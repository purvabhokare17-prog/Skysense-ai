"""
SkySense AI - Historical Weather Data & Analytics Module (Stage 3)
------------------------------------------------------------------
Collects, validates, saves, caches, and aggregates 10 years (2016–2025) of
daily historical weather data for Nashik, Maharashtra, India from the
official Open-Meteo Historical Weather API (ERA5 reanalysis model).

Data integrity rules:
  - Missing values are preserved honestly as NaN / empty CSV cells.
  - This module never invents, interpolates, or silently fills weather data.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from weather_api import WeatherAPIError

# Official Open-Meteo Historical Weather (Archive) API endpoint
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Verified Nashik, Maharashtra, India coordinates (from Open-Meteo Geocoding API)
NASHIK_NAME = "Nashik, Maharashtra, India"
NASHIK_LATITUDE = 19.99727
NASHIK_LONGITUDE = 73.79096
NASHIK_TIMEZONE = "Asia/Kolkata"

# 10 full calendar years (2016, 2020, 2024 are leap years -> 3,653 days)
START_DATE = "2016-01-01"
END_DATE = "2025-12-31"

# Consistent single reanalysis model across the full period
REANALYSIS_MODEL = "era5"

# Documented Open-Meteo Archive API daily variables
DAILY_VARIABLES: tuple[str, ...] = (
    "temperature_2m_min",
    "temperature_2m_max",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "rain_sum",
    "precipitation_sum",
    "wind_speed_10m_max",
    "wind_speed_10m_mean",
    "cloud_cover_mean",
    "pressure_msl_mean",
)

# Project-relative data paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CSV_PATH = DATA_DIR / "nashik_daily_weather_2016_2025.csv"
METADATA_PATH = DATA_DIR / "nashik_daily_weather_metadata.json"

# Longer read timeout because 10 years of daily data is a larger response
ARCHIVE_TIMEOUT = (5, 45)

# Clean human-readable labels for charts, previews, and data quality checks
COLUMN_LABELS: dict[str, str] = {
    "date": "Date",
    "temperature_2m_min": "Min Temperature",
    "temperature_2m_max": "Max Temperature",
    "temperature_2m_mean": "Mean Temperature",
    "relative_humidity_2m_mean": "Mean Relative Humidity",
    "rain_sum": "Rain Sum",
    "precipitation_sum": "Precipitation Sum",
    "wind_speed_10m_max": "Max Wind Speed (10m)",
    "wind_speed_10m_mean": "Mean Wind Speed (10m)",
    "cloud_cover_mean": "Mean Cloud Cover",
    "pressure_msl_mean": "Mean Sea-Level Pressure",
}

MONTH_NAMES: tuple[str, ...] = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)


def fetch_nashik_historical_weather(
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    latitude: float = NASHIK_LATITUDE,
    longitude: float = NASHIK_LONGITUDE,
    model: str = REANALYSIS_MODEL,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Downloads daily historical weather data from Open-Meteo's Archive API
    for Nashik, Maharashtra, India and returns (dataframe, metadata_dict).
    """
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": NASHIK_TIMEZONE,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
        "models": model,
    }

    try:
        response = requests.get(
            ARCHIVE_URL,
            params=params,
            timeout=ARCHIVE_TIMEOUT,
            headers={"User-Agent": "SkySenseAI/1.0 (Historical Weather Analytics)"},
        )
        response.raise_for_status()
    except requests.exceptions.Timeout as exc:
        raise WeatherAPIError(
            "Open-Meteo Historical Weather API timed out while downloading the "
            "10-year dataset. Please try again in a moment."
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise WeatherAPIError(
            "Could not connect to Open-Meteo Historical Weather API. "
            "Please check your internet connection."
        ) from exc
    except requests.exceptions.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else "unknown"
        raise WeatherAPIError(
            f"Open-Meteo Historical Weather API returned HTTP {status_code}."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise WeatherAPIError(
            "An unexpected network error occurred while downloading historical weather data."
        ) from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise WeatherAPIError(
            "Received unreadable JSON from the Open-Meteo Historical Weather API."
        ) from exc

    if not isinstance(payload, dict):
        raise WeatherAPIError(
            "Unexpected response format from the Open-Meteo Historical Weather API."
        )

    if payload.get("error"):
        raise WeatherAPIError(
            str(payload.get("reason") or "The Historical Weather API returned an error.")
        )

    daily = payload.get("daily")
    if not isinstance(daily, dict) or not daily.get("time"):
        raise WeatherAPIError(
            "The Historical Weather API response did not contain daily records."
        )

    # Build DataFrame preserving exact API values (None -> NaN, never filled)
    raw_frame: dict[str, Any] = {"date": daily["time"]}
    for var in DAILY_VARIABLES:
        if var not in daily:
            raise WeatherAPIError(
                f"Expected historical variable '{var}' was missing from the API response."
            )
        raw_frame[var] = daily[var]

    df = pd.DataFrame(raw_frame)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for var in DAILY_VARIABLES:
        df[var] = pd.to_numeric(df[var], errors="coerce")

    validation = validate_historical_dataframe(df, expected_start=start_date, expected_end=end_date)

    metadata: dict[str, Any] = {
        "source": "Open-Meteo Historical Weather API",
        "source_url": ARCHIVE_URL,
        "location": NASHIK_NAME,
        "model": model,
        "requested_latitude": latitude,
        "requested_longitude": longitude,
        "grid_latitude": payload.get("latitude"),
        "grid_longitude": payload.get("longitude"),
        "elevation_m": payload.get("elevation"),
        "timezone": payload.get("timezone") or NASHIK_TIMEZONE,
        "timezone_abbreviation": payload.get("timezone_abbreviation"),
        "start_date": start_date,
        "end_date": end_date,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "units": {
            var: str((payload.get("daily_units") or {}).get(var, ""))
            for var in DAILY_VARIABLES
        },
        "validation": validation,
    }

    return df, metadata


def validate_historical_dataframe(
    df: pd.DataFrame,
    expected_start: str = START_DATE,
    expected_end: str = END_DATE,
) -> dict[str, Any]:
    """
    Runs strict read-only data quality checks without altering or filling any values:
      - Actual vs expected record count
      - Missing calendar dates in range
      - Chronological ordering
      - Duplicate date entries
      - Missing (NaN) values per column
    """
    dates = pd.to_datetime(df["date"], errors="coerce")
    valid_dates = dates.dropna()

    expected_range = pd.date_range(start=expected_start, end=expected_end, freq="D")
    actual_unique = pd.DatetimeIndex(valid_dates.unique())
    missing_dates = expected_range.difference(actual_unique)

    is_chronological = bool(dates.isna().sum() == 0 and valid_dates.is_monotonic_increasing)
    duplicate_count = int(valid_dates.duplicated().sum())

    missing_by_col: dict[str, int] = {
        col: int(df[col].isna().sum())
        for col in ["date", *DAILY_VARIABLES]
        if col in df.columns
    }
    total_missing = int(sum(missing_by_col.values()))

    return {
        "record_count": int(len(df)),
        "expected_days": int(len(expected_range)),
        "date_min": valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else None,
        "date_max": valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None,
        "is_chronological": is_chronological,
        "duplicate_date_count": duplicate_count,
        "missing_date_count": int(len(missing_dates)),
        "missing_dates_sample": [d.strftime("%Y-%m-%d") for d in missing_dates[:10]],
        "complete_date_coverage": bool(len(missing_dates) == 0 and duplicate_count == 0),
        "missing_values_by_column": missing_by_col,
        "total_missing_cells": total_missing,
    }


def save_historical_dataset(
    df: pd.DataFrame,
    metadata: dict[str, Any],
    csv_path: Path = CSV_PATH,
    metadata_path: Path = METADATA_PATH,
) -> None:
    """Saves the historical CSV (empty cells for NaN) and JSON metadata file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    export_df = df.copy()
    export_df["date"] = pd.to_datetime(export_df["date"]).dt.strftime("%Y-%m-%d")
    export_df.to_csv(csv_path, index=False, encoding="utf-8")

    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_historical_dataset(
    csv_path: Path = CSV_PATH,
    metadata_path: Path = METADATA_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Loads the locally cached historical CSV and its metadata JSON.
    Raises WeatherAPIError if the file is missing or unreadable.
    """
    if not csv_path.exists():
        raise WeatherAPIError(
            f"Historical dataset file not found at {csv_path.name}. "
            "Please download the dataset first."
        )

    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
    except Exception as exc:
        raise WeatherAPIError(
            f"Could not read historical dataset '{csv_path.name}': {exc}"
        ) from exc

    if "date" not in df.columns:
        raise WeatherAPIError(
            f"Historical dataset '{csv_path.name}' is missing the required 'date' column."
        )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for var in DAILY_VARIABLES:
        if var in df.columns:
            df[var] = pd.to_numeric(df[var], errors="coerce")

    metadata: dict[str, Any] = {}
    if metadata_path.exists():
        try:
            loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                metadata = loaded
        except (ValueError, OSError):
            metadata = {}

    # Always run fresh validation against the actual loaded CSV
    start_date = str(metadata.get("start_date") or START_DATE)
    end_date = str(metadata.get("end_date") or END_DATE)
    metadata["validation"] = validate_historical_dataframe(
        df,
        expected_start=start_date,
        expected_end=end_date,
    )
    metadata.setdefault("location", NASHIK_NAME)
    metadata.setdefault("source", "Open-Meteo Historical Weather API")
    metadata.setdefault("model", REANALYSIS_MODEL)
    metadata.setdefault("timezone", NASHIK_TIMEZONE)
    return df, metadata


def compute_monthly_rainfall(
    df: pd.DataFrame,
    average_across_years: bool,
) -> pd.DataFrame:
    """
    Computes monthly rainfall & precipitation totals without inventing zeros.
    - When `average_across_years` is False (single year): sum per month (Jan–Dec).
    - When `average_across_years` is True (all years): monthly sum per year-month
      first, then average across available years for each calendar month.
    """
    work = df.dropna(subset=["date"]).copy()
    work["year"] = work["date"].dt.year
    work["month"] = work["date"].dt.month

    ym_totals = (
        work.groupby(["year", "month"], as_index=False)[["rain_sum", "precipitation_sum"]]
        .sum(min_count=1)
    )

    if average_across_years:
        monthly = (
            ym_totals.groupby("month", as_index=False)[["rain_sum", "precipitation_sum"]]
            .mean()
        )
    else:
        monthly = (
            ym_totals.groupby("month", as_index=False)[["rain_sum", "precipitation_sum"]]
            .sum(min_count=1)
        )

    # Ensure all 12 calendar months appear in order (missing months remain NaN)
    all_months = pd.DataFrame({"month": list(range(1, 13))})
    monthly = all_months.merge(monthly, on="month", how="left")
    monthly["month_name"] = [MONTH_NAMES[m - 1] for m in monthly["month"]]
    return monthly


def compute_monthly_temperature(df: pd.DataFrame) -> pd.DataFrame:
    """Computes monthly mean, avg min, and avg max temperatures (NaN-safe)."""
    work = df.dropna(subset=["date"]).copy()
    work["year_month"] = work["date"].dt.to_period("M").dt.to_timestamp()
    monthly = (
        work.groupby("year_month", as_index=False)
        .agg(
            temp_min=("temperature_2m_min", "mean"),
            temp_mean=("temperature_2m_mean", "mean"),
            temp_max=("temperature_2m_max", "mean"),
        )
        .sort_values("year_month")
    )
    return monthly


def compute_annual_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates real yearly temperature, rainfall, and atmospheric summaries."""
    work = df.dropna(subset=["date"]).copy()
    work["year"] = work["date"].dt.year

    annual = work.groupby("year", as_index=False).agg(
        days_recorded=("date", "count"),
        temp_mean=("temperature_2m_mean", "mean"),
        temp_min_avg=("temperature_2m_min", "mean"),
        temp_max_avg=("temperature_2m_max", "mean"),
        temp_min_extreme=("temperature_2m_min", "min"),
        temp_max_extreme=("temperature_2m_max", "max"),
        humidity_mean=("relative_humidity_2m_mean", "mean"),
        wind_mean=("wind_speed_10m_mean", "mean"),
        cloud_cover_mean=("cloud_cover_mean", "mean"),
        pressure_mean=("pressure_msl_mean", "mean"),
    )

    rain_totals = work.groupby("year", as_index=False)[["rain_sum", "precipitation_sum"]].sum(
        min_count=1
    )
    annual = annual.merge(rain_totals, on="year", how="left").sort_values("year")
    return annual
