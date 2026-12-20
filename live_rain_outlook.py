"""
SkySense AI - Stage 4B: Forecast-Assisted Live AI Rain Outlook (Nashik Only)
----------------------------------------------------------------------------
Generates an EXPERIMENTAL next-day rain probability for tomorrow in Nashik,
Maharashtra, India by feeding today's full-day forecast estimates from the
official Open-Meteo Forecast API into our existing Stage 4A Joblib model.

Key safeguards:
  - Does NOT retrain or modify the saved Logistic Regression pipeline.
  - Requests ONLY today's calendar day (`forecast_days=1`) in Asia/Kolkata so
    tomorrow's weather values are never fetched or used as model inputs.
  - Locked strictly to Nashik's exact training coordinates and timezone.
  - Strictly validates exact feature names, order, units, and finite values.
  - Never invents probabilities or falls back to stale historical rows if the
    API fails or returns missing data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import requests

from historical_data import (
    NASHIK_LATITUDE,
    NASHIK_LONGITUDE,
    NASHIK_NAME,
    NASHIK_TIMEZONE,
)
from rain_predictor import (
    ModelPredictionError,
    RainPrediction,
    predict_next_day_rain,
)
from weather_api import REQUEST_TIMEOUT, WEATHER_URL

# Exact expected units matching Stage 4A ERA5 training metadata
EXPECTED_FEATURE_UNITS: dict[str, str] = {
    "temperature_2m_min": "°C",
    "temperature_2m_max": "°C",
    "temperature_2m_mean": "°C",
    "relative_humidity_2m_mean": "%",
    "rain_sum": "mm",
    "wind_speed_10m_max": "km/h",
    "wind_speed_10m_mean": "km/h",
    "cloud_cover_mean": "%",
    "pressure_msl_mean": "hPa",
}


@dataclass(frozen=True)
class LiveRainOutlook:
    """Complete Stage 4B experimental live AI outlook result for Nashik."""

    location_name: str
    latitude: float
    longitude: float
    api_grid_latitude: float | None
    api_grid_longitude: float | None
    elevation_m: float | None
    timezone: str
    timezone_abbreviation: str | None
    input_date: str
    target_date: str
    prediction: RainPrediction
    features: dict[str, float]
    feature_units: dict[str, str]
    feature_sources: dict[str, str]
    model_name: str
    rain_threshold_mm: float
    forecast_source: str
    updated_at_local: str


def _fetch_today_forecast_payload(feature_names: list[str]) -> dict[str, Any]:
    """
    Fetches ONLY today's daily forecast aggregates (`forecast_days=1`) for
    Nashik from Open-Meteo Forecast API using training coordinates & timezone.
    """
    params = {
        "latitude": NASHIK_LATITUDE,
        "longitude": NASHIK_LONGITUDE,
        "daily": ",".join(feature_names),
        "forecast_days": 1,
        "timezone": NASHIK_TIMEZONE,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }

    try:
        response = requests.get(
            WEATHER_URL,
            params=params,
            timeout=REQUEST_TIMEOUT,
            headers={"User-Agent": "SkySenseAI/1.0 (Stage 4B Live AI Outlook)"},
        )
        response.raise_for_status()
    except requests.exceptions.Timeout as exc:
        raise ModelPredictionError(
            "Prediction unavailable: Open-Meteo Forecast API timed out while fetching "
            "today's full-day inputs for Nashik."
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise ModelPredictionError(
            "Prediction unavailable: Could not connect to Open-Meteo Forecast API. "
            "Check your internet connection and try refreshing."
        ) from exc
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        raise ModelPredictionError(
            f"Prediction unavailable: Open-Meteo Forecast API returned HTTP {status}."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise ModelPredictionError(
            "Prediction unavailable: Unexpected network error while contacting Open-Meteo."
        ) from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise ModelPredictionError(
            "Prediction unavailable: Received unreadable JSON from Open-Meteo Forecast API."
        ) from exc

    if not isinstance(payload, dict):
        raise ModelPredictionError(
            "Prediction unavailable: Unexpected response format from Open-Meteo Forecast API."
        )

    if payload.get("error"):
        reason = payload.get("reason") or "The API reported an error."
        raise ModelPredictionError(f"Prediction unavailable: {reason}")

    return payload


def _extract_and_validate_today_features(
    payload: dict[str, Any],
    feature_names: list[str],
    expected_input_date: str,
) -> tuple[dict[str, float], dict[str, str], dict[str, str]]:
    """
    Validates that the Open-Meteo response covers strictly today's local date
    in Nashik, matches expected training units, and contains finite numbers for
    every required model feature in exact training order.
    """
    daily = payload.get("daily")
    daily_units = payload.get("daily_units") or {}

    if not isinstance(daily, dict):
        raise ModelPredictionError(
            "Prediction unavailable: Open-Meteo did not return daily forecast aggregates."
        )

    times = daily.get("time")
    if not isinstance(times, list) or not times:
        raise ModelPredictionError(
            "Prediction unavailable: Open-Meteo daily forecast did not include a date list."
        )

    # Locate strictly today's date in Nashik's local timezone (never pick tomorrow)
    if expected_input_date not in times:
        raise ModelPredictionError(
            f"Prediction unavailable: Today's local date ({expected_input_date}) for Nashik "
            "was not present in the Open-Meteo response."
        )
    day_idx = times.index(expected_input_date)

    features: dict[str, float] = {}
    units_used: dict[str, str] = {}
    sources_used: dict[str, str] = {}

    for col in feature_names:
        expected_unit = EXPECTED_FEATURE_UNITS.get(col)
        actual_unit = daily_units.get(col)
        if expected_unit and actual_unit != expected_unit:
            raise ModelPredictionError(
                f"Prediction unavailable: Unit mismatch for '{col}' "
                f"(expected '{expected_unit}', received '{actual_unit}')."
            )

        series = daily.get(col)
        if not isinstance(series, list) or day_idx >= len(series):
            raise ModelPredictionError(
                f"Prediction unavailable: Missing required daily forecast feature '{col}'."
            )

        raw_val = series[day_idx]
        if raw_val is None or isinstance(raw_val, bool):
            raise ModelPredictionError(
                f"Prediction unavailable: Open-Meteo returned a missing value for '{col}'."
            )

        try:
            num_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ModelPredictionError(
                f"Prediction unavailable: Non-numeric value returned for '{col}'."
            ) from exc

        if not math.isfinite(num_val):
            raise ModelPredictionError(
                f"Prediction unavailable: Non-finite value returned for '{col}'."
            )

        features[col] = num_val
        units_used[col] = str(actual_unit or expected_unit or "")
        sources_used[col] = "Open-Meteo daily aggregate (today full-day forecast)"

    return features, units_used, sources_used


def generate_live_nashik_outlook(
    pipeline: Any,
    metadata: dict[str, Any],
    now_local: datetime | None = None,
) -> LiveRainOutlook:
    """
    Runs the Stage 4B forecast-assisted experimental prediction for tomorrow
    in Nashik ONLY. Accepts no city argument to guarantee Nashik restriction.
    """
    feature_names: list[str] = list(metadata.get("feature_names") or [])
    if not feature_names:
        raise ModelPredictionError(
            "Prediction unavailable: Model metadata is missing 'feature_names'."
        )

    tz_obj = ZoneInfo(NASHIK_TIMEZONE)
    current_local = (
        now_local.astimezone(tz_obj) if now_local is not None else datetime.now(tz_obj)
    )
    input_date = current_local.strftime("%Y-%m-%d")
    target_date = (current_local.date() + timedelta(days=1)).isoformat()

    payload = _fetch_today_forecast_payload(feature_names)
    features, units_used, sources_used = _extract_and_validate_today_features(
        payload=payload,
        feature_names=feature_names,
        expected_input_date=input_date,
    )

    # Reuse Stage 4A's exact predict_proba + stored decision threshold logic
    prediction = predict_next_day_rain(pipeline, metadata, features)

    tz_abbr = (
        str(payload["timezone_abbreviation"])
        if payload.get("timezone_abbreviation")
        else current_local.strftime("%Z")
    )
    updated_label = current_local.strftime("%d %b %Y, %I:%M %p").replace(" 0", " ")
    if tz_abbr:
        updated_label = f"{updated_label} {tz_abbr}"

    return LiveRainOutlook(
        location_name=NASHIK_NAME,
        latitude=NASHIK_LATITUDE,
        longitude=NASHIK_LONGITUDE,
        api_grid_latitude=payload.get("latitude"),
        api_grid_longitude=payload.get("longitude"),
        elevation_m=payload.get("elevation"),
        timezone=str(payload.get("timezone") or NASHIK_TIMEZONE),
        timezone_abbreviation=tz_abbr or None,
        input_date=input_date,
        target_date=target_date,
        prediction=prediction,
        features=features,
        feature_units=units_used,
        feature_sources=sources_used,
        model_name=str(metadata.get("model_name") or "LogisticRegression"),
        rain_threshold_mm=float(metadata.get("rain_threshold_mm", 1.0)),
        forecast_source="Open-Meteo Forecast API (daily aggregates, forecast_days=1)",
        updated_at_local=updated_label,
    )
