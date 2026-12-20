"""
SkySense AI - Weather API Integration Module (Stages 1 & 2)
-----------------------------------------------------------
Connects to the official Open-Meteo Geocoding and Weather Forecast APIs
to fetch real-time weather, the next 24-hour forecast, and the 7-day
daily forecast with clear error handling.

This module contains zero invented weather values: if the API omits a
field, it stays None so the user interface can display it honestly.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import requests

# Official Open-Meteo endpoints (no API key required)
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

# Timeout in seconds for all network requests (connect, read)
REQUEST_TIMEOUT = (5, 10)

# Mapping of official WMO weather interpretation codes to:
#   (human-readable label, visual category for icon & card atmosphere)
WMO_WEATHER_CODES: dict[int, tuple[str, str]] = {
    0: ("Clear sky", "clear"),
    1: ("Mainly clear", "mainly_clear"),
    2: ("Partly cloudy", "partly_cloudy"),
    3: ("Overcast", "cloudy"),
    45: ("Fog", "fog"),
    48: ("Depositing rime fog", "fog"),
    51: ("Light drizzle", "drizzle"),
    53: ("Moderate drizzle", "drizzle"),
    55: ("Dense drizzle", "drizzle"),
    56: ("Light freezing drizzle", "drizzle"),
    57: ("Dense freezing drizzle", "drizzle"),
    61: ("Slight rain", "rain"),
    63: ("Moderate rain", "rain"),
    65: ("Heavy rain", "rain"),
    66: ("Light freezing rain", "rain"),
    67: ("Heavy freezing rain", "rain"),
    71: ("Slight snowfall", "snow"),
    73: ("Moderate snowfall", "snow"),
    75: ("Heavy snowfall", "snow"),
    77: ("Snow grains", "snow"),
    80: ("Slight rain showers", "rain"),
    81: ("Moderate rain showers", "rain"),
    82: ("Violent rain showers", "rain"),
    85: ("Slight snow showers", "snow"),
    86: ("Heavy snow showers", "snow"),
    95: ("Thunderstorm", "thunderstorm"),
    96: ("Thunderstorm with slight hail", "thunderstorm"),
    99: ("Thunderstorm with heavy hail", "thunderstorm"),
}


class WeatherAPIError(Exception):
    """Friendly exception raised when geocoding or weather fetching fails."""


@dataclass(frozen=True)
class Location:
    """Represents a single verified geographic location from Open-Meteo."""

    id: int | None
    name: str
    latitude: float
    longitude: float
    country: str | None = None
    admin1: str | None = None
    timezone: str | None = None

    @property
    def region_label(self) -> str:
        """Returns 'State, Country' when available, without empty commas."""
        parts = [part for part in (self.admin1, self.country) if part]
        return ", ".join(parts)

    @property
    def display_label(self) -> str:
        """Clear label used in the location disambiguation dropdown."""
        region = self.region_label
        coords = f"{self.latitude:.2f}°, {self.longitude:.2f}°"
        if region:
            return f"{self.name}, {region} ({coords})"
        return f"{self.name} ({coords})"


@dataclass(frozen=True)
class CurrentWeather:
    """Structured real-time weather observation returned by Open-Meteo."""

    location: Location
    temperature: float | None
    temperature_unit: str
    feels_like: float | None
    feels_like_unit: str
    humidity: int | float | None
    humidity_unit: str
    wind_speed: float | None
    wind_speed_unit: str
    weather_code: int | None
    condition: str
    visual_key: str
    is_day: bool | None
    raw_time: str | None
    timezone: str | None
    timezone_abbreviation: str | None
    formatted_time: str
    formatted_date: str


@dataclass(frozen=True)
class HourlyForecastPoint:
    """One hour in the next 24-hour Open-Meteo forecast (city local time)."""

    raw_time: str
    short_time: str
    full_time_label: str
    temperature: float | None
    temperature_unit: str
    feels_like: float | None
    humidity: float | None
    humidity_unit: str
    wind_speed: float | None
    wind_speed_unit: str
    precip_probability: float | None
    precip_prob_unit: str
    weather_code: int | None
    condition: str
    visual_key: str
    is_day: bool | None


@dataclass(frozen=True)
class DailyForecastPoint:
    """One day in the 7-day Open-Meteo daily forecast (city local time)."""

    raw_date: str
    day_label: str
    date_label: str
    full_date_label: str
    temp_min: float | None
    temp_max: float | None
    temp_unit: str
    precip_probability_max: float | None
    precip_prob_unit: str
    weather_code: int | None
    condition: str
    visual_key: str


@dataclass(frozen=True)
class WeatherReport:
    """Complete live observation plus Open-Meteo hourly & 7-day forecasts."""

    current: CurrentWeather
    hourly: list[HourlyForecastPoint]
    daily: list[DailyForecastPoint]
    timezone: str | None
    timezone_abbreviation: str | None


def _make_request(url: str, params: dict[str, Any]) -> dict[str, Any]:
    """
    Sends a GET request and converts network/API failures into clear,
    beginner-friendly WeatherAPIError messages.
    """
    try:
        response = requests.get(
            url,
            params=params,
            timeout=REQUEST_TIMEOUT,
            headers={"User-Agent": "SkySenseAI/1.0 (Live Weather Dashboard)"},
        )
        response.raise_for_status()
    except requests.exceptions.Timeout as exc:
        raise WeatherAPIError(
            "The weather service took too long to respond (request timed out). "
            "Please try again in a moment."
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise WeatherAPIError(
            "Could not connect to Open-Meteo. Please check your internet connection "
            "and try again."
        ) from exc
    except requests.exceptions.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else "unknown"
        raise WeatherAPIError(
            f"The weather service returned an error (HTTP {status_code}). "
            "Please try again shortly."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise WeatherAPIError(
            "An unexpected network error occurred while contacting Open-Meteo."
        ) from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise WeatherAPIError(
            "Received an unreadable response from the weather service."
        ) from exc

    if not isinstance(payload, dict):
        raise WeatherAPIError(
            "Received an unexpected data format from the weather service."
        )

    if payload.get("error"):
        reason = payload.get("reason") or "The API reported an error."
        raise WeatherAPIError(str(reason))

    return payload


def _to_number(value: Any) -> float | None:
    """Safely converts a numeric API value to float, returning None if missing."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> int | None:
    """Safely converts an integer API value to int, returning None if missing."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _to_is_day(value: Any) -> bool | None:
    """Safely converts Open-Meteo's 0/1 is_day flag to bool or None."""
    if value in (0, 1) and not isinstance(value, bool):
        return bool(value)
    return None


def _safe_at(seq: Any, index: int) -> Any:
    """Safely reads sequence[index], returning None if missing or out of bounds."""
    if isinstance(seq, list) and 0 <= index < len(seq):
        return seq[index]
    return None


def _parse_iso(raw: str | None) -> datetime | None:
    """Parses an ISO date or datetime string, returning None if invalid."""
    if not raw or not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def describe_weather_code(code: int | None, is_day: bool | None) -> tuple[str, str]:
    """
    Translates a WMO weather code into:
      - A human-readable condition description
      - A visual key (adding '_night' for clear/partly cloudy night skies)
    """
    if code is None or code not in WMO_WEATHER_CODES:
        return ("Condition unavailable", "unknown")

    label, category = WMO_WEATHER_CODES[code]
    if is_day is False and category in {"clear", "mainly_clear", "partly_cloudy"}:
        return (label, f"{category}_night")
    return (label, category)


def _format_local_observation_time(
    raw_time: str | None,
    tz_abbr: str | None,
) -> tuple[str, str]:
    """
    Formats Open-Meteo's local ISO timestamp (e.g. '2026-12-19T13:00') into
    a crisp display pair: ('01:00 PM', '19 Dec 2026 · IST').
    """
    if not raw_time:
        return ("Unavailable", "Local time not reported")

    try:
        parsed = datetime.fromisoformat(raw_time)
    except ValueError:
        suffix = f" · {tz_abbr}" if tz_abbr else ""
        return (raw_time, f"Local time{suffix}")

    time_part = parsed.strftime("%I:%M %p").lstrip("0")
    date_part = parsed.strftime("%d %b %Y")
    if tz_abbr:
        return (time_part, f"{date_part} · {tz_abbr}")
    return (time_part, date_part)


def search_locations(query: str, count: int = 8) -> list[Location]:
    """
    Searches for matching cities using Open-Meteo's Geocoding API.
    Raises WeatherAPIError on blank input, network issues, or no matches.
    """
    cleaned = query.strip()
    if not cleaned:
        raise WeatherAPIError("Please enter a city name to search.")

    params = {
        "name": cleaned,
        "count": max(1, min(count, 20)),
        "language": "en",
        "format": "json",
    }
    payload = _make_request(GEOCODING_URL, params)
    results = payload.get("results") or []

    locations: list[Location] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        lat = _to_number(item.get("latitude"))
        lon = _to_number(item.get("longitude"))
        if not name or lat is None or lon is None:
            continue
        locations.append(
            Location(
                id=_to_int(item.get("id")),
                name=str(name),
                latitude=lat,
                longitude=lon,
                country=str(item["country"]) if item.get("country") else None,
                admin1=str(item["admin1"]) if item.get("admin1") else None,
                timezone=str(item["timezone"]) if item.get("timezone") else None,
            )
        )

    if not locations:
        raise WeatherAPIError(
            f'No matching city was found for "{cleaned}". '
            "Try checking the spelling or adding a country name."
        )

    return locations


def pick_default_location(
    locations: list[Location],
    preferred_country: str = "India",
) -> int:
    """
    Returns the index of the best default match (used for initial load of
    Nashik, India). Falls back to index 0 if the preferred country isn't listed.
    """
    for idx, loc in enumerate(locations):
        if loc.country and loc.country.lower() == preferred_country.lower():
            return idx
    return 0


def _parse_current_weather(
    location: Location,
    payload: dict[str, Any],
) -> CurrentWeather:
    """Parses the 'current' section of an Open-Meteo forecast payload."""
    current = payload.get("current")
    units = payload.get("current_units") or {}

    if not isinstance(current, dict):
        raise WeatherAPIError(
            "Open-Meteo did not return current weather measurements for this location."
        )

    is_day = _to_is_day(current.get("is_day"))
    weather_code = _to_int(current.get("weather_code"))
    condition, visual_key = describe_weather_code(weather_code, is_day)

    raw_time = str(current["time"]) if current.get("time") else None
    tz_name = str(payload["timezone"]) if payload.get("timezone") else location.timezone
    tz_abbr = (
        str(payload["timezone_abbreviation"])
        if payload.get("timezone_abbreviation")
        else None
    )
    formatted_time, formatted_date = _format_local_observation_time(raw_time, tz_abbr)

    return CurrentWeather(
        location=location,
        temperature=_to_number(current.get("temperature_2m")),
        temperature_unit=str(units.get("temperature_2m") or "°C"),
        feels_like=_to_number(current.get("apparent_temperature")),
        feels_like_unit=str(units.get("apparent_temperature") or "°C"),
        humidity=_to_number(current.get("relative_humidity_2m")),
        humidity_unit=str(units.get("relative_humidity_2m") or "%"),
        wind_speed=_to_number(current.get("wind_speed_10m")),
        wind_speed_unit=str(units.get("wind_speed_10m") or "km/h"),
        weather_code=weather_code,
        condition=condition,
        visual_key=visual_key,
        is_day=is_day,
        raw_time=raw_time,
        timezone=tz_name,
        timezone_abbreviation=tz_abbr,
        formatted_time=formatted_time,
        formatted_date=formatted_date,
    )


def _parse_hourly_forecast(
    payload: dict[str, Any],
    current_raw_time: str | None,
    hours: int = 24,
) -> list[HourlyForecastPoint]:
    """
    Extracts the next `hours` hourly entries starting at the current local
    hour in the selected city's timezone.
    """
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict):
        return []

    times = hourly.get("time")
    if not isinstance(times, list) or not times:
        return []

    units = payload.get("hourly_units") or {}
    temp_unit = str(units.get("temperature_2m") or "°C")
    humidity_unit = str(units.get("relative_humidity_2m") or "%")
    wind_unit = str(units.get("wind_speed_10m") or "km/h")
    precip_unit = str(units.get("precipitation_probability") or "%")

    temps = hourly.get("temperature_2m")
    feels = hourly.get("apparent_temperature")
    humidities = hourly.get("relative_humidity_2m")
    winds = hourly.get("wind_speed_10m")
    precips = hourly.get("precipitation_probability")
    codes = hourly.get("weather_code")
    day_flags = hourly.get("is_day")

    # Align starting slot with the city's current local hour (e.g. 13:15 -> 13:00)
    current_dt = _parse_iso(current_raw_time)
    start_idx = 0
    if current_dt is not None:
        current_hour = current_dt.replace(minute=0, second=0, microsecond=0)
        for idx, raw in enumerate(times):
            point_dt = _parse_iso(str(raw)) if raw is not None else None
            if point_dt is not None and point_dt >= current_hour:
                start_idx = idx
                break

    points: list[HourlyForecastPoint] = []
    for offset, idx in enumerate(range(start_idx, min(len(times), start_idx + hours))):
        raw_t = str(times[idx])
        dt = _parse_iso(raw_t)
        if dt is not None:
            hour_label = dt.strftime("%I %p").lstrip("0")
            short_time = "Now" if offset == 0 and current_dt is not None else hour_label
            full_label = f"{dt.strftime('%a, %d %b')} · {dt.strftime('%I:%M %p').lstrip('0')}"
        else:
            short_time = raw_t
            full_label = raw_t

        code = _to_int(_safe_at(codes, idx))
        is_day = _to_is_day(_safe_at(day_flags, idx))
        condition, visual_key = describe_weather_code(code, is_day)

        points.append(
            HourlyForecastPoint(
                raw_time=raw_t,
                short_time=short_time,
                full_time_label=full_label,
                temperature=_to_number(_safe_at(temps, idx)),
                temperature_unit=temp_unit,
                feels_like=_to_number(_safe_at(feels, idx)),
                humidity=_to_number(_safe_at(humidities, idx)),
                humidity_unit=humidity_unit,
                wind_speed=_to_number(_safe_at(winds, idx)),
                wind_speed_unit=wind_unit,
                precip_probability=_to_number(_safe_at(precips, idx)),
                precip_prob_unit=precip_unit,
                weather_code=code,
                condition=condition,
                visual_key=visual_key,
                is_day=is_day,
            )
        )

    return points


def _parse_daily_forecast(
    payload: dict[str, Any],
    current_raw_time: str | None,
    days: int = 7,
) -> list[DailyForecastPoint]:
    """Extracts up to `days` daily forecast entries in the city's local timezone."""
    daily = payload.get("daily")
    if not isinstance(daily, dict):
        return []

    dates = daily.get("time")
    if not isinstance(dates, list) or not dates:
        return []

    units = payload.get("daily_units") or {}
    temp_unit = str(units.get("temperature_2m_max") or units.get("temperature_2m_min") or "°C")
    precip_unit = str(units.get("precipitation_probability_max") or "%")

    max_temps = daily.get("temperature_2m_max")
    min_temps = daily.get("temperature_2m_min")
    precip_max = daily.get("precipitation_probability_max")
    codes = daily.get("weather_code")

    current_dt = _parse_iso(current_raw_time)
    today_date = current_dt.date() if current_dt is not None else None

    points: list[DailyForecastPoint] = []
    for idx in range(min(len(dates), days)):
        raw_d = str(dates[idx])
        dt = _parse_iso(raw_d)
        if dt is not None:
            if today_date is not None and dt.date() == today_date:
                day_label = "Today"
            elif today_date is not None and (dt.date() - today_date).days == 1:
                day_label = "Tomorrow"
            else:
                day_label = dt.strftime("%a")
            date_label = dt.strftime("%d %b")
            full_date_label = dt.strftime("%a, %d %b %Y")
        else:
            day_label = raw_d
            date_label = ""
            full_date_label = raw_d

        code = _to_int(_safe_at(codes, idx))
        condition, visual_key = describe_weather_code(code, is_day=True)

        points.append(
            DailyForecastPoint(
                raw_date=raw_d,
                day_label=day_label,
                date_label=date_label,
                full_date_label=full_date_label,
                temp_min=_to_number(_safe_at(min_temps, idx)),
                temp_max=_to_number(_safe_at(max_temps, idx)),
                temp_unit=temp_unit,
                precip_probability_max=_to_number(_safe_at(precip_max, idx)),
                precip_prob_unit=precip_unit,
                weather_code=code,
                condition=condition,
                visual_key=visual_key,
            )
        )

    return points


def fetch_current_weather(location: Location) -> CurrentWeather:
    """
    Fetches live current weather metrics for the provided Location.
    Only returns values directly reported by Open-Meteo (missing -> None).
    """
    params = {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "current": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "apparent_temperature,"
            "is_day,"
            "weather_code,"
            "wind_speed_10m"
        ),
        "timezone": "auto",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
    }
    payload = _make_request(WEATHER_URL, params)
    return _parse_current_weather(location, payload)


def fetch_weather_report(location: Location) -> WeatherReport:
    """
    Fetches live current weather, the next 24-hour forecast, and the 7-day
    daily forecast in a single Open-Meteo API request.
    """
    params = {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "current": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "apparent_temperature,"
            "is_day,"
            "weather_code,"
            "wind_speed_10m"
        ),
        "hourly": (
            "temperature_2m,"
            "apparent_temperature,"
            "relative_humidity_2m,"
            "precipitation_probability,"
            "weather_code,"
            "is_day,"
            "wind_speed_10m"
        ),
        "daily": (
            "weather_code,"
            "temperature_2m_max,"
            "temperature_2m_min,"
            "precipitation_probability_max"
        ),
        "forecast_days": 8,
        "timezone": "auto",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
    }
    payload = _make_request(WEATHER_URL, params)
    current = _parse_current_weather(location, payload)
    hourly = _parse_hourly_forecast(payload, current.raw_time, hours=24)
    daily = _parse_daily_forecast(payload, current.raw_time, days=7)

    return WeatherReport(
        current=current,
        hourly=hourly,
        daily=daily,
        timezone=current.timezone,
        timezone_abbreviation=current.timezone_abbreviation,
    )
