"""
SkySense AI - Rule-Based Smart Weather Insights
-----------------------------------------------
Generates concise, practical weather insights strictly from the selected
city's real Open-Meteo current observation, next 24-hour forecast, and
7-day forecast.

Scientific transparency:
  - These are deterministic RULE-BASED insights, NOT trained ML predictions.
  - Never fabricates weather data or issues unofficial severe-weather alerts.
  - Skips or marks any insight cleanly when required API values are missing.
"""

from __future__ import annotations

from dataclasses import dataclass

from weather_api import WeatherReport


@dataclass(frozen=True)
class WeatherInsight:
    """Single concise insight card displayed on the Overview tab."""

    category: str
    title: str
    detail: str
    icon_kind: str  # "rain", "temp", "wind", "calendar", "comfort"
    tone: str       # "info", "cyan", "calm", "warm"


def _build_rain_insight(report: WeatherReport) -> WeatherInsight:
    """Builds a calm, practical rainfall & umbrella note from next-24h API data."""
    probs = [
        (p.short_time, float(p.precip_probability))
        for p in report.hourly
        if p.precip_probability is not None
    ]
    if not probs:
        return WeatherInsight(
            category="Rain & Umbrella",
            title="Rain Probability Unavailable",
            detail="Open-Meteo did not report hourly precipitation probabilities for this location.",
            icon_kind="rain",
            tone="info",
        )

    peak_time, peak_prob = max(probs, key=lambda item: item[1])
    if peak_prob >= 60:
        return WeatherInsight(
            category="Rain & Umbrella",
            title="Carry an Umbrella",
            detail=f"Higher rain chance ahead — peaks at {round(peak_prob)}% around {peak_time} (Open-Meteo forecast).",
            icon_kind="rain",
            tone="cyan",
        )
    if peak_prob >= 30:
        return WeatherInsight(
            category="Rain & Umbrella",
            title="Keep an Umbrella Handy",
            detail=f"Moderate rain chance in the next 24h — peaks at {round(peak_prob)}% around {peak_time}.",
            icon_kind="rain",
            tone="info",
        )
    if peak_prob > 0:
        return WeatherInsight(
            category="Rain & Umbrella",
            title="Low Rain Chance",
            detail=f"Mostly dry next 24h; highest hourly probability is {round(peak_prob)}% around {peak_time}.",
            icon_kind="rain",
            tone="calm",
        )
    return WeatherInsight(
        category="Rain & Umbrella",
        title="No Umbrella Needed",
        detail="0% precipitation probability reported across the next 24 hours.",
        icon_kind="rain",
        tone="calm",
    )


def _build_temperature_insight(report: WeatherReport) -> WeatherInsight:
    """Summarizes the actual temperature range expected over the next 24 hours."""
    temps = [
        (p.short_time, float(p.temperature))
        for p in report.hourly
        if p.temperature is not None
    ]
    unit = report.current.temperature_unit or "°C"
    if len(temps) < 2:
        return WeatherInsight(
            category="Temperature Swing",
            title="24-Hour Trend Unavailable",
            detail="Insufficient hourly temperature readings were returned for this city.",
            icon_kind="temp",
            tone="info",
        )

    low_time, low_temp = min(temps, key=lambda item: item[1])
    high_time, high_temp = max(temps, key=lambda item: item[1])
    swing = high_temp - low_temp

    if swing >= 12:
        title = "Large Day–Night Swing"
        advice = "Consider light layers as conditions shift significantly."
        tone = "warm"
    elif swing >= 6:
        title = "Noticeable Daily Shift"
        advice = "Expect comfortable changes between daytime warmth and cooler hours."
        tone = "info"
    else:
        title = "Steady Temperatures"
        advice = "Temperatures stay relatively consistent across the next 24 hours."
        tone = "calm"

    return WeatherInsight(
        category="Temperature Swing",
        title=title,
        detail=(
            f"Range of {low_temp:.1f}{unit} ({low_time}) to {high_temp:.1f}{unit} ({high_time}) "
            f"— {swing:.1f}° spread. {advice}"
        ),
        icon_kind="temp",
        tone=tone,
    )


def _build_wind_and_comfort_insight(report: WeatherReport) -> WeatherInsight:
    """Combines actual wind speed, humidity, and feels-like temperature."""
    cur = report.current
    wind = float(cur.wind_speed) if cur.wind_speed is not None else None
    hum = float(cur.humidity) if cur.humidity is not None else None
    temp = float(cur.temperature) if cur.temperature is not None else None
    feels = float(cur.feels_like) if cur.feels_like is not None else None
    wind_unit = cur.wind_speed_unit or "km/h"

    if wind is None and hum is None and (temp is None or feels is None):
        return WeatherInsight(
            category="Wind & Comfort",
            title="Comfort Data Unavailable",
            detail="Current wind, humidity, and apparent temperature readings were not reported.",
            icon_kind="wind",
            tone="info",
        )

    parts: list[str] = []
    title = "Comfortable Conditions"
    tone = "calm"

    if wind is not None:
        if wind >= 30:
            title = "Breezy to Windy"
            tone = "cyan"
            parts.append(f"Wind at {wind:.1f} {wind_unit} — noticeable outdoors.")
        elif wind >= 18:
            title = "Moderate Breeze"
            tone = "info"
            parts.append(f"Steady breeze at {wind:.1f} {wind_unit}.")
        elif wind >= 8:
            parts.append(f"Light breeze at {wind:.1f} {wind_unit}.")
        else:
            parts.append(f"Calm air at {wind:.1f} {wind_unit}.")

    if temp is not None and feels is not None:
        diff = feels - temp
        if diff >= 2.0:
            parts.append(f"Feels {diff:.1f}° warmer than actual temperature.")
            if title == "Comfortable Conditions":
                title = "Feels Slightly Warmer"
                tone = "warm"
        elif diff <= -2.0:
            parts.append(f"Feels {abs(diff):.1f}° cooler than actual temperature.")
            if title == "Comfortable Conditions":
                title = "Feels Slightly Cooler"
                tone = "info"

    if hum is not None:
        if hum >= 75:
            parts.append(f"High humidity ({round(hum)}%).")
        elif hum <= 30:
            parts.append(f"Dry air ({round(hum)}% humidity).")
        else:
            parts.append(f"Humidity at {round(hum)}%.")

    return WeatherInsight(
        category="Wind & Comfort",
        title=title,
        detail=" ".join(parts),
        icon_kind="wind",
        tone=tone,
    )


def _build_weekly_outlook_insight(report: WeatherReport) -> WeatherInsight:
    """Summarizes the 7-day forecast window from real Open-Meteo daily values."""
    daily = report.daily
    if not daily:
        return WeatherInsight(
            category="7-Day Snapshot",
            title="Weekly Outlook Unavailable",
            detail="Open-Meteo did not return 7-day forecast values for this location.",
            icon_kind="calendar",
            tone="info",
        )

    valid_highs = [d for d in daily if d.temp_max is not None]
    valid_rain = [d for d in daily if d.precip_probability_max is not None]
    parts: list[str] = []
    title = "Weekly Outlook"
    tone = "info"

    if valid_highs:
        warmest = max(valid_highs, key=lambda d: float(d.temp_max))
        coolest = min(valid_highs, key=lambda d: float(d.temp_max))
        if warmest.raw_date != coolest.raw_date:
            parts.append(
                f"Warmest high: {warmest.day_label} ({warmest.temp_max:.0f}°); "
                f"coolest high: {coolest.day_label} ({coolest.temp_max:.0f}°)."
            )
        else:
            parts.append(f"Forecast highs stay near {warmest.temp_max:.0f}°.")

    if valid_rain:
        peak_day = max(valid_rain, key=lambda d: float(d.precip_probability_max))
        peak_pct = float(peak_day.precip_probability_max)
        if peak_pct >= 50:
            title = "Wettest Day Ahead"
            tone = "cyan"
            parts.append(
                f"Highest daily max rain probability: {round(peak_pct)}% on {peak_day.day_label}."
            )
        elif peak_pct > 0:
            title = "Mostly Settled Week"
            tone = "calm"
            parts.append(
                f"Peak daily max rain probability across 7 days: {round(peak_pct)}% ({peak_day.day_label})."
            )
        else:
            title = "Dry Week Ahead"
            tone = "calm"
            parts.append("0% daily max rain probability across the 7-day window.")

    return WeatherInsight(
        category="7-Day Snapshot",
        title=title,
        detail=" ".join(parts) if parts else "Limited daily summary details returned.",
        icon_kind="calendar",
        tone=tone,
    )


def generate_smart_insights(report: WeatherReport) -> list[WeatherInsight]:
    """
    Returns up to four clean, concise rule-based weather insight cards
    for the currently selected city's live WeatherReport.
    """
    return [
        _build_rain_insight(report),
        _build_temperature_insight(report),
        _build_wind_and_comfort_insight(report),
        _build_weekly_outlook_insight(report),
    ]
