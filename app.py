"""
SkySense AI - Live Weather Intelligence Dashboard
-------------------------------------------------
Tagline: Understand the sky. Predict tomorrow.

Run using the project's virtual environment:
    .\\.venv\\Scripts\\python.exe -m streamlit run app.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from historical_data import (
    COLUMN_LABELS,
    CSV_PATH,
    DAILY_VARIABLES,
    compute_annual_summary,
    compute_monthly_rainfall,
    compute_monthly_temperature,
    load_historical_dataset,
)
from live_rain_outlook import LiveRainOutlook, generate_live_nashik_outlook
from rain_predictor import (
    METADATA_PATH as MODEL_METADATA_PATH,
    MODEL_PATH,
    ModelPredictionError,
    load_model_bundle,
    load_test_year_examples,
    predict_next_day_rain,
)
from weather_api import (
    CurrentWeather,
    DailyForecastPoint,
    HourlyForecastPoint,
    Location,
    WeatherAPIError,
    WeatherReport,
    fetch_weather_report,
    pick_default_location,
    search_locations,
)
from weather_insights import WeatherInsight, generate_smart_insights

# Default city loaded on first visit (geocoded live via Open-Meteo)
DEFAULT_CITY = "Nashik"
DEFAULT_COUNTRY = "India"

# ---------------------------------------------------------------------------
# Brand & Weather SVG Icons (crisp inline vectors, zero external dependencies)
# ---------------------------------------------------------------------------

BRAND_LOGO_SVG = (
    '<svg width="38" height="38" viewBox="0 0 40 40" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<defs>'
    '<linearGradient id="ssLogoGrad" x1="4" y1="4" x2="36" y2="36" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#67E8F9"/>'
    '<stop offset="100%" stop-color="#38BDF8"/>'
    '</linearGradient>'
    '</defs>'
    '<rect x="1.5" y="1.5" width="37" height="37" rx="11" '
    'fill="rgba(23,43,77,0.85)" stroke="url(#ssLogoGrad)" stroke-opacity="0.45" stroke-width="1.2"/>'
    '<circle cx="24.5" cy="14.5" r="4.8" fill="#67E8F9" fill-opacity="0.88"/>'
    '<path d="M12.5 26.5h15.2a4.3 4.3 0 0 0 .4-8.58 6.4 6.4 0 0 0-12.2-1.22 '
    '4.9 4.9 0 0 0-3.4 9.8Z" fill="#F1F5F9" fill-opacity="0.95"/>'
    '</svg>'
)

# Subtle weather-dependent atmospheric gradients for the hero card
HERO_GRADIENTS: dict[str, str] = {
    "clear": (
        "radial-gradient(circle at 86% 24%, rgba(56, 189, 248, 0.28) 0%, transparent 48%), "
        "radial-gradient(circle at 12% 85%, rgba(103, 232, 249, 0.14) 0%, transparent 45%), "
        "linear-gradient(135deg, rgba(23, 43, 77, 0.90) 0%, rgba(13, 30, 62, 0.92) 55%, rgba(14, 48, 86, 0.88) 100%)"
    ),
    "clear_night": (
        "radial-gradient(circle at 85% 22%, rgba(103, 232, 249, 0.18) 0%, transparent 46%), "
        "radial-gradient(circle at 18% 85%, rgba(56, 189, 248, 0.12) 0%, transparent 48%), "
        "linear-gradient(135deg, rgba(16, 29, 58, 0.94) 0%, rgba(11, 21, 46, 0.96) 100%)"
    ),
    "mainly_clear": (
        "radial-gradient(circle at 85% 24%, rgba(56, 189, 248, 0.25) 0%, transparent 50%), "
        "linear-gradient(135deg, rgba(23, 43, 77, 0.88) 0%, rgba(15, 39, 74, 0.90) 100%)"
    ),
    "mainly_clear_night": (
        "radial-gradient(circle at 84% 24%, rgba(103, 232, 249, 0.16) 0%, transparent 48%), "
        "linear-gradient(135deg, rgba(18, 32, 62, 0.94) 0%, rgba(12, 23, 48, 0.95) 100%)"
    ),
    "partly_cloudy": (
        "radial-gradient(circle at 82% 28%, rgba(103, 232, 249, 0.20) 0%, transparent 50%), "
        "linear-gradient(135deg, rgba(23, 43, 77, 0.90) 0%, rgba(20, 40, 70, 0.92) 100%)"
    ),
    "partly_cloudy_night": (
        "radial-gradient(circle at 82% 28%, rgba(56, 189, 248, 0.15) 0%, transparent 50%), "
        "linear-gradient(135deg, rgba(18, 33, 61, 0.94) 0%, rgba(14, 26, 51, 0.96) 100%)"
    ),
    "cloudy": (
        "radial-gradient(circle at 80% 25%, rgba(148, 163, 184, 0.18) 0%, transparent 52%), "
        "linear-gradient(135deg, rgba(23, 40, 68, 0.92) 0%, rgba(19, 32, 56, 0.95) 100%)"
    ),
    "fog": (
        "radial-gradient(circle at 75% 40%, rgba(148, 163, 184, 0.20) 0%, transparent 58%), "
        "linear-gradient(135deg, rgba(26, 42, 66, 0.92) 0%, rgba(18, 32, 52, 0.96) 100%)"
    ),
    "drizzle": (
        "radial-gradient(circle at 84% 28%, rgba(56, 189, 248, 0.24) 0%, transparent 50%), "
        "linear-gradient(135deg, rgba(19, 41, 74, 0.94) 0%, rgba(13, 33, 62, 0.95) 100%)"
    ),
    "rain": (
        "radial-gradient(circle at 84% 26%, rgba(56, 189, 248, 0.28) 0%, transparent 48%), "
        "radial-gradient(circle at 18% 90%, rgba(14, 165, 233, 0.16) 0%, transparent 46%), "
        "linear-gradient(135deg, rgba(17, 38, 70, 0.94) 0%, rgba(11, 29, 57, 0.96) 100%)"
    ),
    "snow": (
        "radial-gradient(circle at 82% 24%, rgba(224, 242, 254, 0.22) 0%, transparent 50%), "
        "linear-gradient(135deg, rgba(28, 49, 82, 0.92) 0%, rgba(19, 38, 68, 0.95) 100%)"
    ),
    "thunderstorm": (
        "radial-gradient(circle at 82% 26%, rgba(103, 232, 249, 0.22) 0%, transparent 46%), "
        "radial-gradient(circle at 22% 85%, rgba(56, 189, 248, 0.18) 0%, transparent 48%), "
        "linear-gradient(135deg, rgba(20, 30, 62, 0.96) 0%, rgba(12, 22, 48, 0.98) 100%)"
    ),
    "unknown": (
        "linear-gradient(135deg, rgba(23, 43, 77, 0.88) 0%, rgba(15, 30, 58, 0.92) 100%)"
    ),
}


def get_weather_icon_svg(
    visual_key: str,
    size: int = 112,
    id_prefix: str = "hero",
) -> str:
    """Returns a clean, weather-dependent inline SVG icon with unique gradient IDs."""
    sun_id = f"{id_prefix}_sun"
    moon_id = f"{id_prefix}_moon"
    cloud_id = f"{id_prefix}_cloud"

    sun_orb = (
        f'<circle cx="56" cy="56" r="21" fill="url(#{sun_id})"/>'
        '<g stroke="#FDE68A" stroke-width="3.2" stroke-linecap="round" opacity="0.9">'
        '<line x1="56" y1="18" x2="56" y2="26"/>'
        '<line x1="56" y1="86" x2="56" y2="94"/>'
        '<line x1="18" y1="56" x2="26" y2="56"/>'
        '<line x1="86" y1="56" x2="94" y2="56"/>'
        '<line x1="29.1" y1="29.1" x2="34.8" y2="34.8"/>'
        '<line x1="77.2" y1="77.2" x2="82.9" y2="82.9"/>'
        '<line x1="82.9" y1="29.1" x2="77.2" y2="34.8"/>'
        '<line x1="34.8" y1="77.2" x2="29.1" y2="82.9"/>'
        '</g>'
    )
    moon_orb = (
        f'<path d="M68 28a26 26 0 1 0 18 44.5A22 22 0 1 1 68 28Z" fill="url(#{moon_id})"/>'
        '<circle cx="78" cy="34" r="2.2" fill="#67E8F9" opacity="0.9"/>'
        '<circle cx="88" cy="48" r="1.5" fill="#F1F5F9" opacity="0.75"/>'
        '<circle cx="30" cy="38" r="1.6" fill="#67E8F9" opacity="0.65"/>'
    )
    cloud_main = (
        '<path d="M31 76h49a14 14 0 0 0 1.4-27.93A21 21 0 0 0 41.2 44.2 '
        f'16.2 16.2 0 0 0 31 76Z" fill="url(#{cloud_id})"/>'
    )
    cloud_upper = (
        '<path d="M30 69h49a13.5 13.5 0 0 0 1.3-26.94A20.5 20.5 0 0 0 40.9 38.4 '
        f'15.8 15.8 0 0 0 30 69Z" fill="url(#{cloud_id})"/>'
    )

    if visual_key == "clear":
        body = sun_orb
    elif visual_key == "clear_night":
        body = moon_orb
    elif visual_key in {"mainly_clear", "partly_cloudy"}:
        body = (
            '<g transform="translate(18,-14) scale(0.76)">'
            f'<circle cx="56" cy="56" r="20" fill="url(#{sun_id})"/>'
            '<g stroke="#FDE68A" stroke-width="3.2" stroke-linecap="round" opacity="0.85">'
            '<line x1="56" y1="20" x2="56" y2="27"/>'
            '<line x1="92" y1="56" x2="85" y2="56"/>'
            '<line x1="81" y1="31" x2="76" y2="36"/>'
            '<line x1="31" y1="31" x2="36" y2="36"/>'
            '</g></g>'
            f"{cloud_main}"
        )
    elif visual_key in {"mainly_clear_night", "partly_cloudy_night"}:
        body = (
            '<g transform="translate(26,-10) scale(0.68)">'
            f'<path d="M68 28a26 26 0 1 0 18 44.5A22 22 0 1 1 68 28Z" fill="url(#{moon_id})"/>'
            '</g>'
            '<circle cx="88" cy="30" r="1.8" fill="#67E8F9" opacity="0.85"/>'
            f"{cloud_main}"
        )
    elif visual_key == "cloudy":
        body = (
            '<path d="M40 58h40a11 11 0 0 0 1-21.95 16.5 16.5 0 0 0-31.4-2.8 '
            '12.8 12.8 0 0 0-9.6 24.75Z" fill="#94A3B8" opacity="0.45"/>'
            f"{cloud_main}"
        )
    elif visual_key == "fog":
        body = (
            f"{cloud_upper}"
            '<g stroke="#67E8F9" stroke-width="3.6" stroke-linecap="round" opacity="0.72">'
            '<line x1="25" y1="79" x2="83" y2="79"/>'
            '<line x1="33" y1="89" x2="77" y2="89"/>'
            '<line x1="42" y1="98" x2="68" y2="98"/>'
            '</g>'
        )
    elif visual_key == "drizzle":
        body = (
            f"{cloud_upper}"
            '<g stroke="#67E8F9" stroke-width="3.2" stroke-linecap="round">'
            '<line x1="40" y1="78" x2="36" y2="86"/>'
            '<line x1="56" y1="78" x2="52" y2="86"/>'
            '<line x1="72" y1="78" x2="68" y2="86"/>'
            '</g>'
        )
    elif visual_key == "rain":
        body = (
            f"{cloud_upper}"
            '<g stroke="#38BDF8" stroke-width="3.6" stroke-linecap="round">'
            '<line x1="36" y1="77" x2="30" y2="90"/>'
            '<line x1="52" y1="77" x2="46" y2="93"/>'
            '<line x1="68" y1="77" x2="62" y2="90"/>'
            '<line x1="80" y1="77" x2="75" y2="87"/>'
            '</g>'
        )
    elif visual_key == "snow":
        body = (
            f"{cloud_upper}"
            '<g fill="#E0F2FE">'
            '<circle cx="38" cy="82" r="3.4"/>'
            '<circle cx="54" cy="91" r="3.2"/>'
            '<circle cx="69" cy="81" r="3.4"/>'
            '<circle cx="46" cy="79" r="2.2" opacity="0.8"/>'
            '<circle cx="79" cy="89" r="2.3" opacity="0.8"/>'
            '</g>'
        )
    elif visual_key == "thunderstorm":
        body = (
            f"{cloud_upper}"
            '<path d="M58 67 45 85h11l-4 15 17-21H57l6-12Z" fill="#67E8F9"/>'
            '<line x1="34" y1="79" x2="29" y2="90" stroke="#38BDF8" stroke-width="3.2" stroke-linecap="round"/>'
            '<line x1="79" y1="79" x2="74" y2="90" stroke="#38BDF8" stroke-width="3.2" stroke-linecap="round"/>'
        )
    else:
        body = (
            f"{cloud_upper}"
            '<circle cx="56" cy="85" r="2.4" fill="#67E8F9" opacity="0.7"/>'
        )

    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 112 112" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<defs>'
        f'<linearGradient id="{sun_id}" x1="35" y1="35" x2="77" y2="77" gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#FEF08A"/>'
        '<stop offset="100%" stop-color="#38BDF8"/>'
        '</linearGradient>'
        f'<linearGradient id="{moon_id}" x1="38" y1="28" x2="84" y2="82" gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#E0F2FE"/>'
        '<stop offset="100%" stop-color="#67E8F9"/>'
        '</linearGradient>'
        f'<linearGradient id="{cloud_id}" x1="20" y1="30" x2="88" y2="78" gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#F1F5F9"/>'
        '<stop offset="100%" stop-color="#93C5FD"/>'
        '</linearGradient>'
        '</defs>'
        f"{body}"
        '</svg>'
    )


def get_rain_drop_svg(size: int = 11) -> str:
    """Tiny crisp cyan droplet SVG for rain probability badges."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="#67E8F9" '
        'aria-hidden="true" style="vertical-align:-1px;margin-right:2px;">'
        '<path d="M12 2.69 6.34 9.54a7.5 7.5 0 1 0 11.32 0L12 2.69Z"/>'
        '</svg>'
    )


def get_insight_icon_svg(kind: str) -> str:
    """Crisp inline sky-cyan icons for rule-based Smart Weather Insight cards."""
    paths = {
        "rain": (
            '<path d="M20 16.58A5 5 0 0 0 18 7h-1.26A8 8 0 1 0 4 15.25"/>'
            '<path d="M8 19v2"/><path d="M12 17v4"/><path d="M16 19v2"/>'
        ),
        "temp": (
            '<path d="M14 14.76V3.5a2.5 2.5 0 0 0-5 0v11.26a4.5 4.5 0 1 0 5 0Z"/>'
            '<path d="M11.5 10v7"/>'
        ),
        "wind": (
            '<path d="M9.59 4.59A2 2 0 1 1 11 8H2"/>'
            '<path d="M12.59 19.41A2 2 0 1 0 14 16H2"/>'
            '<path d="M17.73 7.73A2.5 2.5 0 1 1 19.5 12H2"/>'
        ),
        "calendar": (
            '<rect x="3" y="4" width="18" height="18" rx="3"/>'
            '<path d="M16 2v4"/><path d="M8 2v4"/><path d="M3 10h18"/>'
        ),
    }
    return (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" '
        'stroke="#67E8F9" stroke-width="1.85" stroke-linecap="round" '
        'stroke-linejoin="round" aria-hidden="true">'
        f'{paths.get(kind, paths["calendar"])}'
        '</svg>'
    )


def get_metric_icon_svg(kind: str) -> str:
    """Small monochrome sky-blue line icons for the four metric cards."""
    paths = {
        "thermo": (
            '<path d="M14 14.76V3.5a2.5 2.5 0 0 0-5 0v11.26a4.5 4.5 0 1 0 5 0Z"/>'
            '<path d="M11.5 11v6"/>'
        ),
        "humidity": (
            '<path d="M12 2.69 6.34 9.54a7.5 7.5 0 1 0 11.32 0L12 2.69Z"/>'
        ),
        "wind": (
            '<path d="M9.59 4.59A2 2 0 1 1 11 8H2"/>'
            '<path d="M12.59 19.41A2 2 0 1 0 14 16H2"/>'
            '<path d="M17.73 7.73A2.5 2.5 0 1 1 19.5 12H2"/>'
        ),
        "clock": (
            '<circle cx="12" cy="12" r="9"/>'
            '<path d="M12 7v5l3 2"/>'
        ),
    }
    return (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="#67E8F9" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round" aria-hidden="true">'
        f'{paths.get(kind, "")}'
        '</svg>'
    )


# Subtle weather-dependent ambient background glows layered over Midnight Navy #080F23
AMBIENT_CANVAS_TINTS: dict[str, str] = {
    "clear": (
        "radial-gradient(ellipse 70% 44% at 50% -10%, rgba(56, 189, 248, 0.20), transparent 65%), "
        "radial-gradient(ellipse 46% 36% at 92% 18%, rgba(103, 232, 249, 0.10), transparent 62%), "
        "radial-gradient(ellipse 50% 42% at 8% 88%, rgba(23, 43, 77, 0.65), transparent 68%), #080F23"
    ),
    "night": (
        "radial-gradient(ellipse 68% 42% at 50% -10%, rgba(56, 189, 248, 0.12), transparent 65%), "
        "radial-gradient(ellipse 42% 34% at 88% 16%, rgba(103, 232, 249, 0.08), transparent 60%), "
        "radial-gradient(ellipse 52% 42% at 10% 90%, rgba(15, 29, 58, 0.72), transparent 68%), #060C1D"
    ),
    "cloudy": (
        "radial-gradient(ellipse 68% 42% at 50% -10%, rgba(148, 163, 184, 0.14), transparent 65%), "
        "radial-gradient(ellipse 46% 36% at 90% 20%, rgba(56, 189, 248, 0.08), transparent 62%), "
        "radial-gradient(ellipse 48% 40% at 8% 88%, rgba(23, 43, 77, 0.68), transparent 68%), #080F23"
    ),
    "rain": (
        "radial-gradient(ellipse 72% 46% at 50% -10%, rgba(14, 165, 233, 0.22), transparent 65%), "
        "radial-gradient(ellipse 48% 38% at 90% 24%, rgba(103, 232, 249, 0.12), transparent 62%), "
        "radial-gradient(ellipse 50% 44% at 8% 88%, rgba(15, 35, 68, 0.72), transparent 68%), #070E21"
    ),
}


def _build_ambient_style(visual_key: str | None) -> str:
    """Returns a tiny CSS override tinting the app canvas to match active sky conditions."""
    if not visual_key:
        return ""
    if "night" in visual_key:
        tint = AMBIENT_CANVAS_TINTS["night"]
    elif visual_key in {"rain", "drizzle", "thunderstorm"}:
        tint = AMBIENT_CANVAS_TINTS["rain"]
    elif visual_key in {"cloudy", "fog"}:
        tint = AMBIENT_CANVAS_TINTS["cloudy"]
    else:
        tint = AMBIENT_CANVAS_TINTS["clear"]
    return f"<style>.stApp {{ background: {tint}; }}</style>"


# ---------------------------------------------------------------------------
# Styling (Midnight Navy #080F23, Deep Ocean #172B4D, Sky Blue #38BDF8)
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg-navy: #080F23;
  --card-ocean: #172B4D;
  --accent-sky: #38BDF8;
  --accent-cyan: #67E8F9;
  --text-cloud: #F1F5F9;
  --text-muted: #94A3B8;
  --border-glass: rgba(103, 232, 249, 0.14);
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* Deep midnight navy canvas with subtle atmospheric glow */
.stApp {
  background:
    radial-gradient(ellipse 68% 42% at 50% -10%, rgba(56, 189, 248, 0.16), transparent 65%),
    radial-gradient(ellipse 46% 36% at 92% 18%, rgba(103, 232, 249, 0.08), transparent 62%),
    radial-gradient(ellipse 48% 40% at 8% 88%, rgba(23, 43, 77, 0.65), transparent 68%),
    #080F23;
  color: #F1F5F9;
}

/* Clean spacing, remove excess Streamlit chrome */
#MainMenu, footer, header[data-testid="stHeader"] {
  visibility: hidden;
  height: 0;
}

.block-container {
  max-width: 1080px;
  padding: 2rem 1.75rem 2.5rem 1.75rem;
}

/* Top Brand Header */
.ss-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  margin-bottom: 1.5rem;
  flex-wrap: wrap;
}

.ss-brand {
  display: flex;
  align-items: center;
  gap: 0.85rem;
}

.ss-brand-title {
  font-size: 1.45rem;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: #F1F5F9;
  line-height: 1.15;
}

.ss-brand-tagline {
  font-size: 0.86rem;
  color: #94A3B8;
  margin-top: 0.12rem;
}

.ss-live-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.4rem 0.85rem;
  border-radius: 999px;
  background: rgba(23, 43, 77, 0.68);
  border: 1px solid rgba(103, 232, 249, 0.22);
  font-size: 0.75rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #67E8F9;
  backdrop-filter: blur(12px);
}

.ss-live-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #67E8F9;
  box-shadow: 0 0 10px rgba(103, 232, 249, 0.85);
}

/* Search Form Glass Container */
[data-testid="stForm"] {
  background: rgba(23, 43, 77, 0.46);
  border: 1px solid rgba(103, 232, 249, 0.14);
  border-radius: 16px;
  padding: 0.7rem 0.85rem 0.65rem 0.85rem;
  backdrop-filter: blur(12px);
  margin-bottom: 0.75rem;
}

div[data-testid="stTextInput"] input {
  background: rgba(8, 15, 35, 0.72) !important;
  border: 1px solid rgba(103, 232, 249, 0.18) !important;
  border-radius: 11px !important;
  color: #F1F5F9 !important;
  padding: 0.68rem 0.95rem !important;
  font-size: 0.95rem !important;
}

div[data-testid="stTextInput"] input::placeholder {
  color: #64748B !important;
}

div[data-testid="stTextInput"] input:focus {
  border-color: #38BDF8 !important;
  box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.18) !important;
}

/* Primary Search Button */
div[data-testid="stFormSubmitButton"] > button {
  background: linear-gradient(135deg, #38BDF8 0%, #0EA5E9 100%) !important;
  color: #080F23 !important;
  border: none !important;
  border-radius: 11px !important;
  font-weight: 600 !important;
  height: 2.75rem !important;
  width: 100% !important;
  transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}

div[data-testid="stFormSubmitButton"] > button:hover {
  transform: translateY(-1px);
  box-shadow: 0 8px 22px rgba(56, 189, 248, 0.30) !important;
}

/* Secondary Refresh Button */
div[data-testid="stButton"] > button {
  background: rgba(23, 43, 77, 0.70) !important;
  color: #F1F5F9 !important;
  border: 1px solid rgba(103, 232, 249, 0.22) !important;
  border-radius: 11px !important;
  font-weight: 500 !important;
  height: 2.75rem !important;
  width: 100% !important;
  margin-top: 0.7rem !important;
  transition: border-color 0.15s ease, background 0.15s ease !important;
}

div[data-testid="stButton"] > button:hover {
  border-color: #67E8F9 !important;
  background: rgba(23, 43, 77, 0.95) !important;
}

/* Disambiguation Selectbox */
div[data-testid="stSelectbox"] label p {
  font-size: 0.82rem !important;
  color: #94A3B8 !important;
  font-weight: 500 !important;
}

div[data-testid="stSelectbox"] > div > div {
  background: rgba(23, 43, 77, 0.62) !important;
  border: 1px solid rgba(103, 232, 249, 0.22) !important;
  border-radius: 12px !important;
  color: #F1F5F9 !important;
}

/* Hero Weather Card */
.ss-hero {
  position: relative;
  border-radius: 24px;
  padding: 2.1rem 2.25rem;
  margin-top: 0.85rem;
  margin-bottom: 1.15rem;
  border: 1px solid rgba(103, 232, 249, 0.18);
  box-shadow:
    0 24px 55px rgba(2, 8, 23, 0.55),
    inset 0 1px 0 rgba(255, 255, 255, 0.08);
  backdrop-filter: blur(18px);
  overflow: hidden;
}

.ss-hero-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  flex-wrap: wrap;
  margin-bottom: 1.25rem;
}

.ss-eyebrow {
  font-size: 0.76rem;
  font-weight: 600;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #67E8F9;
}

.ss-updated-chip {
  font-size: 0.78rem;
  color: #CBD5E1;
  background: rgba(8, 15, 35, 0.45);
  border: 1px solid rgba(148, 163, 184, 0.22);
  padding: 0.32rem 0.78rem;
  border-radius: 999px;
}

.ss-hero-main {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1.5rem;
  flex-wrap: wrap;
}

.ss-city {
  font-size: 2.6rem;
  font-weight: 700;
  letter-spacing: -0.03em;
  color: #F1F5F9;
  line-height: 1.08;
}

.ss-condition {
  font-size: 1.22rem;
  font-weight: 500;
  color: #BAE6FD;
  margin-top: 0.45rem;
}

.ss-meta {
  font-size: 0.84rem;
  color: #94A3B8;
  margin-top: 0.7rem;
}

.ss-hero-right {
  display: flex;
  align-items: center;
  gap: 0.85rem;
}

.ss-temp {
  font-size: 4.5rem;
  font-weight: 700;
  letter-spacing: -0.04em;
  color: #F1F5F9;
  line-height: 1;
  font-variant-numeric: tabular-nums;
}

.ss-temp-unit {
  font-size: 1.9rem;
  font-weight: 500;
  color: #67E8F9;
  vertical-align: top;
  margin-left: 0.1rem;
}

/* Responsive 4-Column Metric Grid */
.ss-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 1rem;
  margin-bottom: 1.5rem;
}

.ss-card {
  background: rgba(23, 43, 77, 0.70);
  border: 1px solid rgba(103, 232, 249, 0.14);
  border-radius: 18px;
  padding: 1.25rem 1.3rem;
  backdrop-filter: blur(14px);
  box-shadow: 0 12px 30px rgba(2, 8, 23, 0.30);
  transition: transform 0.18s ease, border-color 0.18s ease;
}

.ss-card:hover {
  transform: translateY(-2px);
  border-color: rgba(103, 232, 249, 0.34);
}

.ss-card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 0.85rem;
}

.ss-card-label {
  font-size: 0.76rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #94A3B8;
}

.ss-card-value {
  font-size: 1.82rem;
  font-weight: 700;
  color: #F1F5F9;
  letter-spacing: -0.025em;
  line-height: 1.15;
  font-variant-numeric: tabular-nums;
}

.ss-card-unit {
  font-size: 1rem;
  font-weight: 500;
  color: #67E8F9;
  margin-left: 0.18rem;
}

.ss-card-sub {
  font-size: 0.8rem;
  color: #94A3B8;
  margin-top: 0.45rem;
}

.ss-bar-track {
  width: 100%;
  height: 5px;
  border-radius: 999px;
  background: rgba(8, 15, 35, 0.65);
  margin-top: 0.7rem;
  overflow: hidden;
}

.ss-bar-fill {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #38BDF8 0%, #67E8F9 100%);
}

/* Error Notice Card */
.ss-alert {
  background: rgba(127, 29, 29, 0.24);
  border: 1px solid rgba(248, 113, 113, 0.35);
  border-radius: 14px;
  padding: 0.95rem 1.15rem;
  color: #FEE2E2;
  font-size: 0.92rem;
  margin-top: 0.65rem;
  margin-bottom: 0.95rem;
}

/* Stage 2 Forecast Sections */
.ss-section-header {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.65rem;
  margin-top: 1.85rem;
  margin-bottom: 0.9rem;
}

.ss-section-title-group {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  flex-wrap: wrap;
}

.ss-section-title {
  font-size: 1.2rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #F1F5F9;
}

.ss-source-badge {
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #67E8F9;
  background: rgba(56, 189, 248, 0.12);
  border: 1px solid rgba(103, 232, 249, 0.25);
  border-radius: 999px;
  padding: 0.22rem 0.62rem;
}

.ss-section-sub {
  font-size: 0.8rem;
  color: #94A3B8;
}

/* Horizontally scrollable 24-hour outlook strip */
.ss-hourly-strip {
  display: flex;
  gap: 0.7rem;
  overflow-x: auto;
  padding: 0.15rem 0.1rem 0.65rem 0.1rem;
  margin-bottom: 1rem;
  scrollbar-width: thin;
  scrollbar-color: rgba(56, 189, 248, 0.35) rgba(8, 15, 35, 0.35);
}

.ss-hourly-strip::-webkit-scrollbar {
  height: 6px;
}

.ss-hourly-strip::-webkit-scrollbar-track {
  background: rgba(8, 15, 35, 0.35);
  border-radius: 999px;
}

.ss-hourly-strip::-webkit-scrollbar-thumb {
  background: rgba(56, 189, 248, 0.35);
  border-radius: 999px;
}

.ss-hour-card {
  flex: 0 0 86px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 0.28rem;
  padding: 0.85rem 0.55rem;
  border-radius: 16px;
  background: rgba(23, 43, 77, 0.60);
  border: 1px solid rgba(103, 232, 249, 0.12);
  backdrop-filter: blur(12px);
  text-align: center;
  transition: transform 0.16s ease, border-color 0.16s ease;
}

.ss-hour-card:hover {
  transform: translateY(-2px);
  border-color: rgba(103, 232, 249, 0.32);
}

.ss-hour-card.is-now {
  background: linear-gradient(160deg, rgba(56, 189, 248, 0.22) 0%, rgba(23, 43, 77, 0.82) 100%);
  border-color: rgba(103, 232, 249, 0.42);
}

.ss-hour-time {
  font-size: 0.74rem;
  font-weight: 600;
  color: #CBD5E1;
}

.ss-hour-temp {
  font-size: 1rem;
  font-weight: 700;
  color: #F1F5F9;
  font-variant-numeric: tabular-nums;
}

.ss-hour-rain {
  font-size: 0.7rem;
  font-weight: 500;
  color: #67E8F9;
  min-height: 0.95rem;
  font-variant-numeric: tabular-nums;
}

/* Glass styling around Plotly charts */
[data-testid="stPlotlyChart"] {
  background: rgba(23, 43, 77, 0.62);
  border: 1px solid rgba(103, 232, 249, 0.14);
  border-radius: 18px;
  padding: 0.65rem 0.65rem 0.25rem 0.65rem;
  backdrop-filter: blur(14px);
  box-shadow: 0 12px 30px rgba(2, 8, 23, 0.28);
}

/* 7-Day Forecast Responsive Grid */
.ss-daily-grid {
  display: grid;
  grid-template-columns: repeat(7, minmax(0, 1fr));
  gap: 0.85rem;
  margin-bottom: 1.75rem;
}

.ss-day-card {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  padding: 1.15rem 0.7rem;
  border-radius: 18px;
  background: rgba(23, 43, 77, 0.68);
  border: 1px solid rgba(103, 232, 249, 0.14);
  backdrop-filter: blur(14px);
  box-shadow: 0 12px 28px rgba(2, 8, 23, 0.26);
  transition: transform 0.18s ease, border-color 0.18s ease;
}

.ss-day-card:hover {
  transform: translateY(-2px);
  border-color: rgba(103, 232, 249, 0.34);
}

.ss-day-card.is-today {
  background: linear-gradient(170deg, rgba(56, 189, 248, 0.18) 0%, rgba(23, 43, 77, 0.84) 100%);
  border-color: rgba(103, 232, 249, 0.34);
}

.ss-day-name {
  font-size: 0.84rem;
  font-weight: 700;
  color: #F1F5F9;
}

.ss-day-date {
  font-size: 0.72rem;
  color: #94A3B8;
  margin-top: 0.12rem;
  margin-bottom: 0.55rem;
}

.ss-day-cond {
  font-size: 0.74rem;
  color: #CBD5E1;
  line-height: 1.25;
  min-height: 1.9rem;
  display: flex;
  align-items: center;
  justify-content: center;
  margin-top: 0.35rem;
}

.ss-day-rain {
  display: inline-flex;
  align-items: center;
  gap: 0.28rem;
  font-size: 0.72rem;
  font-weight: 600;
  color: #67E8F9;
  background: rgba(8, 15, 35, 0.45);
  border: 1px solid rgba(103, 232, 249, 0.16);
  border-radius: 999px;
  padding: 0.18rem 0.55rem;
  margin: 0.45rem 0 0.65rem 0;
  font-variant-numeric: tabular-nums;
}

.ss-day-temps {
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  font-size: 0.84rem;
  font-variant-numeric: tabular-nums;
  padding: 0 0.15rem;
}

.ss-temp-low {
  color: #94A3B8;
  font-weight: 500;
}

.ss-temp-high {
  color: #F1F5F9;
  font-weight: 700;
}

.ss-range-track {
  position: relative;
  width: 100%;
  height: 5px;
  border-radius: 999px;
  background: rgba(8, 15, 35, 0.65);
  margin-top: 0.4rem;
  overflow: hidden;
}

.ss-range-fill {
  position: absolute;
  top: 0;
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #38BDF8 0%, #67E8F9 100%);
}

/* Empty/Unavailable Forecast Card */
.ss-empty-note {
  background: rgba(23, 43, 77, 0.48);
  border: 1px dashed rgba(103, 232, 249, 0.24);
  border-radius: 16px;
  padding: 1.25rem 1.35rem;
  color: #94A3B8;
  font-size: 0.88rem;
  text-align: center;
  margin-bottom: 1rem;
}

/* Stage 3 Tab Navigation Styling */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
  gap: 0.55rem;
  background: rgba(23, 43, 77, 0.42);
  border: 1px solid rgba(103, 232, 249, 0.14);
  border-radius: 14px;
  padding: 0.35rem;
  margin-top: 0.55rem;
  margin-bottom: 1.15rem;
  backdrop-filter: blur(12px);
}

[data-testid="stTabs"] [data-baseweb="tab"] {
  border-radius: 10px !important;
  padding: 0.55rem 1.15rem !important;
  color: #94A3B8 !important;
  font-weight: 600 !important;
  font-size: 0.9rem !important;
  border: 1px solid transparent !important;
  background: transparent !important;
  height: auto !important;
}

[data-testid="stTabs"] [data-baseweb="tab"]:hover {
  color: #F1F5F9 !important;
  background: rgba(56, 189, 248, 0.08) !important;
}

[data-testid="stTabs"] [aria-selected="true"] {
  color: #F1F5F9 !important;
  background: linear-gradient(135deg, rgba(56, 189, 248, 0.22) 0%, rgba(23, 43, 77, 0.92) 100%) !important;
  border-color: rgba(103, 232, 249, 0.36) !important;
}

[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"] {
  display: none !important;
}

/* Historical Analytics Banner & Controls */
.ss-hist-banner {
  background:
    radial-gradient(circle at 88% 20%, rgba(56, 189, 248, 0.20) 0%, transparent 50%),
    linear-gradient(135deg, rgba(23, 43, 77, 0.86) 0%, rgba(12, 27, 56, 0.92) 100%);
  border: 1px solid rgba(103, 232, 249, 0.18);
  border-radius: 20px;
  padding: 1.45rem 1.7rem;
  margin-bottom: 1.1rem;
  backdrop-filter: blur(14px);
  box-shadow: 0 18px 40px rgba(2, 8, 23, 0.38);
}

.ss-hist-title-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.65rem;
}

.ss-hist-title {
  font-size: 1.42rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #F1F5F9;
}

.ss-hist-meta {
  font-size: 0.83rem;
  color: #CBD5E1;
  margin-top: 0.55rem;
  line-height: 1.5;
}

.ss-hist-note {
  font-size: 0.78rem;
  color: #94A3B8;
  margin-top: 0.35rem;
}

.ss-overview-hint {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.5rem;
  background: rgba(23, 43, 77, 0.42);
  border: 1px solid rgba(103, 232, 249, 0.12);
  border-radius: 14px;
  padding: 0.85rem 1.2rem;
  margin-bottom: 1.5rem;
  font-size: 0.84rem;
  color: #CBD5E1;
}

/* Download Button matching sky-cyan aesthetic */
div[data-testid="stDownloadButton"] > button {
  background: rgba(56, 189, 248, 0.14) !important;
  color: #67E8F9 !important;
  border: 1px solid rgba(103, 232, 249, 0.32) !important;
  border-radius: 11px !important;
  font-weight: 600 !important;
  height: 2.65rem !important;
  width: 100% !important;
  margin-top: 1.55rem !important;
  transition: background 0.15s ease, border-color 0.15s ease !important;
}

div[data-testid="stDownloadButton"] > button:hover {
  background: rgba(56, 189, 248, 0.26) !important;
  border-color: #67E8F9 !important;
  color: #F1F5F9 !important;
}

div[data-testid="stRadio"] > label p {
  font-size: 0.82rem !important;
  color: #94A3B8 !important;
  font-weight: 500 !important;
}

div[data-testid="stExpander"] {
  background: rgba(23, 43, 77, 0.45) !important;
  border: 1px solid rgba(103, 232, 249, 0.14) !important;
  border-radius: 16px !important;
  margin-top: 0.9rem !important;
  margin-bottom: 1.4rem !important;
}

/* Stage 4A AI Prediction Cards & Disclaimer */
.ss-exp-badge {
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #FDE68A;
  background: rgba(251, 191, 36, 0.14);
  border: 1px solid rgba(251, 191, 36, 0.34);
  border-radius: 999px;
  padding: 0.22rem 0.64rem;
}

.ss-demo-card {
  background:
    radial-gradient(circle at 86% 24%, rgba(56, 189, 248, 0.18) 0%, transparent 52%),
    linear-gradient(135deg, rgba(23, 43, 77, 0.84) 0%, rgba(12, 26, 54, 0.92) 100%);
  border: 1px solid rgba(103, 232, 249, 0.20);
  border-radius: 20px;
  padding: 1.4rem 1.6rem;
  margin-top: 0.7rem;
  margin-bottom: 1.15rem;
  backdrop-filter: blur(14px);
  box-shadow: 0 16px 36px rgba(2, 8, 23, 0.36);
}

.ss-demo-card.is-rain {
  background:
    radial-gradient(circle at 86% 24%, rgba(103, 232, 249, 0.24) 0%, transparent 52%),
    linear-gradient(135deg, rgba(16, 42, 78, 0.90) 0%, rgba(10, 26, 56, 0.95) 100%);
  border-color: rgba(103, 232, 249, 0.42);
}

.ss-demo-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.6rem;
  margin-bottom: 0.65rem;
}

.ss-demo-kicker {
  font-size: 0.74rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #67E8F9;
}

.ss-demo-result {
  font-size: 1.65rem;
  font-weight: 700;
  color: #F1F5F9;
  letter-spacing: -0.02em;
  line-height: 1.2;
}

.ss-demo-prob {
  font-size: 0.95rem;
  color: #BAE6FD;
  margin-top: 0.4rem;
  font-variant-numeric: tabular-nums;
}

.ss-compare-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.28rem 0.72rem;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 600;
}

.ss-compare-pill.is-match {
  color: #A7F3D0;
  background: rgba(16, 185, 129, 0.16);
  border: 1px solid rgba(52, 211, 153, 0.38);
}

.ss-compare-pill.is-miss {
  color: #FECACA;
  background: rgba(239, 68, 68, 0.16);
  border: 1px solid rgba(248, 113, 113, 0.38);
}

.ss-input-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.65rem;
  margin-top: 0.85rem;
  margin-bottom: 0.85rem;
}

.ss-input-chip {
  background: rgba(8, 15, 35, 0.56);
  border: 1px solid rgba(103, 232, 249, 0.12);
  border-radius: 12px;
  padding: 0.6rem 0.8rem;
}

.ss-input-chip-label {
  font-size: 0.7rem;
  color: #94A3B8;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}

.ss-input-chip-val {
  font-size: 1rem;
  font-weight: 600;
  color: #F1F5F9;
  margin-top: 0.15rem;
  font-variant-numeric: tabular-nums;
}

.ss-disclaimer-note {
  background: rgba(251, 191, 36, 0.08);
  border: 1px solid rgba(251, 191, 36, 0.28);
  border-radius: 14px;
  padding: 0.85rem 1.1rem;
  font-size: 0.83rem;
  color: #FEF3C7;
  line-height: 1.5;
  margin-top: 0.5rem;
  margin-bottom: 1.1rem;
}

@media (max-width: 720px) {
  .ss-input-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

/* Stage 4B Live AI Outlook Card */
.ss-live-ai-card {
  background:
    radial-gradient(circle at 88% 22%, rgba(56, 189, 248, 0.24) 0%, transparent 50%),
    radial-gradient(circle at 12% 88%, rgba(103, 232, 249, 0.12) 0%, transparent 48%),
    linear-gradient(135deg, rgba(23, 43, 77, 0.90) 0%, rgba(11, 25, 52, 0.95) 100%);
  border: 1px solid rgba(103, 232, 249, 0.28);
  border-radius: 22px;
  padding: 1.65rem 1.85rem;
  margin-top: 0.35rem;
  margin-bottom: 0.95rem;
  backdrop-filter: blur(16px);
  box-shadow:
    0 20px 44px rgba(2, 8, 23, 0.44),
    inset 0 1px 0 rgba(255, 255, 255, 0.07);
}

.ss-live-ai-card.is-rain {
  border-color: rgba(103, 232, 249, 0.48);
  background:
    radial-gradient(circle at 88% 20%, rgba(103, 232, 249, 0.28) 0%, transparent 48%),
    linear-gradient(135deg, rgba(16, 44, 82, 0.92) 0%, rgba(10, 26, 56, 0.96) 100%);
}

.ss-live-ai-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.6rem;
  margin-bottom: 0.95rem;
}

.ss-live-ai-main {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 1.25rem;
}

.ss-live-ai-class {
  font-size: 1.95rem;
  font-weight: 700;
  color: #F1F5F9;
  letter-spacing: -0.025em;
  line-height: 1.15;
}

.ss-live-ai-sub {
  font-size: 0.88rem;
  color: #BAE6FD;
  margin-top: 0.38rem;
}

.ss-live-ai-prob-box {
  text-align: right;
  min-width: 150px;
}

.ss-live-ai-prob {
  font-size: 3.15rem;
  font-weight: 700;
  line-height: 1;
  letter-spacing: -0.04em;
  color: #67E8F9;
  font-variant-numeric: tabular-nums;
}

.ss-live-ai-prob-label {
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #94A3B8;
  margin-top: 0.28rem;
}

.ss-live-ai-meta-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.65rem;
  margin-top: 1.05rem;
}

.ss-live-ai-meta-item {
  background: rgba(8, 15, 35, 0.52);
  border: 1px solid rgba(103, 232, 249, 0.12);
  border-radius: 12px;
  padding: 0.58rem 0.78rem;
}

.ss-live-ai-meta-label {
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #94A3B8;
}

.ss-live-ai-meta-val {
  font-size: 0.85rem;
  font-weight: 600;
  color: #F1F5F9;
  margin-top: 0.18rem;
}

.ss-scope-note {
  font-size: 0.82rem;
  color: #BAE6FD;
  background: rgba(56, 189, 248, 0.10);
  border: 1px solid rgba(103, 232, 249, 0.24);
  border-radius: 12px;
  padding: 0.62rem 0.92rem;
  margin-bottom: 0.7rem;
}

.ss-unavailable-card {
  background: rgba(127, 29, 29, 0.20);
  border: 1px solid rgba(248, 113, 113, 0.36);
  border-radius: 18px;
  padding: 1.35rem 1.55rem;
  margin-top: 0.35rem;
  margin-bottom: 0.95rem;
}

.ss-unavailable-title {
  font-size: 1.15rem;
  font-weight: 700;
  color: #FECACA;
}

.ss-unavailable-msg {
  font-size: 0.88rem;
  color: #FEE2E2;
  margin-top: 0.35rem;
  line-height: 1.45;
}

@media (max-width: 820px) {
  .ss-live-ai-meta-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .ss-live-ai-prob-box {
    text-align: left;
  }
}

/* Stage 5 Model Lab Cards */
.ss-explainer-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.95rem;
  margin-top: 0.6rem;
  margin-bottom: 1.25rem;
}

.ss-explainer-card {
  background: rgba(23, 43, 77, 0.62);
  border: 1px solid rgba(103, 232, 249, 0.14);
  border-radius: 16px;
  padding: 1.15rem 1.25rem;
  backdrop-filter: blur(12px);
}

.ss-explainer-title {
  font-size: 0.98rem;
  font-weight: 700;
  color: #67E8F9;
  margin-bottom: 0.35rem;
}

.ss-explainer-text {
  font-size: 0.83rem;
  color: #CBD5E1;
  line-height: 1.5;
}

.ss-winner-badge {
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #A7F3D0;
  background: rgba(16, 185, 129, 0.16);
  border: 1px solid rgba(52, 211, 153, 0.38);
  border-radius: 999px;
  padding: 0.22rem 0.64rem;
}

@media (max-width: 820px) {
  .ss-explainer-grid {
    grid-template-columns: 1fr;
  }
}

/* Rule-Based Smart Weather Insights Section */
.ss-rule-badge {
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #BAE6FD;
  background: rgba(56, 189, 248, 0.12);
  border: 1px solid rgba(56, 189, 248, 0.28);
  border-radius: 999px;
  padding: 0.22rem 0.64rem;
}

.ss-insights-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.95rem;
  margin-bottom: 1.35rem;
}

.ss-insight-card {
  position: relative;
  background: rgba(23, 43, 77, 0.62);
  border: 1px solid rgba(103, 232, 249, 0.14);
  border-left: 3px solid rgba(56, 189, 248, 0.55);
  border-radius: 16px;
  padding: 1.1rem 1.25rem;
  backdrop-filter: blur(14px);
  box-shadow: 0 12px 28px rgba(2, 8, 23, 0.26);
  transition: transform 0.16s ease, border-color 0.16s ease;
}

.ss-insight-card:hover {
  transform: translateY(-2px);
  border-color: rgba(103, 232, 249, 0.30);
}

.ss-insight-card.tone-cyan {
  border-left-color: #67E8F9;
}

.ss-insight-card.tone-calm {
  border-left-color: #34D399;
}

.ss-insight-card.tone-warm {
  border-left-color: #FBBF24;
}

.ss-insight-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.48rem;
}

.ss-insight-category {
  font-size: 0.71rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #94A3B8;
}

.ss-insight-title {
  font-size: 1.02rem;
  font-weight: 700;
  color: #F1F5F9;
  letter-spacing: -0.015em;
  margin-bottom: 0.28rem;
}

.ss-insight-detail {
  font-size: 0.85rem;
  color: #CBD5E1;
  line-height: 1.48;
}

/* Improved keyboard focus visibility for accessibility */
button:focus-visible,
input:focus-visible,
[data-baseweb="tab"]:focus-visible {
  outline: 2px solid #67E8F9 !important;
  outline-offset: 2px !important;
}

@media (max-width: 720px) {
  .ss-insights-grid {
    grid-template-columns: 1fr;
  }
}

/* Footer Attribution */
.ss-footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.5rem;
  padding-top: 1.1rem;
  border-top: 1px solid rgba(148, 163, 184, 0.16);
  font-size: 0.8rem;
  color: #64748B;
}

.ss-footer a {
  color: #38BDF8;
  text-decoration: none;
  font-weight: 500;
}

.ss-footer a:hover {
  color: #67E8F9;
  text-decoration: underline;
}

/* Tablet & Mobile Responsiveness */
@media (max-width: 980px) {
  .ss-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .ss-daily-grid {
    grid-template-columns: repeat(4, minmax(0, 1fr));
  }
  .ss-city {
    font-size: 2.15rem;
  }
  .ss-temp {
    font-size: 3.75rem;
  }
}

@media (max-width: 560px) {
  .block-container {
    padding: 1.25rem 1rem 2rem 1rem;
  }
  .ss-hero {
    padding: 1.5rem 1.35rem;
  }
  .ss-grid {
    grid-template-columns: 1fr;
  }
  .ss-daily-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .ss-temp {
    font-size: 3.2rem;
  }
}
</style>
"""


# ---------------------------------------------------------------------------
# Formatting & State Helpers
# ---------------------------------------------------------------------------

def _fmt_number(value: float | int | None, decimals: int = 1) -> str:
    """Formats a real API number or returns an em dash when missing."""
    if value is None:
        return "—"
    if decimals == 0:
        return f"{round(value)}"
    return f"{value:.{decimals}f}"


def _fmt_coords(lat: float, lon: float) -> str:
    """Formats latitude/longitude with hemisphere letters (e.g. 20.00° N, 73.79° E)."""
    lat_dir = "N" if lat >= 0 else "S"
    lon_dir = "E" if lon >= 0 else "W"
    return f"{abs(lat):.2f}° {lat_dir}, {abs(lon):.2f}° {lon_dir}"


def _init_state() -> None:
    """Sets up Streamlit session_state keys cleanly on first run."""
    defaults = {
        "initialized": False,
        "locations": [],
        "selected_index": 0,
        "report": None,
        "weather": None,
        "error": None,
        "last_query": DEFAULT_CITY,
        "city_search_input": DEFAULT_CITY,
        "search_id": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _load_city_search(query: str, preferred_country: str | None = None) -> None:
    """Searches Open-Meteo geocoding and loads live weather plus forecasts."""
    st.session_state["last_query"] = query.strip()
    try:
        locations = search_locations(query)
        idx = (
            pick_default_location(locations, preferred_country)
            if preferred_country
            else 0
        )
        report = fetch_weather_report(locations[idx])
        st.session_state["locations"] = locations
        st.session_state["selected_index"] = idx
        st.session_state["report"] = report
        st.session_state["weather"] = report.current
        st.session_state["error"] = None
        st.session_state["search_id"] += 1
    except WeatherAPIError as exc:
        st.session_state["error"] = str(exc)


def _refresh_selected_location() -> None:
    """Re-fetches live weather and forecasts for the currently active location."""
    locations: list[Location] = st.session_state["locations"]
    idx: int = st.session_state["selected_index"]
    if not locations:
        _load_city_search(
            st.session_state["last_query"] or DEFAULT_CITY,
            preferred_country=DEFAULT_COUNTRY,
        )
        return
    try:
        report = fetch_weather_report(locations[idx])
        st.session_state["report"] = report
        st.session_state["weather"] = report.current
        st.session_state["error"] = None
    except WeatherAPIError as exc:
        st.session_state["error"] = str(exc)


# ---------------------------------------------------------------------------
# UI Rendering Functions (all API strings escaped with html.escape)
# ---------------------------------------------------------------------------

def render_header(status: str) -> None:
    """Renders the SkySense AI brand mark, tagline, and status indicator."""
    if status == "live":
        pill_text = "Live Data"
        dot_style = ""
    elif status == "warning":
        pill_text = "Search Issue"
        dot_style = ' style="background:#FBBF24;box-shadow:0 0 8px rgba(251,191,36,0.6);"'
    else:
        pill_text = "Offline"
        dot_style = ' style="background:#F87171;box-shadow:none;"'
    st.markdown(
        f'<div class="ss-header">'
        f'<div class="ss-brand">{BRAND_LOGO_SVG}'
        f'<div><div class="ss-brand-title">SkySense AI</div>'
        f'<div class="ss-brand-tagline">Understand the sky. Predict tomorrow.</div></div>'
        f'</div>'
        f'<div class="ss-live-pill"><span class="ss-live-dot"{dot_style}></span>{pill_text}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_hero(weather: CurrentWeather) -> None:
    """Renders the main glassmorphic hero weather card."""
    loc = weather.location
    gradient = HERO_GRADIENTS.get(weather.visual_key, HERO_GRADIENTS["unknown"])
    icon_svg = get_weather_icon_svg(weather.visual_key)

    city_safe = html.escape(loc.name)
    eyebrow_safe = html.escape(loc.region_label.upper() if loc.region_label else "LIVE OBSERVATION")
    condition_safe = html.escape(weather.condition)

    temp_str = _fmt_number(weather.temperature, decimals=1)
    unit_safe = html.escape(weather.temperature_unit)
    temp_markup = (
        f'{temp_str}<span class="ss-temp-unit">{unit_safe}</span>'
        if weather.temperature is not None
        else f'{temp_str}'
    )

    meta_parts = []
    if weather.is_day is True:
        meta_parts.append("Daytime")
    elif weather.is_day is False:
        meta_parts.append("Nighttime")
    meta_parts.append(_fmt_coords(loc.latitude, loc.longitude))
    if weather.timezone:
        meta_parts.append(weather.timezone)
    meta_safe = html.escape(" · ".join(meta_parts))

    if weather.raw_time:
        updated_safe = html.escape(f"Updated {weather.formatted_time} · {weather.formatted_date}")
    else:
        updated_safe = "Update time unavailable"

    st.markdown(
        f'<section class="ss-hero" style="background: {gradient};">'
        f'<div class="ss-hero-top">'
        f'<div class="ss-eyebrow">{eyebrow_safe}</div>'
        f'<div class="ss-updated-chip">{updated_safe}</div>'
        f'</div>'
        f'<div class="ss-hero-main">'
        f'<div>'
        f'<div class="ss-city">{city_safe}</div>'
        f'<div class="ss-condition">{condition_safe}</div>'
        f'<div class="ss-meta">{meta_safe}</div>'
        f'</div>'
        f'<div class="ss-hero-right">'
        f'{icon_svg}'
        f'<div class="ss-temp">{temp_markup}</div>'
        f'</div>'
        f'</div>'
        f'</section>',
        unsafe_allow_html=True,
    )


def render_metrics(weather: CurrentWeather) -> None:
    """Renders the four responsive glassmorphic metric cards."""
    # Feels Like
    feels_val = _fmt_number(weather.feels_like, decimals=1)
    feels_unit = html.escape(weather.feels_like_unit)
    feels_display = (
        f'{feels_val}<span class="ss-card-unit">{feels_unit}</span>'
        if weather.feels_like is not None
        else feels_val
    )
    feels_sub = "Apparent temperature" if weather.feels_like is not None else "Not reported"

    # Humidity (with minimal progress bar directly scaled to real 0–100% value)
    hum_val = _fmt_number(weather.humidity, decimals=0)
    hum_unit = html.escape(weather.humidity_unit)
    hum_display = (
        f'{hum_val}<span class="ss-card-unit">{hum_unit}</span>'
        if weather.humidity is not None
        else hum_val
    )
    if weather.humidity is not None:
        clamped = max(0.0, min(100.0, float(weather.humidity)))
        hum_extra = (
            f'<div class="ss-bar-track">'
            f'<div class="ss-bar-fill" style="width: {clamped:.0f}%;"></div>'
            f'</div>'
        )
    else:
        hum_extra = '<div class="ss-card-sub">Not reported</div>'

    # Wind Speed
    wind_val = _fmt_number(weather.wind_speed, decimals=1)
    wind_unit = html.escape(weather.wind_speed_unit)
    wind_display = (
        f'{wind_val}<span class="ss-card-unit">{wind_unit}</span>'
        if weather.wind_speed is not None
        else wind_val
    )
    wind_sub = "Measured at 10 m height" if weather.wind_speed is not None else "Not reported"

    # Local Update Time
    time_display = html.escape(weather.formatted_time)
    date_sub = html.escape(weather.formatted_date)

    st.markdown(
        f'<div class="ss-grid">'
        f'<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">Feels Like</span>{get_metric_icon_svg("thermo")}</div>'
        f'<div class="ss-card-value">{feels_display}</div>'
        f'<div class="ss-card-sub">{feels_sub}</div>'
        f'</div>'
        f'<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">Humidity</span>{get_metric_icon_svg("humidity")}</div>'
        f'<div class="ss-card-value">{hum_display}</div>'
        f'{hum_extra}'
        f'</div>'
        f'<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">Wind Speed</span>{get_metric_icon_svg("wind")}</div>'
        f'<div class="ss-card-value">{wind_display}</div>'
        f'<div class="ss-card-sub">{wind_sub}</div>'
        f'</div>'
        f'<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">Local Update</span>{get_metric_icon_svg("clock")}</div>'
        f'<div class="ss-card-value" style="font-size:1.48rem;">{time_display}</div>'
        f'<div class="ss-card-sub">{date_sub}</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _build_hourly_temperature_chart(hourly: list[HourlyForecastPoint]) -> go.Figure:
    """Builds the interactive Plotly hourly temperature spline chart."""
    x_positions = list(range(len(hourly)))
    y_temps = [p.temperature for p in hourly]
    temp_unit = hourly[0].temperature_unit

    customdata = []
    for p in hourly:
        feels_txt = (
            f"{p.feels_like:.1f}{p.temperature_unit}"
            if p.feels_like is not None
            else "N/A"
        )
        hum_txt = f"{round(p.humidity)}{p.humidity_unit}" if p.humidity is not None else "N/A"
        rain_txt = (
            f"{round(p.precip_probability)}{p.precip_prob_unit}"
            if p.precip_probability is not None
            else "N/A"
        )
        wind_txt = (
            f"{p.wind_speed:.1f} {p.wind_speed_unit}"
            if p.wind_speed is not None
            else "N/A"
        )
        customdata.append([p.full_time_label, p.condition, feels_txt, hum_txt, wind_txt, rain_txt])

    valid_temps = [t for t in y_temps if t is not None]
    y_min = min(valid_temps)
    y_max = max(valid_temps)
    pad = max(1.8, (y_max - y_min) * 0.24)

    tick_step = max(1, len(hourly) // 8)
    tick_vals = x_positions[::tick_step]
    tick_text = [hourly[i].short_time for i in tick_vals]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_positions,
            y=y_temps,
            mode="lines+markers",
            line=dict(color="#38BDF8", width=3, shape="spline", smoothing=0.85),
            marker=dict(
                size=6,
                color="#67E8F9",
                line=dict(color="#080F23", width=1.4),
            ),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.13)",
            connectgaps=False,
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Temp: <b>%{y:.1f}" + temp_unit + "</b> · Feels: %{customdata[2]}<br>"
                "%{customdata[1]}<br>"
                "Humidity: %{customdata[3]} · Wind: %{customdata[4]}<br>"
                "Rain chance: %{customdata[5]}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=dict(
            text=(
                "<b>Hourly Temperature</b>"
                f"<br><span style='font-size:12px;color:#94A3B8;'>"
                f"Low {y_min:.1f}{temp_unit} · High {y_max:.1f}{temp_unit} over next {len(hourly)} hours"
                "</span>"
            ),
            x=0.02,
            y=0.95,
            font=dict(size=15, color="#F1F5F9"),
        ),
        height=315,
        margin=dict(l=46, r=18, t=68, b=42),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#CBD5E1"),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#0B1633",
            bordercolor="rgba(103, 232, 249, 0.45)",
            font=dict(color="#F1F5F9", size=12),
        ),
        showlegend=False,
        xaxis=dict(
            tickmode="array",
            tickvals=tick_vals,
            ticktext=tick_text,
            showgrid=False,
            zeroline=False,
            tickfont=dict(size=11, color="#94A3B8"),
            linecolor="rgba(148, 163, 184, 0.18)",
        ),
        yaxis=dict(
            range=[y_min - pad, y_max + pad],
            ticksuffix=temp_unit,
            gridcolor="rgba(148, 163, 184, 0.14)",
            griddash="dot",
            zeroline=False,
            tickfont=dict(size=11, color="#94A3B8"),
        ),
    )
    return fig


def _build_precipitation_chart(hourly: list[HourlyForecastPoint]) -> go.Figure:
    """Builds the interactive Plotly hourly precipitation probability bar chart."""
    x_positions = list(range(len(hourly)))
    y_probs = [p.precip_probability for p in hourly]
    prob_unit = hourly[0].precip_prob_unit

    valid_pairs = [(i, p.precip_probability) for i, p in enumerate(hourly) if p.precip_probability is not None]
    peak_idx, peak_val = max(valid_pairs, key=lambda item: item[1])
    if peak_val > 0:
        subtitle = f"Peak chance: {round(peak_val)}{prob_unit} at {hourly[peak_idx].short_time}"
    else:
        subtitle = f"0{prob_unit} precipitation chance across reported hours"

    bar_colors = [
        "rgba(148, 163, 184, 0.25)"
        if val is None or val <= 0
        else ("#67E8F9" if val >= 50 else "#38BDF8")
        for val in y_probs
    ]
    bar_labels = [
        f"{round(val)}%" if (val is not None and val >= 1) else ""
        for val in y_probs
    ]
    customdata = [
        [p.full_time_label, p.condition, f"{round(p.precip_probability)}{prob_unit}" if p.precip_probability is not None else "Not reported"]
        for p in hourly
    ]

    tick_step = max(1, len(hourly) // 8)
    tick_vals = x_positions[::tick_step]
    tick_text = [hourly[i].short_time for i in tick_vals]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=x_positions,
            y=y_probs,
            marker=dict(color=bar_colors, line=dict(width=0)),
            text=bar_labels,
            textposition="outside",
            textfont=dict(size=10, color="#BAE6FD"),
            cliponaxis=False,
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Rain chance: <b>%{customdata[2]}</b><br>"
                "%{customdata[1]}"
                "<extra></extra>"
            ),
        )
    )

    if peak_val == 0:
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.52,
            text=f"0{prob_unit} precipitation probability expected<br>across the next {len(hourly)} hours",
            showarrow=False,
            font=dict(size=12.5, color="#94A3B8"),
            align="center",
        )

    fig.update_layout(
        title=dict(
            text=(
                "<b>Precipitation Probability</b>"
                f"<br><span style='font-size:12px;color:#94A3B8;'>{subtitle}</span>"
            ),
            x=0.02,
            y=0.95,
            font=dict(size=15, color="#F1F5F9"),
        ),
        height=315,
        margin=dict(l=46, r=18, t=68, b=42),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#CBD5E1"),
        hoverlabel=dict(
            bgcolor="#0B1633",
            bordercolor="rgba(103, 232, 249, 0.45)",
            font=dict(color="#F1F5F9", size=12),
        ),
        showlegend=False,
        bargap=0.28,
        xaxis=dict(
            tickmode="array",
            tickvals=tick_vals,
            ticktext=tick_text,
            showgrid=False,
            zeroline=False,
            tickfont=dict(size=11, color="#94A3B8"),
            linecolor="rgba(148, 163, 184, 0.18)",
        ),
        yaxis=dict(
            range=[0, 114],
            tickvals=[0, 25, 50, 75, 100],
            ticksuffix="%",
            gridcolor="rgba(148, 163, 184, 0.14)",
            griddash="dot",
            zeroline=True,
            zerolinecolor="rgba(148, 163, 184, 0.22)",
            tickfont=dict(size=11, color="#94A3B8"),
        ),
    )
    return fig


def render_hourly_forecast(report: WeatherReport) -> None:
    """Renders the 24-hour glass outlook strip and both interactive Plotly charts."""
    loc_name = html.escape(report.current.location.name)
    tz_note = f" ({html.escape(report.timezone_abbreviation)})" if report.timezone_abbreviation else ""

    st.markdown(
        '<div class="ss-section-header">'
        '<div class="ss-section-title-group">'
        '<div class="ss-section-title">Next 24 Hours</div>'
        '<span class="ss-source-badge">Open-Meteo Forecast</span>'
        '</div>'
        f'<div class="ss-section-sub">Local time for {loc_name}{tz_note} · API forecast, not an ML prediction</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    hourly = report.hourly
    if not hourly:
        st.markdown(
            '<div class="ss-empty-note">Hourly forecast data is currently unavailable from Open-Meteo for this location.</div>',
            unsafe_allow_html=True,
        )
        return

    # Compact 24-hour horizontal strip
    cards_html = []
    for idx, point in enumerate(hourly):
        cls = "ss-hour-card is-now" if idx == 0 else "ss-hour-card"
        temp_txt = (
            f"{point.temperature:.0f}{html.escape(point.temperature_unit)}"
            if point.temperature is not None
            else "—"
        )
        if point.precip_probability is not None:
            rain_txt = f"{get_rain_drop_svg(10)}{round(point.precip_probability)}%"
        else:
            rain_txt = "—"
        icon_svg = get_weather_icon_svg(point.visual_key, size=36, id_prefix=f"hr{idx}")
        cards_html.append(
            f'<div class="{cls}" title="{html.escape(point.full_time_label + " · " + point.condition)}">'
            f'<div class="ss-hour-time">{html.escape(point.short_time)}</div>'
            f'{icon_svg}'
            f'<div class="ss-hour-temp">{temp_txt}</div>'
            f'<div class="ss-hour-rain">{rain_txt}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="ss-hourly-strip">{"".join(cards_html)}</div>', unsafe_allow_html=True)

    # Interactive Plotly Charts side-by-side
    has_temps = any(p.temperature is not None for p in hourly)
    has_precip = any(p.precip_probability is not None for p in hourly)
    plot_config = {"displayModeBar": False, "responsive": True}

    temp_col, rain_col = st.columns([1.08, 1.0], gap="medium")
    with temp_col:
        if has_temps:
            st.plotly_chart(
                _build_hourly_temperature_chart(hourly),
                width="stretch",
                config=plot_config,
            )
        else:
            st.markdown(
                '<div class="ss-empty-note">Hourly temperature values were not reported by Open-Meteo.</div>',
                unsafe_allow_html=True,
            )
    with rain_col:
        if has_precip:
            st.plotly_chart(
                _build_precipitation_chart(hourly),
                width="stretch",
                config=plot_config,
            )
        else:
            st.markdown(
                '<div class="ss-empty-note">Hourly precipitation probabilities were not reported by Open-Meteo.</div>',
                unsafe_allow_html=True,
            )


def render_daily_forecast(report: WeatherReport) -> None:
    """Renders the 7-day forecast card grid with weekly temperature range bars."""
    st.markdown(
        '<div class="ss-section-header">'
        '<div class="ss-section-title-group">'
        '<div class="ss-section-title">7-Day Forecast</div>'
        '<span class="ss-source-badge">Open-Meteo Forecast</span>'
        '</div>'
        '<div class="ss-section-sub">'
        'Daily outlook in local time · Rain badge shows daily max probability '
        '(precipitation_probability_max) · API forecast, not an ML prediction'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    daily = report.daily
    if not daily:
        st.markdown(
            '<div class="ss-empty-note">7-day forecast data is currently unavailable from Open-Meteo for this location.</div>',
            unsafe_allow_html=True,
        )
        return

    all_mins = [d.temp_min for d in daily if d.temp_min is not None]
    all_maxs = [d.temp_max for d in daily if d.temp_max is not None]
    week_min = min(all_mins) if all_mins else None
    week_max = max(all_maxs) if all_maxs else None
    week_span = (week_max - week_min) if (week_min is not None and week_max is not None) else 0.0

    cards_html = []
    for idx, day in enumerate(daily):
        cls = "ss-day-card is-today" if day.day_label == "Today" else "ss-day-card"
        icon_svg = get_weather_icon_svg(day.visual_key, size=48, id_prefix=f"dy{idx}")
        if day.precip_probability_max is not None:
            rain_pct = f"{round(day.precip_probability_max)}{html.escape(day.precip_prob_unit)}"
            rain_label = f"{rain_pct} max"
            rain_title = f"Daily max precipitation probability: {rain_pct}"
        else:
            rain_label = "—"
            rain_title = "Daily max precipitation probability not reported"
        low_txt = f"{round(day.temp_min)}°" if day.temp_min is not None else "—"
        high_txt = f"{round(day.temp_max)}°" if day.temp_max is not None else "—"

        if (
            day.temp_min is not None
            and day.temp_max is not None
            and week_min is not None
            and week_span > 0
        ):
            left_pct = max(0.0, min(100.0, ((day.temp_min - week_min) / week_span) * 100.0))
            width_pct = max(6.0, min(100.0 - left_pct, ((day.temp_max - day.temp_min) / week_span) * 100.0))
            bar_html = (
                '<div class="ss-range-track">'
                f'<div class="ss-range-fill" style="left:{left_pct:.1f}%;width:{width_pct:.1f}%;"></div>'
                '</div>'
            )
        else:
            bar_html = '<div class="ss-range-track"></div>'

        cards_html.append(
            f'<div class="{cls}" title="{html.escape(day.full_date_label + " · " + day.condition)}">'
            f'<div class="ss-day-name">{html.escape(day.day_label)}</div>'
            f'<div class="ss-day-date">{html.escape(day.date_label)}</div>'
            f'{icon_svg}'
            f'<div class="ss-day-cond">{html.escape(day.condition)}</div>'
            f'<div class="ss-day-rain" title="{html.escape(rain_title)}">'
            f'{get_rain_drop_svg(11)}{rain_label}</div>'
            f'<div class="ss-day-temps">'
            f'<span class="ss-temp-low">{low_txt}</span>'
            f'<span class="ss-temp-high">{high_txt}</span>'
            f'</div>'
            f'{bar_html}'
            f'</div>'
        )

    st.markdown(f'<div class="ss-daily-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Stage 3: Cached Historical Data Loader & Analytics Charts (Nashik 2016–2025)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _load_cached_nashik_history(cache_buster: float) -> tuple[pd.DataFrame, dict]:
    """
    Loads the locally saved Nashik CSV dataset once and caches it in memory.
    `cache_buster` is the CSV file's modified timestamp so updates reload cleanly.
    """
    _ = cache_buster
    return load_historical_dataset()


def _base_plotly_layout(title_html: str, height: int = 330) -> dict:
    """Shared midnight-blue/cyan styling for Stage 3 Plotly figures."""
    return dict(
        title=dict(text=title_html, x=0.02, y=0.95, font=dict(size=15, color="#F1F5F9")),
        height=height,
        margin=dict(l=52, r=20, t=70, b=46),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#CBD5E1"),
        hoverlabel=dict(
            bgcolor="#0B1633",
            bordercolor="rgba(103, 232, 249, 0.45)",
            font=dict(color="#F1F5F9", size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color="#CBD5E1"),
            bgcolor="rgba(0,0,0,0)",
        ),
    )


def _build_historical_temp_chart(
    df: pd.DataFrame,
    selected_label: str,
    use_monthly: bool,
    unit: str,
) -> go.Figure:
    """Builds the interactive historical min / mean / max temperature chart."""
    fig = go.Figure()

    if use_monthly:
        plot_df = compute_monthly_temperature(df)
        x_vals = plot_df["year_month"]
        y_min = plot_df["temp_min"]
        y_mean = plot_df["temp_mean"]
        y_max = plot_df["temp_max"]
        hover_fmt = "%b %Y"
        subtitle = f"{selected_label} · Monthly average of daily min, mean & max ({unit})"
    else:
        plot_df = df.sort_values("date")
        x_vals = plot_df["date"]
        y_min = plot_df["temperature_2m_min"]
        y_mean = plot_df["temperature_2m_mean"]
        y_max = plot_df["temperature_2m_max"]
        hover_fmt = "%a, %d %b %Y"
        subtitle = f"{selected_label} · Daily min, mean & max temperatures ({unit})"

    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_min,
            mode="lines",
            name="Min Temp",
            line=dict(color="rgba(147, 197, 253, 0.72)", width=1.6),
            connectgaps=False,
            hovertemplate=f"Min: <b>%{{y:.1f}}{unit}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_max,
            mode="lines",
            name="Max Temp",
            line=dict(color="#67E8F9", width=1.8),
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.13)",
            connectgaps=False,
            hovertemplate=f"Max: <b>%{{y:.1f}}{unit}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_mean,
            mode="lines",
            name="Mean Temp",
            line=dict(color="#38BDF8", width=2.4),
            connectgaps=False,
            hovertemplate=f"Mean: <b>%{{y:.1f}}{unit}</b><extra></extra>",
        )
    )

    layout = _base_plotly_layout(
        f"<b>Historical Temperature Range</b>"
        f"<br><span style='font-size:12px;color:#94A3B8;'>{subtitle}</span>",
        height=355,
    )
    layout["hovermode"] = "x unified"
    layout["xaxis"] = dict(
        showgrid=False,
        zeroline=False,
        hoverformat=hover_fmt,
        tickfont=dict(size=11, color="#94A3B8"),
        linecolor="rgba(148, 163, 184, 0.18)",
    )
    layout["yaxis"] = dict(
        ticksuffix=unit,
        gridcolor="rgba(148, 163, 184, 0.14)",
        griddash="dot",
        zeroline=False,
        tickfont=dict(size=11, color="#94A3B8"),
    )
    fig.update_layout(**layout)
    return fig


def _build_monthly_rainfall_chart(
    monthly_df: pd.DataFrame,
    selected_label: str,
    is_average: bool,
    unit: str,
) -> go.Figure:
    """Builds the interactive monthly rain_sum & precipitation_sum bar chart."""
    kind_label = "Average Monthly Total" if is_average else "Monthly Total"
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=monthly_df["month_name"],
            y=monthly_df["rain_sum"],
            name="Rain Sum",
            marker=dict(color="#38BDF8", line=dict(width=0)),
            hovertemplate=f"<b>%{{x}}</b><br>Rain sum: <b>%{{y:.1f}} {unit}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=monthly_df["month_name"],
            y=monthly_df["precipitation_sum"],
            name="Precipitation Sum",
            marker=dict(color="#67E8F9", line=dict(width=0)),
            hovertemplate=f"<b>%{{x}}</b><br>Precipitation sum: <b>%{{y:.1f}} {unit}</b><extra></extra>",
        )
    )

    layout = _base_plotly_layout(
        f"<b>Monthly Rainfall &amp; Precipitation</b>"
        f"<br><span style='font-size:12px;color:#94A3B8;'>{selected_label} · {kind_label} ({unit})</span>",
        height=330,
    )
    layout["barmode"] = "group"
    layout["bargap"] = 0.24
    layout["bargroupgap"] = 0.12
    layout["hovermode"] = "x unified"
    layout["xaxis"] = dict(
        showgrid=False,
        zeroline=False,
        tickfont=dict(size=11, color="#94A3B8"),
        linecolor="rgba(148, 163, 184, 0.18)",
    )
    layout["yaxis"] = dict(
        ticksuffix=f" {unit}",
        gridcolor="rgba(148, 163, 184, 0.14)",
        griddash="dot",
        zeroline=True,
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        tickfont=dict(size=11, color="#94A3B8"),
    )
    fig.update_layout(**layout)
    return fig


def _build_annual_temp_trend_chart(annual_df: pd.DataFrame, unit: str) -> go.Figure:
    """Builds the 10-year annual average temperature trend chart."""
    years = annual_df["year"].astype(str)
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=years,
            y=annual_df["temp_max_avg"],
            mode="lines+markers",
            name="Avg Max",
            line=dict(color="#67E8F9", width=2.2),
            marker=dict(size=6, color="#67E8F9"),
            hovertemplate=f"Avg Max: <b>%{{y:.2f}}{unit}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=years,
            y=annual_df["temp_mean"],
            mode="lines+markers",
            name="Mean",
            line=dict(color="#38BDF8", width=2.8),
            marker=dict(size=7, color="#38BDF8"),
            hovertemplate=f"Mean: <b>%{{y:.2f}}{unit}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=years,
            y=annual_df["temp_min_avg"],
            mode="lines+markers",
            name="Avg Min",
            line=dict(color="#93C5FD", width=2.2),
            marker=dict(size=6, color="#93C5FD"),
            hovertemplate=f"Avg Min: <b>%{{y:.2f}}{unit}</b><extra></extra>",
        )
    )

    layout = _base_plotly_layout(
        "<b>Annual Temperature Trends</b>"
        f"<br><span style='font-size:12px;color:#94A3B8;'>Nashik (2016–2025) · Yearly averages ({unit})</span>",
        height=320,
    )
    layout["hovermode"] = "x unified"
    layout["xaxis"] = dict(
        type="category",
        showgrid=False,
        tickfont=dict(size=11, color="#94A3B8"),
        linecolor="rgba(148, 163, 184, 0.18)",
    )
    layout["yaxis"] = dict(
        ticksuffix=unit,
        gridcolor="rgba(148, 163, 184, 0.14)",
        griddash="dot",
        zeroline=False,
        tickfont=dict(size=11, color="#94A3B8"),
    )
    fig.update_layout(**layout)
    return fig


def _build_annual_rainfall_trend_chart(annual_df: pd.DataFrame, unit: str) -> go.Figure:
    """Builds the 10-year annual total rainfall bar chart."""
    years = annual_df["year"].astype(str)
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=years,
            y=annual_df["rain_sum"],
            name="Rain Sum",
            marker=dict(color="#38BDF8", line=dict(width=0)),
            text=[f"{v:.0f}" if pd.notna(v) else "" for v in annual_df["rain_sum"]],
            textposition="outside",
            textfont=dict(size=10, color="#BAE6FD"),
            cliponaxis=False,
            hovertemplate=f"<b>%{{x}}</b><br>Annual rain: <b>%{{y:.1f}} {unit}</b><extra></extra>",
        )
    )

    valid_vals = annual_df["rain_sum"].dropna()
    max_y = float(valid_vals.max()) if not valid_vals.empty else 100.0

    layout = _base_plotly_layout(
        "<b>Annual Rainfall Totals</b>"
        f"<br><span style='font-size:12px;color:#94A3B8;'>Nashik (2016–2025) · Yearly rain_sum ({unit})</span>",
        height=320,
    )
    layout["showlegend"] = False
    layout["xaxis"] = dict(
        type="category",
        showgrid=False,
        tickfont=dict(size=11, color="#94A3B8"),
        linecolor="rgba(148, 163, 184, 0.18)",
    )
    layout["yaxis"] = dict(
        range=[0, max_y * 1.18],
        ticksuffix=f" {unit}",
        gridcolor="rgba(148, 163, 184, 0.14)",
        griddash="dot",
        zeroline=True,
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        tickfont=dict(size=11, color="#94A3B8"),
    )
    fig.update_layout(**layout)
    return fig


def render_historical_analytics() -> None:
    """Renders the Nashik-specific 2016–2025 Historical Weather Analytics tab."""
    try:
        cache_buster = CSV_PATH.stat().st_mtime if CSV_PATH.exists() else 0.0
        df, meta = _load_cached_nashik_history(cache_buster)
    except WeatherAPIError as exc:
        st.markdown(
            f'<div class="ss-alert">{html.escape(str(exc))}</div>',
            unsafe_allow_html=True,
        )
        return

    validation = meta.get("validation", {})
    units = meta.get("units", {})
    temp_unit = units.get("temperature_2m_mean") or "°C"
    rain_unit = units.get("rain_sum") or "mm"

    req_lat = meta.get("requested_latitude")
    req_lon = meta.get("requested_longitude")
    grid_lat = meta.get("grid_latitude")
    grid_lon = meta.get("grid_longitude")
    elevation = meta.get("elevation_m")
    tz = meta.get("timezone", "Asia/Kolkata")
    tz_abbr = meta.get("timezone_abbreviation", "")
    model = str(meta.get("model", "era5")).upper()
    tz_display = f"{tz} ({tz_abbr})" if tz_abbr else tz

    meta_line_parts = [f"Source: Open-Meteo Historical Weather API ({model} reanalysis)"]
    if req_lat is not None and req_lon is not None:
        meta_line_parts.append(f"Coords: {req_lat:.5f}° N, {req_lon:.5f}° E")
    if grid_lat is not None and grid_lon is not None:
        meta_line_parts.append(f"ERA5 grid: {grid_lat:.2f}° N, {grid_lon:.2f}° E")
    if elevation is not None:
        meta_line_parts.append(f"Elev: {elevation:.0f} m")
    meta_line_parts.append(f"Timezone: {tz_display}")

    st.markdown(
        '<div class="ss-hist-banner">'
        '<div class="ss-hist-title-row">'
        '<div class="ss-hist-title">Nashik Historical Weather (2016–2025)</div>'
        '<span class="ss-source-badge">Nashik, Maharashtra Only</span>'
        '</div>'
        f'<div class="ss-hist-meta">{html.escape(" · ".join(meta_line_parts))}</div>'
        '<div class="ss-hist-note">'
        'Cached from data/nashik_daily_weather_2016_2025.csv · Independent from the city search above · '
        'No missing values invented or filled · No ML model training yet'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Compute honest KPI summary from real records
    record_count = validation.get("record_count", len(df))
    expected_days = validation.get("expected_days", record_count)
    total_missing = validation.get("total_missing_cells", 0)
    dup_count = validation.get("duplicate_date_count", 0)
    is_chrono = validation.get("is_chronological", False)
    date_min = validation.get("date_min") or "—"
    date_max = validation.get("date_max") or "—"

    annual_df = compute_annual_summary(df)
    avg_temp = df["temperature_2m_mean"].mean()
    avg_annual_rain = annual_df["rain_sum"].mean()

    avg_temp_html = (
        f'{avg_temp:.1f}<span class="ss-card-unit">{html.escape(temp_unit)}</span>'
        if pd.notna(avg_temp)
        else "—"
    )
    avg_rain_html = (
        f'{avg_annual_rain:,.0f}<span class="ss-card-unit">{html.escape(rain_unit)}</span>'
        if pd.notna(avg_annual_rain)
        else "—"
    )
    chrono_note = "Chronological" if is_chrono else "Out of order"

    st.markdown(
        '<div class="ss-grid">'
        '<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">Daily Records</span>{get_metric_icon_svg("clock")}</div>'
        f'<div class="ss-card-value">{record_count:,}</div>'
        f'<div class="ss-card-sub">{html.escape(date_min)} to {html.escape(date_max)} ({expected_days:,} expected)</div>'
        '</div>'
        '<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">Missing Cells</span>{get_metric_icon_svg("humidity")}</div>'
        f'<div class="ss-card-value">{total_missing:,}</div>'
        f'<div class="ss-card-sub">{dup_count} duplicates · {chrono_note}</div>'
        '</div>'
        '<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">10-Year Mean Temp</span>{get_metric_icon_svg("thermo")}</div>'
        f'<div class="ss-card-value">{avg_temp_html}</div>'
        '<div class="ss-card-sub">Average of daily mean temp</div>'
        '</div>'
        '<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">Avg Annual Rain</span>{get_metric_icon_svg("wind")}</div>'
        f'<div class="ss-card-value">{avg_rain_html}</div>'
        '<div class="ss-card-sub">Mean yearly rain_sum</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Filter & CSV download controls
    available_years = sorted(df["date"].dropna().dt.year.unique().tolist(), reverse=True)
    year_options = ["All Years (2016–2025)", *available_years]

    ctrl_year, ctrl_mode, ctrl_dl = st.columns([1.4, 1.35, 1.15], gap="medium")
    with ctrl_year:
        selected_year = st.selectbox(
            "Filter Historical View by Year",
            options=year_options,
            index=0,
            key="hist_year_selector",
        )
    with ctrl_mode:
        if selected_year == "All Years (2016–2025)":
            view_mode = st.radio(
                "Temperature Resolution",
                options=["Monthly Avg", "Daily Values"],
                horizontal=True,
                key="hist_temp_resolution",
            )
            use_monthly = view_mode == "Monthly Avg"
        else:
            st.radio(
                "Temperature Resolution",
                options=["Daily Values"],
                horizontal=True,
                disabled=True,
                key="hist_temp_resolution_single",
            )
            use_monthly = False
    with ctrl_dl:
        csv_bytes = CSV_PATH.read_bytes() if CSV_PATH.exists() else df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download CSV (2016–2025)",
            data=csv_bytes,
            file_name="nashik_daily_weather_2016_2025.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # Apply year filter
    if selected_year == "All Years (2016–2025)":
        filtered_df = df.copy()
        selected_label = "Nashik · 2016–2025"
        is_avg_rain = True
    else:
        filtered_df = df[df["date"].dt.year == int(selected_year)].copy()
        selected_label = f"Nashik · {selected_year} ({len(filtered_df)} days)"
        is_avg_rain = False

    plot_config = {"displayModeBar": False, "responsive": True}

    # Interactive historical temperature chart
    st.plotly_chart(
        _build_historical_temp_chart(filtered_df, selected_label, use_monthly, temp_unit),
        width="stretch",
        config=plot_config,
    )

    # Interactive monthly rainfall & precipitation totals chart
    monthly_rain_df = compute_monthly_rainfall(filtered_df, average_across_years=is_avg_rain)
    st.plotly_chart(
        _build_monthly_rainfall_chart(monthly_rain_df, selected_label, is_avg_rain, rain_unit),
        width="stretch",
        config=plot_config,
    )

    # Annual weather trends (always full 2016–2025 range)
    st.markdown(
        '<div class="ss-section-header">'
        '<div class="ss-section-title-group">'
        '<div class="ss-section-title">Annual Weather Trends</div>'
        '<span class="ss-source-badge">2016–2025 Full Range</span>'
        '</div>'
        '<div class="ss-section-sub">Year-by-year summary computed strictly from real ERA5 daily records</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    trend_col_1, trend_col_2 = st.columns([1.0, 1.0], gap="medium")
    with trend_col_1:
        st.plotly_chart(
            _build_annual_temp_trend_chart(annual_df, temp_unit),
            width="stretch",
            config=plot_config,
        )
    with trend_col_2:
        st.plotly_chart(
            _build_annual_rainfall_trend_chart(annual_df, rain_unit),
            width="stretch",
            config=plot_config,
        )

    # Expandable data quality report & dataset preview
    with st.expander("Data Quality Report & Dataset Preview"):
        qc_rows = []
        missing_by_col = validation.get("missing_values_by_column", {})
        for col in ["date", *DAILY_VARIABLES]:
            if col in df.columns:
                qc_rows.append(
                    {
                        "Column": COLUMN_LABELS.get(col, col),
                        "API Variable": col,
                        "Unit": "YYYY-MM-DD" if col == "date" else (units.get(col) or "—"),
                        "Missing Values": missing_by_col.get(col, 0),
                    }
                )
        st.markdown("**Column Units & Missing-Value Audit**")
        st.dataframe(pd.DataFrame(qc_rows), hide_index=True, width="stretch")

        st.markdown(f"**Filtered Dataset Preview — {selected_label} ({len(filtered_df):,} rows)**")
        preview_df = filtered_df.copy()
        preview_df["date"] = preview_df["date"].dt.strftime("%Y-%m-%d")
        st.dataframe(preview_df, hide_index=True, width="stretch", height=320)


# ---------------------------------------------------------------------------
# Stage 4A: Experimental Nashik Rain Prediction Tab (Held-Out 2025 Demo)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def _load_cached_rain_model(cache_buster: tuple[float, float]):
    """Loads the saved Joblib pipeline and metadata JSON once."""
    _ = cache_buster
    return load_model_bundle()


@st.cache_data(show_spinner=False)
def _load_cached_test_examples(
    cache_buster: float,
    metadata: dict,
) -> pd.DataFrame:
    """Caches the held-out 2025 demonstration table derived from Nashik CSV."""
    _ = cache_buster
    return load_test_year_examples(metadata)


def _build_confusion_matrix_chart(
    test_metrics: dict,
    title_text: str = "Confusion Matrix (2025 Test Set)",
) -> go.Figure:
    """Interactive Plotly confusion matrix heatmap."""
    tn = int(test_metrics.get("tn", 0))
    fp = int(test_metrics.get("fp", 0))
    fn = int(test_metrics.get("fn", 0))
    tp = int(test_metrics.get("tp", 0))

    z = [[tn, fp], [fn, tp]]
    text = [
        [f"<b>{tn}</b><br><span style='font-size:11px'>True Negative</span>",
         f"<b>{fp}</b><br><span style='font-size:11px'>False Positive</span>"],
        [f"<b>{fn}</b><br><span style='font-size:11px'>False Negative</span>",
         f"<b>{tp}</b><br><span style='font-size:11px'>True Positive</span>"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted: No Rain", "Predicted: Rain (≥1mm)"],
            y=["Actual: No Rain", "Actual: Rain (≥1mm)"],
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=14, color="#F1F5F9"),
            colorscale=[
                [0.0, "#0D1B38"],
                [0.4, "#173763"],
                [0.75, "#0284C7"],
                [1.0, "#38BDF8"],
            ],
            showscale=False,
            hovertemplate="<b>%{y}</b><br>%{x}<br>Count: <b>%{z}</b> days<extra></extra>",
        )
    )

    layout = _base_plotly_layout(
        f"<b>{html.escape(title_text)}</b>"
        f"<br><span style='font-size:12px;color:#94A3B8;'>Total days: {tn + fp + fn + tp:,}</span>",
        height=320,
    )
    layout["margin"] = dict(l=130, r=20, t=72, b=52)
    layout["xaxis"] = dict(
        side="bottom",
        tickfont=dict(size=11, color="#CBD5E1"),
        showgrid=False,
    )
    layout["yaxis"] = dict(
        autorange="reversed",
        tickfont=dict(size=11, color="#CBD5E1"),
        showgrid=False,
    )
    fig.update_layout(**layout)
    return fig


def _build_coefficients_chart(coefficients: list[dict]) -> go.Figure:
    """Horizontal bar chart of standardized LogisticRegression coefficients."""
    ordered = list(reversed(coefficients))
    labels = [COLUMN_LABELS.get(item["feature"], item["feature"]) for item in ordered]
    values = [float(item["coefficient"]) for item in ordered]
    colors = ["#67E8F9" if v >= 0 else "#94A3B8" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:+.2f}" for v in values],
            textposition="outside",
            textfont=dict(size=10, color="#CBD5E1"),
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Standardized weight: <b>%{x:+.4f}</b><extra></extra>",
        )
    )

    max_abs = max((abs(v) for v in values), default=1.0)
    layout = _base_plotly_layout(
        "<b>Feature Weights (Standardized)</b>"
        "<br><span style='font-size:12px;color:#94A3B8;'>Positive pushes toward rain · Negative pushes toward dry</span>",
        height=320,
    )
    layout["margin"] = dict(l=165, r=42, t=72, b=42)
    layout["showlegend"] = False
    layout["xaxis"] = dict(
        range=[-(max_abs * 1.28), max_abs * 1.28],
        zeroline=True,
        zerolinecolor="rgba(148, 163, 184, 0.35)",
        gridcolor="rgba(148, 163, 184, 0.14)",
        griddash="dot",
        tickfont=dict(size=11, color="#94A3B8"),
    )
    layout["yaxis"] = dict(
        tickfont=dict(size=11, color="#CBD5E1"),
        showgrid=False,
    )
    fig.update_layout(**layout)
    return fig


def _fetch_and_store_live_ai_outlook(pipeline, meta: dict) -> None:
    """Runs Stage 4B live forecast-assisted outlook for Nashik and stores state."""
    try:
        outlook = generate_live_nashik_outlook(pipeline, meta)
        st.session_state["live_ai_outlook"] = outlook
        st.session_state["live_ai_error"] = None
    except ModelPredictionError as exc:
        # Never keep a stale prediction when a fresh attempt fails
        st.session_state["live_ai_outlook"] = None
        st.session_state["live_ai_error"] = str(exc)


def render_smart_insights(report: WeatherReport) -> None:
    """Renders concise rule-based Smart Weather Insights for the selected city."""
    city_safe = html.escape(report.current.location.name)
    insights: list[WeatherInsight] = generate_smart_insights(report)

    st.markdown(
        '<div class="ss-section-header" style="margin-top:0.65rem;">'
        '<div class="ss-section-title-group">'
        '<div class="ss-section-title">Smart Weather Insights</div>'
        f'<span class="ss-rule-badge">Rule-Based · {city_safe}</span>'
        '</div>'
        '<div class="ss-section-sub">'
        'Practical guidance derived strictly from Open-Meteo data — not trained ML predictions or official alerts'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    cards_html = []
    for item in insights:
        tone_cls = f"tone-{item.tone}" if item.tone in {"cyan", "calm", "warm"} else ""
        cards_html.append(
            f'<div class="ss-insight-card {tone_cls}">'
            '<div class="ss-insight-head">'
            f'<span class="ss-insight-category">{html.escape(item.category)}</span>'
            f'{get_insight_icon_svg(item.icon_kind)}'
            '</div>'
            f'<div class="ss-insight-title">{html.escape(item.title)}</div>'
            f'<div class="ss-insight-detail">{html.escape(item.detail)}</div>'
            '</div>'
        )
    st.markdown(f'<div class="ss-insights-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def render_live_nashik_ai_outlook(
    pipeline,
    meta: dict,
    searched_city: str | None,
) -> None:
    """Renders the Stage 4B Experimental Forecast-Assisted AI Outlook card."""
    header_col, btn_col = st.columns([4.2, 1.35], gap="small")
    with header_col:
        st.markdown(
            '<div class="ss-section-header" style="margin-top:0.35rem;">'
            '<div class="ss-section-title-group">'
            '<div class="ss-section-title">Experimental Forecast-Assisted AI Outlook</div>'
            '<span class="ss-exp-badge">Nashik Only · Tomorrow</span>'
            '</div>'
            '<div class="ss-section-sub">'
            'Uses our locally trained Logistic Regression model with today\'s full-day '
            'Open-Meteo forecast estimates (separate from Open-Meteo\'s official forecast tab)'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with btn_col:
        refresh_outlook = st.button(
            "Refresh Outlook",
            key="live_ai_refresh_btn",
            use_container_width=True,
        )

    # Notify cleanly if the user searched a different city in Overview/Forecast
    if searched_city and searched_city.strip().lower() != "nashik":
        st.markdown(
            f'<div class="ss-scope-note">'
            f'You are currently viewing <b>{html.escape(searched_city)}</b> in Overview and Forecast. '
            f'This ML outlook is locked strictly to <b>Nashik, Maharashtra, India</b> '
            f'and is not applied to other cities.'
            f'</div>',
            unsafe_allow_html=True,
        )

    if refresh_outlook or "live_ai_initialized" not in st.session_state:
        with st.spinner("Fetching today's full-day Nashik forecast inputs for tomorrow's AI outlook..."):
            _fetch_and_store_live_ai_outlook(pipeline, meta)
        st.session_state["live_ai_initialized"] = True

    error_msg: str | None = st.session_state.get("live_ai_error")
    outlook: LiveRainOutlook | None = st.session_state.get("live_ai_outlook")

    if error_msg or outlook is None:
        detail = error_msg or "Prediction unavailable: Live input data could not be loaded."
        st.markdown(
            '<div class="ss-unavailable-card">'
            '<div class="ss-unavailable-title">Prediction Unavailable</div>'
            f'<div class="ss-unavailable-msg">{html.escape(detail)}</div>'
            '<div class="ss-hist-note" style="color:#FCA5A5;margin-top:0.45rem;">'
            'No probability was invented and no stale historical row was substituted.'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    pred = outlook.prediction
    rain_pct = pred.rain_probability * 100.0
    card_cls = "ss-live-ai-card is-rain" if pred.predicted_class == 1 else "ss-live-ai-card"
    tz_display = (
        f"{outlook.timezone} ({outlook.timezone_abbreviation})"
        if outlook.timezone_abbreviation
        else outlook.timezone
    )

    st.markdown(
        f'<div class="{card_cls}">'
        '<div class="ss-live-ai-top">'
        '<span class="ss-exp-badge">Experimental Forecast-Assisted AI Outlook</span>'
        f'<span class="ss-updated-chip">Updated {html.escape(outlook.updated_at_local)}</span>'
        '</div>'
        '<div class="ss-live-ai-main">'
        '<div>'
        f'<div class="ss-live-ai-class">{html.escape(pred.predicted_label)}</div>'
        f'<div class="ss-live-ai-sub">'
        f'Nashik, Maharashtra · Model: <b>{html.escape(outlook.model_name)}</b> · '
        f'Rain threshold: <b>≥ {outlook.rain_threshold_mm:.0f} mm</b> · '
        f'Decision threshold: <b>{pred.threshold * 100:.0f}%</b>'
        f'</div>'
        '</div>'
        '<div class="ss-live-ai-prob-box">'
        f'<div class="ss-live-ai-prob">{rain_pct:.1f}%</div>'
        '<div class="ss-live-ai-prob-label">Est. Rain Probability</div>'
        '</div>'
        '</div>'
        '<div class="ss-bar-track" style="height:8px;margin-top:1rem;">'
        f'<div class="ss-bar-fill" style="width:{max(0.0, min(100.0, rain_pct)):.1f}%;"></div>'
        '</div>'
        '<div class="ss-live-ai-meta-grid">'
        '<div class="ss-live-ai-meta-item">'
        '<div class="ss-live-ai-meta-label">Input Date (Today)</div>'
        f'<div class="ss-live-ai-meta-val">{html.escape(outlook.input_date)}</div>'
        '</div>'
        '<div class="ss-live-ai-meta-item">'
        '<div class="ss-live-ai-meta-label">Target Date (Tomorrow)</div>'
        f'<div class="ss-live-ai-meta-val">{html.escape(outlook.target_date)}</div>'
        '</div>'
        '<div class="ss-live-ai-meta-item">'
        '<div class="ss-live-ai-meta-label">Timezone</div>'
        f'<div class="ss-live-ai-meta-val">{html.escape(tz_display)}</div>'
        '</div>'
        '<div class="ss-live-ai-meta-item">'
        '<div class="ss-live-ai-meta-label">Input Source</div>'
        '<div class="ss-live-ai-meta-val">Open-Meteo (1-day)</div>'
        '</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="ss-disclaimer-note">'
        '<b>Scientific Transparency:</b> This model was trained on <b>completed-day ERA5 reanalysis</b> '
        '(2016–2023), whereas this live outlook uses <b>Open-Meteo forecast-derived estimates for today\'s '
        'complete day</b> (tomorrow\'s weather is never passed to the model). Historical 2025 test accuracy '
        '(93.42%) is <b>not</b> validated live forecast accuracy. Official Open-Meteo forecasts live '
        'separately in the <b>Forecast</b> tab.'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.expander("View Live Model Input Features & Units (Today — Nashik)"):
        feat_rows = []
        for idx, (col, val) in enumerate(outlook.features.items(), start=1):
            unit = outlook.feature_units.get(col, "")
            feat_rows.append(
                {
                    "Order": idx,
                    "Feature": COLUMN_LABELS.get(col, col),
                    "API Variable": col,
                    "Value": f"{val:.1f}" if unit != "%" else f"{val:.0f}",
                    "Unit": unit,
                    "Source": outlook.feature_sources.get(col, "Open-Meteo daily aggregate"),
                }
            )
        st.dataframe(pd.DataFrame(feat_rows), hide_index=True, width="stretch")
        st.caption(
            f"Requested coordinates: {outlook.latitude:.5f}° N, {outlook.longitude:.5f}° E · "
            f"Open-Meteo grid: {outlook.api_grid_latitude}°, {outlook.api_grid_longitude}° · "
            f"Elevation: {outlook.elevation_m} m · Source: {outlook.forecast_source}"
        )


def render_ai_prediction(searched_city: str | None = None) -> None:
    """Renders Stage 4B live outlook plus Stage 4A historical evaluation & demo."""
    try:
        model_mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0
        meta_mtime = MODEL_METADATA_PATH.stat().st_mtime if MODEL_METADATA_PATH.exists() else 0.0
        pipeline, meta = _load_cached_rain_model((model_mtime, meta_mtime))
    except ModelPredictionError as exc:
        st.markdown(
            f'<div class="ss-alert">{html.escape(str(exc))}</div>',
            unsafe_allow_html=True,
        )
        return

    test_metrics = meta.get("test_metrics", {})
    base_metrics = meta.get("baseline_test_metrics", {})
    val_metrics = meta.get("validation_metrics", {})
    splits = meta.get("splits", {})
    test_dist = test_metrics.get("class_distribution", {})
    feature_names = meta.get("feature_names", [])
    threshold = float(meta.get("decision_threshold", 0.5))
    rain_mm = float(meta.get("rain_threshold_mm", 1.0))

    # Stage 4B: Experimental Forecast-Assisted Live AI Outlook (Nashik Only)
    render_live_nashik_ai_outlook(pipeline, meta, searched_city)

    # Divider into Stage 4A Model Card, Held-Out Test Metrics & Historical Demo
    st.markdown(
        '<div class="ss-hist-banner" style="margin-top:1.45rem;">'
        '<div class="ss-hist-title-row">'
        '<div class="ss-hist-title">Model Evaluation &amp; Historical Demo (Nashik)</div>'
        '<span class="ss-source-badge">ERA5 Held-Out 2025</span>'
        '</div>'
        f'<div class="ss-hist-meta">'
        f'Pipeline: <b>StandardScaler + {html.escape(str(meta.get("model_name", "LogisticRegression")))}</b> · '
        f'Target: Next calendar day <code>rain_sum ≥ {rain_mm:.0f} mm</code> · '
        f'Threshold: <code>{threshold:.2f}</code> · '
        f'Features: {len(feature_names)} completed-day ERA5 variables'
        '</div>'
        '<div class="ss-hist-note">'
        'Chronological split by target date (never shuffled): Train 2016–2023 · Validation 2024 · Test 2025 · '
        'Historical metrics below reflect completed ERA5 data, not live forecast accuracy.'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Genuine held-out 2025 evaluation KPI cards
    acc = float(test_metrics.get("accuracy", 0.0))
    prec = float(test_metrics.get("precision", 0.0))
    rec = float(test_metrics.get("recall", 0.0))
    f1 = float(test_metrics.get("f1_score", 0.0))
    auc = test_metrics.get("roc_auc")
    base_acc = float(base_metrics.get("accuracy", 0.0))
    auc_str = f"{float(auc):.3f}" if auc is not None else "N/A"

    st.markdown(
        '<div class="ss-grid">'
        '<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">2025 Accuracy</span>{get_metric_icon_svg("clock")}</div>'
        f'<div class="ss-card-value">{acc * 100:.2f}<span class="ss-card-unit">%</span></div>'
        f'<div class="ss-card-sub">Baseline: {base_acc * 100:.2f}% (always no rain)</div>'
        '</div>'
        '<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">Precision</span>{get_metric_icon_svg("humidity")}</div>'
        f'<div class="ss-card-value">{prec * 100:.2f}<span class="ss-card-unit">%</span></div>'
        '<div class="ss-card-sub">When model predicts rain</div>'
        '</div>'
        '<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">Recall</span>{get_metric_icon_svg("wind")}</div>'
        f'<div class="ss-card-value">{rec * 100:.2f}<span class="ss-card-unit">%</span></div>'
        '<div class="ss-card-sub">Actual rain days caught</div>'
        '</div>'
        '<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">F1-Score · AUC</span>{get_metric_icon_svg("thermo")}</div>'
        f'<div class="ss-card-value">{f1 * 100:.2f}<span class="ss-card-unit">%</span></div>'
        f'<div class="ss-card-sub">ROC-AUC: {auc_str} ({test_dist.get("rain_1", 0)}/{test_dist.get("total", 0)} rain days)</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Interactive Confusion Matrix & Standardized Feature Weights
    plot_config = {"displayModeBar": False, "responsive": True}
    cm_col, coef_col = st.columns([1.0, 1.15], gap="medium")
    with cm_col:
        st.plotly_chart(
            _build_confusion_matrix_chart(test_metrics),
            width="stretch",
            config=plot_config,
        )
    with coef_col:
        st.plotly_chart(
            _build_coefficients_chart(meta.get("coefficients", [])),
            width="stretch",
            config=plot_config,
        )

    # Held-Out 2025 Historical Prediction Demonstration
    st.markdown(
        '<div class="ss-section-header">'
        '<div class="ss-section-title-group">'
        '<div class="ss-section-title">Held-Out 2025 Demonstration</div>'
        '<span class="ss-source-badge">Out-of-Sample Test Year</span>'
        '</div>'
        '<div class="ss-section-sub">'
        'Pick a completed input day to run our saved .joblib model for the following calendar day'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    try:
        csv_mtime = CSV_PATH.stat().st_mtime if CSV_PATH.exists() else 0.0
        test_df = _load_cached_test_examples(csv_mtime, meta)
    except ModelPredictionError as exc:
        st.markdown(
            f'<div class="ss-alert">{html.escape(str(exc))}</div>',
            unsafe_allow_html=True,
        )
        return

    if test_df.empty:
        st.markdown(
            '<div class="ss-empty-note">No held-out 2025 demonstration rows are available.</div>',
            unsafe_allow_html=True,
        )
    else:
        # Default to a monsoon-era day so beginners can immediately see an informative example
        default_date_str = "2025-07-15"
        input_dates = test_df["date"].dt.strftime("%Y-%m-%d").tolist()
        target_dates = test_df["target_date"].dt.strftime("%Y-%m-%d").tolist()
        default_idx = input_dates.index(default_date_str) if default_date_str in input_dates else len(input_dates) // 2

        sel_col, toggle_col = st.columns([2.2, 1.4], gap="medium")
        with sel_col:
            selected_idx = st.selectbox(
                "Select completed input day (predicts the following day in 2025):",
                options=list(range(len(test_df))),
                index=default_idx,
                format_func=lambda i: f"Input: {input_dates[i]}  →  Predicts: {target_dates[i]}",
                key="ml_demo_day_picker",
            )
        with toggle_col:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            show_actual = st.checkbox(
                "Show known actual outcome for comparison",
                value=False,
                key="ml_demo_show_actual",
            )

        selected_row = test_df.iloc[selected_idx]
        input_features = {col: selected_row[col] for col in feature_names}

        try:
            pred = predict_next_day_rain(pipeline, meta, input_features)
        except ModelPredictionError as exc:
            st.markdown(
                f'<div class="ss-alert">{html.escape(str(exc))}</div>',
                unsafe_allow_html=True,
            )
            return

        actual_class = int(selected_row["actual_class"])
        actual_rain_mm = float(selected_row["actual_next_day_rain_mm"])
        input_date_txt = selected_row["date"].strftime("%a, %d %b %Y")
        target_date_txt = selected_row["target_date"].strftime("%a, %d %b %Y")

        card_cls = "ss-demo-card is-rain" if pred.predicted_class == 1 else "ss-demo-card"
        rain_pct = pred.rain_probability * 100.0
        if show_actual:
            matched = pred.predicted_class == actual_class
            actual_txt = "Rain" if actual_class == 1 else "No Rain"
            pill_cls = "ss-compare-pill is-match" if matched else "ss-compare-pill is-miss"
            verdict = "Correct" if matched else "Missed"
            actual_badge_html = (
                f'<span class="{pill_cls}">'
                f'Actual: {actual_txt} ({actual_rain_mm:.1f} mm) · {verdict}</span>'
            )
        else:
            actual_badge_html = (
                '<span class="ss-source-badge">Actual outcome hidden</span>'
            )

        # Show the completed day's real input features used by the model
        feature_units = {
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
        chips_html = []
        for col in feature_names:
            val = float(selected_row[col])
            unit = feature_units.get(col, "")
            label = COLUMN_LABELS.get(col, col)
            val_fmt = f"{val:.0f}{unit}" if unit == "%" else f"{val:.1f} {unit}".strip()
            chips_html.append(
                '<div class="ss-input-chip">'
                f'<div class="ss-input-chip-label">{html.escape(label)}</div>'
                f'<div class="ss-input-chip-val">{html.escape(val_fmt)}</div>'
                '</div>'
            )

        st.markdown(
            f'<div class="{card_cls}">'
            '<div class="ss-demo-top">'
            f'<div class="ss-demo-kicker">Prediction for {html.escape(target_date_txt)} (from {html.escape(input_date_txt)})</div>'
            f'{actual_badge_html}'
            '</div>'
            f'<div class="ss-demo-result">{html.escape(pred.predicted_label)}</div>'
            f'<div class="ss-demo-prob">Estimated rain probability: <b>{rain_pct:.1f}%</b> '
            f'(decision threshold: {pred.threshold * 100:.0f}%)</div>'
            '<div class="ss-bar-track" style="height:7px;margin-top:0.75rem;">'
            f'<div class="ss-bar-fill" style="width:{max(0.0, min(100.0, rain_pct)):.1f}%;"></div>'
            '</div>'
            f'<div class="ss-input-grid">{"".join(chips_html)}</div>'
            '<div class="ss-hist-note">Note: These are real completed ERA5 historical inputs for Nashik, '
            'evaluated by the saved model trained only on 2016–2023 data.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    # Expandable technical details: Baseline comparison, splits, leakage notes
    with st.expander("Model Evaluation Details, Chronological Splits & Baseline Comparison"):
        comp_rows = [
            {
                "Model / Split": "Majority-Class Baseline (Test 2025)",
                "Accuracy": f"{float(base_metrics.get('accuracy', 0)) * 100:.2f}%",
                "Precision": f"{float(base_metrics.get('precision', 0)) * 100:.2f}%",
                "Recall": f"{float(base_metrics.get('recall', 0)) * 100:.2f}%",
                "F1-Score": f"{float(base_metrics.get('f1_score', 0)) * 100:.2f}%",
                "ROC-AUC": f"{float(base_metrics['roc_auc']):.4f}" if base_metrics.get("roc_auc") is not None else "N/A",
            },
            {
                "Model / Split": f"{meta.get('model_name')} (Validation 2024)",
                "Accuracy": f"{float(val_metrics.get('accuracy', 0)) * 100:.2f}%",
                "Precision": f"{float(val_metrics.get('precision', 0)) * 100:.2f}%",
                "Recall": f"{float(val_metrics.get('recall', 0)) * 100:.2f}%",
                "F1-Score": f"{float(val_metrics.get('f1_score', 0)) * 100:.2f}%",
                "ROC-AUC": f"{float(val_metrics['roc_auc']):.4f}" if val_metrics.get("roc_auc") is not None else "N/A",
            },
            {
                "Model / Split": f"{meta.get('model_name')} (Held-Out Test 2025)",
                "Accuracy": f"{acc * 100:.2f}%",
                "Precision": f"{prec * 100:.2f}%",
                "Recall": f"{rec * 100:.2f}%",
                "F1-Score": f"{f1 * 100:.2f}%",
                "ROC-AUC": f"{float(auc):.4f}" if auc is not None else "N/A",
            },
        ]
        st.markdown("**Model vs Majority-Class Baseline**")
        st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")

        split_rows = []
        for s_name in ("train", "validation", "test"):
            s_info = splits.get(s_name, {})
            s_dist = s_info.get("class_distribution", {})
            split_rows.append(
                {
                    "Split": s_name.capitalize(),
                    "Rows": s_info.get("rows", 0),
                    "Target Date Range": f"{s_info.get('target_date_min', '—')} to {s_info.get('target_date_max', '—')}",
                    "No Rain (0)": f"{s_dist.get('no_rain_0', 0)} ({s_dist.get('no_rain_pct', 0)}%)",
                    "Rain ≥ 1 mm (1)": f"{s_dist.get('rain_1', 0)} ({s_dist.get('rain_pct', 0)}%)",
                }
            )
        st.markdown("**Chronological Dataset Splits (No Shuffling)**")
        st.dataframe(pd.DataFrame(split_rows), hide_index=True, width="stretch")

        st.markdown("**Why this simple model scores well (honest interpretation)**")
        st.caption(
            "Nashik has a strongly seasonal monsoon climate with long dry spells and persistent wet days, "
            "so today's rain, humidity, cloud cover, and warm night temperatures carry strong signal for "
            "tomorrow's rainfall. `precipitation_sum` was excluded because it was 100% identical to "
            "`rain_sum` across all 3,653 rows. Only completed day-t features were used to predict day t+1, "
            "and test data (2025) remained untouched until final evaluation."
        )
        st.caption(
            f"Saved model: `models/{meta.get('model_file')}` · "
            f"Saved metadata: `models/{MODEL_METADATA_PATH.name}` · "
            f"Trained at: {meta.get('trained_at_utc', '—')}"
        )


# ---------------------------------------------------------------------------
# Stage 5: Machine Learning Model Comparison Lab (Read-Only Saved Artifacts)
# ---------------------------------------------------------------------------

MODEL_LAB_RESULTS_PATH = Path(__file__).resolve().parent / "models" / "model_lab_results.json"


@st.cache_data(show_spinner=False)
def _load_cached_model_lab(cache_buster: float) -> dict:
    """Loads saved Stage 5 evaluation results without retraining any model."""
    _ = cache_buster
    if not MODEL_LAB_RESULTS_PATH.exists():
        raise ModelPredictionError(
            "Model Lab results file not found at models/model_lab_results.json. "
            "Run train_model_lab.py first."
        )
    try:
        data = json.loads(MODEL_LAB_RESULTS_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "models" not in data:
            raise ValueError("Invalid Model Lab results format.")
        return data
    except Exception as exc:
        raise ModelPredictionError(f"Could not read Model Lab results: {exc}") from exc


def _build_model_comparison_bar_chart(
    models: list[dict],
    split_key: str,
    split_label: str,
) -> go.Figure:
    """Grouped bar chart comparing Accuracy, Precision, Recall, F1, and ROC-AUC."""
    names = [m["short_name"] for m in models]
    metric_specs = [
        ("accuracy", "Accuracy", "#38BDF8"),
        ("precision", "Precision", "#67E8F9"),
        ("recall", "Recall", "#93C5FD"),
        ("f1_score", "F1-Score", "#2DD4BF"),
        ("roc_auc", "ROC-AUC", "#A5B4FC"),
    ]

    fig = go.Figure()
    for key, label, color in metric_specs:
        y_vals = [
            round(float(m[f"{split_key}_metrics"][key]) * 100.0, 2)
            if m[f"{split_key}_metrics"].get(key) is not None
            else None
            for m in models
        ]
        fig.add_trace(
            go.Bar(
                name=label,
                x=names,
                y=y_vals,
                marker=dict(color=color, line=dict(width=0)),
                hovertemplate=f"<b>%{{x}}</b><br>{label}: <b>%{{y:.2f}}%</b><extra></extra>",
            )
        )

    layout = _base_plotly_layout(
        f"<b>Model Metric Comparison — {html.escape(split_label)}</b>"
        "<br><span style='font-size:12px;color:#94A3B8;'>Percentage scale (ROC-AUC × 100; Persistence has no probability score)</span>",
        height=355,
    )
    layout["barmode"] = "group"
    layout["bargap"] = 0.22
    layout["bargroupgap"] = 0.08
    layout["hovermode"] = "x unified"
    layout["xaxis"] = dict(
        showgrid=False,
        tickfont=dict(size=11, color="#CBD5E1"),
        linecolor="rgba(148, 163, 184, 0.18)",
    )
    layout["yaxis"] = dict(
        range=[0, 108],
        ticksuffix="%",
        gridcolor="rgba(148, 163, 184, 0.14)",
        griddash="dot",
        zeroline=True,
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        tickfont=dict(size=11, color="#94A3B8"),
    )
    fig.update_layout(**layout)
    return fig


def _build_roc_curves_chart(
    models: list[dict],
    split_key: str,
    split_label: str,
) -> go.Figure:
    """Overlaid ROC curves for all probabilistic ML models."""
    colors = {
        "logistic_regression": "#38BDF8",
        "random_forest": "#67E8F9",
        "gradient_boosting": "#2DD4BF",
    }

    fig = go.Figure()
    for m in models:
        roc = m.get(f"{split_key}_roc")
        if not roc:
            continue
        fig.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"{m['short_name']} (AUC {roc['auc']:.4f})",
                line=dict(color=colors.get(m["key"], "#93C5FD"), width=2.4),
                hovertemplate=(
                    f"<b>{m['name']}</b><br>"
                    "False Positive Rate: %{x:.3f}<br>"
                    "True Positive Rate: %{y:.3f}<extra></extra>"
                ),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random (AUC 0.5000)",
            line=dict(color="rgba(148, 163, 184, 0.48)", width=1.4, dash="dash"),
            hoverinfo="skip",
        )
    )

    layout = _base_plotly_layout(
        f"<b>ROC Curves — {html.escape(split_label)}</b>"
        "<br><span style='font-size:12px;color:#94A3B8;'>Closer to the top-left corner means stronger ranking ability</span>",
        height=340,
    )
    layout["margin"] = dict(l=54, r=20, t=72, b=52)
    layout["legend"] = dict(
        orientation="h",
        yanchor="top",
        y=-0.16,
        xanchor="center",
        x=0.5,
        font=dict(size=10.5, color="#CBD5E1"),
        bgcolor="rgba(0,0,0,0)",
    )
    layout["xaxis"] = dict(
        title=dict(text="False Positive Rate", font=dict(size=11, color="#94A3B8")),
        range=[0, 1.01],
        gridcolor="rgba(148, 163, 184, 0.14)",
        griddash="dot",
        tickfont=dict(size=11, color="#94A3B8"),
    )
    layout["yaxis"] = dict(
        title=dict(text="True Positive Rate", font=dict(size=11, color="#94A3B8")),
        range=[0, 1.02],
        gridcolor="rgba(148, 163, 184, 0.14)",
        griddash="dot",
        tickfont=dict(size=11, color="#94A3B8"),
    )
    fig.update_layout(**layout)
    return fig


def _build_lab_feature_importance_chart(model_entry: dict) -> go.Figure:
    """Horizontal bar chart matching each model's native importance type."""
    items = list(reversed(model_entry.get("feature_importances", [])))
    labels = [COLUMN_LABELS.get(item["feature"], item["feature"]) for item in items]
    values = [float(item["value"]) for item in items]
    is_signed = model_entry["key"] == "logistic_regression"

    if is_signed:
        colors = ["#67E8F9" if v >= 0 else "#94A3B8" for v in values]
        max_abs = max((abs(v) for v in values), default=1.0)
        x_range = [-(max_abs * 1.28), max_abs * 1.28]
        text_vals = [f"{v:+.2f}" for v in values]
        hover_tpl = "<b>%{y}</b><br>Standardized coef: <b>%{x:+.4f}</b><extra></extra>"
    else:
        colors = ["#38BDF8" if v < max(values, default=0) * 0.6 else "#67E8F9" for v in values]
        max_val = max(values, default=0.5)
        x_range = [0, max_val * 1.22]
        text_vals = [f"{v * 100:.1f}%" for v in values]
        hover_tpl = "<b>%{y}</b><br>Gini importance: <b>%{x:.4f}</b><extra></extra>"

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=text_vals,
            textposition="outside",
            textfont=dict(size=10, color="#CBD5E1"),
            cliponaxis=False,
            hovertemplate=hover_tpl,
        )
    )

    subtitle = model_entry.get("importance_type") or ""
    layout = _base_plotly_layout(
        f"<b>Feature Importance — {html.escape(model_entry['name'])}</b>"
        f"<br><span style='font-size:11.5px;color:#94A3B8;'>{html.escape(subtitle)}</span>",
        height=330,
    )
    layout["margin"] = dict(l=170, r=48, t=72, b=42)
    layout["showlegend"] = False
    layout["xaxis"] = dict(
        range=x_range,
        zeroline=True,
        zerolinecolor="rgba(148, 163, 184, 0.35)",
        gridcolor="rgba(148, 163, 184, 0.14)",
        griddash="dot",
        tickfont=dict(size=11, color="#94A3B8"),
    )
    layout["yaxis"] = dict(
        tickfont=dict(size=11, color="#CBD5E1"),
        showgrid=False,
    )
    fig.update_layout(**layout)
    return fig


def render_model_lab() -> None:
    """Renders the Stage 5 Machine Learning Model Comparison Lab tab."""
    try:
        cache_buster = MODEL_LAB_RESULTS_PATH.stat().st_mtime if MODEL_LAB_RESULTS_PATH.exists() else 0.0
        lab = _load_cached_model_lab(cache_buster)
    except ModelPredictionError as exc:
        st.markdown(
            f'<div class="ss-alert">{html.escape(str(exc))}</div>',
            unsafe_allow_html=True,
        )
        return

    models: list[dict] = lab["models"]
    ml_models = [m for m in models if m["kind"] == "ml_model"]
    best_name = lab["best_validation_model_name"]
    best_val_f1 = float(lab["best_validation_f1"])

    logreg_entry = next(m for m in models if m["key"] == "logistic_regression")
    persist_entry = next(m for m in models if m["key"] == "persistence_baseline")
    best_test_auc_model = max(
        ml_models,
        key=lambda m: m["test_metrics"].get("roc_auc") or 0.0,
    )

    st.markdown(
        '<div class="ss-hist-banner">'
        '<div class="ss-hist-title-row">'
        '<div class="ss-hist-title">Model Comparison Lab (Nashik · Next-Day Rain ≥ 1 mm)</div>'
        f'<span class="ss-winner-badge">Best Val F1: {html.escape(best_name)} ({best_val_f1 * 100:.2f}%)</span>'
        '</div>'
        '<div class="ss-hist-meta">'
        'Same leak-free 9-feature set &amp; chronological splits across all models: '
        '<b>Train 2016–2023</b> (2,921) · <b>Validation 2024</b> (366) · <b>Held-Out Test 2025</b> (365) · '
        f'Seed: <code>{lab.get("random_seed", 42)}</code>'
        '</div>'
        '<div class="ss-hist-note">'
        'Selection rule: Validation (2024) F1-score only (2025 test metrics are retrospective evaluation results). '
        'The active live AI outlook continues using <b>Logistic Regression</b> — it was NOT automatically replaced.'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Top KPI summary cards
    st.markdown(
        '<div class="ss-grid">'
        '<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">Best Val (2024) F1</span>{get_metric_icon_svg("clock")}</div>'
        f'<div class="ss-card-value">{best_val_f1 * 100:.2f}<span class="ss-card-unit">%</span></div>'
        f'<div class="ss-card-sub">{html.escape(best_name)} (selected by val F1)</div>'
        '</div>'
        '<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">Active Live Model</span>{get_metric_icon_svg("thermo")}</div>'
        f'<div class="ss-card-value">{logreg_entry["test_metrics"]["f1_score"] * 100:.2f}<span class="ss-card-unit">%</span></div>'
        '<div class="ss-card-sub">LogReg Test F1 · kept unchanged</div>'
        '</div>'
        '<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">Best Test ROC-AUC</span>{get_metric_icon_svg("humidity")}</div>'
        f'<div class="ss-card-value">{best_test_auc_model["test_metrics"]["roc_auc"]:.4f}</div>'
        f'<div class="ss-card-sub">{html.escape(best_test_auc_model["name"])} (retrospective 2025)</div>'
        '</div>'
        '<div class="ss-card">'
        f'<div class="ss-card-head"><span class="ss-card-label">Persistence Test F1</span>{get_metric_icon_svg("wind")}</div>'
        f'<div class="ss-card-value">{persist_entry["test_metrics"]["f1_score"] * 100:.2f}<span class="ss-card-unit">%</span></div>'
        f'<div class="ss-card-sub">Acc: {persist_entry["test_metrics"]["accuracy"] * 100:.2f}% (today → tomorrow)</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Split selector for table + grouped bar chart + confusion matrix
    split_options = {
        "test": "Held-Out Test (2025 — Retrospective)",
        "validation": "Validation (2024 — Selection Split)",
        "train": "Training (2016–2023 — Fit Split)",
    }
    selected_split = st.radio(
        "Evaluation Split to Inspect:",
        options=list(split_options.keys()),
        format_func=lambda k: split_options[k],
        horizontal=True,
        key="model_lab_split_selector",
    )
    split_label = split_options[selected_split]

    # Attractive comparison table including Train/Val/Test F1 overfitting check
    table_rows = []
    for m in models:
        sm = m[f"{selected_split}_metrics"]
        train_f1 = m["train_metrics"]["f1_score"]
        val_f1 = m["validation_metrics"]["f1_score"]
        test_f1 = m["test_metrics"]["f1_score"]
        gap = train_f1 - test_f1
        role = (
            "Baseline"
            if m["kind"] == "baseline"
            else (
                "★ Best Val F1 + Active Live"
                if m["key"] == lab["best_validation_model_key"] and m.get("is_live_model")
                else (
                    "★ Best Val F1"
                    if m["key"] == lab["best_validation_model_key"]
                    else ("Active Live Model" if m.get("is_live_model") else "Challenger")
                )
            )
        )
        table_rows.append(
            {
                "Model": m["name"],
                "Role": role,
                "Accuracy": f"{sm['accuracy'] * 100:.2f}%",
                "Precision": f"{sm['precision'] * 100:.2f}%",
                "Recall": f"{sm['recall'] * 100:.2f}%",
                "F1-Score": f"{sm['f1_score'] * 100:.2f}%",
                "ROC-AUC": f"{sm['roc_auc']:.4f}" if sm.get("roc_auc") is not None else "N/A",
                "Train F1": f"{train_f1 * 100:.2f}%",
                "Val F1": f"{val_f1 * 100:.2f}%",
                "Test F1": f"{test_f1 * 100:.2f}%",
                "Train−Test F1": f"{gap * 100:+.2f} pts",
            }
        )
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    plot_config = {"displayModeBar": False, "responsive": True}

    # Interactive grouped bar chart
    st.plotly_chart(
        _build_model_comparison_bar_chart(models, selected_split, split_label),
        width="stretch",
        config=plot_config,
    )

    # Selectable Confusion Matrix & ROC Curves side by side
    cm_col, roc_col = st.columns([1.0, 1.05], gap="medium")
    with cm_col:
        cm_model_key = st.selectbox(
            "Select Model for Confusion Matrix:",
            options=[m["key"] for m in models],
            index=next(i for i, m in enumerate(models) if m["key"] == lab["best_validation_model_key"]),
            format_func=lambda k: next(m["name"] for m in models if m["key"] == k),
            key="model_lab_cm_picker",
        )
        cm_entry = next(m for m in models if m["key"] == cm_model_key)
        st.plotly_chart(
            _build_confusion_matrix_chart(
                cm_entry[f"{selected_split}_metrics"],
                title_text=f"{cm_entry['name']} — {selected_split.capitalize()}",
            ),
            width="stretch",
            config=plot_config,
        )
    with roc_col:
        roc_split = st.selectbox(
            "ROC Curve Split:",
            options=["test", "validation"],
            index=0,
            format_func=lambda k: "Held-Out Test (2025)" if k == "test" else "Validation (2024)",
            key="model_lab_roc_split",
        )
        st.plotly_chart(
            _build_roc_curves_chart(
                ml_models,
                roc_split,
                "Held-Out Test (2025)" if roc_split == "test" else "Validation (2024)",
            ),
            width="stretch",
            config=plot_config,
        )

    # Model-specific Feature Importance visualizer
    fi_model_key = st.selectbox(
        "Select ML Model for Feature Importance:",
        options=[m["key"] for m in ml_models],
        index=0,
        format_func=lambda k: next(m["name"] for m in ml_models if m["key"] == k),
        key="model_lab_fi_picker",
    )
    fi_entry = next(m for m in ml_models if m["key"] == fi_model_key)
    st.plotly_chart(
        _build_lab_feature_importance_chart(fi_entry),
        width="stretch",
        config=plot_config,
    )

    # Beginner-friendly plain-language explainer cards
    st.markdown(
        '<div class="ss-section-header">'
        '<div class="ss-section-title-group">'
        '<div class="ss-section-title">How These Three Models Differ</div>'
        '<span class="ss-source-badge">Beginner Guide</span>'
        '</div>'
        '<div class="ss-section-sub">Simple intuition + what we actually observed on Nashik data</div>'
        '</div>'
        '<div class="ss-explainer-grid">'
        '<div class="ss-explainer-card">'
        '<div class="ss-explainer-title">Logistic Regression</div>'
        '<div class="ss-explainer-text">'
        'Combines scaled weather numbers with a single straight-line formula to output a rain probability. '
        'Easy to interpret and very steady — tiny gap between training (88.4% F1) and 2025 test (92.3% F1). '
        'Remains our active live outlook model.'
        '</div>'
        '</div>'
        '<div class="ss-explainer-card">'
        '<div class="ss-explainer-title">Random Forest</div>'
        '<div class="ss-explainer-text">'
        'Grows 300 independent decision trees on slightly different samples and averages their votes. '
        'Captures non-linear weather interactions and won 2024 validation F1 (93.4%), '
        'but shows some overfitting: 97.1% train F1 vs 92.1% retrospective 2025 test F1.'
        '</div>'
        '</div>'
        '<div class="ss-explainer-card">'
        '<div class="ss-explainer-title">Gradient Boosting</div>'
        '<div class="ss-explainer-text">'
        'Builds small shallow trees one after another, where each new tree focuses on fixing the '
        'mistakes of the earlier trees. Here it generalized smoothly (90.1% train, 93.0% val, 91.7% test F1) '
        'with minimal overfitting.'
        '</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="ss-disclaimer-note">'
        '<b>Scientific Transparency:</b> Historical ERA5 scores above do <b>not</b> represent verified '
        'live forecast accuracy. All three ML models score close to each other and only modestly above the '
        'simple persistence baseline on 2025 (91.03% F1) because Nashik has a strongly seasonal monsoon climate.'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.expander("Validation (2024) Tuning Log & Saved Model Artifacts"):
        for fam_key, fam_title in (
            ("random_forest", "Random Forest Candidates (Evaluated on 2024 Validation Only)"),
            ("gradient_boosting", "Gradient Boosting Candidates (Evaluated on 2024 Validation Only)"),
        ):
            st.markdown(f"**{fam_title}**")
            rows = []
            for entry in lab.get("tuning_log", {}).get(fam_key, []):
                vm = entry["validation_metrics"]
                rows.append(
                    {
                        "Selected": "✓ Winner" if entry["selected"] else "",
                        "Hyperparameters": json.dumps(entry["params"]),
                        "Val Accuracy": f"{vm['accuracy'] * 100:.2f}%",
                        "Val Precision": f"{vm['precision'] * 100:.2f}%",
                        "Val Recall": f"{vm['recall'] * 100:.2f}%",
                        "Val F1": f"{vm['f1_score'] * 100:.2f}%",
                        "Val ROC-AUC": f"{vm['roc_auc']:.4f}" if vm.get("roc_auc") is not None else "N/A",
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        st.caption(
            "Saved artifacts: `models/nashik_rain_logreg.joblib` (active live model, unchanged), "
            "`models/nashik_rain_random_forest.joblib`, `models/nashik_rain_gradient_boosting.joblib`, "
            f"and `models/{MODEL_LAB_RESULTS_PATH.name}` · Generated: {lab.get('generated_at_utc', '—')}"
        )


def render_footer() -> None:
    """Displays clean, proper Open-Meteo data attribution."""
    st.markdown(
        '<div class="ss-footer">'
        '<div>Live weather, forecasts &amp; ERA5 historical archive by '
        '<a href="https://open-meteo.com/" target="_blank" rel="noopener noreferrer">'
        'Open-Meteo</a> · Official API forecasts and rule-based insights are separate from experimental Nashik ML models</div>'
        '<div>SkySense AI · Understand the sky. Predict tomorrow.</div>'
        '</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Application Flow
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="SkySense AI — Weather Intelligence Dashboard",
        page_icon="🌤️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    _init_state()

    # Load Nashik, India live on first launch
    if not st.session_state["initialized"]:
        with st.spinner("Loading live weather & forecasts for Nashik, India..."):
            _load_city_search(DEFAULT_CITY, preferred_country=DEFAULT_COUNTRY)
        st.session_state["initialized"] = True

    # Apply subtle weather-dependent ambient background glow for the active city
    active_report: WeatherReport | None = st.session_state["report"]
    if active_report is not None:
        st.markdown(_build_ambient_style(active_report.current.visual_key), unsafe_allow_html=True)

    if st.session_state["error"] and st.session_state["weather"] is not None:
        header_status = "warning"
    elif st.session_state["weather"] is not None:
        header_status = "live"
    else:
        header_status = "offline"
    render_header(status=header_status)

    # Search bar + Refresh control
    search_col, refresh_col = st.columns([5.2, 1.0], gap="small")
    with search_col:
        with st.form("city_search_form", border=False):
            input_col, btn_col = st.columns([4.2, 1.15], gap="small")
            with input_col:
                query = st.text_input(
                    "Search city",
                    placeholder="Search any city (e.g., Nashik, Mumbai, London, Tokyo)",
                    label_visibility="collapsed",
                    key="city_search_input",
                )
            with btn_col:
                submitted = st.form_submit_button("Search", use_container_width=True)
    with refresh_col:
        refresh_clicked = st.button("Refresh", use_container_width=True)

    if submitted:
        with st.spinner("Searching locations and live weather..."):
            _load_city_search(query)
    elif refresh_clicked:
        with st.spinner("Refreshing live weather..."):
            _refresh_selected_location()

    # Location disambiguation selector (shown when Open-Meteo returns multiple matches)
    locations: list[Location] = st.session_state["locations"]
    if len(locations) > 1:
        options = list(range(len(locations)))
        chosen_idx = st.selectbox(
            f"{len(locations)} matching locations found — select the exact city:",
            options=options,
            index=st.session_state["selected_index"],
            format_func=lambda i: locations[i].display_label,
            key=f"location_picker_{st.session_state['search_id']}",
        )
        if chosen_idx != st.session_state["selected_index"]:
            st.session_state["selected_index"] = chosen_idx
            with st.spinner(f"Loading weather for {locations[chosen_idx].name}..."):
                _refresh_selected_location()

    # Error banner (no fake fallback weather values; actionable hint included)
    if st.session_state["error"]:
        extra_note = (
            " Showing the last loaded location below — try searching e.g. 'Nashik', 'Mumbai', or 'London'."
            if st.session_state["weather"] is not None
            else " Check your spelling or internet connection, then click Search or Refresh."
        )
        st.markdown(
            f'<div class="ss-alert" role="alert">{html.escape(st.session_state["error"] + extra_note)}</div>',
            unsafe_allow_html=True,
        )

    # Organized navigation tabs to keep each view clean and uncluttered
    overview_tab, forecast_tab, history_tab, ai_tab, lab_tab = st.tabs(
        ["Overview", "Forecast", "Historical Analytics", "AI Prediction", "Model Lab"]
    )

    report: WeatherReport | None = st.session_state["report"]

    with overview_tab:
        if report is not None:
            render_hero(report.current)
            render_metrics(report.current)
            render_smart_insights(report)
            st.markdown(
                '<div class="ss-overview-hint">'
                '<span><b>Overview &amp; Forecast</b> follow your searched city.</span>'
                '<span><b>Historical Analytics</b>, <b>AI Prediction</b> &amp; <b>Model Lab</b> are scoped to <b>Nashik, India</b>.</span>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="ss-empty-note">'
                'No live weather data loaded yet. Search for a city such as <b>Nashik</b>, <b>Mumbai</b>, '
                'or <b>London</b> above to get started.'
                '</div>',
                unsafe_allow_html=True,
            )

    with forecast_tab:
        if report is not None:
            render_hourly_forecast(report)
            render_daily_forecast(report)
        else:
            st.markdown(
                '<div class="ss-empty-note">Search for a city above to view hourly and 7-day forecasts.</div>',
                unsafe_allow_html=True,
            )

    with history_tab:
        render_historical_analytics()

    with ai_tab:
        active_city = report.current.location.name if report is not None else None
        render_ai_prediction(searched_city=active_city)

    with lab_tab:
        render_model_lab()

    render_footer()


if __name__ == "__main__":
    main()
