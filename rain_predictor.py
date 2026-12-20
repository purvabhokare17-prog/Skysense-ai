"""
SkySense AI - Stage 4A: Rain Prediction Inference Helper
--------------------------------------------------------
Keeps model loading, input validation, held-out 2025 test-case lookup, and
prediction logic cleanly separated from the Streamlit user interface.

Note: Stage 4A runs historical demonstration predictions on completed
day-t records for Nashik only. Live tomorrow predictions are deferred
to Stage 4B.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "nashik_daily_weather_2016_2025.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "nashik_rain_logreg.joblib"
METADATA_PATH = MODELS_DIR / "nashik_rain_model_metadata.json"


class ModelPredictionError(Exception):
    """Friendly exception raised when the saved model or inputs cannot be used."""


@dataclass(frozen=True)
class RainPrediction:
    """Structured output returned by our trained Stage 4A rain classifier."""

    predicted_class: int
    predicted_label: str
    rain_probability: float
    no_rain_probability: float
    threshold: float


def load_model_bundle(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> tuple[Any, dict[str, Any]]:
    """
    Loads the saved Joblib pipeline and its JSON metadata from models/.
    Raises ModelPredictionError if either artifact is missing or unreadable.
    """
    if not model_path.exists():
        raise ModelPredictionError(
            f"Trained model file not found at models/{model_path.name}. "
            "Run train_rain_model.py first."
        )
    if not metadata_path.exists():
        raise ModelPredictionError(
            f"Model metadata file not found at models/{metadata_path.name}. "
            "Run train_rain_model.py first."
        )

    try:
        pipeline = joblib.load(model_path)
    except Exception as exc:
        raise ModelPredictionError(
            f"Could not load trained model '{model_path.name}': {exc}"
        ) from exc

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError("Metadata JSON must be an object.")
    except Exception as exc:
        raise ModelPredictionError(
            f"Could not read model metadata '{metadata_path.name}': {exc}"
        ) from exc

    return pipeline, metadata


def predict_next_day_rain(
    pipeline: Any,
    metadata: dict[str, Any],
    features: dict[str, Any],
) -> RainPrediction:
    """
    Predicts whether the following calendar day will have >= rain_threshold_mm
    using a single completed day's feature dictionary.
    """
    feature_names: list[str] = list(metadata.get("feature_names") or [])
    if not feature_names:
        raise ModelPredictionError("Model metadata is missing 'feature_names'.")

    threshold = float(metadata.get("decision_threshold", 0.5))
    rain_mm = float(metadata.get("rain_threshold_mm", 1.0))

    row: dict[str, float] = {}
    missing: list[str] = []
    invalid: list[str] = []

    for col in feature_names:
        if col not in features or pd.isna(features[col]):
            missing.append(col)
            continue
        try:
            row[col] = float(features[col])
        except (TypeError, ValueError):
            invalid.append(col)

    if missing:
        raise ModelPredictionError(
            f"Cannot predict because required feature(s) are missing: {', '.join(missing)}"
        )
    if invalid:
        raise ModelPredictionError(
            f"Cannot predict because feature(s) are non-numeric: {', '.join(invalid)}"
        )

    # Single-row DataFrame preserving exact training column names and order
    input_df = pd.DataFrame([row], columns=feature_names)

    try:
        proba = pipeline.predict_proba(input_df)[0]
    except Exception as exc:
        raise ModelPredictionError(f"Model inference failed: {exc}") from exc

    no_rain_prob = float(proba[0])
    rain_prob = float(proba[1])
    pred_class = 1 if rain_prob >= threshold else 0
    pred_label = (
        f"Rain Expected (≥ {rain_mm:.0f} mm)"
        if pred_class == 1
        else f"No Significant Rain (< {rain_mm:.0f} mm)"
    )

    return RainPrediction(
        predicted_class=pred_class,
        predicted_label=pred_label,
        rain_probability=rain_prob,
        no_rain_probability=no_rain_prob,
        threshold=threshold,
    )


def load_test_year_examples(
    metadata: dict[str, Any],
    csv_path: Path = DATA_PATH,
) -> pd.DataFrame:
    """
    Loads the held-out test-year records (2025 target dates) from the saved
    Nashik CSV so the UI can demonstrate real out-of-sample predictions.
    """
    if not csv_path.exists():
        raise ModelPredictionError(
            f"Historical dataset not found at data/{csv_path.name}."
        )

    feature_names: list[str] = list(metadata.get("feature_names") or [])
    test_split = (metadata.get("splits") or {}).get("test") or {}
    test_start = test_split.get("target_date_min", "2025-01-01")
    test_end = test_split.get("target_date_max", "2025-12-31")
    rain_mm = float(metadata.get("rain_threshold_mm", 1.0))

    df = pd.read_csv(csv_path, encoding="utf-8")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    for col in [*feature_names, "rain_sum"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    next_day = df[["date", "rain_sum"]].rename(
        columns={"date": "target_date", "rain_sum": "actual_next_day_rain_mm"}
    )

    table = df[["date", *feature_names]].copy()
    table["target_date"] = table["date"] + pd.Timedelta(days=1)
    table = table.merge(next_day, on="target_date", how="left")

    mask = (table["target_date"] >= test_start) & (table["target_date"] <= test_end)
    test_table = table.loc[mask].dropna(subset=[*feature_names, "actual_next_day_rain_mm"]).copy()
    test_table["actual_class"] = (test_table["actual_next_day_rain_mm"] >= rain_mm).astype(int)
    return test_table.reset_index(drop=True)
