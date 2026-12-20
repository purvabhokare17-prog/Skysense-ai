"""
SkySense AI - Stage 4A: Rain Prediction Model Training Script
-------------------------------------------------------------
Trains and evaluates an experimental binary classification model for
Nashik, Maharashtra, India:
    Target = 1 if next calendar day's rain_sum >= 1.0 mm, else 0

Leak-free design:
  - Uses ONLY completed day-t features to predict calendar day t + 1.
  - Excludes duplicate column `precipitation_sum` (100% identical to
    `rain_sum` in Nashik's warm climate; documented after inspection).
  - Splits chronologically by `target_date` (NEVER randomly shuffled):
        Train:      2016-01-01 to 2023-12-31
        Validation: 2024-01-01 to 2024-12-31
        Test:       2025-01-01 to 2025-12-31
  - Fits StandardScaler + LogisticRegression strictly on training data.
  - Uses validation data (2024) for model selection; keeps test data (2025)
    completely untouched until the final evaluation step.

Run from project root:
    .\\.venv\\Scripts\\python.exe train_rain_model.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "nashik_daily_weather_2016_2025.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "nashik_rain_logreg.joblib"
METADATA_PATH = MODELS_DIR / "nashik_rain_model_metadata.json"

# Task definition
RAIN_THRESHOLD_MM = 1.0
DECISION_THRESHOLD = 0.50

# Completed-day input features (day t only — zero future information).
# `precipitation_sum` is excluded because inspection confirmed it is 100%
# identical to `rain_sum` on all 3,653 Nashik rows (max diff = 0.0 mm).
FEATURE_COLUMNS: list[str] = [
    "temperature_2m_min",
    "temperature_2m_max",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "rain_sum",
    "wind_speed_10m_max",
    "wind_speed_10m_mean",
    "cloud_cover_mean",
    "pressure_msl_mean",
]

# Chronological split ranges (based on target_date)
TRAIN_START, TRAIN_END = "2016-01-01", "2023-12-31"
VAL_START, VAL_END = "2024-01-01", "2024-12-31"
TEST_START, TEST_END = "2025-01-01", "2025-12-31"


def load_and_prepare_dataset(csv_path: Path = DATA_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Loads the Nashik CSV, validates chronological dates, and builds a leak-free
    supervised table where each row maps completed day t -> target day t + 1.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    raw_rows = int(len(df))

    if "date" not in df.columns:
        raise ValueError("CSV is missing the required 'date' column.")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        raise ValueError("CSV contains unparseable date values.")

    # Validate uniqueness and sort strictly in chronological order
    duplicate_dates = int(df["date"].duplicated().sum())
    if duplicate_dates > 0:
        raise ValueError(f"CSV contains {duplicate_dates} duplicate date(s); fix before training.")

    df = df.sort_values("date").reset_index(drop=True)

    # Check whether precipitation_sum duplicates rain_sum identically
    precip_identical = False
    if "precipitation_sum" in df.columns and "rain_sum" in df.columns:
        diff = (df["rain_sum"] - df["precipitation_sum"]).abs().max()
        precip_identical = bool(pd.notna(diff) and diff == 0.0)

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Required feature column '{col}' missing from CSV.")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Build exact calendar-day lookup (t + 1 day) so date gaps never misalign targets
    next_day_lookup = df[["date", "rain_sum"]].rename(
        columns={"date": "target_date", "rain_sum": "next_day_rain_mm"}
    )

    supervised = df[["date", *FEATURE_COLUMNS]].copy()
    supervised["target_date"] = supervised["date"] + pd.Timedelta(days=1)
    supervised = supervised.merge(next_day_lookup, on="target_date", how="left")

    # Drop rows whose next-day target or required features are unavailable
    before_drop = len(supervised)
    supervised = supervised.dropna(subset=[*FEATURE_COLUMNS, "next_day_rain_mm"]).reset_index(drop=True)
    dropped_rows = int(before_drop - len(supervised))

    supervised["target_rain_next_day"] = (
        supervised["next_day_rain_mm"] >= RAIN_THRESHOLD_MM
    ).astype(int)

    # Double-check target_date is strictly after input date by exactly 1 day
    assert ((supervised["target_date"] - supervised["date"]).dt.days == 1).all()

    prep_summary = {
        "raw_csv_rows": raw_rows,
        "usable_supervised_rows": int(len(supervised)),
        "dropped_rows": dropped_rows,
        "precipitation_sum_identical_to_rain_sum": precip_identical,
        "excluded_columns": ["date", "target_date", "next_day_rain_mm", "target_rain_next_day"]
        + (["precipitation_sum"] if "precipitation_sum" in df.columns else []),
    }
    return supervised, prep_summary


def split_chronologically(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Splits records strictly by target_date with zero shuffling and zero overlap."""
    train_mask = (df["target_date"] >= TRAIN_START) & (df["target_date"] <= TRAIN_END)
    val_mask = (df["target_date"] >= VAL_START) & (df["target_date"] <= VAL_END)
    test_mask = (df["target_date"] >= TEST_START) & (df["target_date"] <= TEST_END)

    train_df = df.loc[train_mask].copy().reset_index(drop=True)
    val_df = df.loc[val_mask].copy().reset_index(drop=True)
    test_df = df.loc[test_mask].copy().reset_index(drop=True)

    # Verify strict chronological separation (no leakage across splits)
    assert not train_df.empty and not val_df.empty and not test_df.empty
    assert train_df["target_date"].max() < val_df["target_date"].min()
    assert val_df["target_date"].max() < test_df["target_date"].min()

    return train_df, val_df, test_df


def class_distribution(y: pd.Series) -> dict[str, Any]:
    """Reports counts and percentages for class 0 (no rain) and class 1 (rain)."""
    total = int(len(y))
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    return {
        "total": total,
        "no_rain_0": neg,
        "rain_1": pos,
        "no_rain_pct": round((neg / total) * 100.0, 2) if total else 0.0,
        "rain_pct": round((pos / total) * 100.0, 2) if total else 0.0,
    }


def compute_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
) -> dict[str, Any]:
    """Computes honest classification metrics and confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    roc_auc: float | None = None
    if y_prob is not None and len(set(y_true)) == 2:
        roc_auc = round(float(roc_auc_score(y_true, y_prob)), 4)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": roc_auc,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "class_distribution": class_distribution(y_true),
    }


def build_pipeline(class_weight: str | None) -> Pipeline:
    """Creates a simple StandardScaler + LogisticRegression pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight=class_weight,
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def summarize_split(df: pd.DataFrame) -> dict[str, Any]:
    """Returns exact input/target date ranges and row count for a split."""
    return {
        "rows": int(len(df)),
        "input_date_min": df["date"].min().strftime("%Y-%m-%d"),
        "input_date_max": df["date"].max().strftime("%Y-%m-%d"),
        "target_date_min": df["target_date"].min().strftime("%Y-%m-%d"),
        "target_date_max": df["target_date"].max().strftime("%Y-%m-%d"),
        "class_distribution": class_distribution(df["target_rain_next_day"]),
    }


def train_and_evaluate() -> dict[str, Any]:
    """Runs the full Stage 4A training, validation selection, and test evaluation."""
    supervised, prep_summary = load_and_prepare_dataset()
    train_df, val_df, test_df = split_chronologically(supervised)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["target_rain_next_day"]
    X_val = val_df[FEATURE_COLUMNS]
    y_val = val_df["target_rain_next_day"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["target_rain_next_day"]

    # Majority-class baseline fit strictly on training labels
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_val_metrics = compute_metrics(
        y_val,
        baseline.predict(X_val),
        baseline.predict_proba(X_val)[:, 1],
    )
    baseline_test_metrics = compute_metrics(
        y_test,
        baseline.predict(X_test),
        baseline.predict_proba(X_test)[:, 1],
    )

    # Compare two beginner-friendly LogisticRegression candidates on VALIDATION (2024) only.
    # Test data (2025) is NEVER inspected here.
    candidates: list[tuple[str, str | None]] = [
        ("LogisticRegression (default)", None),
        ("LogisticRegression (balanced class weights)", "balanced"),
    ]

    candidate_results: list[dict[str, Any]] = []
    fitted_candidates: dict[str, Pipeline] = {}

    for name, cw in candidates:
        pipe = build_pipeline(class_weight=cw)
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        val_pred = (val_prob >= DECISION_THRESHOLD).astype(int)
        val_metrics = compute_metrics(y_val, val_pred, val_prob)
        candidate_results.append(
            {
                "name": name,
                "class_weight": cw,
                "validation_metrics": val_metrics,
            }
        )
        fitted_candidates[name] = pipe

    # Select winner strictly by validation F1-score (tie-break by ROC-AUC)
    best_entry = max(
        candidate_results,
        key=lambda c: (
            c["validation_metrics"]["f1_score"],
            c["validation_metrics"]["roc_auc"] or 0.0,
        ),
    )
    best_name = best_entry["name"]
    best_pipeline = fitted_candidates[best_name]

    # Single final evaluation on the untouched held-out 2025 test set
    test_prob = best_pipeline.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= DECISION_THRESHOLD).astype(int)
    test_metrics = compute_metrics(y_test, test_pred, test_prob)

    # Extract standardized coefficients for beginner-friendly interpretability
    clf: LogisticRegression = best_pipeline.named_steps["classifier"]
    coefficients = [
        {"feature": feat, "coefficient": round(float(coef), 4)}
        for feat, coef in zip(FEATURE_COLUMNS, clf.coef_[0])
    ]
    coefficients.sort(key=lambda item: abs(item["coefficient"]), reverse=True)

    metadata: dict[str, Any] = {
        "model_name": best_name,
        "model_stage": "Stage 4A (Experimental — Nashik Only)",
        "model_file": MODEL_PATH.name,
        "pipeline_steps": ["StandardScaler", "LogisticRegression"],
        "class_weight": best_entry["class_weight"],
        "decision_threshold": DECISION_THRESHOLD,
        "target_definition": f"Next calendar day rain_sum >= {RAIN_THRESHOLD_MM:.1f} mm (1 = Rain, 0 = No Rain)",
        "rain_threshold_mm": RAIN_THRESHOLD_MM,
        "location": "Nashik, Maharashtra, India",
        "data_source": "data/nashik_daily_weather_2016_2025.csv (Open-Meteo ERA5 reanalysis)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_names": FEATURE_COLUMNS,
        "preparation": prep_summary,
        "splits": {
            "train": summarize_split(train_df),
            "validation": summarize_split(val_df),
            "test": summarize_split(test_df),
        },
        "selection_criterion": "Highest validation (2024) F1-score, tie-broken by validation ROC-AUC. Test set (2025) was untouched until final evaluation.",
        "validation_candidates": candidate_results,
        "baseline_name": "Majority-Class Baseline (DummyClassifier: most_frequent, fit on 2016–2023)",
        "baseline_validation_metrics": baseline_val_metrics,
        "baseline_test_metrics": baseline_test_metrics,
        "validation_metrics": best_entry["validation_metrics"],
        "test_metrics": test_metrics,
        "intercept": round(float(clf.intercept_[0]), 4),
        "coefficients": coefficients,
        "limitations": (
            "Experimental baseline trained solely on Nashik's 2016–2023 ERA5 daily history. "
            "Demonstrates held-out 2025 historical inference only (not live tomorrow forecasts)."
        ),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = train_and_evaluate()
    print(f"Saved model:    {MODEL_PATH}")
    print(f"Saved metadata: {METADATA_PATH}")
    print(f"\nSelected model (via 2024 validation): {meta['model_name']}")
    print("Splits:")
    for split_name, info in meta["splits"].items():
        dist = info["class_distribution"]
        print(
            f"  {split_name.capitalize():10s}: {info['rows']:4d} rows | "
            f"target {info['target_date_min']} -> {info['target_date_max']} | "
            f"Rain={dist['rain_1']} ({dist['rain_pct']}%), No Rain={dist['no_rain_0']} ({dist['no_rain_pct']}%)"
        )
    print("\nValidation candidates (2024):")
    for c in meta["validation_candidates"]:
        m = c["validation_metrics"]
        print(
            f"  - {c['name']}: Acc={m['accuracy']:.4f}, Prec={m['precision']:.4f}, "
            f"Rec={m['recall']:.4f}, F1={m['f1_score']:.4f}, AUC={m['roc_auc']}"
        )
    print("\nBaseline test metrics (2025):")
    bm = meta["baseline_test_metrics"]
    print(
        f"  Acc={bm['accuracy']:.4f}, Prec={bm['precision']:.4f}, "
        f"Rec={bm['recall']:.4f}, F1={bm['f1_score']:.4f}, AUC={bm['roc_auc']}, CM={bm['confusion_matrix']}"
    )
    print("\nFinal held-out test metrics (2025):")
    tm = meta["test_metrics"]
    print(
        f"  Acc={tm['accuracy']:.4f}, Prec={tm['precision']:.4f}, "
        f"Rec={tm['recall']:.4f}, F1={tm['f1_score']:.4f}, AUC={tm['roc_auc']}, CM={tm['confusion_matrix']}"
    )
    print("\nTop standardized coefficients:")
    for item in meta["coefficients"]:
        print(f"  {item['feature']:28s}: {item['coefficient']:+.4f}")
