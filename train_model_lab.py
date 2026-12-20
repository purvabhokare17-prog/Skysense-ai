"""
SkySense AI - Stage 5: Machine Learning Model Comparison Lab
------------------------------------------------------------
Trains and evaluates RandomForestClassifier and GradientBoostingClassifier
on the EXACT same leak-free features, target definition (>= 1.0 mm next day),
and chronological splits (2016–2023 train, 2024 val, 2025 test) used in
Stage 4A, and compares them against:
  - Existing Stage 4A Logistic Regression (reloaded untouched)
  - Majority-Class Baseline (DummyClassifier: most_frequent, fit on train)
  - Persistence Baseline (today's rain >= 1 mm predicts tomorrow)

Model selection rules:
  - Fixed reproducible random seed (42) everywhere applicable.
  - All fitting & tuning happen strictly on Training (2016–2023) and
    Validation (2024) data only.
  - Primary selection metric: Validation (2024) F1-score
    (tie-broken by Validation ROC-AUC).
  - Test data (2025) is NEVER used for tuning or model selection.
  - Does NOT overwrite or replace models/nashik_rain_logreg.joblib.

Run from project root:
    .\\.venv\\Scripts\\python.exe train_model_lab.py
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
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_curve

from train_rain_model import (
    DECISION_THRESHOLD,
    FEATURE_COLUMNS,
    MODEL_PATH as LOGREG_MODEL_PATH,
    MODELS_DIR,
    RAIN_THRESHOLD_MM,
    compute_metrics,
    load_and_prepare_dataset,
    split_chronologically,
    summarize_split,
)

RANDOM_SEED = 42

RF_MODEL_PATH = MODELS_DIR / "nashik_rain_random_forest.joblib"
GB_MODEL_PATH = MODELS_DIR / "nashik_rain_gradient_boosting.joblib"
LAB_RESULTS_PATH = MODELS_DIR / "model_lab_results.json"


def _build_roc_payload(y_true: pd.Series, y_prob: np.ndarray) -> dict[str, Any]:
    """Computes clean ROC curve coordinates (fpr, tpr, auc) for Plotly."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = float(np.trapezoid(tpr, fpr))
    return {
        "fpr": [round(float(x), 5) for x in fpr],
        "tpr": [round(float(y), 5) for y in tpr],
        "auc": round(auc_val, 4),
    }


def _evaluate_prob_model(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Evaluates a probabilistic classifier on train, val, and test separately."""
    results: dict[str, Any] = {}
    for split_name, X_part, y_part in (
        ("train", X_train, y_train),
        ("validation", X_val, y_val),
        ("test", X_test, y_test),
    ):
        probs = model.predict_proba(X_part)[:, 1]
        preds = (probs >= DECISION_THRESHOLD).astype(int)
        results[f"{split_name}_metrics"] = compute_metrics(y_part, preds, probs)
        if split_name in {"validation", "test"}:
            results[f"{split_name}_roc"] = _build_roc_payload(y_part, probs)
    return results


def _evaluate_persistence_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluates rule-based persistence: tomorrow rains iff today rain_sum >= 1 mm."""
    results: dict[str, Any] = {}
    for split_name, part in (
        ("train", train_df),
        ("validation", val_df),
        ("test", test_df),
    ):
        preds = (part["rain_sum"] >= RAIN_THRESHOLD_MM).astype(int).to_numpy()
        y_true = part["target_rain_next_day"]
        results[f"{split_name}_metrics"] = compute_metrics(y_true, preds, y_prob=None)
    return results


def _tune_on_validation(
    family_name: str,
    candidates: list[tuple[dict[str, Any], Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[dict[str, Any], Any, list[dict[str, Any]]]:
    """
    Fits each candidate strictly on training data and selects the winner
    exclusively by Validation (2024) F1-score (tie-break by Validation ROC-AUC).
    Test data is never passed into this function.
    """
    log: list[dict[str, Any]] = []
    best_params: dict[str, Any] = {}
    best_model: Any = None
    best_key = (-1.0, -1.0)

    for params, estimator in candidates:
        estimator.fit(X_train, y_train)
        val_probs = estimator.predict_proba(X_val)[:, 1]
        val_preds = (val_probs >= DECISION_THRESHOLD).astype(int)
        val_metrics = compute_metrics(y_val, val_preds, val_probs)
        score_key = (val_metrics["f1_score"], val_metrics["roc_auc"] or 0.0)
        log.append(
            {
                "family": family_name,
                "params": params,
                "validation_metrics": val_metrics,
                "selected": False,
            }
        )
        if score_key > best_key:
            best_key = score_key
            best_params = params
            best_model = estimator

    # Mark the single selected candidate clearly in the validation tuning log
    for entry in log:
        if entry["params"] == best_params:
            entry["selected"] = True
            break

    return best_params, best_model, log


def run_model_lab() -> dict[str, Any]:
    """Runs the complete reproducible Stage 5 comparison lab."""
    if not LOGREG_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Existing Stage 4A model not found at {LOGREG_MODEL_PATH}. "
            "Run train_rain_model.py first."
        )

    # Reuse Stage 4A's exact dataset preparation & chronological splits
    supervised, prep_summary = load_and_prepare_dataset()
    train_df, val_df, test_df = split_chronologically(supervised)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["target_rain_next_day"]
    X_val = val_df[FEATURE_COLUMNS]
    y_val = val_df["target_rain_next_day"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["target_rain_next_day"]

    # 1. Reload original Stage 4A Logistic Regression (NEVER retrained or modified)
    logreg_pipe = joblib.load(LOGREG_MODEL_PATH)
    logreg_clf = logreg_pipe.named_steps["classifier"]
    logreg_eval = _evaluate_prob_model(
        logreg_pipe, X_train, y_train, X_val, y_val, X_test, y_test
    )
    logreg_importances = sorted(
        [
            {"feature": feat, "value": round(float(coef), 4)}
            for feat, coef in zip(FEATURE_COLUMNS, logreg_clf.coef_[0])
        ],
        key=lambda item: abs(item["value"]),
        reverse=True,
    )

    # 2. Majority-Class Baseline (fit strictly on training labels)
    majority_clf = DummyClassifier(strategy="most_frequent")
    majority_clf.fit(X_train, y_train)
    majority_eval = _evaluate_prob_model(
        majority_clf, X_train, y_train, X_val, y_val, X_test, y_test
    )

    # 3. Persistence Baseline (today's rain >= 1 mm -> tomorrow rain)
    persistence_eval = _evaluate_persistence_baseline(train_df, val_df, test_df)

    # 4. Random Forest Classifier — tune strictly on 2024 validation
    rf_candidates: list[tuple[dict[str, Any], Any]] = [
        (
            {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 5, "random_state": RANDOM_SEED},
            RandomForestClassifier(
                n_estimators=300, max_depth=6, min_samples_leaf=5, random_state=RANDOM_SEED, n_jobs=-1
            ),
        ),
        (
            {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 3, "random_state": RANDOM_SEED},
            RandomForestClassifier(
                n_estimators=300, max_depth=10, min_samples_leaf=3, random_state=RANDOM_SEED, n_jobs=-1
            ),
        ),
        (
            {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2, "random_state": RANDOM_SEED},
            RandomForestClassifier(
                n_estimators=300, max_depth=None, min_samples_leaf=2, random_state=RANDOM_SEED, n_jobs=-1
            ),
        ),
        (
            {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 4, "class_weight": "balanced", "random_state": RANDOM_SEED},
            RandomForestClassifier(
                n_estimators=300, max_depth=8, min_samples_leaf=4, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1
            ),
        ),
    ]
    rf_params, rf_model, rf_tuning_log = _tune_on_validation(
        "Random Forest", rf_candidates, X_train, y_train, X_val, y_val
    )
    rf_eval = _evaluate_prob_model(rf_model, X_train, y_train, X_val, y_val, X_test, y_test)
    rf_importances = sorted(
        [
            {"feature": feat, "value": round(float(imp), 4)}
            for feat, imp in zip(FEATURE_COLUMNS, rf_model.feature_importances_)
        ],
        key=lambda item: item["value"],
        reverse=True,
    )

    # 5. Gradient Boosting Classifier — tune strictly on 2024 validation
    gb_candidates: list[tuple[dict[str, Any], Any]] = [
        (
            {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 2, "subsample": 0.85, "random_state": RANDOM_SEED},
            GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.05, max_depth=2, subsample=0.85, random_state=RANDOM_SEED
            ),
        ),
        (
            {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.85, "random_state": RANDOM_SEED},
            GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.05, max_depth=3, subsample=0.85, random_state=RANDOM_SEED
            ),
        ),
        (
            {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3, "random_state": RANDOM_SEED},
            GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.1, max_depth=3, random_state=RANDOM_SEED
            ),
        ),
        (
            {"n_estimators": 200, "learning_rate": 0.03, "max_depth": 3, "subsample": 0.8, "random_state": RANDOM_SEED},
            GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.03, max_depth=3, subsample=0.8, random_state=RANDOM_SEED
            ),
        ),
    ]
    gb_params, gb_model, gb_tuning_log = _tune_on_validation(
        "Gradient Boosting", gb_candidates, X_train, y_train, X_val, y_val
    )
    gb_eval = _evaluate_prob_model(gb_model, X_train, y_train, X_val, y_val, X_test, y_test)
    gb_importances = sorted(
        [
            {"feature": feat, "value": round(float(imp), 4)}
            for feat, imp in zip(FEATURE_COLUMNS, gb_model.feature_importances_)
        ],
        key=lambda item: item["value"],
        reverse=True,
    )

    # Save newly trained Random Forest and Gradient Boosting models ONLY
    # (never overwrite nashik_rain_logreg.joblib!)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_model, RF_MODEL_PATH)
    joblib.dump(gb_model, GB_MODEL_PATH)

    models_summary: list[dict[str, Any]] = [
        {
            "key": "majority_baseline",
            "name": "Majority-Class Baseline",
            "short_name": "Majority",
            "kind": "baseline",
            "model_file": None,
            "hyperparameters": {"strategy": "most_frequent"},
            "importance_type": None,
            "feature_importances": [],
            "description": "Always predicts the most common training class (No Rain).",
            **majority_eval,
        },
        {
            "key": "persistence_baseline",
            "name": "Persistence Baseline",
            "short_name": "Persistence",
            "kind": "baseline",
            "model_file": None,
            "hyperparameters": {"rule": "rain_sum_today >= 1.0 mm"},
            "importance_type": None,
            "feature_importances": [],
            "description": "Predicts tomorrow will have the same rain/no-rain status as today.",
            **persistence_eval,
        },
        {
            "key": "logistic_regression",
            "name": "Logistic Regression",
            "short_name": "LogReg",
            "kind": "ml_model",
            "model_file": LOGREG_MODEL_PATH.name,
            "is_live_model": True,
            "hyperparameters": {"scaler": "StandardScaler", "class_weight": None, "max_iter": 1000, "random_state": RANDOM_SEED},
            "importance_type": "Standardized linear coefficient (signed: + pushes toward rain, − pushes toward dry)",
            "feature_importances": logreg_importances,
            "description": "Existing Stage 4A linear model (kept as the active Stage 4B live outlook model).",
            **logreg_eval,
        },
        {
            "key": "random_forest",
            "name": "Random Forest",
            "short_name": "Random Forest",
            "kind": "ml_model",
            "model_file": RF_MODEL_PATH.name,
            "is_live_model": False,
            "hyperparameters": rf_params,
            "importance_type": "Gini impurity importance (unsigned, sums to 1.0)",
            "feature_importances": rf_importances,
            "description": "Ensemble of independent decision trees voting together on rain probability.",
            **rf_eval,
        },
        {
            "key": "gradient_boosting",
            "name": "Gradient Boosting",
            "short_name": "Grad Boosting",
            "kind": "ml_model",
            "model_file": GB_MODEL_PATH.name,
            "is_live_model": False,
            "hyperparameters": gb_params,
            "importance_type": "Gini impurity importance (unsigned, sums to 1.0)",
            "feature_importances": gb_importances,
            "description": "Sequential shallow decision trees where each tree corrects errors from earlier trees.",
            **gb_eval,
        },
    ]

    # Pick the best ML model strictly by VALIDATION (2024) F1-score
    ml_models = [m for m in models_summary if m["kind"] == "ml_model"]
    best_val_model = max(
        ml_models,
        key=lambda m: (
            m["validation_metrics"]["f1_score"],
            m["validation_metrics"]["roc_auc"] or 0.0,
        ),
    )

    lab_results: dict[str, Any] = {
        "stage": "Stage 5 — Machine Learning Model Comparison Lab",
        "location": "Nashik, Maharashtra, India",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_seed": RANDOM_SEED,
        "decision_threshold": DECISION_THRESHOLD,
        "rain_threshold_mm": RAIN_THRESHOLD_MM,
        "primary_selection_metric": "Validation (2024) F1-score (tie-break: Validation ROC-AUC)",
        "best_validation_model_key": best_val_model["key"],
        "best_validation_model_name": best_val_model["name"],
        "best_validation_f1": best_val_model["validation_metrics"]["f1_score"],
        "active_live_model_key": "logistic_regression",
        "active_live_model_note": (
            "Stage 4B live outlook continues using the original Logistic Regression "
            "model (models/nashik_rain_logreg.joblib). It was NOT automatically replaced."
        ),
        "feature_names": FEATURE_COLUMNS,
        "preparation": prep_summary,
        "splits": {
            "train": summarize_split(train_df),
            "validation": summarize_split(val_df),
            "test": summarize_split(test_df),
        },
        "models": models_summary,
        "tuning_log": {
            "random_forest": rf_tuning_log,
            "gradient_boosting": gb_tuning_log,
        },
    }

    LAB_RESULTS_PATH.write_text(
        json.dumps(lab_results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return lab_results


if __name__ == "__main__":
    results = run_model_lab()
    print(f"Saved: {RF_MODEL_PATH}")
    print(f"Saved: {GB_MODEL_PATH}")
    print(f"Saved: {LAB_RESULTS_PATH}")
    print(
        f"\nBest model by Validation (2024) F1-score: "
        f"{results['best_validation_model_name']} (F1={results['best_validation_f1']:.4f})"
    )
    print(f"Live Stage 4B model unchanged: {results['active_live_model_key']}")

    for split in ("train", "validation", "test"):
        print(f"\n=== {split.upper()} METRICS ===")
        for m in results["models"]:
            s = m[f"{split}_metrics"]
            auc_s = f"{s['roc_auc']:.4f}" if s["roc_auc"] is not None else "   N/A"
            print(
                f"  {m['name']:24s} | Acc={s['accuracy']:.4f} | Prec={s['precision']:.4f} | "
                f"Rec={s['recall']:.4f} | F1={s['f1_score']:.4f} | AUC={auc_s} | CM={s['confusion_matrix']}"
            )
    print("\n=== VALIDATION TUNING LOG ===")
    for fam in ("random_forest", "gradient_boosting"):
        print(f"\n{fam}:")
        for c in results["tuning_log"][fam]:
            vm = c["validation_metrics"]
            mark = " [SELECTED]" if c["selected"] else ""
            print(
                f"  {c['params']} -> Val F1={vm['f1_score']:.4f}, AUC={vm['roc_auc']:.4f}, Acc={vm['accuracy']:.4f}{mark}"
            )
