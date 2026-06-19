"""
Yogyank Entitlement Score - Safer Baseline Training Script (v0.1)

Baseline for review, not production deployment.
Trains a regression model on point-in-time features and applies business
policy as a separate, auditable post-processing step.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RANDOM_STATE = 42
DATA_PATH = Path("farmer_scoring_sample_yogyank_round1.csv")
ARTIFACTS_DIR = Path("artifacts")
PIPELINE_PATH = ARTIFACTS_DIR / "yogyank_pipeline.pkl"

# Temporal holdout: score 2024 applications using a model trained on 2022-2023.
HOLDOUT_YEAR = 2024

# Documented business rule from the draft script; kept outside the ML model.
PM_KISAN_PENALTY = 150.0

# Features assumed available at or before the application/scoring date.
# See README.md for timing assumptions per column.
MODEL_FEATURES = [
    "district",
    "land_area_acres",
    "crop_type",
    "historical_repayment_score",
    "irrigation_type",
    "land_ownership",
    "soil_type",
    "sales_channel",
    "annual_income_inr",
    "liability_ratio_pct",
    "rainfall_deviation_pct",
    "ndvi_score",
]

# Explicitly excluded from modeling features.
EXCLUDED_COLUMNS = {
    "farmer_id",  # identifier
    "application_year",  # used for temporal validation only
    "pm_kisan_status",  # policy input, not model feature
    "defaulted_in_next_12_months",  # future outcome (leakage)
    "target_entitlement_score",  # label
}

NUMERIC_FEATURES = [
    "land_area_acres",
    "historical_repayment_score",
    "annual_income_inr",
    "liability_ratio_pct",
    "rainfall_deviation_pct",
    "ndvi_score",
]

CATEGORICAL_FEATURES = [
    "district",
    "crop_type",
    "irrigation_type",
    "land_ownership",
    "soil_type",
    "sales_channel",
]

# Stable reason codes for audit trails (not SHAP-based in this baseline).
REASON_THRESHOLDS = {
    "historical_repayment_score": ("low", 45.0, "REPAYMENT_HISTORY_WEAK"),
    "liability_ratio_pct": ("high", 30.0, "DEBT_BURDEN_HIGH"),
    "land_area_acres": ("low", 3.0, "LAND_AREA_SMALL"),
    "annual_income_inr": ("low", 150_000.0, "INCOME_LOW"),
}

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load farmer scoring dataset."""
    df = pd.read_csv(path)
    logger.info("Loaded %d rows, %d columns from %s", len(df), len(df.columns), path)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Fail fast if required columns are missing."""
    required = set(MODEL_FEATURES) | EXCLUDED_COLUMNS
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    leaked = set(MODEL_FEATURES) & {"defaulted_in_next_12_months"}
    if leaked:
        raise ValueError(f"Leakage columns must not be model features: {leaked}")


def temporal_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split by application_year to approximate future scoring.

    Training on earlier years and evaluating on the latest year reduces
    optimism from random row splits that mix past and future applications.
    """
    train_df = df[df["application_year"] < HOLDOUT_YEAR].copy()
    holdout_df = df[df["application_year"] == HOLDOUT_YEAR].copy()

    if train_df.empty or holdout_df.empty:
        raise ValueError(
            f"Temporal split failed: train={len(train_df)}, holdout={len(holdout_df)}"
        )

    logger.info(
        "Temporal split: train years %s (%d rows), holdout year %d (%d rows)",
        sorted(train_df["application_year"].unique()),
        len(train_df),
        HOLDOUT_YEAR,
        len(holdout_df),
    )
    return train_df, holdout_df


def build_pipeline() -> Pipeline:
    """Preprocessing + model. All fitting happens on training data only."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    model = XGBRegressor(
        n_estimators=80,
        max_depth=4,
        learning_rate=0.08,
        random_state=RANDOM_STATE,
        n_jobs=1,
        tree_method="hist",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def apply_pm_kisan_policy(
    base_scores: np.ndarray, pm_kisan_status: pd.Series
) -> np.ndarray:
    """
    Deterministic policy layer separate from the ML model.

    pm_kisan_status is not a model input so the penalty is explicit and auditable.
    """
    adjusted = base_scores.copy()
    no_mask = pm_kisan_status.eq("No").to_numpy()
    adjusted[no_mask] -= PM_KISAN_PENALTY
    return adjusted


def compute_reason_codes(row: pd.Series, base_score: float, final_score: float) -> list[str]:
    """Generate stable, human-readable reason codes for one scored farmer."""
    codes: list[str] = []

    if row.get("pm_kisan_status") == "No":
        codes.append("POLICY_PM_KISAN_PENALTY")

    for feature, (direction, threshold, code) in REASON_THRESHOLDS.items():
        value = row.get(feature)
        if pd.isna(value):
            continue
        if direction == "low" and value < threshold:
            codes.append(code)
        elif direction == "high" and value > threshold:
            codes.append(code)

    if final_score < 600:
        codes.append("SCORE_BAND_LOW")
    elif final_score >= 900:
        codes.append("SCORE_BAND_HIGH")

    # Deduplicate while preserving order.
    return list(dict.fromkeys(codes))


def evaluate_split(
    y_true: np.ndarray, y_pred: np.ndarray, split_name: str
) -> dict[str, float]:
    """Regression metrics for one evaluation split."""
    metrics = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "n": int(len(y_true)),
    }
    logger.info(
        "%s metrics — MAE: %.2f, RMSE: %.2f, R²: %.4f (n=%d)",
        split_name,
        metrics["mae"],
        metrics["rmse"],
        metrics["r2"],
        metrics["n"],
    )
    return metrics


def extract_feature_names(pipeline: Pipeline) -> list[str]:
    """Resolved feature names after preprocessing."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    return list(preprocessor.get_feature_names_out())


def save_artifacts(
    pipeline: Pipeline,
    feature_schema: dict[str, Any],
    metadata: dict[str, Any],
    validation_summary: dict[str, Any],
    sample_reason_codes: list[dict[str, Any]],
) -> None:
    """Persist model pipeline and audit artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, PIPELINE_PATH)

    with open(ARTIFACTS_DIR / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump(feature_schema, f, indent=2)

    with open(ARTIFACTS_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(ARTIFACTS_DIR / "validation_summary.json", "w", encoding="utf-8") as f:
        json.dump(validation_summary, f, indent=2)

    with open(ARTIFACTS_DIR / "sample_reason_codes.json", "w", encoding="utf-8") as f:
        json.dump(sample_reason_codes, f, indent=2)

    logger.info("Artifacts written to %s", ARTIFACTS_DIR.resolve())


def train_and_validate() -> dict[str, Any]:
    """End-to-end training with temporal validation and artifact export."""
    df = load_data()
    validate_schema(df)

    train_df, holdout_df = temporal_split(df)

    X_train = train_df[MODEL_FEATURES]
    y_train = train_df["target_entitlement_score"].to_numpy()
    X_holdout = holdout_df[MODEL_FEATURES]
    y_holdout = holdout_df["target_entitlement_score"].to_numpy()

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    train_base = pipeline.predict(X_train)
    holdout_base = pipeline.predict(X_holdout)

    train_final = apply_pm_kisan_policy(train_base, train_df["pm_kisan_status"])
    holdout_final = apply_pm_kisan_policy(holdout_base, holdout_df["pm_kisan_status"])

    train_metrics = evaluate_split(y_train, train_final, "Train (2022-2023, policy-adjusted)")
    holdout_metrics = evaluate_split(
        y_holdout, holdout_final, f"Holdout ({HOLDOUT_YEAR}, policy-adjusted)"
    )

    feature_schema = {
        "model_features": MODEL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "excluded_columns": sorted(EXCLUDED_COLUMNS),
        "policy_inputs": ["pm_kisan_status"],
        "label": "target_entitlement_score",
        "preprocessed_feature_names": extract_feature_names(pipeline),
        "missing_value_strategy": {
            "numeric": "median (fit on train only)",
            "categorical": "most_frequent (fit on train only)",
        },
    }

    metadata = {
        "engine": "Yogyank",
        "artifact_version": "0.1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "model_type": "XGBRegressor",
        "validation_strategy": f"temporal_holdout_year_{HOLDOUT_YEAR}",
        "policy_rules": {
            "pm_kisan_no_penalty": PM_KISAN_PENALTY,
        },
        "data_path": str(DATA_PATH),
        "train_rows": len(train_df),
        "holdout_rows": len(holdout_df),
    }

    validation_summary = {
        "approach": (
            "Train on application_year < 2024; evaluate on 2024 only. "
            "Simulates scoring new-season applications with a model fit on prior seasons."
        ),
        "limitations": [
            "Single temporal fold; no cross-year backtesting.",
            "District/crop distribution may shift across years.",
            "Target is a synthetic legacy score; calibration to business outcomes not verified.",
            "PM Kisan penalty magnitude (-150) is inherited from draft script, not validated.",
        ],
        "metrics": {
            "train": train_metrics,
            "holdout": holdout_metrics,
        },
    }

    sample_reason_codes = []
    for idx in holdout_df.head(5).index:
        row = holdout_df.loc[idx]
        base = float(holdout_base[holdout_df.index.get_loc(idx)])
        final = float(holdout_final[holdout_df.index.get_loc(idx)])
        sample_reason_codes.append(
            {
                "farmer_id": row["farmer_id"],
                "application_year": int(row["application_year"]),
                "base_model_score": round(base, 2),
                "final_entitlement_score": round(final, 2),
                "reason_codes": compute_reason_codes(row, base, final),
            }
        )

    save_artifacts(
        pipeline=pipeline,
        feature_schema=feature_schema,
        metadata=metadata,
        validation_summary=validation_summary,
        sample_reason_codes=sample_reason_codes,
    )

    return validation_summary


if __name__ == "__main__":
    summary = train_and_validate()
    print("\n--- Validation summary (holdout) ---")
    holdout = summary["metrics"]["holdout"]
    print(f"MAE:  {holdout['mae']:.2f}")
    print(f"RMSE: {holdout['rmse']:.2f}")
    print(f"R²:   {holdout['r2']:.4f}")
