"""Data cleaning, validation, and Scikit-learn preprocessing pipelines."""

from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import (
    BLEND_CLASSES,
    CONSTANT_ENV_FEATURES,
    DATASET_PATH,
    INCLUDED_COL,
    OBSERVED_RANGES,
    TARGET_COL,
    UI_INPUT_FEATURES,
    VARYING_SENSOR_FEATURES,
)


def engineer_sensor_features(X: np.ndarray) -> np.ndarray:
    """Create domain-safe non-linear features from [MQ3_Normalized_Response_Index, Apparent_pH_Simulated]."""
    X_arr = np.asarray(X, dtype=float)
    mq3 = X_arr[:, 0]
    ph = X_arr[:, 1]
    safe_ph = np.where(np.abs(ph) < 1e-6, 1e-6, ph)
    interaction = mq3 * ph
    ratio = mq3 / safe_ph
    mq3_sq = mq3 ** 2
    ph_sq = ph ** 2
    return np.column_stack([mq3, ph, interaction, ratio, mq3_sq, ph_sq])


ENGINEERED_FEATURE_NAMES = [
    "MQ3_Normalized_Response_Index",
    "Apparent_pH_Simulated",
    "MQ3_x_pH",
    "MQ3_div_pH",
    "MQ3_Squared",
    "pH_Squared",
]


def load_raw_dataset() -> pd.DataFrame:
    """Load experimental_data.csv untouched."""
    return pd.read_csv(DATASET_PATH)


def load_clean_dataset() -> pd.DataFrame:
    """Load dataset excluding rows flagged Included_In_Statistics == 'No' (SIM-01 outlier)."""
    df = load_raw_dataset()
    clean_df = df[df[INCLUDED_COL] == "Yes"].copy()
    clean_df[TARGET_COL] = pd.Categorical(clean_df[TARGET_COL], categories=BLEND_CLASSES, ordered=True)
    return clean_df


def build_preprocessor(scale_features: bool = True, use_engineered: bool = False) -> ColumnTransformer:
    """
    Build a Scikit-learn ColumnTransformer that accepts all 4 UI_INPUT_FEATURES,
    drops zero-variance environment constants (Temperature_C, Relative_Humidity_Percentage),
    and imputes/transforms/scales the 2 varying sensor features without test leakage.
    """
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if use_engineered:
        steps.append(("engineer", FunctionTransformer(engineer_sensor_features, validate=False)))
    if scale_features:
        steps.append(("scaler", StandardScaler()))

    sensor_pipeline = Pipeline(steps=steps)

    preprocessor = ColumnTransformer(
        transformers=[
            ("sensors", sensor_pipeline, VARYING_SENSOR_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def validate_sensor_inputs(inputs: dict[str, float]) -> tuple[bool, list[str], list[str]]:
    """
    Validate a single observation dict containing UI_INPUT_FEATURES.
    Returns (is_valid, errors, domain_warnings).
    """
    errors: list[str] = []
    warnings: list[str] = []

    for col in UI_INPUT_FEATURES:
        if col not in inputs:
            errors.append(f"Missing required input parameter: {col}")
            continue
        val = inputs[col]
        if val is None or not np.isfinite(float(val)):
            errors.append(f"Invalid non-finite value for {col}.")

    if errors:
        return False, errors, warnings

    mq3 = float(inputs["MQ3_Normalized_Response_Index"])
    ph = float(inputs["Apparent_pH_Simulated"])
    temp = float(inputs["Temperature_C"])
    rh = float(inputs["Relative_Humidity_Percentage"])

    if mq3 < 0:
        errors.append("MQ-3 Normalized Response Index cannot be negative.")
    if not (0.0 <= ph <= 14.0):
        errors.append("Apparent pH must be within the physical pH scale [0.0, 14.0].")
    if not (0.0 <= rh <= 100.0):
        errors.append("Relative Humidity (%) must be between 0% and 100%.")
    if not (-20.0 <= temp <= 80.0):
        errors.append("Temperature (°C) must be within realistic sensor operating bounds [-20°C, 80°C].")

    if errors:
        return False, errors, warnings

    # Domain-range warnings (outside clean training observations)
    mq3_bounds = OBSERVED_RANGES["MQ3_Normalized_Response_Index"]
    if not (mq3_bounds["min"] <= mq3 <= mq3_bounds["max"]):
        warnings.append(
            f"MQ-3 reading ({mq3:.3f}) is outside the clean training range "
            f"[{mq3_bounds['min']}, {mq3_bounds['max']}]. Prediction is extrapolated."
        )

    ph_bounds = OBSERVED_RANGES["Apparent_pH_Simulated"]
    if not (ph_bounds["min"] <= ph <= ph_bounds["max"]):
        warnings.append(
            f"Apparent pH ({ph:.2f}) is outside the clean training range "
            f"[{ph_bounds['min']}, {ph_bounds['max']}]. Prediction is extrapolated."
        )

    if abs(temp - CONSTANT_ENV_FEATURES["Temperature_C"]) > 1e-6:
        warnings.append(
            f"Temperature ({temp:.1f}°C) differs from the training condition "
            f"({CONSTANT_ENV_FEATURES['Temperature_C']:.0f}°C constant across all 1,000 rows). "
            "The model could not learn temperature compensation from this dataset."
        )

    if abs(rh - CONSTANT_ENV_FEATURES["Relative_Humidity_Percentage"]) > 1e-6:
        warnings.append(
            f"Relative Humidity ({rh:.1f}%) differs from the training condition "
            f"({CONSTANT_ENV_FEATURES['Relative_Humidity_Percentage']:.0f}% constant across all 1,000 rows). "
            "The model could not learn humidity compensation from this dataset."
        )

    return True, errors, warnings
