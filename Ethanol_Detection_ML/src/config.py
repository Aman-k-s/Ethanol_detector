"""Shared configuration, paths, and feature schema for Ethanol Blend Detection ML."""

from pathlib import Path

# Project root: Ethanol_Detection_ML/
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "experimental_data.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
GRAPHS_DIR = OUTPUTS_DIR / "graphs"

MODEL_PATH = MODELS_DIR / "best_model.pkl"
REGRESSION_MODEL_PATH = MODELS_DIR / "best_regressor.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVALUATION_RESULTS_PATH = OUTPUTS_DIR / "evaluation_results.json"
MODEL_COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.csv"
REGRESSION_COMPARISON_PATH = OUTPUTS_DIR / "regression_comparison.csv"
EDA_SUMMARY_PATH = OUTPUTS_DIR / "eda_summary.json"
GROUP_STATS_PATH = OUTPUTS_DIR / "group_wise_stats.csv"

RANDOM_STATE = 42

# Ordered target classes (E0 through E20)
BLEND_CLASSES = [f"E{i}" for i in range(21)]
TARGET_COL = "Blend_Label"
ETHANOL_PCT_COL = "Reference_Ethanol_Percentage"
INCLUDED_COL = "Included_In_Statistics"
DATA_TYPE_COL = "Data_Type"

# The four physical input parameters collected by the hardware/UI
UI_INPUT_FEATURES = [
    "Apparent_pH_Simulated",
    "MQ3_Normalized_Response_Index",
    "Relative_Humidity_Percentage",
    "Temperature_C",
]

# Features with actual non-zero variance in Expanded_Dataset
VARYING_SENSOR_FEATURES = [
    "MQ3_Normalized_Response_Index",
    "Apparent_pH_Simulated",
]

# Features that are constant in Expanded_Dataset (zero variance)
CONSTANT_ENV_FEATURES = {
    "Temperature_C": 25.0,
    "Relative_Humidity_Percentage": 50.0,
}

# Columns that must NEVER enter model training (IDs, leakage, metadata)
EXCLUDED_LEAKAGE_AND_META_COLS = [
    "Record_ID",
    "Reference_Ethanol_Percentage",
    "Preparation_Batch_ID",
    "Repeat_Number",
    "Data_Type",
    "Included_In_Statistics",
    "Notes",
    "Unnamed: 12",
    "Legend",
]

# Clean observed sensor ranges (excluding SIM-01 outlier)
OBSERVED_RANGES = {
    "MQ3_Normalized_Response_Index": {"min": 0.063, "max": 0.278, "unit": "Normalized Index (unitless)"},
    "Apparent_pH_Simulated": {"min": 5.54, "max": 8.50, "unit": "pH (simulated/apparent)"},
    "Temperature_C": {"min": 25.0, "max": 25.0, "unit": "°C (constant in dataset)"},
    "Relative_Humidity_Percentage": {"min": 50.0, "max": 50.0, "unit": "% (constant in dataset)"},
}

FEATURE_MAPPING_TABLE = [
    {
        "Column": "Apparent_pH_Simulated",
        "Role": "Input Feature (Varying)",
        "Type": "Numerical (float)",
        "Unit": "pH (apparent/simulated)",
        "Notes": "Clean range 5.54-8.50; SIM-01 outlier=0.0688",
    },
    {
        "Column": "MQ3_Normalized_Response_Index",
        "Role": "Input Feature (Varying)",
        "Type": "Numerical (float)",
        "Unit": "Normalized Index (unitless)",
        "Notes": "Clean range 0.063-0.278; SIM-01 outlier=27.600",
    },
    {
        "Column": "Temperature_C",
        "Role": "Input Feature (Constant)",
        "Type": "Numerical (int/float)",
        "Unit": "°C",
        "Notes": "Constant 25°C across all 1,000 rows (zero variance)",
    },
    {
        "Column": "Relative_Humidity_Percentage",
        "Role": "Input Feature (Constant)",
        "Type": "Numerical (int/float)",
        "Unit": "%",
        "Notes": "Constant 50% across all 1,000 rows (zero variance)",
    },
    {
        "Column": "Blend_Label",
        "Role": "Target (Classification)",
        "Type": "Categorical (21 classes)",
        "Unit": "E0 to E20",
        "Notes": "Primary classification target",
    },
    {
        "Column": "Reference_Ethanol_Percentage",
        "Role": "Target (Regression) / Leakage if input",
        "Type": "Numerical (int)",
        "Unit": "% v/v (0-20)",
        "Notes": "1:1 exact mirror of Blend_Label; excluded from X",
    },
    {
        "Column": "Preparation_Batch_ID",
        "Role": "Excluded (Leakage)",
        "Type": "Categorical",
        "Unit": "ID",
        "Notes": "Directly encodes Blend_Label (e.g., E0-B1, SYN-E3)",
    },
    {
        "Column": "Repeat_Number",
        "Role": "Excluded (Index)",
        "Type": "Numerical (int)",
        "Unit": "Index (1-48)",
        "Notes": "Measurement sequence within each blend",
    },
    {
        "Column": "Data_Type",
        "Role": "Excluded (Provenance)",
        "Type": "Categorical",
        "Unit": "Experimental / Synthetic",
        "Notes": "25 Experimental (E0,E5,E10,E15,E20), 975 Synthetic",
    },
    {
        "Column": "Included_In_Statistics",
        "Role": "Quality Filter Flag",
        "Type": "Categorical",
        "Unit": "Yes / No",
        "Notes": "No for SIM-01 outlier; Yes for remaining 999 rows",
    },
]
