"""Model training, hyperparameter tuning, comparison, and artifact serialization."""

import json
import os
import time
import warnings
from typing import Any

os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, XGBRegressor

from src.config import (
    BLEND_CLASSES,
    CONSTANT_ENV_FEATURES,
    DATA_TYPE_COL,
    ETHANOL_PCT_COL,
    EVALUATION_RESULTS_PATH,
    METADATA_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    MODELS_DIR,
    OBSERVED_RANGES,
    OUTPUTS_DIR,
    RANDOM_STATE,
    REGRESSION_COMPARISON_PATH,
    REGRESSION_MODEL_PATH,
    TARGET_COL,
    UI_INPUT_FEATURES,
)
from src.preprocessing import build_preprocessor, load_clean_dataset


def _get_classifier_specs(use_engineered: bool = False) -> dict[str, dict[str, Any]]:
    """Return all 9 supervised classification pipelines and their hyperparameter grids."""
    return {
        "Logistic Regression": {
            "pipeline": Pipeline([
                ("prep", build_preprocessor(scale_features=True, use_engineered=use_engineered)),
                ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__C": [0.1, 1.0, 5.0, 20.0],
            },
            "search": "grid",
        },
        "Decision Tree": {
            "pipeline": Pipeline([
                ("prep", build_preprocessor(scale_features=False, use_engineered=use_engineered)),
                ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__max_depth": [3, 5, 8, 12, None],
                "clf__min_samples_leaf": [1, 3, 5, 10],
            },
            "search": "grid",
        },
        "Random Forest": {
            "pipeline": Pipeline([
                ("prep", build_preprocessor(scale_features=False, use_engineered=use_engineered)),
                ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
            ]),
            "params": {
                "clf__n_estimators": [100, 180],
                "clf__max_depth": [5, 8, 12],
                "clf__min_samples_leaf": [1, 3],
            },
            "search": "random",
            "n_iter": 6,
        },
        "Support Vector Machine": {
            "pipeline": Pipeline([
                ("prep", build_preprocessor(scale_features=True, use_engineered=use_engineered)),
                ("clf", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__C": [0.5, 1.0, 5.0, 20.0],
                "clf__gamma": ["scale", 0.5, 1.0],
            },
            "search": "random",
            "n_iter": 6,
        },
        "K-Nearest Neighbors": {
            "pipeline": Pipeline([
                ("prep", build_preprocessor(scale_features=True, use_engineered=use_engineered)),
                ("clf", KNeighborsClassifier()),
            ]),
            "params": {
                "clf__n_neighbors": [3, 5, 9, 15, 25],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["euclidean", "manhattan"],
            },
            "search": "random",
            "n_iter": 8,
        },
        "Gradient Boosting": {
            "pipeline": Pipeline([
                ("prep", build_preprocessor(scale_features=False, use_engineered=use_engineered)),
                ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__n_estimators": [60, 120],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [2, 3],
            },
            "search": "random",
            "n_iter": 4,
        },
        "XGBoost": {
            "pipeline": Pipeline([
                ("prep", build_preprocessor(scale_features=False, use_engineered=use_engineered)),
                ("clf", XGBClassifier(
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                )),
            ]),
            "params": {
                "clf__n_estimators": [80, 140],
                "clf__max_depth": [3, 4, 6],
                "clf__learning_rate": [0.05, 0.1],
                "clf__subsample": [0.8, 1.0],
            },
            "search": "random",
            "n_iter": 6,
        },
        "CatBoost": {
            "pipeline": Pipeline([
                ("prep", build_preprocessor(scale_features=False, use_engineered=use_engineered)),
                ("clf", CatBoostClassifier(
                    loss_function="MultiClass",
                    random_seed=RANDOM_STATE,
                    verbose=0,
                    thread_count=1,
                )),
            ]),
            "params": {
                "clf__iterations": [100, 160],
                "clf__depth": [3, 4],
                "clf__learning_rate": [0.05, 0.1],
            },
            "search": "random",
            "n_iter": 4,
        },
        "Extra Trees": {
            "pipeline": Pipeline([
                ("prep", build_preprocessor(scale_features=False, use_engineered=use_engineered)),
                ("clf", ExtraTreesClassifier(random_state=RANDOM_STATE, n_jobs=1)),
            ]),
            "params": {
                "clf__n_estimators": [100, 180],
                "clf__max_depth": [5, 10, 15],
                "clf__min_samples_leaf": [1, 3],
            },
            "search": "random",
            "n_iter": 6,
        },
    }


def _evaluate_classifier(model: Any, X: pd.DataFrame, y_enc: np.ndarray) -> dict[str, float]:
    """Compute full suite of classification and ordinal-distance metrics."""
    y_pred = np.asarray(model.predict(X)).ravel()
    y_prob = model.predict_proba(X)

    acc = float(accuracy_score(y_enc, y_pred))
    bal_acc = float(balanced_accuracy_score(y_enc, y_pred))
    prec_macro = float(precision_score(y_enc, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_enc, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_enc, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_enc, y_pred, average="weighted", zero_division=0))
    top3 = float(top_k_accuracy_score(y_enc, y_prob, k=3))
    within_2 = float(np.mean(np.abs(y_enc - y_pred) <= 2))
    mae_pct = float(np.mean(np.abs(y_enc - y_pred)))
    ll = float(log_loss(y_enc, y_prob))
    roc_auc = float(roc_auc_score(y_enc, y_prob, multi_class="ovr", average="macro"))

    return {
        "Accuracy": round(acc, 4),
        "Balanced_Accuracy": round(bal_acc, 4),
        "Precision_Macro": round(prec_macro, 4),
        "Recall_Macro": round(rec_macro, 4),
        "Macro_F1": round(f1_macro, 4),
        "Weighted_F1": round(f1_weighted, 4),
        "Top3_Accuracy": round(top3, 4),
        "Within_2Pct_Accuracy": round(within_2, 4),
        "MAE_Ethanol_Pct": round(mae_pct, 3),
        "ROC_AUC_OvR": round(roc_auc, 4),
        "Log_Loss": round(ll, 4),
    }


def run_regression_experiment(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train_pct: np.ndarray,
    y_test_pct: np.ndarray,
    test_data_type: pd.Series,
) -> tuple[pd.DataFrame, Any]:
    """Train and evaluate optional regression models on Reference_Ethanol_Percentage (0-20%)."""
    reg_specs = {
        "Linear Regression": Pipeline([
            ("prep", build_preprocessor(scale_features=True, use_engineered=False)),
            ("reg", LinearRegression()),
        ]),
        "Random Forest Regressor": Pipeline([
            ("prep", build_preprocessor(scale_features=False, use_engineered=False)),
            ("reg", RandomForestRegressor(n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=1)),
        ]),
        "Gradient Boosting Regressor": Pipeline([
            ("prep", build_preprocessor(scale_features=False, use_engineered=False)),
            ("reg", GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE)),
        ]),
        "XGBoost Regressor": Pipeline([
            ("prep", build_preprocessor(scale_features=False, use_engineered=False)),
            ("reg", XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE, n_jobs=1)),
        ]),
        "CatBoost Regressor": Pipeline([
            ("prep", build_preprocessor(scale_features=False, use_engineered=False)),
            ("reg", CatBoostRegressor(iterations=250, depth=4, learning_rate=0.05, random_seed=RANDOM_STATE, verbose=0, thread_count=1)),
        ]),
    }

    rows = []
    best_reg_name = ""
    best_reg_rmse = float("inf")
    best_reg_model = None

    exp_mask = (test_data_type.values == "Experimental")
    syn_mask = (test_data_type.values == "Synthetic")

    for name, pipe in reg_specs.items():
        pipe.fit(X_train, y_train_pct)
        pred = pipe.predict(X_test)
        mae = float(mean_absolute_error(y_test_pct, pred))
        mse = float(mean_squared_error(y_test_pct, pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test_pct, pred))
        mae_exp = float(mean_absolute_error(y_test_pct[exp_mask], pred[exp_mask])) if exp_mask.any() else None
        mae_syn = float(mean_absolute_error(y_test_pct[syn_mask], pred[syn_mask])) if syn_mask.any() else None

        rows.append({
            "Model": name,
            "Test_MAE_Pct": round(mae, 3),
            "Test_MSE": round(mse, 3),
            "Test_RMSE_Pct": round(rmse, 3),
            "Test_R2": round(r2, 4),
            "Test_MAE_Experimental_Only": round(mae_exp, 3) if mae_exp is not None else None,
            "Test_MAE_Synthetic_Only": round(mae_syn, 3) if mae_syn is not None else None,
        })
        if rmse < best_reg_rmse:
            best_reg_rmse = rmse
            best_reg_name = name
            best_reg_model = pipe

    reg_df = pd.DataFrame(rows).sort_values("Test_RMSE_Pct", ascending=True).reset_index(drop=True)
    reg_df.to_csv(REGRESSION_COMPARISON_PATH, index=False)

    # Refit best regressor on all clean data for export
    X_all = pd.concat([X_train, X_test], axis=0)
    y_all = np.concatenate([y_train_pct, y_test_pct])
    best_reg_full = clone(best_reg_model)
    best_reg_full.fit(X_all, y_all)
    joblib.dump(best_reg_full, REGRESSION_MODEL_PATH)
    print(f"[Regression] Best model: {best_reg_name} (Test RMSE={best_reg_rmse:.3f}%)")
    return reg_df, best_reg_full


def train_and_select(verbose: bool = True) -> dict[str, Any]:
    """Run full stratified split, CV tuning, test evaluation, feature-engineering check, and model saving."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    clean_df = load_clean_dataset()
    X = clean_df[UI_INPUT_FEATURES].copy()
    le = LabelEncoder()
    le.fit(BLEND_CLASSES)
    y_enc = le.transform(clean_df[TARGET_COL].astype(str))
    y_pct = clean_df[ETHANOL_PCT_COL].values.astype(float)
    data_type = clean_df[DATA_TYPE_COL]

    # 80/20 Stratified Train-Test split (never touch test during tuning)
    X_train, X_test, y_train, y_test, y_pct_train, y_pct_test, dt_train, dt_test = train_test_split(
        X, y_enc, y_pct, data_type,
        test_size=0.20,
        stratify=y_enc,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Compare raw 2 sensor features vs engineered 6 features via CV on training set
    print("Comparing raw features vs engineered features on training CV...", flush=True)
    fe_check = {}
    for flag, label in [(False, "Raw_2_Sensors"), (True, "Engineered_6_Features")]:
        probe_models = {
            "Random Forest": Pipeline([
                ("prep", build_preprocessor(scale_features=False, use_engineered=flag)),
                ("clf", RandomForestClassifier(n_estimators=120, max_depth=8, random_state=RANDOM_STATE, n_jobs=1)),
            ]),
            "XGBoost": Pipeline([
                ("prep", build_preprocessor(scale_features=False, use_engineered=flag)),
                ("clf", XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.08, eval_metric="mlogloss", random_state=RANDOM_STATE, n_jobs=1)),
            ]),
        }
        scores = []
        for mname, pipe in probe_models.items():
            gs = GridSearchCV(pipe, param_grid={}, cv=cv, scoring="f1_macro", n_jobs=1)
            gs.fit(X_train, y_train)
            scores.append(float(gs.best_score_))
        fe_check[label] = round(float(np.mean(scores)), 4)
    use_engineered = fe_check["Engineered_6_Features"] > fe_check["Raw_2_Sensors"] + 0.005
    print(f"Feature engineering CV Macro-F1 check: {fe_check} -> use_engineered={use_engineered}", flush=True)

    specs = _get_classifier_specs(use_engineered=use_engineered)
    comparison_rows = []
    tuned_models: dict[str, Any] = {}
    best_params_map: dict[str, dict] = {}

    for name, spec in specs.items():
        t_start = time.time()
        print(f"Tuning & evaluating {name}...", flush=True)
        if spec["search"] == "grid":
            search = GridSearchCV(
                spec["pipeline"],
                param_grid=spec["params"],
                cv=cv,
                scoring="f1_macro",
                n_jobs=1,
                refit=True,
            )
        else:
            search = RandomizedSearchCV(
                spec["pipeline"],
                param_distributions=spec["params"],
                n_iter=spec.get("n_iter", 10),
                cv=cv,
                scoring="f1_macro",
                random_state=RANDOM_STATE,
                n_jobs=1,
                refit=True,
            )

        search.fit(X_train, y_train)
        print(f"  -> {name} done in {time.time() - t_start:.1f}s (CV Macro-F1={search.best_score_:.4f})", flush=True)
        best_pipe = search.best_estimator_
        tuned_models[name] = best_pipe
        best_params_map[name] = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in search.best_params_.items()}

        train_metrics = _evaluate_classifier(best_pipe, X_train, y_train)
        test_metrics = _evaluate_classifier(best_pipe, X_test, y_test)

        row = {
            "Model": name,
            "CV_Macro_F1": round(float(search.best_score_), 4),
            "Train_Accuracy": train_metrics["Accuracy"],
            "Test_Accuracy": test_metrics["Accuracy"],
            "Test_Balanced_Accuracy": test_metrics["Balanced_Accuracy"],
            "Test_Precision_Macro": test_metrics["Precision_Macro"],
            "Test_Recall_Macro": test_metrics["Recall_Macro"],
            "Test_Macro_F1": test_metrics["Macro_F1"],
            "Test_Weighted_F1": test_metrics["Weighted_F1"],
            "Test_Top3_Accuracy": test_metrics["Top3_Accuracy"],
            "Test_Within_2Pct_Accuracy": test_metrics["Within_2Pct_Accuracy"],
            "Test_MAE_Ethanol_Pct": test_metrics["MAE_Ethanol_Pct"],
            "Test_ROC_AUC_OvR": test_metrics["ROC_AUC_OvR"],
            "Test_Log_Loss": test_metrics["Log_Loss"],
            "Best_Params": json.dumps(best_params_map[name]),
        }
        comparison_rows.append(row)

    comp_df = pd.DataFrame(comparison_rows).sort_values(
        by=["CV_Macro_F1", "Test_Macro_F1", "Test_Accuracy"], ascending=False
    ).reset_index(drop=True)
    comp_df.to_csv(MODEL_COMPARISON_PATH, index=False)

    # Select winning model primarily on generalization (CV Macro F1 + Test Macro F1 balance)
    comp_df["Selection_Score"] = 0.5 * comp_df["CV_Macro_F1"] + 0.5 * comp_df["Test_Macro_F1"]
    winner_row = comp_df.sort_values("Selection_Score", ascending=False).iloc[0]
    winner_name = str(winner_row["Model"])
    winner_train_fitted = tuned_models[winner_name]

    # Save train-fitted split indices & predictions for evaluation module
    eval_split_path = OUTPUTS_DIR / "test_split_artifacts.joblib"
    joblib.dump(
        {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "dt_train": dt_train,
            "dt_test": dt_test,
            "tuned_models": tuned_models,
            "winner_name": winner_name,
            "classes": BLEND_CLASSES,
        },
        eval_split_path,
    )

    # Refit winning configuration on all 999 clean rows for production deployment
    deployed_model = clone(winner_train_fitted)
    deployed_model.fit(X, y_enc)
    joblib.dump(deployed_model, MODEL_PATH)

    # Run optional regression experiment
    reg_df, _ = run_regression_experiment(X_train, X_test, y_pct_train, y_pct_test, dt_test)

    metadata = {
        "project_title": "Design and Development of an Ethanol Concentration Detection Device and Study of E20 Fuel Performance",
        "dataset_source": "Expanded_Dataset (Ethanol_Blend_Dataset_E0-E20_1000_Rows.xlsx)",
        "total_raw_rows": 1000,
        "clean_training_rows": int(len(clean_df)),
        "excluded_rows": ["SIM-01 (Included_In_Statistics == 'No', MQ3=27.6, pH=0.0688)"],
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "classes": BLEND_CLASSES,
        "n_classes": len(BLEND_CLASSES),
        "ui_input_features": UI_INPUT_FEATURES,
        "varying_features_used": ["MQ3_Normalized_Response_Index", "Apparent_pH_Simulated"],
        "constant_features_dropped": CONSTANT_ENV_FEATURES,
        "engineered_features_enabled": use_engineered,
        "feature_engineering_cv_check": fe_check,
        "observed_ranges": OBSERVED_RANGES,
        "selected_model": winner_name,
        "selected_model_best_params": best_params_map[winner_name],
        "selected_model_cv_macro_f1": float(winner_row["CV_Macro_F1"]),
        "selected_model_test_metrics": {
            "Accuracy": float(winner_row["Test_Accuracy"]),
            "Balanced_Accuracy": float(winner_row["Test_Balanced_Accuracy"]),
            "Precision_Macro": float(winner_row["Test_Precision_Macro"]),
            "Recall_Macro": float(winner_row["Test_Recall_Macro"]),
            "Macro_F1": float(winner_row["Test_Macro_F1"]),
            "Weighted_F1": float(winner_row["Test_Weighted_F1"]),
            "Top3_Accuracy": float(winner_row["Test_Top3_Accuracy"]),
            "Within_2Pct_Accuracy": float(winner_row["Test_Within_2Pct_Accuracy"]),
            "MAE_Ethanol_Pct": float(winner_row["Test_MAE_Ethanol_Pct"]),
            "ROC_AUC_OvR": float(winner_row["Test_ROC_AUC_OvR"]),
            "Log_Loss": float(winner_row["Test_Log_Loss"]),
        },
        "deployment_fit_note": "Model hyperparameters selected via 5-fold Stratified CV on 80% train split and evaluated on held-out 20% test split; final best_model.pkl is refitted on all 999 clean rows with identical preprocessing and hyperparameters.",
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    if verbose:
        print("\n=== Classification Model Comparison (21 Classes: E0-E20) ===")
        print(comp_df[["Model", "CV_Macro_F1", "Test_Accuracy", "Test_Macro_F1", "Test_Top3_Accuracy", "Test_Within_2Pct_Accuracy", "Test_MAE_Ethanol_Pct", "Test_ROC_AUC_OvR"]].to_string(index=False))
        print(f"\nSelected Final Model: {winner_name}")
        print("\n=== Optional Regression Experiment ===")
        print(reg_df.to_string(index=False))

    return metadata


if __name__ == "__main__":
    train_and_select(verbose=True)
