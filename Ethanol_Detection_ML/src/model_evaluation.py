"""Detailed evaluation, confusion matrices, ROC/PR curves, and error analysis."""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.config import (
    EVALUATION_RESULTS_PATH,
    GRAPHS_DIR,
    METADATA_PATH,
    MODEL_COMPARISON_PATH,
    OUTPUTS_DIR,
)


def run_evaluation(verbose: bool = True) -> dict:
    """Evaluate tuned models on the held-out 20% test set and export charts + JSON report."""
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = joblib.load(OUTPUTS_DIR / "test_split_artifacts.joblib")
    comp_df = pd.read_csv(MODEL_COMPARISON_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    X_test = artifacts["X_test"]
    y_test = artifacts["y_test"]
    dt_test = artifacts["dt_test"]
    tuned_models = artifacts["tuned_models"]
    winner_name = artifacts["winner_name"]
    classes = artifacts["classes"]
    n_classes = len(classes)

    winner_model = tuned_models[winner_name]
    y_pred = np.asarray(winner_model.predict(X_test)).ravel()
    y_prob = winner_model.predict_proba(X_test)

    # 1. Model Comparison Bar Charts (Accuracy, Precision, Recall, Macro F1)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    metrics_to_plot = [
        ("Test_Accuracy", "Test Accuracy Comparison", "#1f77b4"),
        ("Test_Precision_Macro", "Test Macro Precision Comparison", "#2ca02c"),
        ("Test_Recall_Macro", "Test Macro Recall Comparison", "#ff7f0e"),
        ("Test_Macro_F1", "Test Macro F1-Score Comparison", "#9467bd"),
    ]
    for ax, (col, title, color) in zip(axes.ravel(), metrics_to_plot):
        sorted_df = comp_df.sort_values(col, ascending=True)
        bars = ax.barh(sorted_df["Model"], sorted_df[col], color=color, alpha=0.85, edgecolor="black", linewidth=0.4)
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(0, max(0.5, float(sorted_df[col].max()) * 1.2))
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.005, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(GRAPHS_DIR / "09_model_comparison_metrics.png", dpi=180)
    plt.close(fig)

    # 2. Raw & Normalized Confusion Matrices
    cm = confusion_matrix(y_test, y_pred, labels=list(range(n_classes)))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax, cbar=True)
    ax.set_title(f"Confusion Matrix (Raw Counts) — {winner_name} (Test n={len(y_test)})", fontweight="bold")
    ax.set_xlabel("Predicted Blend Label")
    ax.set_ylabel("True Blend Label")
    plt.tight_layout()
    fig.savefig(GRAPHS_DIR / "10_confusion_matrix_raw.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlGnBu", xticklabels=classes, yticklabels=classes, ax=ax, vmin=0, vmax=1)
    ax.set_title(f"Normalized Confusion Matrix (Recall per Class) — {winner_name}", fontweight="bold")
    ax.set_xlabel("Predicted Blend Label")
    ax.set_ylabel("True Blend Label")
    plt.tight_layout()
    fig.savefig(GRAPHS_DIR / "11_confusion_matrix_normalized.png", dpi=180)
    plt.close(fig)

    # 3. Multiclass ROC Curves (Macro-average + Anchor Blends E0, E5, E10, E15, E20)
    y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))
    key_blends = ["E0", "E5", "E10", "E15", "E20"]
    key_indices = [classes.index(b) for b in key_blends]

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
    for idx, bname, color in zip(key_indices, key_blends, colors):
        fpr, tpr, _ = roc_curve(y_test_bin[:, idx], y_prob[:, idx])
        roc_auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=1.8, color=color, label=f"{bname} OvR (AUC = {roc_auc_val:.3f})")

    # Micro-average ROC
    fpr_micro, tpr_micro, _ = roc_curve(y_test_bin.ravel(), y_prob.ravel())
    ax.plot(fpr_micro, tpr_micro, lw=2.2, linestyle="--", color="black", label=f"Micro-avg all 21 (AUC = {auc(fpr_micro, tpr_micro):.3f})")
    ax.plot([0, 1], [0, 1], "k:", alpha=0.5, label="Random Chance (AUC = 0.500)")
    ax.set_title(f"Multiclass One-vs-Rest ROC Curves — {winner_name}", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    fig.savefig(GRAPHS_DIR / "12_multiclass_roc_curves.png", dpi=180)
    plt.close(fig)

    # 4. Precision-Recall Curves (Micro-avg + Key Blends)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for idx, bname, color in zip(key_indices, key_blends, colors):
        prec_c, rec_c, _ = precision_recall_curve(y_test_bin[:, idx], y_prob[:, idx])
        ap = average_precision_score(y_test_bin[:, idx], y_prob[:, idx])
        ax.plot(rec_c, prec_c, lw=1.8, color=color, label=f"{bname} (AP = {ap:.3f})")
    prec_m, rec_m, _ = precision_recall_curve(y_test_bin.ravel(), y_prob.ravel())
    ap_m = average_precision_score(y_test_bin, y_prob, average="micro")
    ax.plot(rec_m, prec_m, lw=2.2, linestyle="--", color="black", label=f"Micro-avg all 21 (AP = {ap_m:.3f})")
    ax.set_title(f"Multiclass Precision-Recall Curves — {winner_name}", fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    fig.savefig(GRAPHS_DIR / "13_precision_recall_curves.png", dpi=180)
    plt.close(fig)

    # 5. Classification Report & Per-class F1 Bar Chart
    report_dict = classification_report(y_test, y_pred, target_names=classes, output_dict=True, zero_division=0)
    per_class_f1 = [report_dict[c]["f1-score"] for c in classes]
    fig, ax = plt.subplots(figsize=(13, 4.8))
    bar_colors = ["#d62728" if f < 0.2 else "#2a9d8f" for f in per_class_f1]
    ax.bar(classes, per_class_f1, color=bar_colors, edgecolor="black", linewidth=0.5)
    ax.axhline(report_dict["macro avg"]["f1-score"], color="navy", linestyle="--", label=f"Macro F1 = {report_dict['macro avg']['f1-score']:.3f}")
    ax.set_title(f"Per-Class Test F1-Score Across E0-E20 — {winner_name}", fontweight="bold")
    ax.set_ylabel("F1-Score")
    ax.set_ylim(0, 1.0)
    ax.legend()
    plt.tight_layout()
    fig.savefig(GRAPHS_DIR / "14_per_class_f1_scores.png", dpi=180)
    plt.close(fig)

    # Identify most frequently misclassified classes and top confused pairs
    per_class_errors = []
    for i, cname in enumerate(classes):
        support = int(cm[i].sum())
        correct = int(cm[i, i])
        errors = support - correct
        per_class_errors.append({
            "Blend": cname,
            "Support": support,
            "Correct": correct,
            "Misclassified": errors,
            "Error_Rate": round(errors / support, 4) if support > 0 else 0.0,
            "F1_Score": round(float(report_dict[cname]["f1-score"]), 4),
        })
    per_class_errors_sorted = sorted(per_class_errors, key=lambda x: (-x["Error_Rate"], x["F1_Score"]))

    confused_pairs = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and cm[i, j] > 0:
                confused_pairs.append({
                    "True_Blend": classes[i],
                    "Predicted_Blend": classes[j],
                    "Count": int(cm[i, j]),
                    "Ethanol_Gap_Pct": abs(i - j),
                })
    confused_pairs = sorted(confused_pairs, key=lambda x: -x["Count"])[:15]

    # Experimental vs Synthetic test breakdown
    exp_mask = (dt_test.values == "Experimental")
    syn_mask = (dt_test.values == "Synthetic")
    exp_acc = float(np.mean(y_pred[exp_mask] == y_test[exp_mask])) if exp_mask.any() else None
    syn_acc = float(np.mean(y_pred[syn_mask] == y_test[syn_mask])) if syn_mask.any() else None

    # Pairwise focus on E10, E15, E20
    focus_blends = {
        b: {
            "Precision": round(float(report_dict[b]["precision"]), 4),
            "Recall": round(float(report_dict[b]["recall"]), 4),
            "F1": round(float(report_dict[b]["f1-score"]), 4),
            "Support": int(report_dict[b]["support"]),
            "Confused_Into": {
                classes[j]: int(cm[classes.index(b), j])
                for j in range(n_classes)
                if j != classes.index(b) and cm[classes.index(b), j] > 0
            },
        }
        for b in ["E0", "E5", "E10", "E15", "E20"]
    }

    eval_payload = {
        "selected_model": winner_name,
        "test_set_size": int(len(y_test)),
        "test_metrics": metadata["selected_model_test_metrics"],
        "cv_macro_f1": metadata["selected_model_cv_macro_f1"],
        "experimental_test_n": int(exp_mask.sum()),
        "experimental_test_accuracy": round(exp_acc, 4) if exp_acc is not None else None,
        "synthetic_test_n": int(syn_mask.sum()),
        "synthetic_test_accuracy": round(syn_acc, 4) if syn_acc is not None else None,
        "most_misclassified_blends": per_class_errors_sorted[:6],
        "top_confused_pairs": confused_pairs,
        "anchor_blends_focus": focus_blends,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "classes": classes,
        "model_comparison_summary": comp_df.to_dict(orient="records"),
    }

    with open(EVALUATION_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)

    if verbose:
        print(f"Evaluation completed for {winner_name}.")
        print(f"Test Acc={metadata['selected_model_test_metrics']['Accuracy']}, Macro F1={metadata['selected_model_test_metrics']['Macro_F1']}, Top-3 Acc={metadata['selected_model_test_metrics']['Top3_Accuracy']}")
        print(f"Experimental test (n={int(exp_mask.sum())}) accuracy: {eval_payload['experimental_test_accuracy']}")
        print("Most misclassified blends:", [f"{r['Blend']} ({r['Error_Rate']*100:.0f}% err)" for r in per_class_errors_sorted[:5]])

    return eval_payload


if __name__ == "__main__":
    run_evaluation(verbose=True)
