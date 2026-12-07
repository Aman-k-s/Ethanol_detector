"""Exploratory Data Analysis and Statistical Reporting for Expanded_Dataset."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    BLEND_CLASSES,
    CONSTANT_ENV_FEATURES,
    DATA_TYPE_COL,
    DATASET_PATH,
    EDA_SUMMARY_PATH,
    ETHANOL_PCT_COL,
    GRAPHS_DIR,
    GROUP_STATS_PATH,
    INCLUDED_COL,
    OUTPUTS_DIR,
    TARGET_COL,
    VARYING_SENSOR_FEATURES,
)


def compute_group_statistics(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Mean, Median, SD, Min, Max, Variance, IQR, and CV% per Blend_Label."""
    rows = []
    for blend in BLEND_CLASSES:
        sub = clean_df[clean_df[TARGET_COL] == blend]
        if sub.empty:
            continue
        eth_pct = int(sub[ETHANOL_PCT_COL].iloc[0])
        n_exp = int((sub[DATA_TYPE_COL] == "Experimental").sum())
        n_syn = int((sub[DATA_TYPE_COL] == "Synthetic").sum())
        row = {
            "Blend_Label": blend,
            "Ethanol_Pct": eth_pct,
            "Count_Clean": int(len(sub)),
            "Count_Experimental": n_exp,
            "Count_Synthetic": n_syn,
        }
        for col, prefix in [
            ("MQ3_Normalized_Response_Index", "MQ3"),
            ("Apparent_pH_Simulated", "pH"),
        ]:
            vals = sub[col].astype(float)
            mean_v = float(vals.mean())
            std_v = float(vals.std(ddof=1))
            q25, q75 = float(vals.quantile(0.25)), float(vals.quantile(0.75))
            row.update({
                f"{prefix}_Mean": round(mean_v, 5),
                f"{prefix}_Median": round(float(vals.median()), 5),
                f"{prefix}_Std": round(std_v, 5),
                f"{prefix}_Min": round(float(vals.min()), 5),
                f"{prefix}_Max": round(float(vals.max()), 5),
                f"{prefix}_Var": round(float(vals.var(ddof=1)), 6),
                f"{prefix}_IQR": round(q75 - q25, 5),
                f"{prefix}_CV_Pct": round((std_v / mean_v) * 100.0, 2) if mean_v != 0 else 0.0,
            })
        rows.append(row)
    return pd.DataFrame(rows)


def generate_eda_plots(raw_df: pd.DataFrame, clean_df: pd.DataFrame, group_stats: pd.DataFrame) -> list[str]:
    """Generate all EDA and statistical visualizations in outputs/graphs/."""
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    generated = []

    # 1. Class Distribution stacked by Experimental vs Synthetic
    ct = pd.crosstab(raw_df[TARGET_COL], raw_df[DATA_TYPE_COL]).reindex(BLEND_CLASSES).fillna(0)
    fig, ax = plt.subplots(figsize=(13, 5))
    ct[["Experimental", "Synthetic"]].plot(
        kind="bar", stacked=True, ax=ax, color=["#1f77b4", "#aec7e8"], edgecolor="black", linewidth=0.5
    )
    ax.set_title("Class Distribution Across E0-E20 (Experimental vs. Synthetic Observations)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Ethanol Blend Label")
    ax.set_ylabel("Number of Observations")
    ax.tick_params(axis="x", rotation=0)
    for idx, total in enumerate(ct.sum(axis=1)):
        ax.text(idx, total + 0.8, f"{int(total)}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    p1 = GRAPHS_DIR / "01_class_distribution.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    generated.append(p1.name)

    # 2. Sensor Histograms + KDE + Constant Env Annotation
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.histplot(clean_df["MQ3_Normalized_Response_Index"], kde=True, bins=25, ax=axes[0], color="#2a9d8f")
    axes[0].set_title("MQ-3 Normalized Response Index Distribution (n=999 clean)")
    axes[0].set_xlabel("MQ3_Normalized_Response_Index")
    sns.histplot(clean_df["Apparent_pH_Simulated"], kde=True, bins=25, ax=axes[1], color="#e76f51")
    axes[1].set_title("Apparent pH (Simulated) Distribution (n=999 clean)")
    axes[1].set_xlabel("Apparent_pH_Simulated")
    fig.suptitle(
        "Sensor Distributions (Note: Temperature_C = 25°C and Relative_Humidity_Percentage = 50% are constant across all 1,000 rows)",
        fontsize=10,
        y=1.02,
    )
    plt.tight_layout()
    p2 = GRAPHS_DIR / "02_sensor_histograms_kde.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(p2.name)

    # 3. Sensor Boxplots across E0..E20
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    sns.boxplot(
        data=clean_df, x=TARGET_COL, y="MQ3_Normalized_Response_Index",
        order=BLEND_CLASSES, ax=axes[0], color="#4ea8de"
    )
    axes[0].set_title("MQ-3 Normalized Response Index Across All 21 Blends (E0-E20)", fontweight="bold")
    axes[0].set_ylabel("MQ-3 Response Index")
    sns.boxplot(
        data=clean_df, x=TARGET_COL, y="Apparent_pH_Simulated",
        order=BLEND_CLASSES, ax=axes[1], color="#f4a261"
    )
    axes[1].set_title("Apparent pH (Simulated) Across All 21 Blends (E0-E20)", fontweight="bold")
    axes[1].set_ylabel("Apparent pH")
    axes[1].set_xlabel("Blend Label")
    plt.tight_layout()
    p3 = GRAPHS_DIR / "03_sensor_boxplots_by_blend.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    generated.append(p3.name)

    # 4. Violin Plots for the 5 Experimental Anchor Blends (E0, E5, E10, E15, E20)
    anchors = ["E0", "E5", "E10", "E15", "E20"]
    anchor_df = clean_df[clean_df[TARGET_COL].isin(anchors)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.violinplot(
        data=anchor_df, x=TARGET_COL, y="MQ3_Normalized_Response_Index",
        order=anchors, hue=TARGET_COL, hue_order=anchors, legend=False,
        inner="quartile", ax=axes[0], palette="Blues"
    )
    axes[0].set_title("MQ-3 Distribution at Experimental Anchor Blends")
    sns.violinplot(
        data=anchor_df, x=TARGET_COL, y="Apparent_pH_Simulated",
        order=anchors, hue=TARGET_COL, hue_order=anchors, legend=False,
        inner="quartile", ax=axes[1], palette="Oranges"
    )
    axes[1].set_title("Apparent pH Distribution at Experimental Anchor Blends")
    plt.tight_layout()
    p4 = GRAPHS_DIR / "04_sensor_violin_anchor_blends.png"
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    generated.append(p4.name)

    # 5. 2D Scatter & Density of MQ-3 vs pH colored by Ethanol %
    fig, ax = plt.subplots(figsize=(9, 6.5))
    sc = ax.scatter(
        clean_df["MQ3_Normalized_Response_Index"],
        clean_df["Apparent_pH_Simulated"],
        c=clean_df[ETHANOL_PCT_COL],
        cmap="viridis",
        alpha=0.72,
        edgecolors="k",
        linewidths=0.3,
        s=36,
    )
    exp_clean = clean_df[clean_df[DATA_TYPE_COL] == "Experimental"]
    ax.scatter(
        exp_clean["MQ3_Normalized_Response_Index"],
        exp_clean["Apparent_pH_Simulated"],
        facecolors="none",
        edgecolors="red",
        linewidths=1.5,
        s=90,
        label="Experimental Readings (n=24 clean)",
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Reference Ethanol Concentration (%)")
    ax.set_title("2D Sensor Feature Space: MQ-3 vs. Apparent pH (Heavy Class Overlap)", fontweight="bold")
    ax.set_xlabel("MQ3_Normalized_Response_Index")
    ax.set_ylabel("Apparent_pH_Simulated")
    ax.legend(loc="lower right")
    plt.tight_layout()
    p5 = GRAPHS_DIR / "05_sensor_scatter_2d.png"
    fig.savefig(p5, dpi=180)
    plt.close(fig)
    generated.append(p5.name)

    # 6. Pearson & Spearman Correlation Heatmaps
    corr_cols = [
        ETHANOL_PCT_COL,
        "MQ3_Normalized_Response_Index",
        "Apparent_pH_Simulated",
        "Repeat_Number",
    ]
    short_names = ["Ethanol %", "MQ-3 Index", "Apparent pH", "Repeat #"]
    pearson = clean_df[corr_cols].corr(method="pearson")
    spearman = clean_df[corr_cols].corr(method="spearman")
    pearson.index = pearson.columns = short_names
    spearman.index = spearman.columns = short_names

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.heatmap(pearson, annot=True, fmt=".3f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[0], square=True)
    axes[0].set_title("Pearson Correlation Matrix (n=999 clean)")
    sns.heatmap(spearman, annot=True, fmt=".3f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1], square=True)
    axes[1].set_title("Spearman Rank Correlation Matrix (n=999 clean)")
    plt.tight_layout()
    p6 = GRAPHS_DIR / "06_correlation_matrices.png"
    fig.savefig(p6, dpi=180)
    plt.close(fig)
    generated.append(p6.name)

    # 7. Group-wise Mean +/- SD Curves across Ethanol %
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].errorbar(
        group_stats["Ethanol_Pct"], group_stats["MQ3_Mean"], yerr=group_stats["MQ3_Std"],
        fmt="-o", capsize=3, color="#1d3557", ecolor="#a8dadc", label="Mean ± 1 SD"
    )
    axes[0].set_title("MQ-3 Mean ± SD Across Ethanol Concentration (0-20%)")
    axes[0].set_xlabel("Reference Ethanol Concentration (%)")
    axes[0].set_ylabel("MQ-3 Normalized Response Index")
    axes[0].set_xticks(range(0, 21, 2))
    axes[0].legend()

    axes[1].errorbar(
        group_stats["Ethanol_Pct"], group_stats["pH_Mean"], yerr=group_stats["pH_Std"],
        fmt="-s", capsize=3, color="#9b2226", ecolor="#f4a261", label="Mean ± 1 SD"
    )
    axes[1].set_title("Apparent pH Mean ± SD Across Ethanol Concentration (0-20%)")
    axes[1].set_xlabel("Reference Ethanol Concentration (%)")
    axes[1].set_ylabel("Apparent pH (Simulated)")
    axes[1].set_xticks(range(0, 21, 2))
    axes[1].legend()
    plt.tight_layout()
    p7 = GRAPHS_DIR / "07_sensor_mean_trends_by_blend.png"
    fig.savefig(p7, dpi=180)
    plt.close(fig)
    generated.append(p7.name)

    # 8. Outlier Inspection (SIM-01 vs clean data)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(
        clean_df["MQ3_Normalized_Response_Index"], clean_df["Apparent_pH_Simulated"],
        alpha=0.5, s=25, color="#457b9d", label="Clean Observations (n=999)"
    )
    outlier = raw_df[raw_df[INCLUDED_COL] == "No"]
    ax.scatter(
        outlier["MQ3_Normalized_Response_Index"], outlier["Apparent_pH_Simulated"],
        color="red", s=130, marker="X", label="Excluded Outlier: SIM-01 (MQ3=27.6, pH=0.0688)"
    )
    ax.set_xscale("log")
    ax.set_title("Outlier Verification (Log Scale on MQ-3 Axis)")
    ax.set_xlabel("MQ3_Normalized_Response_Index (log scale)")
    ax.set_ylabel("Apparent_pH_Simulated")
    ax.legend()
    plt.tight_layout()
    p8 = GRAPHS_DIR / "08_outlier_inspection.png"
    fig.savefig(p8, dpi=180)
    plt.close(fig)
    generated.append(p8.name)

    return generated


def run_eda(verbose: bool = True) -> dict:
    """Execute full dataset inspection, statistical analysis, and visualization export."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(DATASET_PATH)
    clean_df = raw_df[raw_df[INCLUDED_COL] == "Yes"].copy()

    # Duplicate checks
    exact_row_dups = int(raw_df.duplicated().sum())
    sensor_dup_mask = clean_df.duplicated(subset=VARYING_SENSOR_FEATURES + [TARGET_COL], keep=False)
    sensor_dups = clean_df[sensor_dup_mask][
        ["Record_ID", TARGET_COL, "MQ3_Normalized_Response_Index", "Apparent_pH_Simulated", DATA_TYPE_COL]
    ].to_dict(orient="records")

    group_stats = compute_group_statistics(clean_df)
    group_stats.to_csv(GROUP_STATS_PATH, index=False)

    graphs = generate_eda_plots(raw_df, clean_df, group_stats)

    pearson_corr = clean_df[[ETHANOL_PCT_COL] + VARYING_SENSOR_FEATURES].corr(method="pearson").round(5).to_dict()
    spearman_corr = clean_df[[ETHANOL_PCT_COL] + VARYING_SENSOR_FEATURES].corr(method="spearman").round(5).to_dict()

    # Between-class vs within-class variance ratio (ANOVA F-statistic / eta-squared)
    eta_sq = {}
    for col in VARYING_SENSOR_FEATURES:
        grand_mean = clean_df[col].mean()
        ss_total = ((clean_df[col] - grand_mean) ** 2).sum()
        ss_between = sum(
            len(g) * ((g[col].mean() - grand_mean) ** 2)
            for _, g in clean_df.groupby(TARGET_COL)
        )
        eta_sq[col] = round(float(ss_between / ss_total), 5)

    summary = {
        "dataset_path": str(DATASET_PATH.relative_to(DATASET_PATH.parent.parent)),
        "raw_shape": list(raw_df.shape),
        "clean_shape": list(clean_df.shape),
        "columns": list(raw_df.columns),
        "dtypes": {c: str(t) for c, t in raw_df.dtypes.items()},
        "missing_values_raw": {c: int(v) for c, v in raw_df.isnull().sum().items()},
        "missing_values_clean_features": {
            c: int(clean_df[c].isnull().sum()) for c in VARYING_SENSOR_FEATURES + list(CONSTANT_ENV_FEATURES.keys())
        },
        "exact_duplicate_rows": exact_row_dups,
        "sensor_value_duplicates_within_blend": sensor_dups,
        "excluded_outliers": raw_df[raw_df[INCLUDED_COL] == "No"][
            ["Record_ID", TARGET_COL, "MQ3_Normalized_Response_Index", "Apparent_pH_Simulated", "Notes"]
        ].to_dict(orient="records"),
        "data_type_counts": {str(k): int(v) for k, v in raw_df[DATA_TYPE_COL].value_counts().items()},
        "class_distribution_raw": {
            c: int((raw_df[TARGET_COL] == c).sum()) for c in BLEND_CLASSES
        },
        "class_distribution_clean": {
            c: int((clean_df[TARGET_COL] == c).sum()) for c in BLEND_CLASSES
        },
        "constant_features": CONSTANT_ENV_FEATURES,
        "pearson_correlation": pearson_corr,
        "spearman_correlation": spearman_corr,
        "variance_explained_eta_squared_across_21_blends": eta_sq,
        "generated_graphs": graphs,
    }

    with open(EDA_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if verbose:
        print(f"Raw Shape: {raw_df.shape} | Clean Shape: {clean_df.shape}")
        print(f"Excluded Outlier(s): {len(summary['excluded_outliers'])} -> {[r['Record_ID'] for r in summary['excluded_outliers']]}")
        print(f"Sensor-duplicate rows within same blend: {len(sensor_dups)} -> {[r['Record_ID'] for r in sensor_dups]}")
        print(f"Eta-squared (between-blend variance / total variance): {eta_sq}")
        print(f"Generated {len(graphs)} EDA graphs in {GRAPHS_DIR}")
    return summary


if __name__ == "__main__":
    run_eda(verbose=True)
