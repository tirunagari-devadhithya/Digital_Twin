import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
)


# ============================================================
# EXISTING MODEL RESULTS
# ============================================================

baseline_results = pd.DataFrame({

    "model": [
        "Logistic Regression",
        "Random Forest",
        "XGBoost",
        "Digital Twin + Random Forest",
        "Digital Twin + XGBoost"
    ],

    "accuracy": [
        0.8980,
        0.9813,
        0.9776,
        0.9739,
        0.9776
    ],

    "precision": [
        0.1590,
        0.5106,
        0.4419,
        0.4035,
        0.4490
    ],

    "recall": [
        1.0000,
        0.7742,
        0.6129,
        0.7419,
        0.7097
    ],

    "f1": [
        0.2743,
        0.6154,
        0.5135,
        0.5227,
        0.5500
    ],

    "auroc": [
        0.9637,
        0.9856,
        0.9766,
        0.9723,
        0.9798
    ],

    "auprc": [
        0.2020,
        0.5700,
        0.6925,
        0.3505,
        0.4402
    ]
})


# ============================================================
# SAVE FINAL RESULTS
# ============================================================

RESULT_FILE = (
    OUTPUT_DIR
    / "final_model_comparison.csv"
)

baseline_results.to_csv(
    RESULT_FILE,
    index=False
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("=" * 75)
print("FINAL MODEL COMPARISON")
print("=" * 75)

print()

print(
    baseline_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# FIND METRIC VALUES
# ============================================================

print("\n" + "=" * 75)
print("METRIC SUMMARY")
print("=" * 75)

metrics = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "auroc",
    "auprc"
]

for metric in metrics:

    best_index = (
        baseline_results[metric]
        .idxmax()
    )

    best_model = (
        baseline_results
        .loc[best_index, "model"]
    )

    best_value = (
        baseline_results
        .loc[best_index, metric]
    )

    print(
        f"{metric.upper():10s}: "
        f"{best_model:30s} "
        f"{best_value:.4f}"
    )


# ============================================================
# PLOT 1 — AUROC
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    baseline_results["model"],
    baseline_results["auroc"]
)

plt.ylabel("AUROC")
plt.title("Model Comparison — AUROC")

plt.xticks(
    rotation=25,
    ha="right"
)

plt.ylim(0, 1)

plt.tight_layout()

auroc_file = (
    OUTPUT_DIR
    / "model_comparison_auroc.png"
)

plt.savefig(
    auroc_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# PLOT 2 — AUPRC
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    baseline_results["model"],
    baseline_results["auprc"]
)

plt.ylabel("AUPRC")
plt.title("Model Comparison — AUPRC")

plt.xticks(
    rotation=25,
    ha="right"
)

plt.ylim(0, 1)

plt.tight_layout()

auprc_file = (
    OUTPUT_DIR
    / "model_comparison_auprc.png"
)

plt.savefig(
    auprc_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# PLOT 3 — F1 SCORE
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    baseline_results["model"],
    baseline_results["f1"]
)

plt.ylabel("F1 Score")
plt.title("Model Comparison — F1 Score")

plt.xticks(
    rotation=25,
    ha="right"
)

plt.ylim(0, 1)

plt.tight_layout()

f1_file = (
    OUTPUT_DIR
    / "model_comparison_f1.png"
)

plt.savefig(
    f1_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# PLOT 4 — RECALL
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    baseline_results["model"],
    baseline_results["recall"]
)

plt.ylabel("Recall")
plt.title("Model Comparison — Recall")

plt.xticks(
    rotation=25,
    ha="right"
)

plt.ylim(0, 1)

plt.tight_layout()

recall_file = (
    OUTPUT_DIR
    / "model_comparison_recall.png"
)

plt.savefig(
    recall_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# DIGITAL TWIN IMPACT
# ============================================================

print("\n" + "=" * 75)
print("DIGITAL TWIN VS ORIGINAL MODELS")
print("=" * 75)


# ------------------------------------------------------------
# Random Forest
# ------------------------------------------------------------

rf_original = baseline_results[
    baseline_results["model"]
    == "Random Forest"
].iloc[0]

rf_twin = baseline_results[
    baseline_results["model"]
    == "Digital Twin + Random Forest"
].iloc[0]


print("\nRandom Forest:")

print(
    f"AUROC change: "
    f"{rf_twin['auroc'] - rf_original['auroc']:+.4f}"
)

print(
    f"AUPRC change: "
    f"{rf_twin['auprc'] - rf_original['auprc']:+.4f}"
)

print(
    f"F1 change: "
    f"{rf_twin['f1'] - rf_original['f1']:+.4f}"
)


# ------------------------------------------------------------
# XGBoost
# ------------------------------------------------------------

xgb_original = baseline_results[
    baseline_results["model"]
    == "XGBoost"
].iloc[0]

xgb_twin = baseline_results[
    baseline_results["model"]
    == "Digital Twin + XGBoost"
].iloc[0]


print("\nXGBoost:")

print(
    f"AUROC change: "
    f"{xgb_twin['auroc'] - xgb_original['auroc']:+.4f}"
)

print(
    f"AUPRC change: "
    f"{xgb_twin['auprc'] - xgb_original['auprc']:+.4f}"
)

print(
    f"F1 change: "
    f"{xgb_twin['f1'] - xgb_original['f1']:+.4f}"
)


# ============================================================
# FINAL FILE LIST
# ============================================================

print("\n" + "=" * 75)
print("FILES CREATED")
print("=" * 75)

print(
    f"\nResults:\n{RESULT_FILE}"
)

print(
    f"\nAUROC plot:\n{auroc_file}"
)

print(
    f"\nAUPRC plot:\n{auprc_file}"
)

print(
    f"\nF1 plot:\n{f1_file}"
)

print(
    f"\nRecall plot:\n{recall_file}"
)

print("\n" + "=" * 75)
print("FINAL MODEL COMPARISON COMPLETE")
print("=" * 75)