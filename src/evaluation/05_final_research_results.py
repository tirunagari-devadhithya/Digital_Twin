import pandas as pd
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

OUTPUT_FILE = (
    OUTPUT_DIR
    / "final_research_results.csv"
)


# ============================================================
# MAIN MODEL RESULTS
# ============================================================

main_results = pd.DataFrame({

    "experiment": [
        "Main",
        "Main",
        "Main",
        "Main",
        "Main"
    ],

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
# BMI ABLATION RESULTS
# ============================================================

ablation_results = pd.DataFrame({

    "experiment": [
        "BMI Ablation",
        "BMI Ablation",
        "BMI Ablation",
        "BMI Ablation"
    ],

    "model": [
        "BMI-Ablated Logistic Regression",
        "BMI-Ablated Random Forest",
        "BMI-Ablated XGBoost",
        "BMI-Ablated Digital Twin + XGBoost"
    ],

    "accuracy": [
        0.5112,
        0.9789,
        0.9714,
        0.9502
    ],

    "precision": [
        0.0228,
        0.0000,
        0.0000,
        0.0000
    ],

    "recall": [
        0.5806,
        0.0000,
        0.0000,
        0.0000
    ],

    "f1": [
        0.0438,
        0.0000,
        0.0000,
        0.0000
    ],

    "auroc": [
        0.5378,
        0.5237,
        0.5519,
        0.4917
    ],

    "auprc": [
        0.0198,
        0.0216,
        0.0247,
        0.0202
    ]
})


# ============================================================
# COMBINE
# ============================================================

final_results = pd.concat(
    [
        main_results,
        ablation_results
    ],
    ignore_index=True
)


# ============================================================
# SAVE
# ============================================================

final_results.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# DISPLAY
# ============================================================

print("=" * 80)
print("FINAL RESEARCH RESULTS")
print("=" * 80)

print()

print(
    final_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# DATASET SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("DATASET SUMMARY")
print("=" * 80)

print(
    "\nTraining patients : 1124"
)

print(
    "Training states   : 4660"
)

print(
    "Training positives: 98"
)

print(
    "\nTest patients     : 281"
)

print(
    "Test states       : 1608"
)

print(
    "Test positives    : 31"
)

print(
    "\nTest prevalence   : "
    f"{31 / 1608:.4f}"
)


# ============================================================
# DIGITAL TWIN EFFECT
# ============================================================

print("\n" + "=" * 80)
print("DIGITAL TWIN EFFECT")
print("=" * 80)


rf_main = main_results[
    main_results["model"]
    == "Random Forest"
].iloc[0]

rf_twin = main_results[
    main_results["model"]
    == "Digital Twin + Random Forest"
].iloc[0]

xgb_main = main_results[
    main_results["model"]
    == "XGBoost"
].iloc[0]

xgb_twin = main_results[
    main_results["model"]
    == "Digital Twin + XGBoost"
].iloc[0]


print("\nRandom Forest → Digital Twin + Random Forest")

print(
    f"AUROC: "
    f"{rf_main['auroc']:.4f} → "
    f"{rf_twin['auroc']:.4f}"
)

print(
    f"AUPRC: "
    f"{rf_main['auprc']:.4f} → "
    f"{rf_twin['auprc']:.4f}"
)

print(
    f"F1: "
    f"{rf_main['f1']:.4f} → "
    f"{rf_twin['f1']:.4f}"
)


print("\nXGBoost → Digital Twin + XGBoost")

print(
    f"AUROC: "
    f"{xgb_main['auroc']:.4f} → "
    f"{xgb_twin['auroc']:.4f}"
)

print(
    f"AUPRC: "
    f"{xgb_main['auprc']:.4f} → "
    f"{xgb_twin['auprc']:.4f}"
)

print(
    f"F1: "
    f"{xgb_main['f1']:.4f} → "
    f"{xgb_twin['f1']:.4f}"
)


# ============================================================
# BMI ABLATION EFFECT
# ============================================================

print("\n" + "=" * 80)
print("BMI ABLATION EFFECT")
print("=" * 80)


print(
    "\nOriginal XGBoost AUROC : "
    f"{xgb_main['auroc']:.4f}"
)

print(
    "No-BMI XGBoost AUROC   : "
    f"{0.5519:.4f}"
)

print(
    "\nOriginal XGBoost AUPRC : "
    f"{xgb_main['auprc']:.4f}"
)

print(
    "No-BMI XGBoost AUPRC   : "
    f"{0.0247:.4f}"
)


print(
    "\nDigital Twin XGBoost AUROC : "
    f"{xgb_twin['auroc']:.4f}"
)

print(
    "No-BMI Twin AUROC          : "
    f"{0.4917:.4f}"
)

print(
    "\nDigital Twin XGBoost AUPRC : "
    f"{xgb_twin['auprc']:.4f}"
)

print(
    "No-BMI Twin AUPRC          : "
    f"{0.0202:.4f}"
)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 80)

print(
    "Final research results saved to:"
)

print(
    OUTPUT_FILE
)

print("=" * 80)
