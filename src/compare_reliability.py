from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score

from reliability_score import (
    calculate_reliability_score
)


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"


# ==========================================
# LOAD VALIDATION RESULTS
# ==========================================

df = pd.read_csv(
    REPORT_DIR / "ecg_validation_reliability.csv"
)

df["reliability_score"] = (
    calculate_reliability_score(
        df["original_confidence"],
        df["agreement"],
        df["mean_confidence"],
        df["confidence_std"],
        df["entropy"]
    )
)

total = len(df)
total_correct = int(df["correct"].sum())
total_incorrect = total - total_correct


# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate_selection(data, accepted, method):

    accepted = np.asarray(
        accepted,
        dtype=bool
    )

    correct = data["correct"].to_numpy(
        dtype=bool
    )

    accepted_count = int(accepted.sum())

    correct_accepted = int(
        (accepted & correct).sum()
    )

    incorrect_accepted = int(
        (accepted & ~correct).sum()
    )

    correct_rejected = int(
        (~accepted & correct).sum()
    )

    incorrect_rejected = int(
        (~accepted & ~correct).sum()
    )

    return {

        "method": method,

        "accepted": accepted_count,

        "coverage":
            accepted_count / len(data),

        "selective_accuracy":
            correct_accepted / accepted_count
            if accepted_count else np.nan,

        "selective_risk":
            incorrect_accepted / accepted_count
            if accepted_count else np.nan,

        "correct_accepted":
            correct_accepted,

        "incorrect_accepted":
            incorrect_accepted,

        "correct_rejected":
            correct_rejected,

        "incorrect_rejected":
            incorrect_rejected,

        "error_detection_rate":
            incorrect_rejected / total_incorrect
            if total_incorrect else np.nan,

        "false_rejection_rate":
            correct_rejected / total_correct
            if total_correct else np.nan
    }


# ==========================================
# RANKING FUNCTION
# ==========================================

def top_k_mask(data, column, k):

    scores = data[column].to_numpy()

    order = np.argsort(
        -scores,
        kind="stable"
    )

    accepted = np.zeros(
        len(data),
        dtype=bool
    )

    accepted[order[:k]] = True

    return accepted


# ==========================================
# BASELINE CLASSIFIER
# ==========================================

baseline = evaluate_selection(
    df,
    np.ones(total, dtype=bool),
    "ResNet-18"
)


print("=" * 60)
print("HEARTIFY - RELIABILITY COMPARISON")
print("=" * 60)

print("Validation images:", total)
print("Correct predictions:", total_correct)
print("Incorrect predictions:", total_incorrect)

print("\n--- BASELINE ---")

print(
    f"Accuracy: "
    f"{baseline['selective_accuracy']:.4f}"
)


# ==========================================
# EQUAL-COVERAGE COMPARISON
# ==========================================

target_coverages = [
    1.00,
    0.95,
    0.90,
    0.85,
    0.80,
    0.70
]

records = []

for target in target_coverages:

    k = round(total * target)

    for method, column in [

        ("Softmax", "original_confidence"),

        ("Heartify PRE", "reliability_score")
    ]:

        accepted = top_k_mask(
            df,
            column,
            k
        )

        result = evaluate_selection(
            df,
            accepted,
            method
        )

        result["target_coverage"] = target

        records.append(result)


comparison = pd.DataFrame(records)


print("\n--- EQUAL-COVERAGE COMPARISON ---")

print(
    comparison[[
        "method",
        "coverage",
        "selective_accuracy",
        "incorrect_accepted",
        "incorrect_rejected",
        "correct_rejected"
    ]].round(4).to_string(index=False)
)


# ==========================================
# ERROR DETECTION AUROC
# ==========================================

incorrect = (
    ~df["correct"].to_numpy(dtype=bool)
).astype(int)

softmax_auc = roc_auc_score(
    incorrect,
    1 - df["original_confidence"]
)

pre_auc = roc_auc_score(
    incorrect,
    1 - df["reliability_score"]
)


print("\n--- ERROR DETECTION AUROC ---")

print(f"Softmax: {softmax_auc:.4f}")
print(f"Heartify PRE: {pre_auc:.4f}")


# ==========================================
# COMPLETE RISK-COVERAGE CURVES
# ==========================================

curve_records = []

for method, column in [

    ("Softmax", "original_confidence"),

    ("Heartify PRE", "reliability_score")
]:

    for k in range(1, total + 1):

        accepted = top_k_mask(
            df,
            column,
            k
        )

        result = evaluate_selection(
            df,
            accepted,
            method
        )

        curve_records.append(result)


curves = pd.DataFrame(curve_records)


# ==========================================
# AREA UNDER RISK-COVERAGE CURVE
# ==========================================

print("\n--- AURC (LOWER IS BETTER) ---")

aurc_results = {}

for method in ["Softmax", "Heartify PRE"]:

    subset = curves[
        curves["method"] == method
    ]

    aurc = float(
        subset["selective_risk"].mean()
    )

    aurc_results[method] = aurc

    print(f"{method}: {aurc:.6f}")


# ==========================================
# SELECT OPERATIONAL THRESHOLDS
# ==========================================

# Retain at least 80% of validation images.
# Among eligible thresholds, minimise
# incorrect accepted predictions.
# Break ties by retaining more images.

MIN_COVERAGE = 0.80


def select_threshold(data, column, method):

    candidates = []

    for threshold in sorted(
        data[column].unique()
    ):

        accepted = (
            data[column] >= threshold
        )

        result = evaluate_selection(
            data,
            accepted,
            method
        )

        if result["coverage"] >= MIN_COVERAGE:

            result["threshold"] = float(
                threshold
            )

            candidates.append(result)

    best = min(
        candidates,
        key=lambda x: (
            x["incorrect_accepted"],
            -x["coverage"]
        )
    )

    return best


softmax_best = select_threshold(
    df,
    "original_confidence",
    "Softmax"
)

pre_best = select_threshold(
    df,
    "reliability_score",
    "Heartify PRE"
)


print("\n--- SELECTED THRESHOLDS ---")

for result in [softmax_best, pre_best]:

    print("\nMethod:", result["method"])

    print(
        f"Threshold: "
        f"{result['threshold']:.6f}"
    )

    print(
        f"Coverage: "
        f"{result['coverage']:.4f}"
    )

    print(
        f"Selective accuracy: "
        f"{result['selective_accuracy']:.4f}"
    )

    print(
        "Incorrect accepted:",
        result["incorrect_accepted"]
    )

    print(
        "Incorrect rejected:",
        result["incorrect_rejected"]
    )

    print(
        "Correct rejected:",
        result["correct_rejected"]
    )


# ==========================================
# SAVE FROZEN THRESHOLDS
# ==========================================

config = {

    "selected_using": "validation",

    "minimum_validation_coverage":
        MIN_COVERAGE,

    "softmax_threshold":
        softmax_best["threshold"],

    "pre_threshold":
        pre_best["threshold"],

    "score_version": "equal_weight_v1"
}

with open(
    REPORT_DIR / "reliability_thresholds.json",
    "w"
) as file:

    json.dump(
        config,
        file,
        indent=4
    )


# ==========================================
# RISK-COVERAGE GRAPH
# ==========================================

plt.figure(figsize=(9, 6))

for method in ["Softmax", "Heartify PRE"]:

    subset = curves[
        curves["method"] == method
    ]

    plt.plot(
        subset["coverage"] * 100,
        subset["selective_risk"] * 100,
        label=method,
        linewidth=2
    )

plt.xlabel("Coverage (%)")
plt.ylabel("Selective risk (%)")

plt.title(
    "Heartify - Risk Coverage Comparison"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "ecg_risk_coverage.png",
    dpi=200
)

plt.close()


# ==========================================
# SCORE DISTRIBUTION GRAPH
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

for ax, column, title in [

    (
        axes[0],
        "original_confidence",
        "Softmax Confidence"
    ),

    (
        axes[1],
        "reliability_score",
        "Heartify PRE Score"
    )
]:

    ax.hist(
        df.loc[df["correct"], column],
        bins=np.linspace(0, 1, 16),
        alpha=0.65,
        density=True,
        label="Correct"
    )

    ax.hist(
        df.loc[~df["correct"], column],
        bins=np.linspace(0, 1, 16),
        alpha=0.65,
        density=True,
        label="Incorrect"
    )

    ax.set_title(title)
    ax.set_xlabel("Score")
    ax.set_ylabel("Density")
    ax.legend()

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "ecg_score_distribution.png",
    dpi=200
)

plt.close()


# ==========================================
# SAVE EXPERIMENTAL RESULTS
# ==========================================

df.to_csv(
    REPORT_DIR / "ecg_validation_scored.csv",
    index=False
)

comparison.to_csv(
    REPORT_DIR / "ecg_reliability_comparison.csv",
    index=False
)

curves.to_csv(
    REPORT_DIR / "ecg_risk_coverage.csv",
    index=False
)

pd.DataFrame([
    softmax_best,
    pre_best
]).to_csv(
    REPORT_DIR / "ecg_selected_thresholds.csv",
    index=False
)

pd.DataFrame([

    {
        "method": "Softmax",
        "error_detection_auroc": softmax_auc,
        "aurc": aurc_results["Softmax"]
    },

    {
        "method": "Heartify PRE",
        "error_detection_auroc": pre_auc,
        "aurc": aurc_results["Heartify PRE"]
    }

]).to_csv(
    REPORT_DIR / "ecg_reliability_summary.csv",
    index=False
)

print("\nAll comparison reports saved.")
print("Reliability thresholds saved.")
print("Experiment completed successfully.")