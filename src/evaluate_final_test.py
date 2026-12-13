from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score
)

from reliability_score import (
    calculate_reliability_score
)


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"


# ==========================================
# LOAD FROZEN VALIDATION THRESHOLDS
# ==========================================

with open(
    REPORT_DIR / "reliability_thresholds.json"
) as file:

    config = json.load(file)


assert config["selected_using"] == "validation"
assert config["score_version"] == "equal_weight_v1"

softmax_threshold = config["softmax_threshold"]
pre_threshold = config["pre_threshold"]


# ==========================================
# LOAD TEST RESULTS
# ==========================================

df = pd.read_csv(
    REPORT_DIR / "ecg_test_reliability.csv"
)

df["correct"] = (
    df["actual_label"] == df["predicted_label"]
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
correct = df["correct"].to_numpy(dtype=bool)

total_correct = int(correct.sum())
total_incorrect = total - total_correct


print("=" * 60)
print("HEARTIFY - INDEPENDENT TEST EVALUATION")
print("=" * 60)

print("Test images:", total)
print("Correct:", total_correct)
print("Incorrect:", total_incorrect)

print("\nFrozen Softmax threshold:", softmax_threshold)
print("Frozen PRE threshold:", pre_threshold)


# ==========================================
# BASELINE CLASSIFICATION PERFORMANCE
# ==========================================

print("\n--- CLASSIFICATION REPORT ---")

class_names = [
    "abnormal_heartbeat",
    "history_of_mi",
    "myocardial_infarction",
    "normal"
]

print(
    classification_report(
        df["actual_label"],
        df["predicted_label"],
        labels=class_names,
        digits=4,
        zero_division=0
    )
)


# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate_selection(accepted, method):

    accepted = np.asarray(
        accepted,
        dtype=bool
    )

    n = int(accepted.sum())

    ca = int((accepted & correct).sum())
    ia = int((accepted & ~correct).sum())

    cr = int((~accepted & correct).sum())
    ir = int((~accepted & ~correct).sum())

    return {
        "method": method,
        "accepted": n,
        "coverage": n / total,
        "selective_accuracy":
            ca / n if n else np.nan,
        "selective_risk":
            ia / n if n else np.nan,
        "correct_accepted": ca,
        "incorrect_accepted": ia,
        "correct_rejected": cr,
        "incorrect_rejected": ir,
        "error_detection_rate":
            ir / total_incorrect
            if total_incorrect else np.nan,
        "false_rejection_rate":
            cr / total_correct
            if total_correct else np.nan
    }


# ==========================================
# APPLY FROZEN THRESHOLDS
# ==========================================

df["softmax_accepted"] = (
    df["original_confidence"]
    >= softmax_threshold
)

df["pre_accepted"] = (
    df["reliability_score"]
    >= pre_threshold
)

baseline = evaluate_selection(
    np.ones(total, dtype=bool),
    "ResNet-18"
)

softmax = evaluate_selection(
    df["softmax_accepted"],
    "Softmax"
)

pre = evaluate_selection(
    df["pre_accepted"],
    "Heartify PRE"
)

operating_results = pd.DataFrame([
    baseline,
    softmax,
    pre
])

print("\n--- FROZEN THRESHOLD PERFORMANCE ---")

print(
    operating_results.round(4)
    .to_string(index=False)
)


# ==========================================
# EQUAL COVERAGE COMPARISON
# ==========================================

def top_k_mask(column, k):

    order = np.argsort(
        -df[column].to_numpy(),
        kind="stable"
    )

    mask = np.zeros(total, dtype=bool)
    mask[order[:k]] = True

    return mask


records = []

for target in [
    1.00, 0.95, 0.90, 0.85, 0.80, 0.70
]:

    k = round(total * target)

    for method, column in [
        ("Softmax", "original_confidence"),
        ("Heartify PRE", "reliability_score")
    ]:

        result = evaluate_selection(
            top_k_mask(column, k),
            method
        )

        result["target_coverage"] = target
        records.append(result)


comparison = pd.DataFrame(records)

print("\n--- EQUAL COVERAGE COMPARISON ---")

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
# AUROC AND RISK-COVERAGE ANALYSIS
# ==========================================

curve_records = []
summary_records = []

for method, column in [
    ("Softmax", "original_confidence"),
    ("Heartify PRE", "reliability_score")
]:

    risks = []

    for k in range(1, total + 1):

        result = evaluate_selection(
            top_k_mask(column, k),
            method
        )

        risks.append(
            result["selective_risk"]
        )

        curve_records.append(result)

    auc = (
        roc_auc_score(
            (~correct).astype(int),
            1 - df[column]
        )
        if total_correct and total_incorrect
        else np.nan
    )

    summary_records.append({
        "method": method,
        "error_detection_auroc": auc,
        "aurc": float(np.mean(risks))
    })


curves = pd.DataFrame(curve_records)
summary = pd.DataFrame(summary_records)

print("\n--- FINAL RELIABILITY METRICS ---")

print(
    summary.round(6)
    .to_string(index=False)
)


# ==========================================
# PER-CLASS REJECTION ANALYSIS
# ==========================================

class_records = []

for label, group in df.groupby("actual_label"):

    accepted = group[group["pre_accepted"]]

    class_records.append({

        "class": label,

        "total": len(group),

        "baseline_correct":
            int(group["correct"].sum()),

        "accepted": len(accepted),

        "rejected":
            len(group) - len(accepted),

        "incorrect_accepted":
            int((~accepted["correct"]).sum()),

        "coverage":
            len(accepted) / len(group),

        "selective_accuracy":
            accepted["correct"].mean()
            if len(accepted) else np.nan
    })


class_results = pd.DataFrame(class_records)

print("\n--- PER-CLASS PRE PERFORMANCE ---")

print(
    class_results.round(4)
    .to_string(index=False)
)


# ==========================================
# REMAINING INCORRECT ACCEPTED PREDICTIONS
# ==========================================

remaining_errors = df[
    df["pre_accepted"] & ~df["correct"]
]

print("\n--- REMAINING ACCEPTED ERRORS ---")

print(
    remaining_errors[[
        "actual_label",
        "predicted_label",
        "original_confidence",
        "agreement",
        "reliability_score"
    ]].round(4).to_string(index=False)
)


# ==========================================
# TEST RISK-COVERAGE GRAPH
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
plt.title("Heartify - Test Risk Coverage Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "ecg_test_risk_coverage.png",
    dpi=200
)

plt.close()


# ==========================================
# TEST CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    df["actual_label"],
    df["predicted_label"],
    labels=class_names
)

fig, ax = plt.subplots(figsize=(9, 7))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=35
)

ax.set_title(
    "Heartify - ECG Test Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "ecg_test_confusion_matrix.png",
    dpi=200
)

plt.close()


# ==========================================
# SAVE ALL FINAL REPORTS
# ==========================================

outputs = {
    "ecg_test_scored.csv": df,
    "ecg_test_operating_results.csv":
        operating_results,
    "ecg_test_reliability_comparison.csv":
        comparison,
    "ecg_test_risk_coverage.csv": curves,
    "ecg_test_reliability_summary.csv": summary,
    "ecg_test_per_class.csv": class_results,
    "ecg_test_remaining_errors.csv":
        remaining_errors
}

for filename, dataframe in outputs.items():

    dataframe.to_csv(
        REPORT_DIR / filename,
        index=False
    )


print("\nAll final test reports saved.")
print("Original thresholds remain unchanged.")
print("Independent test evaluation completed.")