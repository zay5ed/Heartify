from pathlib import Path
import argparse
import time

import pandas as pd
import numpy as np

from PIL import Image

from ecg_reliability import (
    load_ecg_model,
    analyse_ecg
)


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"


parser = argparse.ArgumentParser()

parser.add_argument(
    "--split",
    choices=["validation", "test"],
    default="validation"
)

args = parser.parse_args()


model, class_names, device = load_ecg_model()


df = pd.read_csv(
    REPORT_DIR / f"ecg_{args.split}.csv"
)


results = []
variant_records = []

start = time.time()


print("=" * 60)
print("HEARTIFY - FULL RELIABILITY EVALUATION")
print("=" * 60)

print("Device:", device)
print("Dataset:", args.split)
print("Images:", len(df))


for index, row in df.iterrows():

    image_path = ROOT / row["path"]

    with Image.open(image_path) as source:

        image = source.convert("RGB")

    result = analyse_ecg(
        image,
        model,
        class_names,
        device
    )

    correct = (
        row["label"] == result["prediction"]
    )

    results.append({

        "path": row["path"],

        "actual_label": row["label"],

        "predicted_label":
            result["prediction"],

        "correct": correct,

        "original_confidence":
            result["original_confidence"],

        "agreement":
            result["agreement"],

        "mean_confidence":
            result["mean_confidence"],

        "confidence_std":
            result["confidence_std"],

        "entropy":
            result["entropy"]
    })

    for variant in result["variant_results"]:

        variant_records.append({

            "path": row["path"],

            "actual_label": row["label"],

            "variant": variant["variant"],

            "prediction": variant["prediction"],

            "confidence": variant["confidence"],

            "original_class_confidence":
                variant["original_class_confidence"],

            "correct":
                variant["prediction"] == row["label"]
        })

    if (index + 1) % 10 == 0:

        print(
            f"Processed {index + 1}/{len(df)}",
            flush=True
        )


results_df = pd.DataFrame(results)

variants_df = pd.DataFrame(variant_records)


# Verify original predictions match baseline
baseline_path = (
    REPORT_DIR /
    f"ecg_{args.split}_predictions.csv"
)

if baseline_path.exists():

    baseline = pd.read_csv(baseline_path)

    comparison = results_df.merge(
        baseline[["path", "predicted_label"]],
        on="path",
        suffixes=("_pre", "_baseline"),
        validate="one_to_one"
    )

    matches = (
        comparison["predicted_label_pre"]
        == comparison["predicted_label_baseline"]
    )

    print("\n--- BASELINE CONSISTENCY ---")

    print(
        f"Matching predictions: "
        f"{matches.sum()}/{len(df)}"
    )

    if (
        len(comparison) != len(df)
        or not matches.all()
    ):

        raise RuntimeError(
            "Original predictions differ from baseline."
        )


# Save results
results_df.to_csv(
    REPORT_DIR /
    f"ecg_{args.split}_reliability.csv",
    index=False
)

variants_df.to_csv(
    REPORT_DIR /
    f"ecg_{args.split}_variants.csv",
    index=False
)


print("\n--- BASELINE PERFORMANCE ---")

print(
    "Correct:",
    int(results_df["correct"].sum())
)

print(
    "Incorrect:",
    int((~results_df["correct"]).sum())
)

print(
    f"Accuracy: "
    f"{results_df['correct'].mean():.4f}"
)


# Compare reliability measurements
metrics = [

    "original_confidence",
    "agreement",
    "mean_confidence",
    "confidence_std",
    "entropy"
]


print("\n--- CORRECT VS INCORRECT ---")

print(
    results_df.groupby("correct")[metrics]
    .mean()
    .round(4)
    .to_string()
)


# Measure accuracy under each perturbation
print("\n--- PERTURBATION ACCURACY ---")

variant_accuracy = (
    variants_df.groupby("variant")["correct"]
    .agg(["sum", "count", "mean"])
)

print(
    variant_accuracy.round(4).to_string()
)


# Per-class robustness
print("\n--- PER-CLASS MEAN AGREEMENT ---")

print(
    results_df.groupby("actual_label")["agreement"]
    .mean()
    .round(4)
    .to_string()
)


# Identify confidently incorrect predictions
high_confidence_errors = results_df[
    (~results_df["correct"]) &
    (results_df["original_confidence"] >= 0.90)
]

print("\n--- HIGH CONFIDENCE ERRORS ---")

print(
    high_confidence_errors[
        [
            "actual_label",
            "predicted_label",
            "original_confidence",
            "agreement",
            "mean_confidence",
            "entropy"
        ]
    ].round(4).to_string(index=False)
)


print(
    f"\nTotal inference time: "
    f"{time.time() - start:.2f} seconds"
)

print("\nReliability reports saved successfully.")