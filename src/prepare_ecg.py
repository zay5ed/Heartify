from pathlib import Path
import json

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"

SEED = 42


# Load deduplicated dataset
df = pd.read_csv(
    REPORT_DIR / "ecg_clean_manifest.csv"
)


# Assign numerical labels
CLASS_NAMES = [
    "abnormal_heartbeat",
    "history_of_mi",
    "myocardial_infarction",
    "normal"
]

CLASS_TO_IDX = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

df["target"] = df["label"].map(CLASS_TO_IDX)

assert df["target"].notna().all()
assert df["md5"].is_unique


# Split 70% training and 30% remaining
train_df, remaining_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["target"],
    random_state=SEED
)


# Split remaining data equally
val_df, test_df = train_test_split(
    remaining_df,
    test_size=0.50,
    stratify=remaining_df["target"],
    random_state=SEED
)


# Assign split names
train_df = train_df.assign(split="train")
val_df = val_df.assign(split="validation")
test_df = test_df.assign(split="test")


# Verify no exact duplicate leakage
train_hashes = set(train_df["md5"])
val_hashes = set(val_df["md5"])
test_hashes = set(test_df["md5"])

assert not train_hashes & val_hashes
assert not train_hashes & test_hashes
assert not val_hashes & test_hashes


# Combine into one manifest
final_df = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)

assert len(final_df) == len(df)


# Save dataset manifests
train_df.to_csv(
    REPORT_DIR / "ecg_train.csv",
    index=False
)

val_df.to_csv(
    REPORT_DIR / "ecg_validation.csv",
    index=False
)

test_df.to_csv(
    REPORT_DIR / "ecg_test.csv",
    index=False
)

final_df.to_csv(
    REPORT_DIR / "ecg_final_manifest.csv",
    index=False
)


# Save class mapping
with open(
    REPORT_DIR / "ecg_classes.json", "w"
) as file:

    json.dump(CLASS_TO_IDX, file, indent=4)


# Calculate class weights using training data only
counts = (
    train_df["target"]
    .value_counts()
    .reindex(range(len(CLASS_NAMES)))
)

assert counts.notna().all()
assert (counts > 0).all()

weights = len(train_df) / (
    len(CLASS_NAMES) * counts
)

weight_dict = {
    CLASS_NAMES[i]: float(weights[i])
    for i in range(len(CLASS_NAMES))
}

with open(
    REPORT_DIR / "ecg_class_weights.json", "w"
) as file:

    json.dump(weight_dict, file, indent=4)


# Display results
print("=" * 60)
print("HEARTIFY - ECG DATASET PREPARATION")
print("=" * 60)

print("\n--- CLASS MAPPING ---")
print(CLASS_TO_IDX)

print("\n--- DATASET SPLIT ---")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print("\n--- CLASS DISTRIBUTION ---")

distribution = pd.crosstab(
    final_df["label"],
    final_df["split"]
)

print(distribution)

print("\n--- TRAINING CLASS WEIGHTS ---")

for name, weight in weight_dict.items():
    print(f"{name}: {weight:.4f}")

print("\nExact duplicate leakage check: PASSED")

print("\nDataset manifests saved successfully.")