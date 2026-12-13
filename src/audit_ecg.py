from pathlib import Path
import hashlib
from collections import Counter

import pandas as pd
from PIL import Image
import imagehash


# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ecg" / "raw"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)


# Map original folder names to simpler class labels
CLASS_MAP = {
    "ECG Images of Patient that have abnormal heartbeat (233x12=2796)":
        "abnormal_heartbeat",

    "Normal Person ECG Images (284x12=3408)":
        "normal",

    "ECG Images of Myocardial Infarction Patients (240x12=2880)":
        "myocardial_infarction",

    "ECG Images of Patient that have History of MI (172x12=2064)":
        "history_of_mi"
}


# Generate an exact file fingerprint
def calculate_md5(path):
    with open(path, "rb") as file:
        return hashlib.md5(file.read()).hexdigest()


# Identify the class from the parent folders
def get_label(path):
    for folder in path.parts:
        if folder in CLASS_MAP:
            return CLASS_MAP[folder]

    return "unknown"


# Find all image files
extensions = {".jpg", ".jpeg", ".png"}

image_paths = sorted([
    path for path in DATA_DIR.rglob("*")
    if path.is_file()
    and path.suffix.lower() in extensions
])

print("=" * 60)
print("HEARTIFY - ECG DATASET AUDIT")
print("=" * 60)

print(f"\nTotal images found: {len(image_paths)}")

if not image_paths:
    raise RuntimeError("No ECG images found.")


# Inspect every image
records = []
corrupted = []

for index, path in enumerate(image_paths, start=1):

    try:
        with Image.open(path) as image:

            image.load()

            width, height = image.size
            mode = image.mode

            perceptual_hash = str(
                imagehash.phash(image)
            )

        records.append({
            "path": str(path.relative_to(ROOT)),
            "label": get_label(path),
            "width": width,
            "height": height,
            "mode": mode,
            "md5": calculate_md5(path),
            "phash": perceptual_hash
        })

    except Exception as error:
        corrupted.append({
            "path": str(path.relative_to(ROOT)),
            "error": str(error)
        })

    if index % 100 == 0:
        print(f"Processed {index}/{len(image_paths)} images")


# Convert collected information into a DataFrame
df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError("No readable images found.")


# Display dataset information
print("\n--- CLASS DISTRIBUTION ---")
print(df["label"].value_counts())

print("\n--- IMAGE DIMENSIONS ---")
print(df.groupby(["width", "height"]).size())

print("\n--- IMAGE COLOUR MODES ---")
print(df["mode"].value_counts())

print("\n--- CORRUPTED IMAGES ---")
print(len(corrupted))


# Detect exact duplicates
duplicate_mask = df.duplicated(
    subset="md5",
    keep=False
)

duplicate_images = df[duplicate_mask]

unique_df = df.drop_duplicates(
    subset="md5",
    keep="first"
)

print("\n--- EXACT DUPLICATE ANALYSIS ---")

print("Readable images:", len(df))

print(
    "Images involved in duplicate groups:",
    len(duplicate_images)
)

print(
    "Redundant exact copies:",
    len(df) - len(unique_df)
)

print(
    "Unique images:",
    len(unique_df)
)


# Detect conflicting labels
label_counts = df.groupby("md5")["label"].nunique()

conflicting_hashes = label_counts[
    label_counts > 1
].index

conflicts = df[
    df["md5"].isin(conflicting_hashes)
]

print("\n--- LABEL CONFLICTS ---")
print("Conflicting hash groups:", len(conflicting_hashes))


# Exclude conflicting groups from provisional dataset
clean_df = unique_df[
    ~unique_df["md5"].isin(conflicting_hashes)
].copy()

clean_df = clean_df[
    clean_df["label"] != "unknown"
]

print("\n--- PROVISIONAL CLEAN CLASS DISTRIBUTION ---")
print(clean_df["label"].value_counts())

print("\nProvisional clean images:", len(clean_df))


# Save reports
df.to_csv(
    REPORT_DIR / "ecg_audit.csv",
    index=False
)

duplicate_images.to_csv(
    REPORT_DIR / "ecg_exact_duplicates.csv",
    index=False
)

conflicts.to_csv(
    REPORT_DIR / "ecg_label_conflicts.csv",
    index=False
)

clean_df.to_csv(
    REPORT_DIR / "ecg_clean_manifest.csv",
    index=False
)

pd.DataFrame(
    corrupted,
    columns=["path", "error"]
).to_csv(
    REPORT_DIR / "ecg_corrupted.csv",
    index=False
)

print("\nReports saved successfully.")
print("ECG dataset audit completed.")