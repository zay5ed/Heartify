from pathlib import Path
from itertools import combinations

import pandas as pd
import imagehash


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"

THRESHOLD = 4


# Load the 491 unique images
df = pd.read_csv(
    REPORT_DIR / "ecg_clean_manifest.csv"
)

df = df.reset_index(drop=True)

print("=" * 60)
print("HEARTIFY - NEAR DUPLICATE AUDIT")
print("=" * 60)

print("Images being compared:", len(df))


# Convert stored strings back into perceptual hashes
hashes = [
    imagehash.hex_to_hash(value)
    for value in df["phash"]
]


# Compare every possible pair
pairs = []

for i, j in combinations(range(len(df)), 2):

    distance = hashes[i] - hashes[j]

    if distance <= THRESHOLD:

        pairs.append({
            "image_1": df.loc[i, "path"],
            "image_2": df.loc[j, "path"],
            "label_1": df.loc[i, "label"],
            "label_2": df.loc[j, "label"],
            "distance": distance
        })


# Convert results into a table
pairs_df = pd.DataFrame(
    pairs,
    columns=[
        "image_1",
        "image_2",
        "label_1",
        "label_2",
        "distance"
    ]
)

pairs_df = pairs_df.sort_values("distance")

print("\nTotal possible image pairs:",
      len(df) * (len(df) - 1) // 2)

print("Potential near-duplicate pairs:",
      len(pairs_df))


if not pairs_df.empty:

    print("\n--- HAMMING DISTANCE DISTRIBUTION ---")
    print(
        pairs_df["distance"]
        .value_counts()
        .sort_index()
    )

    same_class = pairs_df[
        pairs_df["label_1"] == pairs_df["label_2"]
    ]

    cross_class = pairs_df[
        pairs_df["label_1"] != pairs_df["label_2"]
    ]

    print("\nSame-class pairs:", len(same_class))
    print("Cross-class pairs:", len(cross_class))

    print("\n--- FIRST 10 MATCHES ---")

    print(
        pairs_df[
            ["label_1", "label_2", "distance"]
        ].head(10).to_string(index=False)
    )


pairs_df.to_csv(
    REPORT_DIR / "ecg_near_duplicate_pairs.csv",
    index=False
)

print("\nNear-duplicate report saved.")
print("Audit completed.")