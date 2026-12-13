from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"

THRESHOLD = 0.98

df = pd.read_csv(
    REPORT_DIR / "ecg_clean_manifest.csv"
)

df = df.reset_index(drop=True)


# Extract waveform region
def extract_waveform(path):

    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(f"Cannot read {path}")

    h, w = image.shape[:2]

    # Same provisional crop used in visualisation
    image = image[
        int(h * 0.25):int(h * 0.90),
        int(w * 0.03):int(w * 0.97)
    ]

    # Convert RGB/BGR image into grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Emphasise dark waveform pixels
    waveform = np.clip(
        (180.0 - gray.astype(np.float32)) / 180.0,
        0,
        1
    )

    # Resize to a common representation
    waveform = cv2.resize(
        waveform,
        (352, 176),
        interpolation=cv2.INTER_AREA
    )

    return waveform


print("=" * 60)
print("HEARTIFY - WAVEFORM SIMILARITY AUDIT")
print("=" * 60)

features = []

for i, row in df.iterrows():

    waveform = extract_waveform(
        ROOT / row["path"]
    )

    vector = waveform.flatten()

    norm = np.linalg.norm(vector)

    vector = vector / max(norm, 1e-8)

    features.append(vector)

    if (i + 1) % 100 == 0:
        print(f"Processed {i + 1}/{len(df)}")


# Convert all feature vectors into a matrix
features = np.array(
    features,
    dtype=np.float32
)

print("\nFeature matrix:", features.shape)


# Compare every image with every other image
similarity = features @ features.T

# Ignore self-comparisons and repeated pairs
i_indices, j_indices = np.triu_indices(
    len(df),
    k=1
)

scores = similarity[i_indices, j_indices]

pairs = pd.DataFrame({
    "image_1": df.iloc[i_indices]["path"].to_numpy(),
    "image_2": df.iloc[j_indices]["path"].to_numpy(),
    "label_1": df.iloc[i_indices]["label"].to_numpy(),
    "label_2": df.iloc[j_indices]["label"].to_numpy(),
    "similarity": scores
})

pairs = pairs.sort_values(
    "similarity",
    ascending=False
)

print("\n--- SIMILARITY DISTRIBUTION ---")

for threshold in [0.90, 0.95, 0.98, 0.99]:

    count = (
        pairs["similarity"] >= threshold
    ).sum()

    print(f"Similarity >= {threshold}: {count}")


candidates = pairs[
    pairs["similarity"] >= THRESHOLD
].copy()

print("\nHigh-similarity candidates:", len(candidates))

print("\n--- TOP 10 MATCHES ---")

print(
    pairs[
        ["label_1", "label_2", "similarity"]
    ].head(10).to_string(index=False)
)

cross_class = candidates[
    candidates["label_1"] != candidates["label_2"]
]

print("\nCross-class candidates:", len(cross_class))


# Save candidate pairs
candidates.to_csv(
    REPORT_DIR / "ecg_waveform_candidates.csv",
    index=False
)

pairs.head(100).to_csv(
    REPORT_DIR / "ecg_top_similarity_pairs.csv",
    index=False
)


# Visualise the 5 most similar pairs
top = pairs.head(5)

fig, axes = plt.subplots(
    len(top),
    2,
    figsize=(12, 3 * len(top)),
    squeeze=False
)

for r, (_, pair) in enumerate(top.iterrows()):

    for c in range(2):

        path = ROOT / pair[f"image_{c + 1}"]

        waveform = extract_waveform(path)

        axes[r, c].imshow(
            waveform,
            cmap="gray_r",
            vmin=0,
            vmax=1
        )

        axes[r, c].set_title(
            f"{pair[f'label_{c + 1}']} | "
            f"{pair['similarity']:.4f}"
        )

        axes[r, c].axis("off")


plt.tight_layout()

plt.savefig(
    REPORT_DIR / "ecg_similarity_preview.png",
    dpi=150
)

plt.close()

print("\nWaveform similarity audit completed.")