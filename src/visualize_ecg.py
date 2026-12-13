from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"

df = pd.read_csv(
    REPORT_DIR / "ecg_clean_manifest.csv"
)


classes = [
    "normal",
    "myocardial_infarction",
    "abnormal_heartbeat",
    "history_of_mi"
]


fig, axes = plt.subplots(
    4, 2,
    figsize=(14, 18)
)


for row, label in enumerate(classes):

    samples = df[
        df["label"] == label
    ].sample(
        n=2,
        random_state=42
    )

    for col, (_, record) in enumerate(
        samples.iterrows()
    ):

        image_path = ROOT / record["path"]

        with Image.open(image_path) as image:

            # Hide outer report regions for this preview.
            # This is not verified anonymisation.
            w, h = image.size

            preview = image.crop((
                int(w * 0.03),
                int(h * 0.25),
                int(w * 0.97),
                int(h * 0.90)
            ))

            axes[row, col].imshow(preview)

        axes[row, col].set_title(
            label.replace("_", " ").title()
        )

        axes[row, col].axis("off")


plt.suptitle(
    "Heartify - ECG Dataset Samples",
    fontsize=20,
    fontweight="bold"
)

plt.tight_layout(
    rect=[0, 0, 1, 0.97]
)

output_path = REPORT_DIR / "ecg_samples.png"

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("Sample visualisation saved:")
print(output_path)