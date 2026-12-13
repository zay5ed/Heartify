from pathlib import Path

import pandas as pd

from PIL import Image

from ecg_reliability import (
    load_ecg_model,
    analyse_ecg
)


ROOT = Path(__file__).resolve().parents[1]


# Load trained neural network
model, class_names, device = load_ecg_model()


# Load previous validation predictions
df = pd.read_csv(
    ROOT / "reports" /
    "ecg_validation_predictions.csv"
)


# Select four correctly classified images
correct_samples = (
    df[df["correct"] == True]
    .groupby("label")
    .head(1)
)


# Select all incorrectly classified images
incorrect_samples = df[
    df["correct"] == False
]


samples = pd.concat([
    correct_samples,
    incorrect_samples
])


print("=" * 60)
print("HEARTIFY - RELIABILITY ENGINE TEST")
print("=" * 60)

print("Device:", device)
print("Images selected:", len(samples))


for index, row in samples.iterrows():

    image_path = ROOT / row["path"]

    with Image.open(image_path) as source:

        image = source.convert("RGB")

    result = analyse_ecg(
        image,
        model,
        class_names,
        device
    )

    print("\n" + "-" * 60)

    print("Actual class:", row["label"])

    print(
        "Predicted class:",
        result["prediction"]
    )

    print(
        "Correct:",
        row["label"] == result["prediction"]
    )

    print(
        f"Original confidence: "
        f"{result['original_confidence']:.4f}"
    )

    print(
        f"Prediction agreement: "
        f"{result['agreement']:.4f}"
    )

    print(
        f"Mean confidence: "
        f"{result['mean_confidence']:.4f}"
    )

    print(
        f"Confidence std: "
        f"{result['confidence_std']:.4f}"
    )

    print(
        f"Predictive entropy: "
        f"{result['entropy']:.4f}"
    )

    print("\nVariant predictions:")

    for variant in result["variant_results"]:

        print(
            f"  {variant['variant']:24s} "
            f"{variant['prediction']:24s} "
            f"{variant['confidence']:.4f}"
        )


print("\nReliability engine test completed.")