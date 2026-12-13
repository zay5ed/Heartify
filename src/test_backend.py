from pathlib import Path

import pandas as pd
from PIL import Image

from backend import (
    initialise_ecg,
    predict_ecg,
    initialise_clinical,
    predict_clinical
)


ROOT = Path(__file__).resolve().parents[1]


def main():

    print("=" * 60)
    print("HEARTIFY - UNIFIED BACKEND TEST")
    print("=" * 60)

    # ======================================
    # ECG BACKEND
    # ======================================

    print("\nLoading ECG backend...")

    ecg_backend = initialise_ecg()

    print("Device:", ecg_backend["device"])
    print("Classes:", ecg_backend["class_names"])
    print("Thresholds:", ecg_backend["thresholds"])

    validation = pd.read_csv(
        ROOT / "reports" / "ecg_validation.csv"
    )

    for label in ecg_backend["class_names"]:

        record = validation[
            validation["label"] == label
        ].iloc[0]

        image_path = ROOT / record["path"]

        with Image.open(image_path) as source:

            image = source.convert("RGB")

        result = predict_ecg(
            image,
            ecg_backend
        )

        print("\n" + "-" * 60)
        print("Actual:", record["label"])
        print("Predicted:", result["prediction"])
        print(
            "Confidence:",
            f"{result['original_confidence']:.2%}"
        )
        print(
            "Agreement:",
            f"{result['agreement']:.2%}"
        )
        print(
            "PRE Score:",
            f"{result['reliability_score']:.4f}"
        )
        print("Decision:", result["decision"])

        print("\nClass probabilities:")

        for name, probability in (
            result["class_probabilities"].items()
        ):

            print(f"  {name}: {probability:.2%}")

    # ======================================
    # CLINICAL BACKEND
    # ======================================

    print("\n" + "=" * 60)
    print("CLINICAL BACKEND TEST")
    print("=" * 60)

    clinical_models = initialise_clinical()

    patient_data = {
        "age": 63,
        "sex": 1,
        "cp": 3,
        "trestbps": 145,
        "chol": 233,
        "fbs": 1,
        "restecg": 2,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 2.3,
        "slope": 3,
        "ca": 0,
        "thal": 6
    }

    clinical_result = predict_clinical(
        patient_data,
        clinical_models
    )

    for result in clinical_result["results"]:

        print(
            f"{result['model']}: "
            f"{result['label']} | "
            f"{result['probability']:.2%}"
        )

    print(
        "\nModel agreement:",
        clinical_result["agreement"]
    )

    print("\nUnified backend test completed.")


if __name__ == "__main__":
    main()