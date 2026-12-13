import json
from pathlib import Path

from PIL import Image

from ecg_reliability import load_ecg_model, analyse_ecg
from reliability_score import reliability_decision
from predict import load_model, predict_patient


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"


CLASS_LABELS = {
    "abnormal_heartbeat": "Abnormal Heartbeat",
    "history_of_mi": "History of Myocardial Infarction",
    "myocardial_infarction": "Myocardial Infarction",
    "normal": "Normal"
}


CLINICAL_MODELS = {
    "Logistic Regression": "logistic",
    "Random Forest": "random_forest",
    "XGBoost": "xgboost"
}


# ==========================================
# LOAD RELIABILITY THRESHOLDS
# ==========================================

def load_thresholds():

    with open(
        REPORT_DIR / "reliability_thresholds.json"
    ) as file:

        return json.load(file)


# ==========================================
# INITIALISE ECG BACKEND
# ==========================================

def initialise_ecg():

    model, class_names, device = load_ecg_model()

    return {
        "model": model,
        "class_names": class_names,
        "device": device,
        "thresholds": load_thresholds()
    }


# ==========================================
# ECG PREDICTION AND RELIABILITY
# ==========================================

def predict_ecg(image, backend):

    image = image.convert("RGB")

    result = analyse_ecg(
        image=image,
        model=backend["model"],
        class_names=backend["class_names"],
        device=backend["device"]
    )

    thresholds = backend["thresholds"]

    decision = reliability_decision(
        result,
        thresholds["pre_threshold"]
    )

    result.update(decision)

    result["display_prediction"] = CLASS_LABELS[
        result["prediction"]
    ]

    result["softmax_accepted"] = (
        result["original_confidence"]
        >= thresholds["softmax_threshold"]
    )

    result["pre_threshold"] = thresholds[
        "pre_threshold"
    ]

    result["class_probabilities"] = {
        CLASS_LABELS[name]: float(probability)
        for name, probability in zip(
            backend["class_names"],
            result["probabilities"][0]
        )
    }

    return result


# ==========================================
# INITIALISE CLINICAL MODELS
# ==========================================

def initialise_clinical():

    return {
        display_name: load_model(model_name)
        for display_name, model_name
        in CLINICAL_MODELS.items()
    }


# ==========================================
# CLINICAL PREDICTION
# ==========================================

def predict_clinical(patient_data, models):

    results = []

    for name, model in models.items():

        prediction = predict_patient(
            model,
            patient_data
        )

        results.append({
            "model": name,
            "prediction": prediction["prediction"],
            "label": prediction["label"],
            "probability": prediction["probability"]
        })

    predicted_classes = {
        result["prediction"]
        for result in results
    }

    return {
        "results": results,
        "agreement": len(predicted_classes) == 1
    }