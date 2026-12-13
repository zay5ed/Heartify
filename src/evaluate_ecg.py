from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score
)

from ecg_dataset import ECGDataset
from ecg_model import build_model


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"


# Choose dataset to evaluate
parser = argparse.ArgumentParser()

parser.add_argument(
    "--split",
    choices=["validation", "test"],
    default="validation"
)

args = parser.parse_args()


# Select device
device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


# Load saved checkpoint
checkpoint = torch.load(
    MODEL_DIR / "ecg_resnet18.pt",
    map_location="cpu",
    weights_only=True
)

class_names = checkpoint["class_names"]

model = build_model(
    num_classes=len(class_names),
    pretrained=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()


# Load evaluation dataset
dataset = ECGDataset(
    REPORT_DIR / f"ecg_{args.split}.csv",
    training=False
)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)


actual_labels = []
predictions = []
probabilities = []


# Perform inference
with torch.inference_mode():

    for images, labels in loader:

        images = images.to(device)

        logits = model(images)

        probs = torch.softmax(
            logits,
            dim=1
        )

        predicted = probs.argmax(dim=1)

        actual_labels.extend(
            labels.tolist()
        )

        predictions.extend(
            predicted.cpu().tolist()
        )

        probabilities.extend(
            probs.cpu().tolist()
        )


actual_labels = np.array(actual_labels)
predictions = np.array(predictions)
probabilities = np.array(probabilities)

class_ids = list(range(len(class_names)))


# Calculate evaluation metrics
accuracy = accuracy_score(
    actual_labels,
    predictions
)

macro_f1 = f1_score(
    actual_labels,
    predictions,
    labels=class_ids,
    average="macro",
    zero_division=0
)

balanced_acc = balanced_accuracy_score(
    actual_labels,
    predictions
)

auc = roc_auc_score(
    actual_labels,
    probabilities,
    labels=class_ids,
    multi_class="ovr",
    average="macro"
)


print("=" * 60)
print("HEARTIFY - ECG MODEL EVALUATION")
print("=" * 60)

print("Device:", device)
print("Dataset:", args.split)
print("Images:", len(dataset))
print("Checkpoint epoch:", checkpoint["epoch"])

print("\n--- OVERALL PERFORMANCE ---")

print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Balanced accuracy: {balanced_acc:.4f}")
print(f"Macro ROC-AUC: {auc:.4f}")


# Per-class classification report
print("\n--- CLASSIFICATION REPORT ---")

print(
    classification_report(
        actual_labels,
        predictions,
        labels=class_ids,
        target_names=class_names,
        zero_division=0
    )
)


# Confusion matrix
cm = confusion_matrix(
    actual_labels,
    predictions,
    labels=class_ids
)

print("\n--- CONFUSION MATRIX ---")
print(cm)


# Save individual predictions
results = dataset.df.copy()

results["predicted_label"] = [
    class_names[i]
    for i in predictions
]

results["confidence"] = probabilities.max(
    axis=1
)

results["correct"] = (
    actual_labels == predictions
)

for i, name in enumerate(class_names):

    results[f"prob_{name}"] = probabilities[:, i]

results.to_csv(
    REPORT_DIR / f"ecg_{args.split}_predictions.csv",
    index=False
)


# Confidence analysis
correct_mask = actual_labels == predictions

print("\n--- CONFIDENCE ANALYSIS ---")

if correct_mask.any():

    print(
        "Mean confidence of correct predictions:",
        round(
            probabilities.max(axis=1)[correct_mask].mean(),
            4
        )
    )

if (~correct_mask).any():

    print(
        "Mean confidence of incorrect predictions:",
        round(
            probabilities.max(axis=1)[~correct_mask].mean(),
            4
        )
    )


# Save confusion matrix visualisation
fig, ax = plt.subplots(figsize=(9, 7))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=25,
    colorbar=False
)

plt.title(
    f"Heartify - ECG {args.split.title()} Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / f"ecg_{args.split}_confusion_matrix.png",
    dpi=200
)

plt.close()


# Save overall metrics
pd.DataFrame([{
    "split": args.split,
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "balanced_accuracy": balanced_acc,
    "macro_roc_auc": auc
}]).to_csv(
    REPORT_DIR / f"ecg_{args.split}_metrics.csv",
    index=False
)

print("\nEvaluation reports saved successfully.")