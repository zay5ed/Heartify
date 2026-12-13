from pathlib import Path
import json
import random
import time

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score
)

from ecg_dataset import ECGDataset
from ecg_model import (
    build_model,
    freeze_backbone,
    unfreeze_last_block,
    count_parameters
)


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(exist_ok=True)

SEED = 42
BATCH_SIZE = 8

HEAD_EPOCHS = 5
FINETUNE_EPOCHS = 10

HEAD_LR = 0.001
FINETUNE_LR = 0.0001

PATIENCE = 4


# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# Select computing device
device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


# ==========================================
# LOAD DATASETS
# ==========================================

train_dataset = ECGDataset(
    REPORT_DIR / "ecg_train.csv",
    training=True
)

val_dataset = ECGDataset(
    REPORT_DIR / "ecg_validation.csv",
    training=False
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# Load class mapping
with open(
    REPORT_DIR / "ecg_classes.json"
) as file:

    class_mapping = json.load(file)


class_names = sorted(
    class_mapping,
    key=class_mapping.get
)


# Load class weights
with open(
    REPORT_DIR / "ecg_class_weights.json"
) as file:

    weight_dict = json.load(file)


class_weights = torch.tensor(
    [weight_dict[name] for name in class_names],
    dtype=torch.float32,
    device=device
)


# ==========================================
# BUILD MODEL
# ==========================================

model = build_model(
    num_classes=len(class_names),
    pretrained=True
).to(device)

freeze_backbone(model)


# Weighted cross-entropy loss
criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train_one_epoch(model, loader, optimizer):

    model.train()

    # Keep frozen BatchNorm layers unchanged
    for module in model.modules():

        if isinstance(module, nn.BatchNorm2d):

            if not any(
                p.requires_grad
                for p in module.parameters()
            ):
                module.eval()

    running_loss = 0.0
    loss_weight = 0.0

    predictions = []
    actual_labels = []

    for batch_index, (images, labels) in enumerate(
        loader,
        start=1
    ):

        images = images.to(device)
        labels = labels.to(device)

        # Clear gradients from previous batch
        optimizer.zero_grad(set_to_none=True)

        # Forward propagation
        outputs = model(images)

        # Calculate prediction error
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update trainable parameters
        optimizer.step()

        batch_weight = (
            class_weights[labels].sum().item()
        )

        running_loss += (
            loss.item() * batch_weight
        )

        loss_weight += batch_weight

        predicted = outputs.argmax(dim=1)

        predictions.extend(
            predicted.detach().cpu().tolist()
        )

        actual_labels.extend(
            labels.cpu().tolist()
        )

        if batch_index % 10 == 0:

            print(
                f"  Batch {batch_index}/{len(loader)} "
                f"| Loss: {loss.item():.4f}",
                flush=True
            )

    epoch_loss = running_loss / loss_weight

    accuracy = accuracy_score(
        actual_labels,
        predictions
    )

    macro_f1 = f1_score(
        actual_labels,
        predictions,
        labels=list(range(len(class_names))),
        average="macro",
        zero_division=0
    )

    return epoch_loss, accuracy, macro_f1


# ==========================================
# VALIDATION FUNCTION
# ==========================================

def validate(model, loader):

    model.eval()

    running_loss = 0.0
    loss_weight = 0.0

    predictions = []
    actual_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            batch_weight = (
                class_weights[labels].sum().item()
            )

            running_loss += (
                loss.item() * batch_weight
            )

            loss_weight += batch_weight

            predicted = outputs.argmax(dim=1)

            predictions.extend(
                predicted.cpu().tolist()
            )

            actual_labels.extend(
                labels.cpu().tolist()
            )

    epoch_loss = running_loss / loss_weight

    accuracy = accuracy_score(
        actual_labels,
        predictions
    )

    macro_f1 = f1_score(
        actual_labels,
        predictions,
        labels=list(range(len(class_names))),
        average="macro",
        zero_division=0
    )

    return epoch_loss, accuracy, macro_f1


# ==========================================
# CHECKPOINT AND TRAINING HISTORY
# ==========================================

history = []

best_f1 = -1.0
best_epoch = 0

global_epoch = 0

checkpoint_path = (
    MODEL_DIR / "ecg_resnet18.pt"
)


def save_checkpoint(model, epoch, val_f1):

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "epoch": epoch,
            "validation_macro_f1": val_f1,
            "image_height": 256,
            "image_width": 512
        },
        checkpoint_path
    )


# ==========================================
# TRAINING STAGES
# ==========================================

print("=" * 60)
print("HEARTIFY - RESNET-18 ECG TRAINING")
print("=" * 60)

print("Device:", device)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Classes:", class_names)

total, trainable = count_parameters(model)

print("Total parameters:", f"{total:,}")
print("Trainable parameters:", f"{trainable:,}")

training_start = time.time()


for stage in ["head", "finetune"]:

    if stage == "head":

        epochs = HEAD_EPOCHS

        optimizer = torch.optim.AdamW(
            model.fc.parameters(),
            lr=HEAD_LR
        )

        print("\n--- STAGE 1: CLASSIFIER TRAINING ---")

    else:

        # Restore best model from Stage 1
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        unfreeze_last_block(model)

        epochs = FINETUNE_EPOCHS

        optimizer = torch.optim.AdamW(
            [
                {
                    "params": model.layer4.parameters(),
                    "lr": FINETUNE_LR
                },
                {
                    "params": model.fc.parameters(),
                    "lr": HEAD_LR * 0.5
                }
            ]
        )

        print("\n--- STAGE 2: FINE-TUNING ---")

    total, trainable = count_parameters(model)

    print("Trainable parameters:", f"{trainable:,}")

    epochs_without_improvement = 0

    for stage_epoch in range(1, epochs + 1):

        global_epoch += 1

        epoch_start = time.time()

        print(
            f"\nEpoch {global_epoch} "
            f"| {stage} {stage_epoch}/{epochs}"
        )

        train_loss, train_acc, train_f1 = (
            train_one_epoch(
                model,
                train_loader,
                optimizer
            )
        )

        val_loss, val_acc, val_f1 = validate(
            model,
            val_loader
        )

        elapsed = time.time() - epoch_start

        history.append({
            "epoch": global_epoch,
            "stage": stage,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "seconds": elapsed
        })

        print(
            f"Train Loss: {train_loss:.4f} "
            f"| Accuracy: {train_acc:.4f} "
            f"| F1: {train_f1:.4f}"
        )

        print(
            f"Val Loss: {val_loss:.4f} "
            f"| Accuracy: {val_acc:.4f} "
            f"| F1: {val_f1:.4f}"
        )

        print(f"Epoch time: {elapsed:.1f} seconds")

        # Save best-performing model
        if val_f1 > best_f1:

            best_f1 = val_f1
            best_epoch = global_epoch

            save_checkpoint(
                model,
                global_epoch,
                val_f1
            )

            epochs_without_improvement = 0

            print("Best model saved.")

        else:

            epochs_without_improvement += 1

        # Save training history after every epoch
        pd.DataFrame(history).to_csv(
            REPORT_DIR / "ecg_training_history.csv",
            index=False
        )

        # Early stopping during fine-tuning
        if (
            stage == "finetune"
            and epochs_without_improvement >= PATIENCE
        ):

            print("\nEarly stopping activated.")
            break


# ==========================================
# FINAL SUMMARY
# ==========================================

total_time = time.time() - training_start

print("\n" + "=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)

print("Best epoch:", best_epoch)

print(
    f"Best validation macro F1: {best_f1:.4f}"
)

print(
    f"Total training time: {total_time / 60:.2f} minutes"
)

print("Model saved to:", checkpoint_path)

print(
    "History saved to:",
    REPORT_DIR / "ecg_training_history.csv"
)