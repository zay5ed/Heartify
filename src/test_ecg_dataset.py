from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ecg_dataset import ECGDataset


ROOT = Path(__file__).resolve().parents[1]


train_dataset = ECGDataset(
    ROOT / "reports" / "ecg_train.csv",
    training=True
)

val_dataset = ECGDataset(
    ROOT / "reports" / "ecg_validation.csv",
    training=False
)

test_dataset = ECGDataset(
    ROOT / "reports" / "ecg_test.csv",
    training=False
)


print("=" * 60)
print("HEARTIFY - PYTORCH DATASET TEST")
print("=" * 60)

print("\nTraining images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Testing images:", len(test_dataset))


# Load one image
image, label = train_dataset[0]

print("\n--- SINGLE IMAGE ---")
print("Image shape:", image.shape)
print("Image data type:", image.dtype)
print("Label:", label.item())


# Load a batch of images
loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

images, labels = next(iter(loader))

print("\n--- IMAGE BATCH ---")
print("Batch shape:", images.shape)
print("Labels:", labels)


# Verify transfer to GPU
device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

images = images.to(device)

print("\n--- DEVICE TEST ---")
print("Device:", images.device)

print("\nDataset pipeline working successfully.")