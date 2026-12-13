from pathlib import Path

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


ROOT = Path(__file__).resolve().parents[1]

IMAGE_HEIGHT = 256
IMAGE_WIDTH = 512


# Extract waveform region
def crop_ecg(image):

    w, h = image.size

    return image.crop((
        int(w * 0.03),
        int(h * 0.25),
        int(w * 0.97),
        int(h * 0.90)
    ))


# ImageNet normalisation values
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# Training transformations
train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_HEIGHT, IMAGE_WIDTH)
    ),

    transforms.RandomRotation(
        degrees=2,
        fill=(255, 255, 255)
    ),

    transforms.ColorJitter(
        brightness=0.10,
        contrast=0.10
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=MEAN,
        std=STD
    )
])


# Validation and testing transformations
eval_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_HEIGHT, IMAGE_WIDTH)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=MEAN,
        std=STD
    )
])


class ECGDataset(Dataset):

    def __init__(self, csv_path, training=False):

        self.df = pd.read_csv(csv_path)

        self.transform = (
            train_transform
            if training
            else eval_transform
        )

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        record = self.df.iloc[index]

        image_path = ROOT / record["path"]

        with Image.open(image_path) as source:

            image = source.convert("RGB")

        image = crop_ecg(image)

        image = self.transform(image)

        label = torch.tensor(
            int(record["target"]),
            dtype=torch.long
        )

        return image, label