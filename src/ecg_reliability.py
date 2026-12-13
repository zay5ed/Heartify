from pathlib import Path
from io import BytesIO

import numpy as np

import torch

from PIL import (
    Image,
    ImageEnhance,
    ImageFilter
)

from ecg_model import build_model
from ecg_dataset import (
    crop_ecg,
    eval_transform
)


ROOT = Path(__file__).resolve().parents[1]


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

def load_ecg_model():

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    checkpoint = torch.load(
        ROOT / "models" / "ecg_resnet18.pt",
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

    return model, class_names, device


# ==========================================
# JPEG COMPRESSION
# ==========================================

def compress_image(image, quality=60):

    buffer = BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=quality
    )

    buffer.seek(0)

    with Image.open(buffer) as compressed:

        return compressed.convert("RGB")


# ==========================================
# GENERATE PERTURBATIONS
# ==========================================

def generate_variants(image):

    image = image.convert("RGB")

    # Crop only once, matching training
    image = crop_ecg(image)

    # Standardise perturbation resolution
    image = image.resize(
        (512, 256),
        Image.Resampling.BILINEAR
    )

    variants = {

        "original": image,

        "rotation_positive": image.rotate(
            2,
            resample=Image.Resampling.BILINEAR,
            fillcolor=(255, 255, 255)
        ),

        "rotation_negative": image.rotate(
            -2,
            resample=Image.Resampling.BILINEAR,
            fillcolor=(255, 255, 255)
        ),

        "brightness_positive":
            ImageEnhance.Brightness(
                image
            ).enhance(1.10),

        "brightness_negative":
            ImageEnhance.Brightness(
                image
            ).enhance(0.90),

        "contrast_negative":
            ImageEnhance.Contrast(
                image
            ).enhance(0.90),

        "gaussian_blur": image.filter(
            ImageFilter.GaussianBlur(
                radius=0.5
            )
        ),

        "jpeg_compression": compress_image(
            image,
            quality=60
        )
    }

    return variants


# ==========================================
# RELIABILITY ANALYSIS
# ==========================================

def analyse_ecg(
    image,
    model,
    class_names,
    device
):

    variants = generate_variants(image)

    variant_names = list(variants.keys())

    # Convert all variants into tensors
    batch = torch.stack([
        eval_transform(variant)
        for variant in variants.values()
    ])

    batch = batch.to(device)

    # Predict all variants together
    with torch.inference_mode():

        logits = model(batch)

        probabilities = torch.softmax(
            logits,
            dim=1
        ).cpu().numpy()

    predicted_classes = probabilities.argmax(
        axis=1
    )

    original_class = int(
        predicted_classes[0]
    )

    original_confidence = float(
        probabilities[0, original_class]
    )

    # Agreement with original prediction
    agreement = float(
        np.mean(
            predicted_classes == original_class
        )
    )

    # Track confidence in the SAME class
    class_confidences = probabilities[
        :, original_class
    ]

    mean_confidence = float(
        class_confidences.mean()
    )

    confidence_std = float(
        class_confidences.std()
    )

    # Average probability distribution
    mean_probabilities = probabilities.mean(
        axis=0
    )

    # Normalised predictive entropy
    entropy = float(
        -np.sum(
            mean_probabilities *
            np.log(
                np.clip(
                    mean_probabilities,
                    1e-12,
                    1.0
                )
            )
        ) / np.log(len(class_names))
    )

    variant_results = []

    for i, name in enumerate(variant_names):

        predicted_class = int(
            predicted_classes[i]
        )

        variant_results.append({

            "variant": name,

            "prediction":
                class_names[predicted_class],

            "confidence": float(
                probabilities[i, predicted_class]
            ),

            "original_class_confidence": float(
                class_confidences[i]
            )
        })

    return {

        "prediction":
            class_names[original_class],

        "predicted_index": original_class,

        "original_confidence":
            original_confidence,

        "agreement": agreement,

        "mean_confidence":
            mean_confidence,

        "confidence_std":
            confidence_std,

        "entropy": entropy,

        "variant_results":
            variant_results,

        "probabilities":
            probabilities.tolist()
    }