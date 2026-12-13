import torch.nn as nn

from torchvision.models import (
    resnet18,
    ResNet18_Weights
)


def build_model(num_classes=4, pretrained=True):

    weights = (
        ResNet18_Weights.DEFAULT
        if pretrained
        else None
    )

    model = resnet18(weights=weights)

    # Number of features from ResNet-18
    in_features = model.fc.in_features

    # Replace the original classification layer
    model.fc = nn.Linear(
        in_features,
        num_classes
    )

    return model


def freeze_backbone(model):

    # Freeze all existing parameters
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Allow the new classifier to learn
    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def unfreeze_last_block(model):

    # Allow the final residual block to learn
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def count_parameters(model):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable
