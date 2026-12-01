"""Model architectures for lightweight satellite land-cover and urban classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torchvision import models


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing an instantiated model architecture."""

    name: str
    num_classes: int
    pretrained: bool
    weights_origin: str
    total_params: int
    trainable_params: int
    approx_size_mb: float


class CustomUrbanCNN(nn.Module):
    """Lightweight 4-block CNN baseline tailored for 64x64 or 128x128 satellite patches."""

    def __init__(self, num_classes: int, in_channels: int = 3, dropout: float = 0.25) -> None:
        super().__init__()
        self.features = nn.Sequential(
            self._conv_block(in_channels, 32),
            self._conv_block(32, 64),
            self._conv_block(64, 128),
            self._conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def _replace_classifier_head(model: nn.Module, arch: str, num_classes: int) -> nn.Module:
    """Replace the final classification layer uniformly across supported backbones."""
    if arch == "custom_cnn":
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif arch == "resnet18":
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif arch == "efficientnet_b0":
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif arch == "mobilenet_v3_small":
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
    return model


def build_model(
    arch: str,
    num_classes: int,
    pretrained: bool = True,
) -> tuple[nn.Module, ModelSpec]:
    """Instantiate a supported model architecture and report parameter statistics."""
    arch = arch.lower()
    weights_origin = "random_init"

    if arch == "custom_cnn":
        model = CustomUrbanCNN(num_classes=num_classes)
        pretrained = False
    elif arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        if pretrained:
            weights_origin = "torchvision:ResNet18_Weights.IMAGENET1K_V1 (BSD-3-Clause)"
        model = _replace_classifier_head(model, arch, num_classes)
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        if pretrained:
            weights_origin = "torchvision:EfficientNet_B0_Weights.IMAGENET1K_V1 (BSD-3-Clause)"
        model = _replace_classifier_head(model, arch, num_classes)
    elif arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        if pretrained:
            weights_origin = "torchvision:MobileNet_V3_Small_Weights.IMAGENET1K_V1 (BSD-3-Clause)"
        model = _replace_classifier_head(model, arch, num_classes)
    else:
        raise ValueError(
            f"Unknown architecture '{arch}'. Choose from: "
            "custom_cnn, resnet18, efficientnet_b0, mobilenet_v3_small."
        )

    spec = summarize_model(model, name=arch, num_classes=num_classes, pretrained=pretrained, weights_origin=weights_origin)
    return model, spec


def summarize_model(
    model: nn.Module,
    name: str,
    num_classes: int,
    pretrained: bool,
    weights_origin: str,
) -> ModelSpec:
    """Compute total parameters, trainable parameters, and FP32 memory footprint."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    byte_size = sum(p.numel() * p.element_size() for p in model.parameters())
    return ModelSpec(
        name=name,
        num_classes=num_classes,
        pretrained=pretrained,
        weights_origin=weights_origin,
        total_params=total_params,
        trainable_params=trainable_params,
        approx_size_mb=round(byte_size / (1024**2), 2),
    )


def get_head_module(model: nn.Module, arch: str) -> nn.Module:
    """Return the final classification head module for a supported architecture."""
    arch = arch.lower()
    if arch == "custom_cnn":
        return model.classifier
    if arch == "resnet18":
        return model.fc
    if arch in {"efficientnet_b0", "mobilenet_v3_small"}:
        return model.classifier
    raise ValueError(f"Unsupported architecture: {arch}")


def get_last_backbone_stage(model: nn.Module, arch: str) -> nn.Module:
    """Return the final feature stage before global pooling for partial fine-tuning."""
    arch = arch.lower()
    if arch == "custom_cnn":
        return model.features[-1]
    if arch == "resnet18":
        return model.layer4
    if arch in {"efficientnet_b0", "mobilenet_v3_small"}:
        return model.features[-2:]
    raise ValueError(f"Unsupported architecture: {arch}")


def model_spec_to_dict(spec: ModelSpec) -> dict[str, Any]:
    """Serialize a ModelSpec dataclass to a plain dictionary."""
    return {
        "name": spec.name,
        "num_classes": spec.num_classes,
        "pretrained": spec.pretrained,
        "weights_origin": spec.weights_origin,
        "total_params": spec.total_params,
        "trainable_params": spec.trainable_params,
        "approx_size_mb": spec.approx_size_mb,
    }
