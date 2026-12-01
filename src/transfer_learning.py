"""Cross-domain transfer learning utilities (weight loading, freezing, differential LRs)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.models import _replace_classifier_head, build_model, get_head_module, get_last_backbone_stage


VALID_TRANSFER_MODES = ("scratch", "frozen_backbone", "partial_finetune", "full_finetune")


def load_source_checkpoint_into_target(
    arch: str,
    target_num_classes: int,
    source_checkpoint: str | Path | None = None,
    transfer_mode: str = "full_finetune",
    imagenet_fallback: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build target model, load source-domain backbone weights if provided, and apply freeze policy."""
    if transfer_mode not in VALID_TRANSFER_MODES:
        raise ValueError(f"Invalid transfer_mode '{transfer_mode}'. Expected one of {VALID_TRANSFER_MODES}.")

    if transfer_mode == "scratch":
        model, spec = build_model(arch=arch, num_classes=target_num_classes, pretrained=False)
        info = {
            "transfer_mode": transfer_mode,
            "source_checkpoint": None,
            "weights_loaded": False,
            "backbone_origin": "random_init",
        }
        return model, info

    if source_checkpoint is not None and Path(source_checkpoint).exists():
        ckpt = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
        source_num_classes = len(ckpt.get("class_names", [])) or ckpt.get("num_classes", target_num_classes)
        model, _ = build_model(arch=arch, num_classes=source_num_classes, pretrained=False)
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict, strict=True)
        if source_num_classes != target_num_classes:
            model = _replace_classifier_head(model, arch=arch, num_classes=target_num_classes)
        origin = f"source_checkpoint:{Path(source_checkpoint).name}"
        loaded = True
    else:
        model, spec = build_model(arch=arch, num_classes=target_num_classes, pretrained=imagenet_fallback)
        origin = spec.weights_origin
        loaded = imagenet_fallback

    configure_trainable_layers(model, arch=arch, transfer_mode=transfer_mode)
    info = {
        "transfer_mode": transfer_mode,
        "source_checkpoint": str(source_checkpoint) if source_checkpoint else None,
        "weights_loaded": loaded,
        "backbone_origin": origin,
    }
    return model, info


def configure_trainable_layers(model: nn.Module, arch: str, transfer_mode: str) -> None:
    """Freeze or unfreeze backbone/head parameters according to the transfer-learning strategy."""
    if transfer_mode in {"scratch", "full_finetune"}:
        for param in model.parameters():
            param.requires_grad = True
        return

    for param in model.parameters():
        param.requires_grad = False

    head = get_head_module(model, arch)
    for param in head.parameters():
        param.requires_grad = True

    if transfer_mode == "partial_finetune":
        last_stage = get_last_backbone_stage(model, arch)
        for param in last_stage.parameters():
            param.requires_grad = True


def build_optimizer_param_groups(
    model: nn.Module,
    arch: str,
    base_lr: float,
    backbone_lr_multiplier: float = 0.1,
) -> list[dict[str, Any]]:
    """Assign base LR to classification head and scaled LR to unfrozen backbone layers."""
    head = get_head_module(model, arch)
    head_param_ids = {id(p) for p in head.parameters()}

    head_params = [p for p in model.parameters() if p.requires_grad and id(p) in head_param_ids]
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_param_ids]

    groups: list[dict[str, Any]] = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": base_lr * backbone_lr_multiplier})
    if head_params:
        groups.append({"params": head_params, "lr": base_lr})
    return groups


def map_source_probabilities_to_urban_classes(
    source_probs: torch.Tensor,
    source_class_names: list[str],
    urban_mapping: dict[str, str],
) -> tuple[torch.Tensor, list[str]]:
    """Aggregate 10-class EuroSAT probabilities into coarse urban-density classes without retraining."""
    target_classes = sorted(set(urban_mapping.values()))
    target_index = {name: idx for idx, name in enumerate(target_classes)}

    batch_size = source_probs.shape[0]
    mapped = torch.zeros((batch_size, len(target_classes)), dtype=source_probs.dtype, device=source_probs.device)
    for src_idx, src_name in enumerate(source_class_names):
        if src_name in urban_mapping:
            tgt_idx = target_index[urban_mapping[src_name]]
            mapped[:, tgt_idx] += source_probs[:, src_idx]
    return mapped, target_classes
