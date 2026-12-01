"""Training pipeline supporting source training, transfer learning, checkpoint resume, and early stopping."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from src.dataset import create_dataloaders
from src.models import model_spec_to_dict, summarize_model
from src.transfer_learning import build_optimizer_param_groups, load_source_checkpoint_into_target
from src.utils import get_device, load_config, resolve_path, set_seed, setup_logging, write_json


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Execute one training or evaluation epoch."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = outputs.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += batch_size

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


def train_model(
    cfg: dict[str, Any],
    arch: str,
    split_csv: str | Path,
    meta_json: str | Path | None,
    run_name: str,
    transfer_mode: str = "full_finetune",
    source_checkpoint: str | Path | None = None,
    epochs: int | None = None,
    train_fraction: float = 1.0,
    use_augmentation: bool = True,
    resume_checkpoint: str | Path | None = None,
    urban_mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Train a model with checkpointing, LR scheduling, early stopping, and resume support."""
    root = Path(cfg["_project_root"])
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    logger = setup_logging(cfg["project"].get("log_level", "INFO"))
    device = get_device()

    train_cfg = cfg["training"]
    prep_cfg = cfg["preprocessing"]
    epochs = int(epochs or train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size"])
    base_lr = float(train_cfg["learning_rate"])
    weight_decay = float(train_cfg["weight_decay"])
    patience = int(train_cfg["early_stopping_patience"])

    loaders, class_names = create_dataloaders(
        split_csv=split_csv,
        meta_json=meta_json,
        image_size=int(prep_cfg["target_image_size"]),
        batch_size=batch_size,
        num_workers=int(train_cfg["num_workers"]),
        aug_cfg=prep_cfg.get("augmentation"),
        use_augmentation=use_augmentation,
        train_fraction=train_fraction,
        seed=seed,
        urban_mapping=urban_mapping,
    )
    if "train" not in loaders or "val" not in loaders:
        raise ValueError("Both 'train' and 'val' splits are required for training.")

    model, transfer_info = load_source_checkpoint_into_target(
        arch=arch,
        target_num_classes=len(class_names),
        source_checkpoint=source_checkpoint,
        transfer_mode=transfer_mode,
        imagenet_fallback=(transfer_mode != "scratch"),
    )
    model = model.to(device)
    spec = summarize_model(
        model,
        name=arch,
        num_classes=len(class_names),
        pretrained=(transfer_mode != "scratch"),
        weights_origin=transfer_info["backbone_origin"],
    )

    param_groups = build_optimizer_param_groups(
        model,
        arch=arch,
        base_lr=base_lr,
        backbone_lr_multiplier=float(train_cfg.get("backbone_lr_multiplier", 0.1)),
    )
    optimizer = AdamW(param_groups, weight_decay=weight_decay)
    scheduler_type = str(train_cfg.get("scheduler", "cosine")).lower()
    scheduler = (
        CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        if scheduler_type == "cosine"
        else ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    )
    criterion = nn.CrossEntropyLoss()

    ckpt_dir = resolve_path(cfg["paths"]["checkpoints_dir"], root) / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / "best.pt"
    last_ckpt_path = ckpt_dir / "last.pt"
    exp_dir = resolve_path(cfg["paths"]["experiments_dir"], root) / run_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    best_val_loss = float("inf")
    best_val_acc = 0.0
    no_improve_epochs = 0
    history: list[dict[str, Any]] = []

    if resume_checkpoint and Path(resume_checkpoint).exists():
        state = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        best_val_acc = float(state.get("best_val_acc", 0.0))
        history = list(state.get("history", []))
        logger.info("Resumed '%s' from epoch %d", run_name, start_epoch - 1)

    t0 = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        ep_start = time.perf_counter()
        train_loss, train_acc = _run_epoch(model, loaders["train"], criterion, device, optimizer=optimizer)
        val_loss, val_acc = _run_epoch(model, loaders["val"], criterion, device, optimizer=None)

        if scheduler_type == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_loss)

        ep_sec = round(time.perf_counter() - ep_start, 2)
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "epoch_seconds": ep_sec,
        }
        history.append(row)
        logger.info(
            "[%s] Epoch %d/%d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f (%.1fs)",
            run_name,
            epoch,
            epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            ep_sec,
        )

        payload = {
            "epoch": epoch,
            "arch": arch,
            "run_name": run_name,
            "class_names": class_names,
            "num_classes": len(class_names),
            "transfer_info": transfer_info,
            "model_spec": model_spec_to_dict(spec),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
            "history": history,
            "meta_json": str(meta_json) if meta_json else None,
            "image_size": int(prep_cfg["target_image_size"]),
        }

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            payload["best_val_loss"] = best_val_loss
            payload["best_val_acc"] = best_val_acc
            torch.save(payload, best_ckpt_path)
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        torch.save(payload, last_ckpt_path)
        if no_improve_epochs >= patience:
            logger.info("[%s] Early stopping triggered at epoch %d.", run_name, epoch)
            break

    total_time_sec = round(time.perf_counter() - t0, 2)
    pd.DataFrame(history).to_csv(exp_dir / "training_log.csv", index=False)

    summary = {
        "run_name": run_name,
        "arch": arch,
        "device": str(device),
        "seed": seed,
        "transfer_info": transfer_info,
        "model_spec": model_spec_to_dict(spec),
        "train_fraction": train_fraction,
        "use_augmentation": use_augmentation,
        "epochs_completed": len(history),
        "best_val_loss": round(best_val_loss, 5),
        "best_val_acc": round(best_val_acc, 5),
        "total_training_seconds": total_time_sec,
        "best_checkpoint": str(best_ckpt_path),
        "checkpoint_disk_mb": round(best_ckpt_path.stat().st_size / (1024**2), 2) if best_ckpt_path.exists() else None,
        "class_names": class_names,
    }
    write_json(summary, exp_dir / "train_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train satellite classification / transfer learning model.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--arch", default="resnet18", choices=["custom_cnn", "resnet18", "efficientnet_b0", "mobilenet_v3_small"])
    parser.add_argument("--split-csv", required=True)
    parser.add_argument("--meta-json", default=None)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--transfer-mode", default="full_finetune", choices=["scratch", "frozen_backbone", "partial_finetune", "full_finetune"])
    parser.add_argument("--source-checkpoint", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_model(
        cfg=cfg,
        arch=args.arch,
        split_csv=args.split_csv,
        meta_json=args.meta_json,
        run_name=args.run_name,
        transfer_mode=args.transfer_mode,
        source_checkpoint=args.source_checkpoint,
        epochs=args.epochs,
        train_fraction=args.train_fraction,
        use_augmentation=not args.no_aug,
        resume_checkpoint=args.resume,
    )


if __name__ == "__main__":
    main()
