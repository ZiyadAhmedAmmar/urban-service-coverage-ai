"""Inference pipeline for single satellite images and batched pilot tiles."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import torch

from src.models import build_model
from src.preprocessing import build_transforms, load_norm_stats
from src.transfer_learning import map_source_probabilities_to_urban_classes
from src.utils import get_device, load_config, resolve_path


def find_available_checkpoints(checkpoints_dir: str | Path) -> list[Path]:
    """Return sorted list of trained best.pt checkpoints if any exist."""
    root = Path(checkpoints_dir)
    if not root.exists():
        return []
    return sorted(root.rglob("best.pt"))


def _load_inference_bundle(checkpoint_path: str | Path) -> dict[str, Any]:
    """Load checkpoint, model, normalization transform, and metadata once."""
    device = get_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_names = list(ckpt["class_names"])
    arch = str(ckpt["arch"])
    image_size = int(ckpt.get("image_size", 64))
    mean, std = (
        load_norm_stats(ckpt["meta_json"])
        if ckpt.get("meta_json")
        else ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    )

    model, _ = build_model(arch=arch, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    transform = build_transforms(image_size=image_size, is_train=False, mean=mean, std=std)
    return {
        "device": device,
        "arch": arch,
        "class_names": class_names,
        "model": model,
        "transform": transform,
        "checkpoint": str(checkpoint_path),
    }


def _decode_probs(
    probs_tensor: torch.Tensor,
    bundle: dict[str, Any],
    urban_mapping: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Decode a batch of probability vectors into prediction dictionaries."""
    class_names = bundle["class_names"]
    probs_batch = probs_tensor.cpu().numpy()

    mapped_batch = None
    mapped_names: list[str] = []
    if urban_mapping and set(class_names).intersection(urban_mapping.keys()):
        mapped_t, mapped_names = map_source_probabilities_to_urban_classes(
            probs_tensor, class_names, urban_mapping
        )
        mapped_batch = mapped_t.cpu().numpy()

    results: list[dict[str, Any]] = []
    for i, probs_np in enumerate(probs_batch):
        top_idx = int(np.argmax(probs_np))
        entropy = float(-np.sum(probs_np * np.log(np.clip(probs_np, 1e-12, 1.0))))
        item: dict[str, Any] = {
            "status": "ok",
            "arch": bundle["arch"],
            "checkpoint": bundle["checkpoint"],
            "prediction": class_names[top_idx],
            "confidence": round(float(probs_np[top_idx]), 5),
            "predictive_entropy": round(entropy, 5),
            "probabilities": {name: round(float(p), 5) for name, p in zip(class_names, probs_np)},
        }
        if mapped_batch is not None:
            m_np = mapped_batch[i]
            m_idx = int(np.argmax(m_np))
            item["urban_indicator"] = mapped_names[m_idx]
            item["urban_indicator_confidence"] = round(float(m_np[m_idx]), 5)
            item["urban_probabilities"] = {n: round(float(p), 5) for n, p in zip(mapped_names, m_np)}
        results.append(item)
    return results


def predict_image(
    image_input: str | Path | Image.Image,
    checkpoint_path: str | Path | None,
    urban_mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run honest model inference; explicitly returns unavailable if checkpoint does not exist."""
    if checkpoint_path is None or not Path(checkpoint_path).exists():
        return {
            "status": "unavailable",
            "reason": "No trained model checkpoint was found. Train a model before running inference.",
            "prediction": None,
            "probabilities": {},
        }

    bundle = _load_inference_bundle(checkpoint_path)
    if isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        with Image.open(image_input) as im:
            img = im.convert("RGB")

    tensor = bundle["transform"](img).unsqueeze(0).to(bundle["device"])
    with torch.no_grad():
        probs = torch.softmax(bundle["model"](tensor), dim=1)
    return _decode_probs(probs, bundle, urban_mapping=urban_mapping)[0]


def predict_tile_directory(
    tiles_csv: str | Path,
    checkpoint_path: str | Path | None,
    output_csv: str | Path,
    urban_mapping: dict[str, str] | None = None,
    batch_size: int = 64,
) -> pd.DataFrame:
    """Run batched inference on geo-referenced pilot tiles while loading the model once."""
    tiles_df = pd.read_csv(tiles_csv)
    if checkpoint_path is None or not Path(checkpoint_path).exists():
        raise FileNotFoundError("Trained checkpoint required for batch tile inference.")

    bundle = _load_inference_bundle(checkpoint_path)
    predictions: list[dict[str, Any]] = []
    filepaths = tiles_df["filepath"].tolist()

    for start in range(0, len(filepaths), batch_size):
        batch_paths = filepaths[start : start + batch_size]
        tensors = []
        for fp in batch_paths:
            with Image.open(fp) as im:
                tensors.append(bundle["transform"](im.convert("RGB")))
        batch_tensor = torch.stack(tensors).to(bundle["device"])
        with torch.no_grad():
            probs = torch.softmax(bundle["model"](batch_tensor), dim=1)
        predictions.extend(_decode_probs(probs, bundle, urban_mapping=urban_mapping))

    rows = []
    for (_, row), pred in zip(tiles_df.iterrows(), predictions):
        rows.append(
            {
                **row.to_dict(),
                "ai_predicted_class": pred["prediction"],
                "ai_confidence": pred["confidence"],
                "ai_predictive_entropy": pred["predictive_entropy"],
                "ai_urban_indicator": pred.get("urban_indicator", pred["prediction"]),
                "ai_urban_confidence": pred.get("urban_indicator_confidence", pred["confidence"]),
                "provenance": "ai_visual_indicator",
            }
        )
    out_df = pd.DataFrame(rows)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-image or pilot-region batched satellite inference.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--image", default=None)
    parser.add_argument("--region", default=None, help="Configured pilot region key (e.g. sanaa, dhamar) or 'all'.")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg["_project_root"])
    ckpt = args.checkpoint
    if ckpt is None:
        preferred = resolve_path(cfg["paths"]["checkpoints_dir"], root) / "exp_source_resnet18_full_finetune" / "best.pt"
        if preferred.exists():
            ckpt = str(preferred)
        else:
            available = find_available_checkpoints(resolve_path(cfg["paths"]["checkpoints_dir"], root))
            ckpt = str(available[0]) if available else None
    mapping = cfg["datasets"]["eurosat_rgb"].get("urban_class_mapping")

    if args.region:
        proc_dir = resolve_path(cfg["paths"]["data_processed"], root)
        regions = list(cfg.get("pilot_regions", {}).keys()) if args.region == "all" else [args.region]
        for rk in regions:
            idx_csv = proc_dir / f"{rk}_pilot" / "tiles_index.csv"
            out_csv = proc_dir / f"{rk}_pilot" / "tiles_predictions.csv"
            df = predict_tile_directory(idx_csv, checkpoint_path=ckpt, output_csv=out_csv, urban_mapping=mapping)
            print(f"[{rk}] Predicted {len(df)} tiles -> {out_csv}")
            print(df["ai_urban_indicator"].value_counts().to_dict())
    elif args.image:
        print(predict_image(args.image, checkpoint_path=ckpt, urban_mapping=mapping))
    else:
        raise ValueError("Provide either --image or --region.")


if __name__ == "__main__":
    main()
