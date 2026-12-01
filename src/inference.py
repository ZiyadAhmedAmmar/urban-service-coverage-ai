"""Inference pipeline for single satellite images and tiled pilot patches."""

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

    device = get_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_names = list(ckpt["class_names"])
    arch = str(ckpt["arch"])
    image_size = int(ckpt.get("image_size", 64))
    mean, std = load_norm_stats(ckpt["meta_json"]) if ckpt.get("meta_json") else (
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
    )

    model, _ = build_model(arch=arch, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    if isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        with Image.open(image_input) as im:
            img = im.convert("RGB")

    tf = build_transforms(image_size=image_size, is_train=False, mean=mean, std=std)
    tensor = tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)

    probs_np = probs.squeeze(0).cpu().numpy()
    raw_probs = {name: round(float(p), 5) for name, p in zip(class_names, probs_np)}
    top_idx = int(np.argmax(probs_np))
    entropy = float(-np.sum(probs_np * np.log(np.clip(probs_np, 1e-12, 1.0))))

    result: dict[str, Any] = {
        "status": "ok",
        "arch": arch,
        "checkpoint": str(checkpoint_path),
        "prediction": class_names[top_idx],
        "confidence": round(float(probs_np[top_idx]), 5),
        "predictive_entropy": round(entropy, 5),
        "probabilities": raw_probs,
    }

    if urban_mapping and set(class_names).intersection(urban_mapping.keys()):
        mapped_probs, mapped_names = map_source_probabilities_to_urban_classes(
            probs, class_names, urban_mapping
        )
        m_np = mapped_probs.squeeze(0).cpu().numpy()
        m_idx = int(np.argmax(m_np))
        result["urban_indicator"] = mapped_names[m_idx]
        result["urban_indicator_confidence"] = round(float(m_np[m_idx]), 5)
        result["urban_probabilities"] = {n: round(float(p), 5) for n, p in zip(mapped_names, m_np)}

    return result


def predict_tile_directory(
    tiles_csv: str | Path,
    checkpoint_path: str | Path | None,
    output_csv: str | Path,
    urban_mapping: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Run batch inference on Sana'a pilot tiles and attach provenance tags."""
    tiles_df = pd.read_csv(tiles_csv)
    if checkpoint_path is None or not Path(checkpoint_path).exists():
        raise FileNotFoundError("Trained checkpoint required for batch tile inference.")

    rows = []
    for _, row in tiles_df.iterrows():
        pred = predict_image(row["filepath"], checkpoint_path=checkpoint_path, urban_mapping=urban_mapping)
        rows.append(
            {
                **row.to_dict(),
                "ai_predicted_class": pred["prediction"],
                "ai_confidence": pred["confidence"],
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
    parser = argparse.ArgumentParser(description="Run inference on a single satellite image.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg["_project_root"])
    ckpt = args.checkpoint
    if ckpt is None:
        available = find_available_checkpoints(resolve_path(cfg["paths"]["checkpoints_dir"], root))
        ckpt = str(available[0]) if available else None
    mapping = cfg["datasets"]["eurosat_rgb"].get("urban_class_mapping")
    print(predict_image(args.image, checkpoint_path=ckpt, urban_mapping=mapping))


if __name__ == "__main__":
    main()
