"""Scientific evaluation with classification metrics, confusion matrices, bootstrap CIs, and latency."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch

from src.dataset import create_dataloaders
from src.models import build_model
from src.transfer_learning import map_source_probabilities_to_urban_classes
from src.utils import get_device, load_config, resolve_path, write_json


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Any,
    n_bootstrap: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute bootstrap confidence interval for a classification metric."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        return {"low": 0.0, "high": 0.0}
    scores = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        scores.append(float(metric_fn(y_true[idx], y_pred[idx])))
    alpha = (1.0 - confidence) / 2.0
    return {
        "low": round(float(np.quantile(scores, alpha)), 5),
        "high": round(float(np.quantile(scores, 1.0 - alpha)), 5),
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path,
    title: str,
) -> None:
    """Save a readable confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 0.7), max(5, len(class_names) * 0.6)))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_checkpoint(
    cfg: dict[str, Any],
    checkpoint_path: str | Path,
    split_csv: str | Path,
    meta_json: str | Path | None = None,
    split_name: str = "test",
    output_subdir: str | None = None,
    urban_mapping: dict[str, str] | None = None,
    map_source_head: bool = False,
) -> dict[str, Any]:
    """Evaluate a saved checkpoint on a chosen split and export metrics and plots."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    root = Path(cfg["_project_root"])
    device = get_device()
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    ckpt_classes = list(ckpt["class_names"])

    model, _ = build_model(arch=arch, num_classes=len(ckpt_classes), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    loaders, eval_classes = create_dataloaders(
        split_csv=split_csv,
        meta_json=meta_json or ckpt.get("meta_json"),
        image_size=int(ckpt.get("image_size", cfg["preprocessing"]["target_image_size"])),
        batch_size=int(cfg["training"]["batch_size"]),
        num_workers=int(cfg["training"]["num_workers"]),
        use_augmentation=False,
        urban_mapping=urban_mapping,
    )
    if split_name not in loaders:
        raise ValueError(f"Split '{split_name}' not found in {split_csv}")
    loader = loaders[split_name]

    y_true_list: list[int] = []
    y_pred_list: list[int] = []
    latencies_ms: list[float] = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            t0 = time.perf_counter()
            logits = model(inputs)
            probs = torch.softmax(logits, dim=1)
            if map_source_head and urban_mapping:
                probs, mapped_classes = map_source_probabilities_to_urban_classes(
                    probs, ckpt_classes, urban_mapping
                )
                target_names = mapped_classes
            else:
                target_names = eval_classes
            preds = probs.argmax(dim=1).cpu().numpy()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms / max(len(preds), 1))

            y_true_list.extend(targets.numpy().tolist())
            y_pred_list.extend(preds.tolist())

    y_true = np.asarray(y_true_list, dtype=int)
    y_pred = np.asarray(y_pred_list, dtype=int)
    labels_range = list(range(len(target_names)))

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels_range)
    per_class = classification_report(
        y_true,
        y_pred,
        labels=labels_range,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    eval_cfg = cfg.get("evaluation", {})
    n_boot = int(eval_cfg.get("bootstrap_samples", 500))
    conf = float(eval_cfg.get("confidence_level", 0.95))
    seed = int(cfg["project"]["seed"])
    acc_ci = bootstrap_ci(y_true, y_pred, accuracy_score, n_bootstrap=n_boot, confidence=conf, seed=seed)
    f1_ci = bootstrap_ci(
        y_true,
        y_pred,
        lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0),
        n_bootstrap=n_boot,
        confidence=conf,
        seed=seed,
    )

    run_folder = output_subdir or ckpt.get("run_name", ckpt_file.parent.name)
    out_dir = resolve_path(cfg["paths"]["experiments_dir"], root) / run_folder
    out_dir.mkdir(parents=True, exist_ok=True)
    cm_path = out_dir / f"confusion_matrix_{split_name}.png"
    plot_confusion_matrix(cm, target_names, cm_path, title=f"{run_folder} ({split_name})")

    results = {
        "run_name": run_folder,
        "arch": arch,
        "split": split_name,
        "num_samples": int(len(y_true)),
        "device": str(device),
        "accuracy": round(acc, 5),
        "accuracy_ci95": acc_ci,
        "precision_macro": round(prec_macro, 5),
        "recall_macro": round(rec_macro, 5),
        "f1_macro": round(f1_macro, 5),
        "f1_macro_ci95": f1_ci,
        "f1_weighted": round(f1_weighted, 5),
        "mean_inference_ms_per_image": round(float(np.mean(latencies_ms)), 3) if latencies_ms else None,
        "class_names": target_names,
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": per_class,
        "confusion_matrix_plot": str(cm_path),
    }
    write_json(results, out_dir / f"eval_{split_name}.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained model checkpoint.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split-csv", required=True)
    parser.add_argument("--meta-json", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-subdir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    res = evaluate_checkpoint(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        split_csv=args.split_csv,
        meta_json=args.meta_json,
        split_name=args.split,
        output_subdir=args.output_subdir,
    )
    print(pd.Series({k: res[k] for k in ["run_name", "arch", "split", "accuracy", "f1_macro"]}))


if __name__ == "__main__":
    main()
