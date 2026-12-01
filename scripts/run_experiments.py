"""Orchestrate Experiments 1-6 (Baseline, Transfer, Fine-Tuning, Data Efficiency, Models, Ablation)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluate import evaluate_checkpoint
from src.train import train_model
from src.utils import get_hardware_summary, load_config, resolve_path, setup_logging, write_json


def run_experimental_suite(
    cfg: dict[str, Any],
    epochs: int | None = None,
    quick: bool = False,
) -> pd.DataFrame:
    """Run reproducible experiments on available splits and export comparison tables."""
    root = Path(cfg["_project_root"])
    splits_dir = resolve_path(cfg["paths"]["data_splits"], root)
    exp_dir = resolve_path(cfg["paths"]["experiments_dir"], root)
    exp_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(cfg["project"].get("log_level", "INFO"))

    euro_csv = splits_dir / "eurosat_rgb_splits.csv"
    euro_meta = splits_dir / "eurosat_rgb_preprocessing_meta.json"
    if not euro_csv.exists():
        raise FileNotFoundError(
            f"Source splits not found at {euro_csv}. Run scripts/download_datasets.py and scripts/prepare_sanaa_pilot.py first."
        )

    write_json(get_hardware_summary(), exp_dir / "hardware_summary.json")

    architectures = list(cfg["models"]["architectures"])
    if quick:
        architectures = ["custom_cnn", "resnet18"]
        epochs = epochs or 3

    urban_mapping = cfg["datasets"]["eurosat_rgb"].get("urban_class_mapping")
    records: list[dict[str, Any]] = []

    # 1. Source-domain training & model comparison across architectures
    source_checkpoints: dict[str, str] = {}
    for arch in architectures:
        mode = "scratch" if arch == "custom_cnn" else "full_finetune"
        run_name = f"exp_source_{arch}_{mode}"
        train_res = train_model(
            cfg=cfg,
            arch=arch,
            split_csv=euro_csv,
            meta_json=euro_meta,
            run_name=run_name,
            transfer_mode=mode,
            epochs=epochs,
        )
        eval_res = evaluate_checkpoint(
            cfg=cfg,
            checkpoint_path=train_res["best_checkpoint"],
            split_csv=euro_csv,
            meta_json=euro_meta,
            split_name="test",
            output_subdir=run_name,
        )
        source_checkpoints[arch] = train_res["best_checkpoint"]
        records.append(
            {
                "experiment": "source_model_comparison",
                "run_name": run_name,
                "arch": arch,
                "transfer_mode": mode,
                "train_fraction": 1.0,
                "use_augmentation": True,
                "best_val_acc": train_res["best_val_acc"],
                "test_accuracy": eval_res["accuracy"],
                "test_f1_macro": eval_res["f1_macro"],
                "total_params": train_res["model_spec"]["total_params"],
                "checkpoint_mb": train_res["checkpoint_disk_mb"],
                "train_seconds": train_res["total_training_seconds"],
                "inference_ms": eval_res["mean_inference_ms_per_image"],
            }
        )

    # 2. Coarse urban-indicator transfer & fine-tuning / data-efficiency study
    best_arch = "resnet18" if "resnet18" in source_checkpoints else architectures[0]
    src_ckpt = source_checkpoints[best_arch]
    fractions = [0.25, 1.0] if quick else list(cfg["training"]["data_efficiency_fractions"])
    modes = ["scratch", "frozen_backbone", "partial_finetune", "full_finetune"]
    if quick:
        modes = ["scratch", "frozen_backbone", "full_finetune"]

    for mode in modes:
        for frac in fractions:
            if mode in {"frozen_backbone", "partial_finetune"} and frac != 1.0 and quick:
                continue
            run_name = f"exp_urban_{best_arch}_{mode}_f{int(frac * 100)}"
            train_res = train_model(
                cfg=cfg,
                arch=best_arch,
                split_csv=euro_csv,
                meta_json=euro_meta,
                run_name=run_name,
                transfer_mode=mode,
                source_checkpoint=None if mode == "scratch" else src_ckpt,
                epochs=epochs,
                train_fraction=frac,
                urban_mapping=urban_mapping,
            )
            eval_res = evaluate_checkpoint(
                cfg=cfg,
                checkpoint_path=train_res["best_checkpoint"],
                split_csv=euro_csv,
                meta_json=euro_meta,
                split_name="test",
                output_subdir=run_name,
                urban_mapping=urban_mapping,
                map_source_head=False,
            )
            # Note: map_source_head=False above because model was trained directly on mapped urban labels;
            # create_dataloaders needs urban_mapping when evaluating mapped-head models.
            records.append(
                {
                    "experiment": "transfer_and_data_efficiency",
                    "run_name": run_name,
                    "arch": best_arch,
                    "transfer_mode": mode,
                    "train_fraction": frac,
                    "use_augmentation": True,
                    "best_val_acc": train_res["best_val_acc"],
                    "test_accuracy": eval_res["accuracy"],
                    "test_f1_macro": eval_res["f1_macro"],
                    "total_params": train_res["model_spec"]["total_params"],
                    "checkpoint_mb": train_res["checkpoint_disk_mb"],
                    "train_seconds": train_res["total_training_seconds"],
                    "inference_ms": eval_res["mean_inference_ms_per_image"],
                }
            )

    # 3. Augmentation ablation (no augmentation vs augmented)
    ablation_name = f"exp_ablation_{best_arch}_no_aug"
    ab_train = train_model(
        cfg=cfg,
        arch=best_arch,
        split_csv=euro_csv,
        meta_json=euro_meta,
        run_name=ablation_name,
        transfer_mode="full_finetune",
        source_checkpoint=src_ckpt,
        epochs=epochs,
        use_augmentation=False,
        urban_mapping=urban_mapping,
    )
    ab_eval = evaluate_checkpoint(
        cfg=cfg,
        checkpoint_path=ab_train["best_checkpoint"],
        split_csv=euro_csv,
        meta_json=euro_meta,
        split_name="test",
        output_subdir=ablation_name,
        urban_mapping=urban_mapping,
    )
    records.append(
        {
            "experiment": "augmentation_ablation",
            "run_name": ablation_name,
            "arch": best_arch,
            "transfer_mode": "full_finetune",
            "train_fraction": 1.0,
            "use_augmentation": False,
            "best_val_acc": ab_train["best_val_acc"],
            "test_accuracy": ab_eval["accuracy"],
            "test_f1_macro": ab_eval["f1_macro"],
            "total_params": ab_train["model_spec"]["total_params"],
            "checkpoint_mb": ab_train["checkpoint_disk_mb"],
            "train_seconds": ab_train["total_training_seconds"],
            "inference_ms": ab_eval["mean_inference_ms_per_image"],
        }
    )

    summary_df = pd.DataFrame(records)
    summary_df.to_csv(exp_dir / "results_summary.csv", index=False)
    write_json(records, exp_dir / "results_summary.json")
    logger.info("Completed %d experimental runs. Saved to %s", len(records), exp_dir)
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full experimental suite.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--quick", action="store_true", help="Run a lightweight subset for fast smoke verification.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_experimental_suite(cfg=cfg, epochs=args.epochs, quick=args.quick)


if __name__ == "__main__":
    main()
