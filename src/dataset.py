"""PyTorch Dataset and DataLoader abstractions for source and target satellite domains."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch.utils.data import DataLoader, Dataset

from src.preprocessing import build_transforms, load_norm_stats


class SatellitePatchDataset(Dataset):
    """Dataset backed by a split CSV containing filepaths, string labels, and optional metadata."""

    def __init__(
        self,
        df: pd.DataFrame,
        class_to_idx: dict[str, int],
        transform: Any = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        with Image.open(row["filepath"]) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(img)
        else:
            from torchvision.transforms import ToTensor

            tensor = ToTensor()(img)
        label_idx = self.class_to_idx[str(row["label"])]
        return tensor, label_idx


def subsample_training_fraction(
    train_df: pd.DataFrame,
    fraction: float,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a stratified subset of the training split for data-efficiency experiments."""
    if fraction >= 1.0:
        return train_df.reset_index(drop=True)
    if not (0.0 < fraction < 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    min_count = train_df["label"].value_counts().min()
    n_samples = max(int(round(len(train_df) * fraction)), train_df["label"].nunique())
    if min_count >= 2 and n_samples < len(train_df):
        sss = StratifiedShuffleSplit(n_splits=1, train_size=n_samples, random_state=seed)
        sub_idx, _ = next(sss.split(train_df, train_df["label"]))
        return train_df.iloc[sub_idx].reset_index(drop=True)
    return train_df.sample(frac=fraction, random_state=seed).reset_index(drop=True)


def create_dataloaders(
    split_csv: str | Path,
    meta_json: str | Path | None = None,
    image_size: int = 64,
    batch_size: int = 64,
    num_workers: int = 2,
    aug_cfg: dict[str, Any] | None = None,
    use_augmentation: bool = True,
    train_fraction: float = 1.0,
    seed: int = 42,
    urban_mapping: dict[str, str] | None = None,
) -> tuple[dict[str, DataLoader], list[str]]:
    """Build train/val/test DataLoaders from a persisted split CSV."""
    df = pd.read_csv(split_csv)
    if urban_mapping:
        df["label"] = df["label"].map(lambda lbl: urban_mapping.get(str(lbl), str(lbl)))

    class_names = sorted(df["label"].astype(str).unique().tolist())
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    mean, std = load_norm_stats(meta_json) if meta_json else ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    train_tf = build_transforms(
        image_size=image_size,
        is_train=use_augmentation,
        mean=mean,
        std=std,
        aug_cfg=aug_cfg,
    )
    eval_tf = build_transforms(
        image_size=image_size,
        is_train=False,
        mean=mean,
        std=std,
    )

    loaders: dict[str, DataLoader] = {}
    pin_memory = torch.cuda.is_available()

    for split_name in ("train", "val", "test"):
        sub_df = df[df["split"] == split_name].copy()
        if sub_df.empty:
            continue
        if split_name == "train" and train_fraction < 1.0:
            sub_df = subsample_training_fraction(sub_df, fraction=train_fraction, seed=seed)
        ds = SatellitePatchDataset(
            sub_df,
            class_to_idx=class_to_idx,
            transform=train_tf if split_name == "train" else eval_tf,
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    return loaders, class_names
