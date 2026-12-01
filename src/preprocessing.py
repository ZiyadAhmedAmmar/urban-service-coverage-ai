"""Reproducible preprocessing, integrity checks, duplicate detection, and leakage-safe splitting."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from torchvision import transforms

from src.utils import read_json, write_json


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def compute_file_sha256(path: Path) -> str:
    """Compute exact SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_average_hash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit perceptual average hash for near-duplicate satellite patch detection."""
    gray = img.convert("L").resize((hash_size, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.float32)
    mean_val = pixels.mean()
    bits = (pixels > mean_val).flatten()
    return "".join("1" if b else "0" for b in bits)


def inspect_image_directory(
    dataset_dir: str | Path,
    check_duplicates: bool = True,
    group_regex_separator: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Scan a class-directory dataset, check corruption/duplicates, and summarize statistics."""
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    records: list[dict[str, Any]] = []
    corrupted: list[dict[str, str]] = []
    seen_sha: dict[str, str] = {}
    seen_ahash: dict[str, str] = {}
    exact_duplicates = 0
    near_duplicates = 0

    class_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    for class_dir in class_dirs:
        label = class_dir.name
        for img_path in sorted(class_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                    width, height = rgb.size
                    ahash = compute_average_hash(rgb) if check_duplicates else ""
                sha = compute_file_sha256(img_path) if check_duplicates else ""
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                corrupted.append({"path": str(img_path), "error": str(exc)})
                continue

            is_exact_dup = False
            is_near_dup = False
            if check_duplicates:
                if sha in seen_sha:
                    is_exact_dup = True
                    exact_duplicates += 1
                else:
                    seen_sha[sha] = str(img_path)
                if ahash in seen_ahash:
                    is_near_dup = True
                    near_duplicates += 1
                else:
                    seen_ahash[ahash] = str(img_path)

            stem = img_path.stem
            group_id = stem.split(group_regex_separator)[0] if group_regex_separator else stem
            records.append(
                {
                    "filepath": str(img_path.resolve()),
                    "label": label,
                    "width": width,
                    "height": height,
                    "sha256": sha,
                    "ahash": ahash,
                    "is_exact_duplicate": is_exact_dup,
                    "is_near_duplicate": is_near_dup,
                    "group_id": group_id,
                }
            )

    df = pd.DataFrame(records)
    class_counts = df["label"].value_counts().sort_index().to_dict() if not df.empty else {}
    summary = {
        "dataset_dir": str(root.resolve()),
        "total_valid_images": int(len(df)),
        "corrupted_count": len(corrupted),
        "corrupted_samples": corrupted[:20],
        "exact_duplicate_count": exact_duplicates,
        "near_duplicate_count": near_duplicates,
        "num_classes": len(class_counts),
        "class_distribution": class_counts,
    }
    return df, summary


def assign_spatial_blocks(
    df: pd.DataFrame,
    lon_col: str = "lon",
    lat_col: str = "lat",
    block_size_deg: float = 0.02,
) -> pd.DataFrame:
    """Assign spatial grid block IDs so nearby tiles stay in the same split (prevents spatial leakage)."""
    out = df.copy()
    if lon_col not in out.columns or lat_col not in out.columns:
        raise ValueError(f"Expected columns '{lon_col}' and '{lat_col}' for spatial blocking.")
    bx = np.floor(out[lon_col].astype(float) / block_size_deg).astype(int)
    by = np.floor(out[lat_col].astype(float) / block_size_deg).astype(int)
    out["group_id"] = [f"block_{x}_{y}" for x, y in zip(bx, by)]
    return out


def create_leakage_safe_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    drop_exact_duplicates: bool = True,
    group_col: str | None = None,
) -> pd.DataFrame:
    """Split dataset into train/val/test using group-based or stratified splitting."""
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, abs_tol=1e-5):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    work = df.copy()
    if drop_exact_duplicates and "is_exact_duplicate" in work.columns:
        work = work[~work["is_exact_duplicate"]].reset_index(drop=True)

    if len(work) < 10:
        raise ValueError(f"Too few samples ({len(work)}) to create train/val/test splits.")

    labels = work["label"].astype(str)
    use_groups = group_col is not None and group_col in work.columns and work[group_col].nunique() >= 5

    if use_groups:
        groups = work[group_col]
        gss1 = GroupShuffleSplit(n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed)
        train_idx, temp_idx = next(gss1.split(work, labels, groups))
        temp_df = work.iloc[temp_idx]
        rel_test = test_ratio / (val_ratio + test_ratio)
        gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
        val_rel, test_rel = next(gss2.split(temp_df, temp_df["label"], temp_df[group_col]))
        val_idx = temp_idx[val_rel]
        test_idx = temp_idx[test_rel]
        split_method = f"group_shuffle_split({group_col})"
    else:
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed)
        train_idx, temp_idx = next(sss1.split(work, labels))
        temp_df = work.iloc[temp_idx]
        rel_test = test_ratio / (val_ratio + test_ratio)
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
        val_rel, test_rel = next(sss2.split(temp_df, temp_df["label"]))
        val_idx = temp_idx[val_rel]
        test_idx = temp_idx[test_rel]
        split_method = "stratified_shuffle_split"

    work["split"] = ""
    work.loc[train_idx, "split"] = "train"
    work.loc[val_idx, "split"] = "val"
    work.loc[test_idx, "split"] = "test"
    work.attrs["split_method"] = split_method
    return work


def compute_channel_stats_from_train(
    split_df: pd.DataFrame,
    image_size: int = 64,
    max_samples: int = 2000,
    seed: int = 42,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute per-channel RGB mean/std strictly on the training split to prevent data leakage."""
    train_df = split_df[split_df["split"] == "train"]
    if train_df.empty:
        return IMAGENET_MEAN, IMAGENET_STD

    if len(train_df) > max_samples:
        train_df = train_df.sample(n=max_samples, random_state=seed)

    resize = transforms.Resize((image_size, image_size))
    to_tensor = transforms.ToTensor()
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    for fp in train_df["filepath"]:
        with Image.open(fp) as im:
            tensor = to_tensor(resize(im.convert("RGB"))).numpy()
        c, h, w = tensor.shape
        pixel_count += h * w
        channel_sum += tensor.reshape(c, -1).sum(axis=1)
        channel_sq_sum += (tensor.reshape(c, -1) ** 2).sum(axis=1)

    mean = channel_sum / pixel_count
    std = np.sqrt(np.maximum(channel_sq_sum / pixel_count - mean**2, 1e-8))
    return tuple(round(float(x), 5) for x in mean), tuple(round(float(x), 5) for x in std)  # type: ignore[return-value]


class RandomDiscreteRotation:
    """Rotate a satellite patch by 0, 90, 180, or 270 degrees (preserves square geometry)."""

    def __call__(self, img: Image.Image) -> Image.Image:
        angle = int(np.random.choice([0, 90, 180, 270]))
        return img.rotate(angle) if angle != 0 else img


def build_transforms(
    image_size: int = 64,
    is_train: bool = True,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    aug_cfg: dict[str, Any] | None = None,
) -> transforms.Compose:
    """Create reproducible torchvision transforms for satellite imagery."""
    aug_cfg = aug_cfg or {}
    ops: list[Any] = [transforms.Resize((image_size, image_size))]

    if is_train:
        h_p = float(aug_cfg.get("horizontal_flip_p", 0.5))
        v_p = float(aug_cfg.get("vertical_flip_p", 0.5))
        if h_p > 0:
            ops.append(transforms.RandomHorizontalFlip(p=h_p))
        if v_p > 0:
            ops.append(transforms.RandomVerticalFlip(p=v_p))
        if aug_cfg.get("random_90_rotation", True):
            ops.append(RandomDiscreteRotation())
        jitter = aug_cfg.get("color_jitter")
        if isinstance(jitter, dict):
            ops.append(
                transforms.ColorJitter(
                    brightness=float(jitter.get("brightness", 0.1)),
                    contrast=float(jitter.get("contrast", 0.1)),
                    saturation=float(jitter.get("saturation", 0.1)),
                    hue=float(jitter.get("hue", 0.02)),
                )
            )

    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    return transforms.Compose(ops)


def save_split_artifacts(
    split_df: pd.DataFrame,
    output_dir: str | Path,
    dataset_name: str,
    summary: dict[str, Any],
    norm_stats: dict[str, Any],
) -> Path:
    """Persist CSV split table and JSON preprocessing metadata."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{dataset_name}_splits.csv"
    split_df.to_csv(csv_path, index=False)

    meta_path = out_dir / f"{dataset_name}_preprocessing_meta.json"
    write_json(
        {
            "dataset_name": dataset_name,
            "split_method": split_df.attrs.get("split_method", "unknown"),
            "split_counts": split_df["split"].value_counts().to_dict(),
            "normalization": norm_stats,
            "inspection_summary": summary,
        },
        meta_path,
    )
    return csv_path


def load_norm_stats(meta_path: str | Path) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Load saved train-split normalization stats or fall back to ImageNet defaults."""
    path = Path(meta_path)
    if not path.exists():
        return IMAGENET_MEAN, IMAGENET_STD
    data = read_json(path)
    norm = data.get("normalization", {})
    mean = tuple(norm.get("mean", IMAGENET_MEAN))
    std = tuple(norm.get("std", IMAGENET_STD))
    return mean, std  # type: ignore[return-value]
