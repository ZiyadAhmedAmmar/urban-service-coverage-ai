"""Prepare EuroSAT splits and tile Sana'a Sentinel-2 pilot imagery with spatial blocking."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.preprocessing import (
    assign_spatial_blocks,
    compute_channel_stats_from_train,
    create_leakage_safe_splits,
    inspect_image_directory,
    save_split_artifacts,
)
from src.utils import load_config, resolve_path, setup_logging, write_json


def _resolve_image_root(base_dir: Path) -> Path:
    """Handle nested folder structures produced by zip archives (e.g., 2750/ or EuroSAT_RGB/)."""
    subdirs = [p for p in base_dir.iterdir() if p.is_dir()]
    if len(subdirs) == 1 and any(p.is_dir() for p in subdirs[0].iterdir()):
        return subdirs[0]
    return base_dir


def prepare_eurosat(cfg: dict[str, Any], force: bool = False) -> Path:
    """Inspect EuroSAT RGB, deduplicate, create stratified splits, and compute train-only stats."""
    root = Path(cfg["_project_root"])
    raw_dir = resolve_path(cfg["paths"]["data_raw"], root)
    splits_dir = resolve_path(cfg["paths"]["data_splits"], root)
    existing_csv = splits_dir / "eurosat_rgb_splits.csv"
    existing_meta = splits_dir / "eurosat_rgb_preprocessing_meta.json"
    if not force and existing_csv.exists() and existing_meta.exists():
        return existing_csv

    prep_cfg = cfg["preprocessing"]
    seed = int(cfg["project"]["seed"])

    euro_dir = _resolve_image_root(raw_dir / cfg["datasets"]["eurosat_rgb"]["extract_subdir"])
    df, summary = inspect_image_directory(
        euro_dir,
        check_duplicates=bool(prep_cfg.get("enable_dedup", True)),
        group_regex_separator="_",
    )
    split_df = create_leakage_safe_splits(
        df,
        train_ratio=float(prep_cfg["train_ratio"]),
        val_ratio=float(prep_cfg["val_ratio"]),
        test_ratio=float(prep_cfg["test_ratio"]),
        seed=seed,
        drop_exact_duplicates=True,
        group_col=None,
    )
    mean, std = compute_channel_stats_from_train(
        split_df,
        image_size=int(prep_cfg["target_image_size"]),
        seed=seed,
    )
    return save_split_artifacts(
        split_df=split_df,
        output_dir=splits_dir,
        dataset_name="eurosat_rgb",
        summary=summary,
        norm_stats={"mean": list(mean), "std": list(std), "computed_on": "train_split_only"},
    )


def tile_region_geotiff(
    cfg: dict[str, Any],
    region_key: str,
    s2_cfg: dict[str, Any],
    force: bool = False,
) -> Path | None:
    """Slice a pilot region's Sentinel-2 clipped GeoTIFF into 64x64 geo-referenced PNG tiles."""
    root = Path(cfg["_project_root"])
    raw_dir = resolve_path(cfg["paths"]["data_raw"], root)
    proc_dir = resolve_path(cfg["paths"]["data_processed"], root) / f"{region_key}_pilot"
    index_csv = proc_dir / "tiles_index.csv"
    summary_json = proc_dir / "tiles_summary.json"
    if not force and index_csv.exists() and summary_json.exists():
        return index_csv

    tiles_dir = proc_dir / "tiles"
    tif_path = raw_dir / s2_cfg["output_tif"]
    if not tif_path.exists():
        return None

    try:
        import rasterio
        from rasterio.warp import transform
    except ImportError as exc:
        raise ImportError(
            f"rasterio is required to tile GeoTIFF imagery ({exc}). Install GIS dependencies first."
        ) from exc

    tile_size = int(s2_cfg.get("tile_size_px", 64))
    stride = int(s2_cfg.get("tile_stride_px", 64))
    tiles_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    with rasterio.open(tif_path) as src:
        data = src.read([1, 2, 3])  # (3, H, W)
        _, height, width = data.shape
        for top in range(0, height - tile_size + 1, stride):
            for left in range(0, width - tile_size + 1, stride):
                patch = data[:, top : top + tile_size, left : left + tile_size]
                if np.all(patch == 0):
                    continue
                center_row = top + tile_size / 2.0
                center_col = left + tile_size / 2.0
                x_native, y_native = src.xy(center_row, center_col)
                lon_list, lat_list = transform(src.crs, "EPSG:4326", [x_native], [y_native])
                lon, lat = float(lon_list[0]), float(lat_list[0])

                tile_id = f"{region_key}_r{top}_c{left}"
                tile_path = tiles_dir / f"{tile_id}.png"
                img = Image.fromarray(np.transpose(patch, (1, 2, 0)).astype(np.uint8))
                img.save(tile_path)

                records.append(
                    {
                        "tile_id": tile_id,
                        "region": region_key,
                        "filepath": str(tile_path.resolve()),
                        "lon": round(lon, 6),
                        "lat": round(lat, 6),
                        "row_px": top,
                        "col_px": left,
                        "is_weak_label": False,
                    }
                )

    tiles_df = pd.DataFrame(records)
    if not tiles_df.empty:
        tiles_df = assign_spatial_blocks(
            tiles_df,
            block_size_deg=float(cfg["preprocessing"].get("spatial_block_size_deg", 0.02)),
        )
    tiles_df.to_csv(index_csv, index=False)
    write_json(
        {
            "region": region_key,
            "num_tiles": int(len(tiles_df)),
            "tile_size_px": tile_size,
            "source_tif": str(tif_path),
        },
        summary_json,
    )
    return index_csv


def tile_sanaa_geotiff(cfg: dict[str, Any]) -> Path | None:
    """Backward-compatible helper for tiling Sana'a GeoTIFF."""
    return tile_region_geotiff(cfg, "sanaa", cfg["pilot_regions"]["sanaa"]["sentinel2"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare EuroSAT splits and all configured pilot region tiles.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = setup_logging(cfg["project"].get("log_level", "INFO"))
    euro_csv = prepare_eurosat(cfg, force=args.force)
    logger.info("Prepared EuroSAT splits: %s", euro_csv)
    for region_key, region_cfg in cfg.get("pilot_regions", {}).items():
        tiles_csv = tile_region_geotiff(cfg, region_key, region_cfg["sentinel2"], force=args.force)
        logger.info("Prepared %s tiles: %s", region_key, tiles_csv)


if __name__ == "__main__":
    main()
