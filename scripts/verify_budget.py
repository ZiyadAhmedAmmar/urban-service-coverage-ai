"""Verify that total downloaded and extracted dataset sizes stay strictly under the 500 MB budget."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils import directory_size_bytes, load_config, read_json, resolve_path, write_json


def _bytes_to_mb(num_bytes: int) -> float:
    return round(num_bytes / (1024.0 * 1024.0), 3)


def verify_dataset_budget(cfg: dict[str, Any]) -> dict[str, Any]:
    """Measure actual disk usage across raw/extracted datasets and update dataset_manifest.json."""
    root = Path(cfg["_project_root"])
    raw_dir = resolve_path(cfg["paths"]["data_raw"], root)
    manifest_path = resolve_path(cfg["paths"]["manifest_path"], root)
    hard_limit_mb = float(cfg["dataset_budget"]["hard_limit_mb"])

    manifest = read_json(manifest_path) if manifest_path.exists() else {"datasets": []}
    ds_cfg = cfg.get("datasets", {})
    pilot_regions = cfg.get("pilot_regions", {})

    euro_zip = raw_dir / ds_cfg["eurosat_rgb"]["archive_name"]
    euro_dir = raw_dir / ds_cfg["eurosat_rgb"]["extract_subdir"]
    uc_zip = raw_dir / ds_cfg["uc_merced"]["archive_name"]
    uc_dir = raw_dir / ds_cfg["uc_merced"]["extract_subdir"]

    measured_bytes: dict[str, tuple[int, int]] = {
        "eurosat_rgb": (
            euro_zip.stat().st_size if euro_zip.exists() else 0,
            directory_size_bytes(euro_dir),
        ),
        "uc_merced": (
            uc_zip.stat().st_size if uc_zip.exists() else 0,
            directory_size_bytes(uc_dir),
        ),
    }
    non_archive_ids: set[str] = set()
    for region_key, region_cfg in pilot_regions.items():
        s2_tif = raw_dir / region_cfg["sentinel2"]["output_tif"]
        osm_dir = raw_dir / region_cfg["osm"]["output_dir"]
        s2_id = f"{region_key}_sentinel2"
        osm_id = f"{region_key}_osm"
        s2_size = s2_tif.stat().st_size if s2_tif.exists() else 0
        osm_size = directory_size_bytes(osm_dir)
        measured_bytes[s2_id] = (s2_size, s2_size)
        measured_bytes[osm_id] = (osm_size, osm_size)
        non_archive_ids.update({s2_id, osm_id})

    total_downloaded_bytes = 0
    total_extracted_bytes = 0
    for entry in manifest.get("datasets", []):
        ds_id = entry.get("id")
        if ds_id in measured_bytes:
            dl_b, ex_b = measured_bytes[ds_id]
            entry["actual_downloaded_bytes"] = dl_b
            entry["actual_extracted_bytes"] = ex_b
            entry["verified"] = (dl_b > 0 or ex_b > 0)
            total_downloaded_bytes += dl_b
            total_extracted_bytes += 0 if ds_id in non_archive_ids else ex_b

    # Also measure total disk usage of data/raw directly as the authoritative footprint check
    raw_total_bytes = directory_size_bytes(raw_dir)
    raw_total_mb = _bytes_to_mb(raw_total_bytes)
    within_budget = raw_total_mb < hard_limit_mb

    manifest["budget_limit_mb"] = hard_limit_mb
    manifest["last_verified_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["total_downloaded_mb"] = _bytes_to_mb(total_downloaded_bytes)
    manifest["total_extracted_mb"] = _bytes_to_mb(total_extracted_bytes)
    manifest["total_combined_mb"] = raw_total_mb
    manifest["within_budget"] = within_budget
    write_json(manifest, manifest_path)

    return {
        "raw_total_mb": raw_total_mb,
        "hard_limit_mb": hard_limit_mb,
        "within_budget": within_budget,
        "manifest_path": str(manifest_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify dataset storage budget (< 500 MB).")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    report = verify_dataset_budget(cfg)
    print(report)
    if not report["within_budget"]:
        raise SystemExit(
            f"Dataset budget exceeded: {report['raw_total_mb']} MB >= {report['hard_limit_mb']} MB"
        )


if __name__ == "__main__":
    main()
