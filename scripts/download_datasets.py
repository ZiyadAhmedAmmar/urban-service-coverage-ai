"""Budget-enforced dataset acquisition for EuroSAT RGB, Sana'a Sentinel-2 COG, and Sana'a OSM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import zipfile

import requests
from tqdm import tqdm

from scripts.verify_budget import verify_dataset_budget
from src.utils import directory_size_bytes, load_config, resolve_path, setup_logging, write_json


def _download_with_budget_guard(
    urls: list[str],
    dest_path: Path,
    max_remaining_bytes: int,
    logger: Any,
) -> Path:
    """Stream-download an archive while aborting immediately if remaining budget would be exceeded."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        logger.info("Archive already exists: %s (%.2f MB)", dest_path, dest_path.stat().st_size / (1024**2))
        return dest_path

    last_err: Exception | None = None
    for url in urls:
        try:
            logger.info("Downloading from %s ...", url)
            with requests.get(url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                content_len = int(resp.headers.get("Content-Length", 0) or 0)
                if content_len and content_len > max_remaining_bytes:
                    raise RuntimeError(
                        f"Remote file ({content_len / (1024**2):.1f} MB) exceeds remaining budget "
                        f"({max_remaining_bytes / (1024**2):.1f} MB)."
                    )
                downloaded = 0
                tmp_path = dest_path.with_suffix(".part")
                with tmp_path.open("wb") as fh, tqdm(
                    total=content_len or None, unit="B", unit_scale=True, desc=dest_path.name
                ) as bar:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        downloaded += len(chunk)
                        if downloaded > max_remaining_bytes:
                            fh.close()
                            tmp_path.unlink(missing_ok=True)
                            raise RuntimeError("Download aborted: exceeded 500 MB dataset budget.")
                        fh.write(chunk)
                        bar.update(len(chunk))
                tmp_path.replace(dest_path)
                return dest_path
        except Exception as exc:
            last_err = exc
            logger.warning("Failed downloading from %s: %s", url, exc)
    raise RuntimeError(f"All download mirrors failed for {dest_path.name}: {last_err}")


def _extract_zip(archive_path: Path, extract_dir: Path, logger: Any) -> None:
    """Safely extract zip archive if target directory is empty."""
    if extract_dir.exists() and any(extract_dir.iterdir()):
        logger.info("Already extracted: %s", extract_dir)
        return
    extract_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting %s -> %s ...", archive_path.name, extract_dir)
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(extract_dir)


def _bbox_overlap_area(b1: list[float], b2: list[float]) -> float:
    """Compute intersection area between two [minx, miny, maxx, maxy] bounding boxes."""
    dx = max(0.0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
    dy = max(0.0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
    return dx * dy


def download_region_sentinel2_cog(
    region_key: str,
    s2_cfg: dict[str, Any],
    raw_dir: Path,
    logger: Any,
) -> Path | None:
    """Clip and download a lightweight Sentinel-2 L2A visual GeoTIFF for a pilot region bbox."""
    if not s2_cfg.get("enabled", True):
        return None
    out_tif = raw_dir / s2_cfg["output_tif"]
    if out_tif.exists() and out_tif.stat().st_size > 0:
        logger.info("%s Sentinel-2 clip already exists: %s", region_key, out_tif)
        return out_tif

    try:
        from pystac_client import Client
        import rasterio
        from rasterio.warp import transform_bounds
        from rasterio.windows import from_bounds
    except ImportError as exc:
        logger.warning(
            "Skipping Sentinel-2 STAC clip (missing GIS library: %s). Install pystac-client & rasterio.",
            exc,
        )
        return None

    bbox = [float(x) for x in s2_cfg["bbox"]]
    client = Client.open(s2_cfg["stac_api_url"])
    search = client.search(
        collections=[s2_cfg["collection"]],
        bbox=bbox,
        datetime=s2_cfg["datetime_range"],
        query={"eo:cloud_cover": {"lt": float(s2_cfg["max_cloud_cover_pct"])}},
    )
    items = list(search.items())
    if not items:
        logger.warning("No low-cloud Sentinel-2 items found for %s bbox %s", region_key, bbox)
        return None

    # Prefer maximum spatial overlap with the target bbox, then lowest cloud cover
    items.sort(
        key=lambda it: (
            -round(_bbox_overlap_area(bbox, list(it.bbox or bbox)), 6),
            float(it.properties.get("eo:cloud_cover", 100.0)),
        )
    )
    item = items[0]
    href = item.assets[s2_cfg["asset_key"]].href
    logger.info(
        "[%s] Clipping Sentinel-2 item %s (cloud=%.2f%%)",
        region_key,
        item.id,
        item.properties.get("eo:cloud_cover", -1),
    )

    out_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(href) as src:
        native_bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
        clipped_bounds = (
            max(native_bounds[0], src.bounds.left),
            max(native_bounds[1], src.bounds.bottom),
            min(native_bounds[2], src.bounds.right),
            min(native_bounds[3], src.bounds.top),
        )
        window = from_bounds(*clipped_bounds, transform=src.transform)
        data = src.read(window=window)
        meta = src.meta.copy()
        meta.update(
            {
                "driver": "GTiff",
                "height": data.shape[1],
                "width": data.shape[2],
                "transform": rasterio.windows.transform(window, src.transform),
                "compress": "deflate",
            }
        )
        with rasterio.open(out_tif, "w", **meta) as dst:
            dst.write(data)
    logger.info("[%s] Saved Sentinel-2 clip (%.2f MB)", region_key, out_tif.stat().st_size / (1024**2))
    return out_tif


def _build_osm_facilities_geojson(elements: list[dict[str, Any]], categories: dict[str, list[str]]) -> dict[str, Any]:
    """Convert Overpass API nodes/ways into a standardized facilities GeoJSON."""
    tag_to_category = {
        tag: cat for cat, tag_list in categories.items() for tag in tag_list
    }
    features = []
    for el in elements:
        tags = el.get("tags") or {}
        amenity = tags.get("amenity") or tags.get("healthcare") or ""
        if amenity not in tag_to_category:
            continue
        if el.get("type") == "node" and "lon" in el and "lat" in el:
            lon, lat = float(el["lon"]), float(el["lat"])
        elif "center" in el:
            lon, lat = float(el["center"]["lon"]), float(el["center"]["lat"])
        else:
            continue
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {
                    "osm_id": f"{el.get('type')}/{el.get('id')}",
                    "name": tags.get("name:en") or tags.get("name") or f"Unnamed {amenity}",
                    "amenity": amenity,
                    "category": tag_to_category[amenity],
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def _build_osm_roads_geojson(elements: list[dict[str, Any]]) -> dict[str, Any]:
    """Convert Overpass highway ways with geometry into LineString GeoJSON."""
    features = []
    for el in elements:
        if el.get("type") != "way" or "geometry" not in el:
            continue
        coords = [[float(pt["lon"]), float(pt["lat"])] for pt in el["geometry"]]
        if len(coords) < 2:
            continue
        tags = el.get("tags") or {}
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {
                    "osm_id": f"way/{el.get('id')}",
                    "highway": tags.get("highway", "road"),
                    "name": tags.get("name:en") or tags.get("name") or "",
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def _query_overpass_with_fallback(
    endpoints: list[str],
    query: str,
    logger: Any,
) -> dict[str, Any]:
    """Execute an Overpass QL query with standard headers and mirror fallback."""
    headers = {
        "User-Agent": "urban-service-coverage-ai/0.1 (research-pipeline; non-commercial)",
        "Accept": "application/json",
    }
    last_err: Exception | None = None
    for url in endpoints:
        try:
            resp = requests.post(url, data={"data": query}, headers=headers, timeout=90)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_err = exc
            logger.warning("Overpass request failed at %s: %s", url, exc)
    raise RuntimeError(f"All Overpass endpoints failed: {last_err}")


def download_region_osm(
    region_key: str,
    osm_cfg: dict[str, Any],
    categories: dict[str, list[str]],
    raw_dir: Path,
    logger: Any,
) -> tuple[Path, Path] | None:
    """Fetch public facilities (health, schools, civic) and major roads for a pilot bbox via Overpass."""
    if not osm_cfg.get("enabled", True):
        return None

    out_dir = raw_dir / osm_cfg["output_dir"]
    fac_path = out_dir / "facilities.geojson"
    roads_path = out_dir / "roads.geojson"
    if fac_path.exists() and roads_path.exists():
        logger.info("[%s] OSM GeoJSON files already exist in %s", region_key, out_dir)
        return fac_path, roads_path

    min_lon, min_lat, max_lon, max_lat = osm_cfg["bbox"]
    bbox_str = f"{min_lat},{min_lon},{max_lat},{max_lon}"
    amenities = "|".join(sorted({tag for tags in categories.values() for tag in tags}))

    fac_query = f"""
    [out:json][timeout:120];
    (
      node["amenity"~"^({amenities})$"]({bbox_str});
      way["amenity"~"^({amenities})$"]({bbox_str});
      node["healthcare"~"^(hospital|clinic|centre|doctor)$"]({bbox_str});
    );
    out center;
    """
    roads_query = f"""
    [out:json][timeout:120];
    (
      way["highway"~"^(motorway|trunk|primary|secondary|tertiary|residential|unclassified)$"]({bbox_str});
    );
    out geom;
    """

    endpoints = [
        osm_cfg["overpass_url"],
        "https://overpass.kumi.systems/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    ]

    logger.info("[%s] Querying Overpass API for facilities...", region_key)
    fac_data = _query_overpass_with_fallback(endpoints, fac_query, logger)
    fac_gj = _build_osm_facilities_geojson(fac_data.get("elements", []), categories)
    write_json(fac_gj, fac_path)

    logger.info("[%s] Querying Overpass API for road network...", region_key)
    road_data = _query_overpass_with_fallback(endpoints, roads_query, logger)
    road_gj = _build_osm_roads_geojson(road_data.get("elements", []))
    write_json(road_gj, roads_path)

    logger.info(
        "[%s] Saved %d facilities and %d road segments.",
        region_key,
        len(fac_gj["features"]),
        len(road_gj["features"]),
    )
    return fac_path, roads_path


def download_all(cfg: dict[str, Any]) -> dict[str, Any]:
    """Download enabled datasets while strictly obeying the < 500 MB storage cap."""
    root = Path(cfg["_project_root"])
    raw_dir = resolve_path(cfg["paths"]["data_raw"], root)
    raw_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(cfg["project"].get("log_level", "INFO"))

    hard_limit_bytes = int(float(cfg["dataset_budget"]["hard_limit_mb"]) * 1024 * 1024)

    for ds_key in ("eurosat_rgb", "uc_merced"):
        ds = cfg["datasets"].get(ds_key, {})
        if not ds.get("enabled", False):
            continue
        used_bytes = directory_size_bytes(raw_dir)
        remaining = max(hard_limit_bytes - used_bytes, 0)
        archive_path = raw_dir / ds["archive_name"]
        _download_with_budget_guard(ds["urls"], archive_path, remaining, logger)
        _extract_zip(archive_path, raw_dir / ds["extract_subdir"], logger)

    categories = cfg["gis"]["facility_categories"]
    for region_key, region_cfg in cfg.get("pilot_regions", {}).items():
        download_region_sentinel2_cog(region_key, region_cfg["sentinel2"], raw_dir, logger)
        download_region_osm(region_key, region_cfg["osm"], categories, raw_dir, logger)

    report = verify_dataset_budget(cfg)
    if not report["within_budget"]:
        raise RuntimeError(f"Dataset budget exceeded after download: {report}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Download datasets under <500 MB budget.")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    print(json.dumps(download_all(cfg), indent=2))


if __name__ == "__main__":
    main()
