"""GIS spatial accessibility and urban service coverage analysis pipeline.

Explicitly separates:
1. Visual information extracted from satellite imagery (AI patch indicators)
2. Geographic information from external spatial datasets (OSM facilities & roads)
3. Computed accessibility indicators (Euclidean & optional road-network distance)
4. Unknown/unmodeled factors (population, capacity, terrain, socioeconomic status)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.utils import load_config, resolve_path, write_json


def _haversine_meters(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 coordinates."""
    r = 6371000.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return float(2.0 * r * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a)))


def _lonlat_to_local_meters(lons: np.ndarray, lats: np.ndarray, ref_lat: float) -> np.ndarray:
    """Convert WGS84 coordinates to local tangent-plane meters for fast spatial indexing."""
    m_per_deg_lat = 111132.92 - 559.82 * np.cos(2 * np.radians(ref_lat))
    m_per_deg_lon = 111412.84 * np.cos(np.radians(ref_lat))
    x = lons * m_per_deg_lon
    y = lats * m_per_deg_lat
    return np.column_stack([x, y])


def load_facilities_geojson(path: str | Path) -> pd.DataFrame:
    """Load OSM facility points/centroids from a GeoJSON file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        gj = json.load(fh)
    rows: list[dict[str, Any]] = []
    for feat in gj.get("features", []):
        geom = feat.get("geometry") or {}
        props = feat.get("properties") or {}
        coords = geom.get("coordinates")
        gtype = geom.get("type")
        if gtype == "Point" and coords and len(coords) >= 2:
            lon, lat = float(coords[0]), float(coords[1])
        elif gtype in {"Polygon", "MultiPolygon"} and coords:
            ring = coords[0] if gtype == "Polygon" else coords[0][0]
            arr = np.asarray(ring, dtype=float)
            lon, lat = float(arr[:, 0].mean()), float(arr[:, 1].mean())
        else:
            continue
        rows.append(
            {
                "osm_id": props.get("osm_id"),
                "name": props.get("name", "Unnamed Facility"),
                "category": props.get("category", "public_facility"),
                "amenity": props.get("amenity", "unknown"),
                "lon": lon,
                "lat": lat,
                "provenance": "external_osm_data",
            }
        )
    return pd.DataFrame(rows)


def build_road_graph_from_geojson(path: str | Path) -> nx.Graph:
    """Construct an undirected weighted road graph (meters) from OSM LineString GeoJSON."""
    graph = nx.Graph()
    file_path = Path(path)
    if not file_path.exists():
        return graph
    with file_path.open("r", encoding="utf-8") as fh:
        gj = json.load(fh)

    for feat in gj.get("features", []):
        geom = feat.get("geometry") or {}
        if geom.get("type") != "LineString":
            continue
        coords = geom.get("coordinates") or []
        for idx in range(len(coords) - 1):
            u = (round(float(coords[idx][0]), 6), round(float(coords[idx][1]), 6))
            v = (round(float(coords[idx + 1][0]), 6), round(float(coords[idx + 1][1]), 6))
            if u == v:
                continue
            dist = _haversine_meters(u[0], u[1], v[0], v[1])
            graph.add_edge(u, v, weight=dist)
    return graph


def compute_accessibility_indicators(
    tiles_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    radii_meters: list[int] | None = None,
    road_graph: nx.Graph | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute Euclidean and optional road-network distances from urban tiles to public facilities."""
    radii = radii_meters or [500, 1000, 2000]
    if tiles_df.empty:
        raise ValueError("tiles_df is empty; cannot compute accessibility indicators.")

    work = tiles_df.copy()
    ref_lat = float(work["lat"].mean())
    tile_xy = _lonlat_to_local_meters(work["lon"].to_numpy(float), work["lat"].to_numpy(float), ref_lat)

    if facilities_df.empty:
        work["nearest_any_facility_m"] = np.nan
        work["provenance_accessibility"] = "unavailable_no_osm_facilities"
        summary = {
            "status": "partial",
            "reason": "No OSM facilities found inside pilot bounding box.",
            "num_tiles": int(len(work)),
            "num_facilities": 0,
        }
        return work, summary

    categories = sorted(facilities_df["category"].unique().tolist())
    all_xy = _lonlat_to_local_meters(
        facilities_df["lon"].to_numpy(float),
        facilities_df["lat"].to_numpy(float),
        ref_lat,
    )
    all_tree = cKDTree(all_xy)
    dists_any, idx_any = all_tree.query(tile_xy, k=1)
    work["nearest_any_facility_m"] = np.round(dists_any, 1)
    work["nearest_any_facility_name"] = facilities_df.iloc[idx_any]["name"].to_numpy()

    for cat in categories:
        sub = facilities_df[facilities_df["category"] == cat].reset_index(drop=True)
        sub_xy = _lonlat_to_local_meters(sub["lon"].to_numpy(float), sub["lat"].to_numpy(float), ref_lat)
        sub_tree = cKDTree(sub_xy)
        cat_dists, _ = sub_tree.query(tile_xy, k=1)
        work[f"nearest_{cat}_m"] = np.round(cat_dists, 1)

    for r in radii:
        work[f"within_{r}m_any"] = work["nearest_any_facility_m"] <= r

    road_network_computed = False
    if road_graph is not None and road_graph.number_of_nodes() > 0:
        nodes = np.asarray(list(road_graph.nodes()), dtype=float)
        node_xy = _lonlat_to_local_meters(nodes[:, 0], nodes[:, 1], ref_lat)
        node_tree = cKDTree(node_xy)

        _, fac_node_idx = node_tree.query(all_xy, k=1)
        facility_nodes = [tuple(nodes[i]) for i in fac_node_idx]
        lengths_from_fac = nx.multi_source_dijkstra_path_length(road_graph, sources=facility_nodes, weight="weight")

        _, tile_node_idx = node_tree.query(tile_xy, k=1)
        snap_dist_m, _ = node_tree.query(tile_xy, k=1)
        road_dists = []
        for idx, s_dist in zip(tile_node_idx, snap_dist_m):
            node = tuple(nodes[idx])
            if node in lengths_from_fac and s_dist <= 1500.0:
                road_dists.append(round(float(lengths_from_fac[node] + s_dist), 1))
            else:
                road_dists.append(np.nan)
        work["road_network_nearest_m"] = road_dists
        road_network_computed = True

    work["provenance_accessibility"] = "computed_accessibility"
    work["uninferable_notice"] = (
        "Excludes population density, facility capacity, socioeconomic status, terrain barriers, and travel cost."
    )

    urban_mask = (
        work["ai_urban_indicator"].isin(["dense_urban", "less_dense_or_industrial"])
        if "ai_urban_indicator" in work.columns
        else pd.Series([True] * len(work))
    )
    urban_tiles = work[urban_mask]

    coverage_by_radius = {
        f"{r}m": round(float((urban_tiles["nearest_any_facility_m"] <= r).mean() * 100.0), 2)
        if not urban_tiles.empty
        else 0.0
        for r in radii
    }
    summary = {
        "status": "ok",
        "num_tiles": int(len(work)),
        "num_urban_flagged_tiles": int(urban_mask.sum()),
        "num_facilities": int(len(facilities_df)),
        "facilities_by_category": facilities_df["category"].value_counts().to_dict(),
        "mean_euclidean_nearest_m": round(float(work["nearest_any_facility_m"].mean()), 1),
        "median_euclidean_nearest_m": round(float(work["nearest_any_facility_m"].median()), 1),
        "urban_tile_coverage_pct_by_radius": coverage_by_radius,
        "road_network_distance_computed": road_network_computed,
        "limitations": [
            "OpenStreetMap facility completeness in Sana'a may be partial.",
            "Euclidean and OSM-graph distances do not account for elevation, road conditions, checkpoints, or facility capacity.",
            "Satellite-derived urban indicators reflect visual built-up appearance only, not population or socioeconomic need.",
        ],
    }
    return work, summary


def export_interactive_map(
    tiles_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    output_html: str | Path,
) -> Path | None:
    """Create a Folium interactive HTML map if folium is installed."""
    try:
        import folium
    except ImportError:
        return None

    center_lat = float(tiles_df["lat"].mean()) if not tiles_df.empty else 15.3547
    center_lon = float(tiles_df["lon"].mean()) if not tiles_df.empty else 44.2066
    m = folium.Map(location=[center_lat, center_lon], zoom_start=13, tiles="OpenStreetMap")

    color_map = {
        "dense_urban": "#d9534f",
        "less_dense_or_industrial": "#f0ad4e",
        "non_urban": "#5cb85c",
    }
    for _, row in tiles_df.iterrows():
        ind = str(row.get("ai_urban_indicator", "unknown"))
        color = color_map.get(ind, "#5bc0de")
        dist_txt = row.get("nearest_any_facility_m", "N/A")
        popup = f"Tile: {row.get('tile_id', '')}<br>AI Indicator: {ind}<br>Nearest OSM Facility: {dist_txt} m"
        folium.CircleMarker(
            location=[float(row["lat"]), float(row["lon"])],
            radius=4,
            color=color,
            fill=True,
            fill_opacity=0.6,
            popup=popup,
        ).add_to(m)

    cat_colors = {"health": "red", "school": "blue", "public_facility": "purple"}
    for _, row in facilities_df.iterrows():
        cat = str(row.get("category", "public_facility"))
        folium.Marker(
            location=[float(row["lat"]), float(row["lon"])],
            popup=f"{row.get('name', 'Facility')} ({cat} / {row.get('amenity', '')})",
            icon=folium.Icon(color=cat_colors.get(cat, "gray"), icon="info-sign"),
        ).add_to(m)

    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out))
    return out


def export_tiles_geojson(df: pd.DataFrame, output_geojson: str | Path) -> Path:
    """Export tile indicators as QGIS-compatible GeoJSON."""
    features = []
    for _, row in df.iterrows():
        props = {k: (None if pd.isna(v) else v) for k, v in row.items() if k not in {"lon", "lat"}}
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [float(row["lon"]), float(row["lat"])]},
                "properties": props,
            }
        )
    out = Path(output_geojson)
    write_json({"type": "FeatureCollection", "features": features}, out)
    return out


def run_region_geospatial_analysis(
    cfg: dict[str, Any],
    region_key: str,
    tiles_csv: Path | None = None,
    facilities_geojson: Path | None = None,
    roads_geojson: Path | None = None,
) -> dict[str, Any]:
    """Run full GIS accessibility analysis and exports for a configured pilot region."""
    root = Path(cfg["_project_root"])
    proc_dir = resolve_path(cfg["paths"]["data_processed"], root)
    raw_dir = resolve_path(cfg["paths"]["data_raw"], root)
    rep_dir = resolve_path(cfg["paths"]["reports_dir"], root)
    region_cfg = cfg["pilot_regions"][region_key]

    resolved_tiles = tiles_csv or (proc_dir / f"{region_key}_pilot" / "tiles_predictions.csv")
    if not resolved_tiles.exists():
        resolved_tiles = proc_dir / f"{region_key}_pilot" / "tiles_index.csv"
    if not resolved_tiles.exists():
        raise FileNotFoundError(f"No tiles CSV found for region '{region_key}' at {resolved_tiles}")

    osm_subdir = region_cfg["osm"]["output_dir"]
    fac_path = facilities_geojson or (raw_dir / osm_subdir / "facilities.geojson")
    roads_path = roads_geojson or (raw_dir / osm_subdir / "roads.geojson")

    tiles_df = pd.read_csv(resolved_tiles)
    fac_df = load_facilities_geojson(fac_path) if fac_path.exists() else pd.DataFrame()
    road_graph = build_road_graph_from_geojson(roads_path) if roads_path.exists() else None

    out_df, summary = compute_accessibility_indicators(
        tiles_df=tiles_df,
        facilities_df=fac_df,
        radii_meters=list(cfg["gis"]["default_radii_meters"]),
        road_graph=road_graph,
    )
    summary["region"] = region_key
    summary["display_name"] = region_cfg.get("display_name", region_key)

    out_df.to_csv(rep_dir / f"{region_key}_accessibility_table.csv", index=False)
    export_tiles_geojson(out_df, rep_dir / f"{region_key}_accessibility.geojson")
    write_json(summary, rep_dir / f"{region_key}_accessibility_summary.json")

    map_tiles = out_df.iloc[:: max(1, len(out_df) // 1200)] if len(out_df) > 1200 else out_df
    map_facs = fac_df.iloc[:: max(1, len(fac_df) // 800)] if len(fac_df) > 800 else fac_df
    export_interactive_map(map_tiles, map_facs, rep_dir / f"{region_key}_accessibility_map.html")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GIS urban accessibility analysis on pilot outputs.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--region", default="all", help="Configured pilot region key (e.g. sanaa, dhamar) or 'all'.")
    parser.add_argument("--tiles-csv", default=None)
    parser.add_argument("--facilities-geojson", default=None)
    parser.add_argument("--roads-geojson", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    regions = list(cfg.get("pilot_regions", {}).keys()) if args.region == "all" else [args.region]
    summaries = {}
    for region_key in regions:
        summaries[region_key] = run_region_geospatial_analysis(
            cfg=cfg,
            region_key=region_key,
            tiles_csv=Path(args.tiles_csv) if args.tiles_csv else None,
            facilities_geojson=Path(args.facilities_geojson) if args.facilities_geojson else None,
            roads_geojson=Path(args.roads_geojson) if args.roads_geojson else None,
        )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
