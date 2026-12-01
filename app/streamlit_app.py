"""Streamlit web application for preliminary urban service coverage estimation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
from PIL import Image
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.geospatial_analysis import compute_accessibility_indicators, load_facilities_geojson
from src.inference import find_available_checkpoints, predict_image
from src.utils import load_config, read_json, resolve_path


st.set_page_config(
    page_title="Urban Service Coverage AI (Preliminary Planning Tool)",
    layout="wide",
)

cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")
root = Path(cfg["_project_root"])
manifest_path = resolve_path(cfg["paths"]["manifest_path"], root)
exp_dir = resolve_path(cfg["paths"]["experiments_dir"], root)
ckpt_dir = resolve_path(cfg["paths"]["checkpoints_dir"], root)
rep_dir = resolve_path(cfg["paths"]["reports_dir"], root)
raw_dir = resolve_path(cfg["paths"]["data_raw"], root)
proc_dir = resolve_path(cfg["paths"]["data_processed"], root)

st.title("AI-Based Urban Service Coverage Estimation")
st.caption(
    "Preliminary planning-support tool combining satellite visual indicators, transfer learning, and OpenStreetMap GIS layers. "
    "Does NOT infer population, poverty, or socioeconomic status."
)

pilot_regions = cfg.get("pilot_regions", {})
region_keys = list(pilot_regions.keys()) or ["sanaa"]
region_key = st.sidebar.selectbox(
    "Pilot Region",
    region_keys,
    format_func=lambda k: pilot_regions.get(k, {}).get("display_name", k),
)
region_cfg = pilot_regions.get(region_key, {})
osm_subdir = region_cfg.get("osm", {}).get("output_dir", f"{region_key}_osm")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Satellite Image Analysis", "Urban Analysis", "GIS Map", "Reports"],
)

checkpoints = find_available_checkpoints(ckpt_dir)

if page == "Dashboard":
    st.header("1. Project Overview & Verified State")
    col1, col2, col3 = st.columns(3)
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    col1.metric("Dataset Budget Limit", f"{manifest.get('budget_limit_mb', 500)} MB")
    col2.metric("Verified Raw Storage", f"{manifest.get('total_combined_mb', 0.0)} MB")
    col3.metric("Trained Checkpoints", str(len(checkpoints)))

    st.subheader("Dataset Manifest")
    if manifest.get("datasets"):
        st.dataframe(pd.DataFrame(manifest["datasets"]), use_container_width=True)
    else:
        st.info("Dataset manifest not found.")

    st.subheader("Experimental Results")
    results_csv = exp_dir / "results_summary.csv"
    if results_csv.exists():
        df_res = pd.read_csv(results_csv)
        st.dataframe(df_res, use_container_width=True)
    else:
        st.warning(
            "No experimental results available yet. Run `python scripts/download_datasets.py`, "
            "`python scripts/prepare_sanaa_pilot.py`, and `python scripts/run_experiments.py` to generate real results."
        )

elif page == "Satellite Image Analysis":
    st.header("2. Satellite Image Analysis")
    if not checkpoints:
        st.error(
            "Analysis unavailable: no trained model checkpoints exist in `checkpoints/`. "
            "Train a model first using `python -m src.train ...` or `python scripts/run_experiments.py`."
        )
    else:
        selected_ckpt = st.selectbox("Select trained checkpoint", [str(p) for p in checkpoints])
        uploaded = st.file_uploader("Upload a satellite image patch (PNG/JPG/TIF)", type=["png", "jpg", "jpeg", "tif", "tiff"])
        if uploaded is not None:
            img = Image.open(uploaded).convert("RGB")
            c1, c2 = st.columns([1, 2])
            c1.image(img, caption="Uploaded Satellite Patch", use_container_width=True)
            res = predict_image(
                img,
                checkpoint_path=selected_ckpt,
                urban_mapping=cfg["datasets"]["eurosat_rgb"].get("urban_class_mapping"),
            )
            if res["status"] != "ok":
                c2.error(res.get("reason", "Inference unavailable."))
            else:
                c2.metric("Predicted Class", res["prediction"], f"Confidence: {res['confidence']:.2%}")
                c2.metric("Predictive Entropy", f"{res['predictive_entropy']:.4f}")
                if "urban_indicator" in res:
                    c2.info(
                        f"Coarse Visual Urban Indicator: **{res['urban_indicator']}** "
                        f"({res['urban_indicator_confidence']:.2%}) — visual appearance only."
                    )
                prob_df = pd.DataFrame(
                    [{"Class": k, "Probability": v} for k, v in res["probabilities"].items()]
                ).sort_values("Probability", ascending=False)
                c2.bar_chart(prob_df.set_index("Class"))

elif page == "Urban Analysis":
    st.header(f"3. Urban & Service Coverage Analysis ({region_cfg.get('display_name', region_key)})")
    st.info(
        "Provenance separation: (1) AI visual indicators come from satellite patches; "
        "(2) facility points & roads come from OpenStreetMap; "
        "(3) accessibility radii are computed spatial distances; "
        "(4) population, capacity, terrain, and socioeconomic status remain UNKNOWN."
    )

    tiles_pred_path = proc_dir / f"{region_key}_pilot" / "tiles_predictions.csv"
    tiles_idx_path = proc_dir / f"{region_key}_pilot" / "tiles_index.csv"
    fac_path = raw_dir / osm_subdir / "facilities.geojson"

    tiles_source = tiles_pred_path if tiles_pred_path.exists() else tiles_idx_path
    if not tiles_source.exists() or not fac_path.exists():
        st.warning(
            f"Pilot spatial inputs for '{region_key}' are not prepared yet. Run `download_datasets.py`, `prepare_sanaa_pilot.py`, "
            "and `src.geospatial_analysis` after obtaining model predictions."
        )
    else:
        radius_m = st.slider("Configurable Coverage Threshold (meters)", min_value=200, max_value=5000, value=1000, step=100)
        tiles_df = pd.read_csv(tiles_source)
        fac_df = load_facilities_geojson(fac_path)
        enriched_df, summary = compute_accessibility_indicators(tiles_df, fac_df, radii_meters=[radius_m])

        m1, m2, m3 = st.columns(3)
        m1.metric("Pilot Tiles", summary.get("num_tiles", 0))
        m2.metric("OSM Facilities", summary.get("num_facilities", 0))
        cov_pct = summary.get("urban_tile_coverage_pct_by_radius", {}).get(f"{radius_m}m", 0.0)
        m3.metric(f"Urban Tiles Within {radius_m}m", f"{cov_pct}%")

        st.subheader("Facility Breakdown (External OSM Data)")
        st.json(summary.get("facilities_by_category", {}))
        st.subheader("Explicit Limitations")
        for item in summary.get("limitations", []):
            st.write(f"- {item}")
        st.dataframe(enriched_df.head(100), use_container_width=True)

elif page == "GIS Map":
    st.header(f"4. Interactive GIS Map ({region_cfg.get('display_name', region_key)})")
    map_html = rep_dir / f"{region_key}_accessibility_map.html"
    acc_csv = rep_dir / f"{region_key}_accessibility_table.csv"
    fac_path = raw_dir / osm_subdir / "facilities.geojson"

    if map_html.exists():
        st.components.v1.html(map_html.read_text(encoding="utf-8"), height=620, scrolling=True)
    elif acc_csv.exists():
        df_map = pd.read_csv(acc_csv)
        st.map(df_map[["lat", "lon"]])
    elif fac_path.exists():
        fac_df = load_facilities_geojson(fac_path)
        st.map(fac_df[["lat", "lon"]])
    else:
        st.warning(f"No GIS layers available yet for '{region_key}'. Prepare pilot data and run `python -m src.geospatial_analysis`.")

elif page == "Reports":
    st.header("5. Reports & Data Exports")
    report_md = rep_dir / "research_report.md"
    acc_csv = rep_dir / f"{region_key}_accessibility_table.csv"
    acc_json = rep_dir / f"{region_key}_accessibility_summary.json"
    results_csv = exp_dir / "results_summary.csv"

    for label, fpath, mime in [
        ("Dataset Manifest (JSON)", manifest_path, "application/json"),
        ("Experiment Summary (CSV)", results_csv, "text/csv"),
        (f"{region_key.title()} GIS Accessibility Table (CSV)", acc_csv, "text/csv"),
        (f"{region_key.title()} GIS Accessibility Summary (JSON)", acc_json, "application/json"),
        ("Research Report (Markdown)", report_md, "text/markdown"),
    ]:
        if fpath.exists():
            st.download_button(
                label=f"Download {label}",
                data=fpath.read_bytes(),
                file_name=fpath.name,
                mime=mime,
            )
        else:
            st.caption(f"{label}: not generated yet ({fpath.name}).")
