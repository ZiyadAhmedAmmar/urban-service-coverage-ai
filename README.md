# AI-Based Urban Service Coverage Estimation Using Satellite Imagery, Transfer Learning, Deep Learning, and GIS

**Subtitle:** Cross-Domain Knowledge Transfer from General Satellite Land-Cover Datasets to Urban Infrastructure and Public-Service Planning.

> **Disclaimer & Scope:** This software is a **preliminary planning-support and research tool**, not an authoritative governmental decision-making system. It does **not** infer population size, poverty, vulnerability, medical need, or socioeconomic status from satellite imagery alone. All outputs explicitly distinguish between (1) visual indicators extracted from imagery, (2) external geospatial data (e.g., OpenStreetMap), (3) computed geographic accessibility indicators, and (4) unknown factors requiring field verification.

---

## 1. Project Overview

This project investigates whether visual representations learned by lightweight convolutional neural networks on a public satellite land-cover dataset (**EuroSAT RGB**, ~94.7 MB) can be transferred to a different geographic region (**Sana'a, Yemen** pilot area) to estimate urban density/land-cover indicators and combine them with OpenStreetMap (OSM) public-facility and road-network layers for preliminary service-coverage analysis.

### Key Design Principles
- **Strict `< 500 MB` Dataset Budget:** Enforced both before download and after extraction via `scripts/verify_budget.py` (target ~150–420 MB depending on optional benchmark selection).
- **Zero Data Leakage:** Supports spatial-block / scene-based splitting (`src/preprocessing.py`) so adjacent or same-scene tiles do not leak across train/validation/test splits.
- **Honest Scientific Reporting:** No fabricated metrics, citations, or fake UI predictions. When checkpoints or datasets are absent, the pipeline and Streamlit UI explicitly report `unavailable`.
- **Cross-Platform Compute:** Automatically detects CUDA GPU and falls back cleanly to CPU (`src/utils.py`), compatible with local Windows/Linux environments, Google Colab, and Kaggle Notebooks.

---

## 2. Project Structure

```text
urban-service-coverage-ai/
├── README.md
├── requirements.txt
├── config/
│   └── config.yaml
├── data/
│   ├── dataset_manifest.json
│   ├── raw/
│   ├── processed/
│   └── splits/
├── notebooks/
│   └── experimental_pipeline.ipynb
├── src/
│   ├── __init__.py
│   ├── utils.py
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── transfer_learning.py
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   └── geospatial_analysis.py
├── scripts/
│   ├── download_datasets.py
│   ├── verify_budget.py
│   ├── prepare_sanaa_pilot.py
│   └── run_experiments.py
├── app/
│   └── streamlit_app.py
├── experiments/
├── checkpoints/
├── reports/
│   └── research_report.md
└── tests/
    └── test_pipeline.py
```

---

## 3. Environment Setup

### Local Conda Environment (`ml-course`)
```powershell
python -m pip install -r requirements.txt
```
*(Core ML/CV libraries such as PyTorch, torchvision, timm, scikit-learn, OpenCV, and Streamlit are already present in `ml-course`; GIS libraries such as `geopandas`, `shapely`, `rasterio`, `folium`, `pystac-client`, and `pytest` should be installed before running the full GIS/test pipeline.)*

### Google Colab / Kaggle
```bash
pip install -r requirements.txt
```

---

## 4. Reproducible Execution Workflow

### Step 1: Verify Hardware & Configuration
```powershell
python -c "from src.utils import get_device, load_config; print(get_device(), load_config('config/config.yaml')['project']['seed'])"
```

### Step 2: Download Datasets (Budget-Enforced `< 500 MB`)
```powershell
python scripts/download_datasets.py --config config/config.yaml
python scripts/verify_budget.py --config config/config.yaml
```

### Step 3: Prepare Sana'a Pilot Imagery & OSM Layers
```powershell
python scripts/prepare_sanaa_pilot.py --config config/config.yaml
```

### Step 4: Train & Evaluate Models (Source, Transfer, Fine-Tuning, Data Efficiency)
Single training run example:
```powershell
python -m src.train --config config/config.yaml --model resnet18 --domain source --epochs 20
```
Full experimental suite (Experiments 1–6):
```powershell
python scripts/run_experiments.py --config config/config.yaml
```

### Step 5: Run GIS Urban Accessibility Analysis
```powershell
python -m src.geospatial_analysis --config config/config.yaml
```

### Step 6: Launch Interactive Streamlit Application
```powershell
python -m streamlit run app/streamlit_app.py
```

### Step 7: Run Automated Tests
```powershell
python -m pytest tests/ -v
```
