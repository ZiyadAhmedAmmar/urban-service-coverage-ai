# Research Report: AI-Based Urban Service Coverage Estimation Using Satellite Imagery, Transfer Learning, Deep Learning, and GIS

**Subtitle:** Cross-Domain Knowledge Transfer from General Satellite Land-Cover Datasets to Urban Infrastructure and Public-Service Planning

**Status Notice:** All datasets, training runs (21 completed runs, 5 epochs each on CPU), evaluation metrics, pilot tile inference outputs, and GIS spatial accessibility indicators reported below were actually executed and verified in the local workspace. Where labels are absent (Sana'a and Dhamar Sentinel-2 pilot imagery), outputs are explicitly identified as unverified visual indicators requiring local validation.

---

## 1. Abstract
This project implements and evaluates a lightweight, reproducible planning-support pipeline combining transfer learning from open satellite land-cover imagery (**EuroSAT RGB**) with public-facility and road-network layers (**OpenStreetMap**) across two pilot study regions in Yemen: **Sana'a** and **Dhamar Governorate**. Under a verified **`277.803 MB`** total dataset footprint (well below the **`500.0 MB`** cap), four architectures (`CustomUrbanCNN`, `ResNet18`, `EfficientNet-B0`, `MobileNetV3-Small`) were trained and evaluated across 21 experimental runs. Pretrained `ResNet18` achieved **`97.88%`** accuracy (`0.9778` macro F1) on the 10-class EuroSAT test split, while `MobileNetV3-Small` achieved **`93.98%`** accuracy at **`1.41 ms/image`** CPU inference latency. In coarse urban-indicator transfer experiments, `frozen_backbone` transfer with only **`10%`** of training data improved test accuracy from **`89.24%`** (`scratch`) to **`99.41%`**. Pilot inference and GIS overlays processed **462 tiles** in Sana'a (`212` urban-flagged, `1,274` OSM facilities, `98.11%` urban-tile coverage within 1,000 m) and **3,540 tiles** in central Dhamar (`65` urban-flagged, `1,162` OSM facilities across Dhamar Governorate, `50.77%` urban-tile coverage within 1,000 m), highlighting both cross-regional domain shift and spatial service disparities.

## 2. Introduction
Urban planners and public institutions often need rapid preliminary spatial indicators of built-up density and proximity to essential services (health facilities, schools, civic services). High-resolution commercial imagery and authoritative municipal facility registries are frequently unavailable or expensive. Open Sentinel-2 imagery and crowdsourced OpenStreetMap (OSM) vectors offer a practical alternative when paired with transfer learning, rigorous data-leakage controls, and transparent separation between visual indicators, external map data, and unmodeled socioeconomic factors.

## 3. Problem Statement
Training convolutional networks from scratch on small or weakly supervised remote-sensing datasets leads to overfitting and poor generalization. Conversely, transferring a model trained on European Sentinel-2 land-cover patches to arid highland cities in Yemen (Sana'a and Dhamar) introduces substantial domain shift in roof materials, soil reflectance, and urban morphology. Investigating how much cross-domain transfer helps—and where domain shift limits reliability—within strict storage (`< 500 MB`) and CPU compute budgets is essential before deploying any planning-support tool.

## 4. Motivation
- Provide a reproducible, low-footprint urban analysis workflow compatible with modest local hardware (`CPU`), Google Colab, and Kaggle Notebooks.
- Enforce a strict `< 500 MB` dataset budget instead of multi-gigabyte benchmark bloat.
- Present AI outputs as preliminary spatial screening indicators rather than authoritative demographic, poverty, or policy claims.

## 5. Research Objectives
1. Build a verified `< 500 MB` dataset pipeline covering EuroSAT RGB plus Sana'a and Dhamar Sentinel-2 + OSM data.
2. Implement and benchmark four lightweight neural architectures (`CustomUrbanCNN`, `ResNet18`, `EfficientNet-B0`, `MobileNetV3-Small`).
3. Evaluate transfer-learning modes (`scratch`, `frozen_backbone`, `partial_finetune`, `full_finetune`), data efficiency (`10%`, `25%`, `50%`, `100%`), and augmentation ablation.
4. Combine satellite-derived urban indicators with OSM Euclidean and road-network accessibility metrics in an interactive Streamlit application.

## 6. Research Questions
1. How accurately do lightweight CNNs trained on EuroSAT RGB classify satellite land-cover and coarse urban density indicators?
2. How much target-split training data is required to stabilize performance under transfer learning?
3. Does transfer learning outperform training from scratch when labeled training data is reduced to 10%–25%?
4. Which architecture provides the best trade-off across accuracy, macro F1, parameter count, disk footprint, and CPU inference latency?
5. How reliably can satellite-derived visual urban indicators be combined with OSM-based service-coverage measurements in Sana'a and Dhamar?
6. What domain-shift, resolution, and completeness limitations arise when applying EuroSAT-trained models to Yemeni highland regions?

## 7. Literature Review (Context & Foundations)
- **EuroSAT (Helber et al., 2019):** A 27,000-patch Sentinel-2 benchmark across 10 land-use/land-cover classes widely adopted for lightweight remote-sensing classification.
- **ImageNet-to-Remote-Sensing Transfer:** Standard CNN backbones (`ResNet18`, `EfficientNet-B0`, `MobileNetV3`) pre-trained on ImageNet-1K transfer low- and mid-level edge/texture filters effectively to satellite patches.
- **Spatial Leakage Prevention:** Splitting adjacent image tiles randomly inflates evaluation scores due to spatial autocorrelation; spatial-block splitting isolates geographic blocks across splits.
- **GIS Accessibility Analysis:** Euclidean buffers provide baseline proximity screening, while shortest-path routing over OSM road graphs captures street-network constraints where road topology is mapped.

## 8. Dataset Description
Verified statistics recorded in `data/dataset_manifest.json` and `data/splits/eurosat_rgb_preprocessing_meta.json`:
- **EuroSAT RGB:** 27,000 valid `64×64×3` patches across 10 classes (`AnnualCrop`: 3,000, `Forest`: 3,000, `HerbaceousVegetation`: 3,000, `Highway`: 2,500, `Industrial`: 2,500, `Pasture`: 2,000, `PermanentCrop`: 2,500, `Residential`: 3,000, `River`: 2,500, `SeaLake`: 3,000) from 34 European countries; Copernicus open terms; `94,280,567` bytes compressed (`89.91 MB`) and `91,844,360` bytes extracted (`87.59 MB`).
- **Sana'a Sentinel-2 L2A Pilot (`S2B_38PMC_20251225_0_L2A`, 0.00% cloud):** Clipped to central Sana'a `[44.14, 15.29, 44.27, 15.42]`, `5,698,796` bytes (`5.43 MB`), tiled into **462** geo-referenced `64×64` patches.
- **Sana'a OpenStreetMap Vectors (ODbL):** `7,776,584` bytes (`7.42 MB`), containing **1,274 public facilities** (`836` health, `355` school, `83` public_facility) and **9,818 road segments**.
- **Dhamar Sentinel-2 L2A Pilot (`S2B_38PMB_20251205_0_L2A`, 0.00% cloud):** Clipped to central Dhamar plateau `[44.20, 14.40, 44.55, 14.75]`, `40,703,301` bytes (`38.82 MB`), tiled into **3,540** geo-referenced `64×64` patches.
- **Dhamar Governorate OpenStreetMap Vectors (ODbL):** `[43.50, 14.00, 44.83, 15.33]`, `50,994,048` bytes (`48.63 MB`), containing **1,162 public facilities** (`856` health, `242` school, `64` public_facility) and **21,258 road segments**.
- **Optional Benchmark (`UC Merced`, disabled):** Excluded from downloads to preserve the budget margin.

## 9. Dataset Budget
- **Hard Limit:** `< 500.0 MB` combined raw/extracted storage, enforced by `scripts/download_datasets.py` and `scripts/verify_budget.py`.
- **Actual Verified Footprint:** **`277.803 MB`** (`190.213 MB` downloaded archives/layers + `87.59 MB` extracted EuroSAT images), leaving **`222.197 MB`** under the hard limit.

## 10. Methodology
1. **Source Training:** Train four CNN architectures on 10-class EuroSAT RGB (`18,900` train / `4,050` val / `4,050` test).
2. **Coarse Urban Transfer:** Group EuroSAT into 3 urban indicators (`Residential` -> `dense_urban`, `Industrial`/`Highway` -> `less_dense_or_industrial`, remaining 7 classes -> `non_urban`) and compare `scratch`, `frozen_backbone`, `partial_finetune`, and `full_finetune` across data fractions.
3. **Pilot Inference:** Run the best 10-class `ResNet18` checkpoint on Sana'a (462 tiles) and Dhamar (3,540 tiles), aggregating posterior probabilities into coarse urban indicators without fabricating target ground-truth labels.
4. **GIS Overlay:** Combine tile indicators with OSM facilities and road graphs to compute Euclidean and road-network accessibility indicators.

## 11. Deep Learning Architecture
Four architectures were implemented in `src/models.py` and evaluated:
- `CustomUrbanCNN`: 4 conv blocks + BatchNorm + adaptive pooling (`1,207,402` params, `13.86 MB` checkpoint).
- `ResNet18` (`IMAGENET1K_V1` via `torchvision`, BSD-3-Clause): `11,181,642` params (`128.07 MB` checkpoint).
- `EfficientNet-B0` (`IMAGENET1K_V1` via `torchvision`, BSD-3-Clause): `4,020,358` params (`46.41 MB` checkpoint).
- `MobileNetV3-Small` (`IMAGENET1K_V1` via `torchvision`, BSD-3-Clause): `1,528,106` params (`17.70 MB` checkpoint).

## 12. Transfer Learning Strategy
Implemented in `src/transfer_learning.py`:
- **Scratch:** Random initialization on target classes.
- **Frozen Backbone:** Freeze pretrained feature extractor; train classification head only (`42.72 MB` saved state size for `ResNet18`).
- **Partial Fine-Tuning:** Unfreeze final backbone stage (`layer4`) + head (`0.1×` backbone LR).
- **Full Fine-Tuning:** Unfreeze all layers (`0.1×` backbone LR, `1.0×` head LR).
- **Probability-Mass Aggregation:** Sum 10-class EuroSAT softmax posteriors into 3 coarse urban indicators for unlabeled Yemen pilot tiles.

## 13. Preprocessing
Implemented in `src/preprocessing.py`:
- Integrity & duplicate inspection on EuroSAT: `27,000` valid images, **`0` corrupted**, **`0` exact SHA-256 duplicates**, **`300` perceptual near-duplicates** flagged.
- Stratified split (`70% / 15% / 15%`) for EuroSAT and `0.02°` spatial-block indexing (`assign_spatial_blocks`) for Sana'a and Dhamar tiles.
- Train-split-only normalization stats: `mean = [0.33732, 0.3753, 0.40474]`, `std = [0.19582, 0.13365, 0.11316]`.
- Satellite-safe augmentations: horizontal/vertical flips (`p=0.5`), discrete 90° rotations, mild color jitter.

## 14. Experimental Design
All 21 runs were executed for **5 epochs** (`batch_size=64`, `seed=42`) on local hardware (`CPU`, 8 cores, `torch 2.6.0+cu124`, driver `11070` incompatible with CUDA 12.4):
- **Exp 1–2 (Source Architecture Comparison):** 4 models on 10-class EuroSAT.
- **Exp 3–4 (Transfer Mode & Data Efficiency):** `ResNet18` across 4 modes × 4 fractions (`10%`, `25%`, `50%`, `100%`).
- **Exp 5 (Model Trade-off):** Accuracy/F1 vs params, checkpoint size, train time, and inference latency.
- **Exp 6 (Augmentation Ablation):** `full_finetune` at `100%` with augmentation vs without augmentation (`no_aug`).

## 15. Evaluation Metrics
Computed on the `4,050`-sample held-out test split in `src/evaluate.py`: Accuracy, 95% bootstrap confidence intervals (`n=500`), macro Precision, macro Recall, macro & weighted F1-score, per-class metrics, confusion matrices, and mean per-image CPU inference latency.

## 16. Results

### 16.1 Source-Domain Model Comparison (EuroSAT RGB, 10 Classes, 5 Epochs on CPU)
| Architecture | Mode | Best Val Acc | Test Acc | Macro F1 | Params | Checkpoint (MB) | Train Time (s) | Latency (ms/img) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet18` | `full_finetune` | 0.97235 | **0.97877** | **0.97784** | 11,181,642 | 128.07 | 2342.22 | 4.828 |
| `efficientnet_b0` | `full_finetune` | 0.97012 | 0.97210 | 0.97068 | 4,020,358 | 46.41 | 2316.18 | 5.177 |
| `mobilenet_v3_small` | `full_finetune` | 0.92617 | 0.93975 | 0.93646 | 1,528,106 | 17.70 | **819.20** | **1.411** |
| `custom_cnn` | `scratch` | 0.91407 | 0.92198 | 0.91957 | **1,207,402** | **13.86** | 1936.56 | 5.815 |

*(95% bootstrap CI for `resnet18`: Accuracy `[0.97358, 0.98321]`, Macro F1 `[0.97238, 0.98230]`.)*

### 16.2 Transfer Learning & Data Efficiency (`ResNet18`, 3 Urban-Mapped Classes)
| Transfer Mode | 10% Data Acc / F1 | 25% Data Acc / F1 | 50% Data Acc / F1 | 100% Data Acc / F1 |
| :--- | :---: | :---: | :---: | :---: |
| `scratch` | 0.89235 / 0.83862 | 0.91556 / 0.88153 | 0.93407 / 0.90692 | 0.96000 / 0.94693 |
| `frozen_backbone` | **0.99407 / 0.99171** | 0.99432 / 0.99184 | 0.99383 / 0.99075 | 0.99432 / 0.99217 |
| `partial_finetune` | 0.99235 / 0.98833 | 0.99284 / 0.98954 | 0.99284 / 0.98937 | 0.99506 / 0.99347 |
| `full_finetune` | 0.99259 / 0.98785 | **0.99506 / 0.99315** | 0.99358 / 0.99005 | **0.99580 / 0.99338** |

*(At 10% data, `frozen_backbone` 95% CI: Accuracy `[0.99160, 0.99630]`, F1 `[0.98810, 0.99504]`, trained in `393.90s`. At 100% data, `full_finetune` 95% CI: Accuracy `[0.99358, 0.99766]`, F1 `[0.98968, 0.99652]`.)*

### 16.3 Augmentation Ablation (`ResNet18`, `full_finetune`, 100% Data)
- **With augmentation:** Val Acc `0.99383`, Test Acc **`0.99580`**, Macro F1 **`0.99338`** (Train Acc `0.9944`).
- **Without augmentation (`no_aug`):** Val Acc `0.99383`, Test Acc `0.99333`, Macro F1 `0.99012` (Train Acc `0.9996`, indicating stronger memorization of training patches).

## 17. Discussion
- **Transfer Learning Gains:** Transferring EuroSAT-trained `ResNet18` representations dramatically outperforms training from scratch, especially in low-data regimes (`+10.17` percentage points in accuracy and `+0.1531` in macro F1 at 10% data). Notably, `frozen_backbone` at 10% data (`99.41%`) already outperforms `scratch` at 100% data (`96.00%`) while training ~5.8× faster (`393.9s` vs `2306.5s`).
- **Architecture Trade-offs:** `ResNet18` maximizes accuracy (`97.88%`), `EfficientNet-B0` delivers nearly matching accuracy (`97.21%`) at roughly one-third the parameter and checkpoint footprint (`46.41 MB`), and `MobileNetV3-Small` offers the fastest CPU throughput (`1.41 ms/image`, `819.2s` training) for constrained edge deployments.
- **Cross-Region Caveat:** High accuracy on EuroSAT-derived splits reflects **within-sensor, within-region** generalization; when applied zero-shot to Sana'a and Dhamar Sentinel-2 patches, domain shift visibly affects recall of arid built-up textures (see Section 19).

## 18. Error Analysis
From `experiments/exp_source_resnet18_full_finetune/eval_test.json` (`4,050` test patches):
- **`Residential` (450 samples):** Precision `0.9955`, Recall `0.9933`, F1 `0.9944` — only `3` patches misclassified (all as `Industrial`).
- **`Industrial` (375 samples):** Precision `0.9893`, Recall `0.9893`, F1 `0.9893` — `3` misclassified as `Highway` and `1` as `Residential`.
- **`Highway` (375 samples) vs `River` (375 samples):** The primary non-agricultural confusion occurred between linear corridors—`6` `Highway` patches were predicted as `River`, and `7` `River` patches were predicted as `Highway`.
- **Vegetation Overlap:** `PermanentCrop` (`0.9568` F1) had `9` patches confused with `HerbaceousVegetation` and `6` with `AnnualCrop`.

## 19. GIS Analysis (Sana'a & Dhamar Pilots)
Using `exp_source_resnet18_full_finetune` for batched inference followed by `src/geospatial_analysis.py` (with road-network shortest-path computation `road_network_distance_computed = true` for both regions):

| Pilot Region | Total Tiles | AI Urban-Flagged Tiles | OSM Facilities (`health / school / public`) | Mean / Median Nearest Distance | Urban Tile Coverage (`500 m / 1,000 m / 2,000 m`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sana'a (`sanaa`)** | 462 | 212 (`189` dense, `23` less dense/ind.) | 1,274 (`836 / 355 / 83`) | 664.7 m / 434.4 m | **89.15% / 98.11% / 100.0%** |
| **Dhamar (`dhamar`)** | 3,540 | 65 (`39` dense, `26` less dense/ind.) | 1,162 (`856 / 242 / 64`) | 2,866.7 m / 2,784.6 m | **40.00% / 50.77% / 66.15%** |

- **Interpretation & Domain Shift Check:** In central Sana'a, `212 / 462` tiles (`45.9%`) were visually flagged as urban and show high proximity to mapped OSM facilities (`98.11%` within 1 km). In central Dhamar's wider `0.35° × 0.35°` plateau clip, only `65 / 3,540` tiles (`1.84%`) were flagged as urban—reflecting both genuinely sparse rural plateaus outside Dhamar City/Ma'bar and **cross-domain under-detection** where arid highland masonry resembles EuroSAT `non_urban` soil/shrub classes. Among those 65 flagged urban tiles in Dhamar, only `50.77%` fall within 1,000 m of an OSM-mapped facility, identifying candidate peri-urban/town clusters for field verification.
- **Exported Artifacts:** `reports/{sanaa,dhamar}_accessibility_table.csv`, `reports/{sanaa,dhamar}_accessibility.geojson`, `reports/{sanaa,dhamar}_accessibility_summary.json`, and `reports/{sanaa,dhamar}_accessibility_map.html`.

## 20. Limitations
1. **Cross-Region Domain Shift:** European Sentinel-2 textures in EuroSAT differ from highland Yemeni stone/mud roofs and arid soils, causing conservative urban detection in Dhamar without local labeled fine-tuning.
2. **Spatial Resolution:** Sentinel-2 `10 m/px` RGB patches (`64×64` = `640 m × 640 m`) capture neighborhood-scale morphology, not individual houses, alleys, or small clinics.
3. **OSM Completeness Bias:** OSM coverage in Sana'a (`1,274` facilities in a compact city bbox) and Dhamar (`1,162` facilities across the whole governorate) reflects volunteer mapping density; rural facilities may be unmapped.
4. **Unmodeled Factors:** Satellite imagery and OSM coordinates do not capture population size, facility staffing/capacity, affordability, elevation/slope barriers, or travel time.
5. **Compute Constraint:** Local training ran on CPU (`5` epochs per run) because the local NVIDIA driver (`11070`) is older than PyTorch's CUDA `12.4` runtime.

## 21. Ethical Considerations
- Outputs are strictly **preliminary screening indicators** and must never replace field surveys, census counts, or governmental planning authority.
- Every output retains explicit provenance (`ai_visual_indicator`, `external_osm_data`, `computed_accessibility`, `unknown_uninferable`).
- OpenStreetMap **ODbL** attribution and Copernicus Sentinel data terms apply to all redistributed outputs.

## 22. Future Work
- Collect a small locally verified benchmark of labeled Sentinel-2 patches across Sana'a, Dhamar, and additional Yemeni cities to measure and correct domain shift via target fine-tuning.
- Add Sentinel-2 NIR/SWIR spectral indices (`NDBI`, `NDVI`) within the `< 500 MB` budget to distinguish arid bare soil from highland urban roofs.
- Incorporate DEM elevation/slope and road speed assumptions into travel-time isochrones.

## 23. Conclusion
A complete, reproducible, budget-compliant (`277.803 MB < 500 MB`) deep-learning and GIS urban analysis system was implemented and executed end-to-end. Empirical benchmarks across 21 runs confirm strong data-efficiency gains from transfer learning (`99.41%` vs `89.24%` at 10% data), while pilot overlays across **Sana'a** and **Dhamar** demonstrate practical GIS integration alongside honest quantification of cross-domain limitations.

## 24. References
1. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*. IEEE JSTARS.
2. OpenStreetMap Contributors. *OpenStreetMap Data (ODbL)* retrieved via Overpass API.
3. Copernicus Sentinel-2 L2A Cloud-Optimized GeoTIFF Archive via Element84 Earth Search STAC API (`earth-search.aws.element84.com/v1`).
4. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition* (`ResNet18`).
5. Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks* (`EfficientNet-B0`).
6. Howard, A., et al. (2019). *Searching for MobileNetV3* (`MobileNetV3-Small`).
