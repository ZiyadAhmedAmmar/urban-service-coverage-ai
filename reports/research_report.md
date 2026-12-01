# Research Report: AI-Based Urban Service Coverage Estimation Using Satellite Imagery, Transfer Learning, Deep Learning, and GIS

**Subtitle:** Cross-Domain Knowledge Transfer from General Satellite Land-Cover Datasets to Urban Infrastructure and Public-Service Planning

**Status Notice:** This report documents the implemented architecture, verified dataset specifications, experimental design, and GIS methodology. The workspace includes 21 recorded experiment runs in `experiments/results_summary.csv`. These are benchmark-split results, not ground-truth validation of service coverage in Sana'a; pilot spatial metrics and their interpretation remain pending.

---

## 1. Abstract
This project designs and implements a lightweight, reproducible planning-support pipeline that pairs transfer learning from open satellite land-cover imagery (**EuroSAT RGB**, ~94.7 MB) with spatial public-facility and road-network layers (**OpenStreetMap**) for a pilot study in **Sana'a, Yemen**. The pipeline operates under a strict **< 500 MB** total dataset budget, prevents spatial data leakage via block-level splitting, evaluates four lightweight neural architectures (`CustomUrbanCNN`, `ResNet18`, `EfficientNet-B0`, `MobileNetV3-Small`), and separates satellite-derived visual indicators from external geospatial data and uninferable socioeconomic variables.

## 2. Introduction
Urban planners and public institutions often require rapid preliminary indicators of urban expansion and spatial proximity to essential services (health facilities, schools, civic services). High-resolution commercial imagery and up-to-date municipal registries are frequently unavailable or costly. Open multispectral/RGB satellite archives (Sentinel-2) and crowdsourced geospatial maps (OpenStreetMap) provide an accessible starting point when combined carefully with transfer learning and explicit uncertainty/provenance boundaries.

## 3. Problem Statement
Training deep neural networks from scratch on scarce, weakly annotated target-region satellite patches leads to severe overfitting and unreliable spatial indicators. Conversely, applying a land-cover classifier trained on European landscapes directly to an arid Middle Eastern city such as Sana'a introduces domain shift (roof materials, soil reflectance, street morphology). Evaluating whether cross-domain transfer learning mitigates limited target supervision under strict storage (< 500 MB) and compute budgets is therefore critical.

## 4. Motivation
- Enable reproducible urban-indicator extraction on modest hardware (local CPU/4 GB GPU, Colab, or Kaggle).
- Avoid multi-gigabyte benchmark bloat by enforcing a verified `< 500 MB` dataset budget.
- Ground AI outputs inside transparent GIS layers rather than overclaiming socioeconomic or demographic predictions.

## 5. Research Objectives
1. Establish a verified `< 500 MB` multi-source dataset pipeline covering source land-cover imagery and Sana'a pilot geospatial data.
2. Implement and compare four lightweight CNN architectures under multiple transfer-learning regimes.
3. Quantify data efficiency (`10%`, `25%`, `50%`, `100%`) and augmentation ablations.
4. Integrate visual urban-density indicators with OpenStreetMap Euclidean and road-network accessibility indicators in a practical Streamlit tool.

## 6. Research Questions
1. How well does a model trained on EuroSAT RGB perform when transferred to coarse urban indicators and cross-region imagery?
2. How much target-domain supervision is required to stabilize performance?
3. Does cross-domain transfer learning outperform training from scratch under limited target data?
4. Which architecture among `CustomUrbanCNN`, `ResNet18`, `EfficientNet-B0`, and `MobileNetV3-Small` offers the best trade-off across accuracy, F1-score, parameter count, disk footprint, and latency?
5. How reliably can satellite-derived urban indicators be combined with OSM-based service-coverage measures?
6. What geographic, annotation, and domain-shift limitations constrain cross-city deployment?

## 7. Literature Review (Context & Foundations)
- **EuroSAT (Helber et al., 2019):** Introduced a 27,000-patch Sentinel-2 land-use/land-cover benchmark across 10 classes widely used for lightweight remote-sensing transfer learning.
- **ImageNet-to-Remote-Sensing Transfer:** Standard backbones (`ResNet18`, `EfficientNet-B0`, `MobileNetV3`) pre-trained on ImageNet-1K capture transferable edge/texture hierarchies that often accelerate convergence on small remote-sensing datasets.
- **Spatial Leakage Prevention:** Random patch splitting across adjacent tiles overestimates generalization due to spatial autocorrelation; spatial-block cross-validation mitigates optimistic bias.
- **GIS Service-Area & Accessibility Analysis:** Euclidean buffers offer fast baseline screening, whereas road-network shortest-path distances capture routing constraints when street topology is mapped.

## 8. Dataset Description
Verified pre-download specifications recorded in `data/dataset_manifest.json`:
- **EuroSAT RGB:** 27,000 RGB patches (`64×64` px), 10 classes (`Residential`, `Industrial`, `Highway`, `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Pasture`, `PermanentCrop`, `River`, `SeaLake`), sourced from Sentinel-2 across 34 European countries; Copernicus open terms; ~94.7 MB compressed / ~89.5–90.3 MB extracted.
- **Sana'a Sentinel-2 L2A Pilot (`visual` COG):** Clipped to central Sana'a pilot bbox `[44.14, 15.29, 44.27, 15.42]` via Element84 Earth Search STAC (`no auth`); Copernicus open terms.
- **Sana'a OpenStreetMap Vectors:** Health facilities, schools, civic facilities, and road network extracted via Overpass API; licensed under **ODbL** (OpenStreetMap Contributors).
- **Optional Labeled Cross-Region Benchmark (`UC Merced`, disabled by default):** 2,100 images (`256×256`, 21 classes, USGS public domain).

## 9. Dataset Budget
- **Hard Limit:** `< 500.0 MB` combined raw/extracted storage, enforced programmatically in `scripts/download_datasets.py` and `scripts/verify_budget.py`.
- **Actual Verified Footprint:** 277.803 MB combined downloaded and extracted data, as recorded in `data/dataset_manifest.json`.

## 10. Methodology
The workflow follows four decoupled stages:
1. **Source Training:** Train models on 10-class EuroSAT RGB.
2. **Coarse Urban Mapping & Transfer:** Map urban-relevant land cover (`Residential` -> `dense_urban`, `Industrial`/`Highway` -> `less_dense_or_industrial`, remaining 7 classes -> `non_urban`) and evaluate `scratch`, `frozen_backbone`, `partial_finetune`, and `full_finetune`.
3. **Pilot Inference:** Slice Sana'a Sentinel-2 imagery into geo-referenced `64×64` tiles with spatial blocking and generate visual urban-density indicators.
4. **GIS Overlay:** Combine tile indicators with OSM facilities and road segments to compute Euclidean and network distances.

## 11. Deep Learning Architecture
Four models are implemented in `src/models.py`:
- `CustomUrbanCNN`: 4 convolutional blocks + BatchNorm + adaptive pooling + 2-layer MLP baseline.
- `ResNet18`: Residual backbone (`IMAGENET1K_V1` weights, BSD-3-Clause via `torchvision`).
- `EfficientNet-B0`: Compound-scaled mobile inverted bottleneck network (`IMAGENET1K_V1`).
- `MobileNetV3-Small`: Ultra-lightweight depthwise-separable architecture (`IMAGENET1K_V1`).

## 12. Transfer Learning Strategy
Implemented in `src/transfer_learning.py`:
- **Frozen Backbone:** Freeze feature extractor, train only classification head.
- **Partial Fine-Tuning:** Unfreeze final stage (`layer4` / `features[-2:]`) + head with differential learning rate (`0.1×` on backbone).
- **Full Fine-Tuning:** Unfreeze all parameters with differential learning rates.
- **Probability-Mass Head Mapping:** Supports zero-shot aggregation of 10-class EuroSAT posteriors into 3 coarse urban indicators when target labels are absent.

## 13. Preprocessing
Implemented in `src/preprocessing.py`:
- Image readability/corruption check (`Image.verify()`).
- Exact duplicate check (SHA-256) and near-duplicate check (64-bit average perceptual hash).
- Leakage-safe splitting (`StratifiedShuffleSplit` for independent source images; `GroupShuffleSplit` over spatial blocks for geo-referenced tiles).
- RGB mean/std computed **strictly on the `train` split** before validation/test evaluation.
- Satellite-safe augmentations: horizontal/vertical flips, discrete 90° rotations, and mild color jitter.

## 14. Experimental Design
Orchestrated by `scripts/run_experiments.py`:
- **Exp 1 (Baseline):** Training from scratch without transfer weights.
- **Exp 2 (Source Transfer):** Training on 10-class EuroSAT RGB across architectures.
- **Exp 3 (Fine-Tuning):** Comparing `scratch`, `frozen_backbone`, `partial_finetune`, and `full_finetune`.
- **Exp 4 (Data Efficiency):** Stratified training subsets at `10%`, `25%`, `50%`, and `100%`.
- **Exp 5 (Model Comparison):** Accuracy, macro F1, parameter count, checkpoint size (MB), training duration, and per-image latency.
- **Exp 6 (Ablation):** Augmentation enabled vs disabled.

## 15. Evaluation Metrics
Implemented in `src/evaluate.py`:
- Accuracy (with 95% bootstrap confidence intervals), macro Precision, macro Recall, macro & weighted F1-score, per-class classification report, confusion matrix heatmaps, and mean inference latency (ms/image).

## 16. Results
The workspace includes 21 recorded runs across source-model comparison, transfer/data-efficiency experiments, and augmentation ablation. Per-run accuracy, macro F1, timing, and model-size metrics are in `experiments/results_summary.csv`; detailed evaluation outputs are in each run directory. These benchmark results do not establish accuracy on unlabeled Sana'a imagery or real-world service coverage.

## 17. Discussion
*Interpretation of the recorded training logs and bootstrap intervals has not yet been completed. Sana'a pilot outputs require separate geographic validation.*

## 18. Error Analysis
Generated confusion matrices are available at `experiments/*/confusion_matrix_test.png`; qualitative inspection of misclassified `Residential` vs `Industrial`/`Highway` patches remains to be completed.

## 19. GIS Analysis
Implemented in `src/geospatial_analysis.py`:
- Computes nearest Euclidean distance (`cKDTree`) across `health`, `school`, and `public_facility` categories, coverage percentages at configurable radii (`500 m`, `1,000 m`, `2,000 m`), and shortest-path road-network distances (`networkx`) along OSM `highway` segments.
- *Pilot spatial metrics pending dataset download and tile inference.*

## 20. Limitations
1. **Domain Shift:** EuroSAT reflects European Sentinel-2 appearances; arid building materials and urban morphology in Sana'a differ substantially.
2. **Spatial Resolution:** Sentinel-2 RGB at 10 m/pixel cannot resolve individual buildings, narrow alleys, or small clinics.
3. **OSM Completeness:** OpenStreetMap coverage in Sana'a may omit unmapped clinics, informal schools, or road closures.
4. **Unmodeled Factors:** Satellite imagery and OSM coordinates cannot measure population density, facility staffing/capacity, affordability, terrain slope, or socioeconomic vulnerability.

## 21. Ethical Considerations
- Results must never be presented as definitive public-policy allocations or socioeconomic diagnoses.
- All outputs include explicit provenance tags (`ai_visual_indicator`, `external_osm_data`, `computed_accessibility`, `unknown_uninferable`).
- OpenStreetMap attribution (**ODbL**) and Copernicus Sentinel terms must be preserved in all downstream exports.

## 22. Future Work
- Acquire locally validated ground-truth urban-density labels for Sana'a via collaborative GIS validation.
- Incorporate Sentinel-2 multispectral bands (NIR/SWIR NDBI/NDVI indices) within the `< 500 MB` budget.
- Integrate elevation/DEM slope and travel-time modeling where verified data exist.

## 23. Conclusion
A modular, budget-enforced (`< 500 MB`), and scientifically transparent research codebase has been implemented. The repository includes benchmark experiment summaries; running the reproducible scripts can regenerate those comparisons and produce Sana'a pilot GIS outputs. Reported benchmark metrics are not a substitute for local ground-truth validation.

## 24. References
1. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*. IEEE JSTARS. (Zenodo record `10.5281/zenodo.7711096`).
2. OpenStreetMap Contributors. *OpenStreetMap Data (ODbL)* via Overpass API / Geofabrik.
3. Copernicus Sentinel-2 L2A Cloud-Optimized GeoTIFF Archive via Element84 Earth Search STAC API (`earth-search.aws.element84.com/v1`).
4. He, K., et al. (2016). *Deep Residual Learning for Image Recognition* (`ResNet18`).
5. Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks* (`EfficientNet-B0`).
6. Howard, A., et al. (2019). *Searching for MobileNetV3* (`MobileNetV3-Small`).
