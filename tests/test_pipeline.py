"""Automated unit and integration tests for models, splits, budget guard, GIS, and inference."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.verify_budget import verify_dataset_budget
from src.geospatial_analysis import compute_accessibility_indicators
from src.inference import predict_image
from src.models import build_model
from src.preprocessing import assign_spatial_blocks, create_leakage_safe_splits
from src.transfer_learning import configure_trainable_layers, map_source_probabilities_to_urban_classes
from src.utils import load_config


class PipelineUnitTests(unittest.TestCase):
    def test_config_loads_and_budget_under_500mb(self) -> None:
        cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")
        self.assertEqual(cfg["dataset_budget"]["hard_limit_mb"], 500.0)
        report = verify_dataset_budget(cfg)
        self.assertTrue(report["within_budget"])

    def test_all_four_architectures_forward_pass(self) -> None:
        x = torch.randn(2, 3, 64, 64)
        for arch in ("custom_cnn", "resnet18", "efficientnet_b0", "mobilenet_v3_small"):
            model, spec = build_model(arch=arch, num_classes=3, pretrained=False)
            out = model(x)
            self.assertEqual(tuple(out.shape), (2, 3))
            self.assertGreater(spec.total_params, 0)

    def test_frozen_backbone_leaves_only_head_trainable(self) -> None:
        model, _ = build_model(arch="resnet18", num_classes=3, pretrained=False)
        configure_trainable_layers(model, arch="resnet18", transfer_mode="frozen_backbone")
        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(all(n.startswith("fc.") for n in trainable_names))

    def test_spatial_block_splitting_prevents_group_leakage(self) -> None:
        rows = []
        for idx in range(40):
            lon = 44.15 + (idx // 4) * 0.025
            lat = 15.30 + (idx % 2) * 0.005
            rows.append(
                {
                    "filepath": f"tile_{idx}.png",
                    "label": "dense_urban" if idx % 2 == 0 else "non_urban",
                    "lon": lon,
                    "lat": lat,
                    "is_exact_duplicate": False,
                }
            )
        df = assign_spatial_blocks(pd.DataFrame(rows), block_size_deg=0.02)
        split_df = create_leakage_safe_splits(df, group_col="group_id", seed=42)
        train_groups = set(split_df[split_df["split"] == "train"]["group_id"])
        val_groups = set(split_df[split_df["split"] == "val"]["group_id"])
        test_groups = set(split_df[split_df["split"] == "test"]["group_id"])
        self.assertTrue(train_groups.isdisjoint(val_groups))
        self.assertTrue(train_groups.isdisjoint(test_groups))
        self.assertTrue(val_groups.isdisjoint(test_groups))

    def test_source_probability_mapping_preserves_probability_mass(self) -> None:
        probs = torch.tensor([[0.4, 0.1, 0.2, 0.3]])
        src_classes = ["Residential", "Industrial", "Forest", "River"]
        mapping = {
            "Residential": "dense_urban",
            "Industrial": "less_dense_or_industrial",
            "Forest": "non_urban",
            "River": "non_urban",
        }
        mapped, names = map_source_probabilities_to_urban_classes(probs, src_classes, mapping)
        self.assertEqual(names, ["dense_urban", "less_dense_or_industrial", "non_urban"])
        self.assertAlmostEqual(float(mapped.sum().item()), 1.0, places=5)

    def test_inference_without_checkpoint_reports_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "dummy.png"
            Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(img_path)
            res = predict_image(img_path, checkpoint_path=None)
            self.assertEqual(res["status"], "unavailable")

    def test_gis_accessibility_computation(self) -> None:
        tiles = pd.DataFrame(
            [
                {"tile_id": "t1", "lon": 44.200, "lat": 15.350, "ai_urban_indicator": "dense_urban"},
                {"tile_id": "t2", "lon": 44.250, "lat": 15.400, "ai_urban_indicator": "non_urban"},
            ]
        )
        facilities = pd.DataFrame(
            [
                {"osm_id": "node/1", "name": "Test Clinic", "category": "health", "amenity": "clinic", "lon": 44.201, "lat": 15.351},
            ]
        )
        out_df, summary = compute_accessibility_indicators(tiles, facilities, radii_meters=[500, 2000])
        self.assertEqual(summary["status"], "ok")
        self.assertLess(out_df.loc[0, "nearest_any_facility_m"], 500.0)
        self.assertGreater(out_df.loc[1, "nearest_any_facility_m"], 2000.0)


if __name__ == "__main__":
    unittest.main()
