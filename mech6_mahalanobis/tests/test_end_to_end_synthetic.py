"""End-to-end synthetic smoke test covering Phase 1, Phase 2, and Phase 3."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calibration.step1_profiles import fit_profiles
from calibration.step2_thresholds import calibrate_thresholds
from calibration.step3_mass_limits import calibrate_mass_limits
from calibration.step4_io import (
    load_calibration_config,
    load_profiles,
    save_calibration_config,
    save_profiles,
)
from config import LOCALIZATION_STEP_NAMES, DetectorSpec
from detectors.base import DetectorAdapter
from evaluation.metrics import evaluate_predictions
from evaluation.visualizer import (
    save_localization_step_visualizations,
    save_localization_visualization,
)
from localization.step5_merge_boxes import localize_from_features


class _SyntheticDetectorAdapter(DetectorAdapter):
    """Lightweight mock detector returning synthetic Gaussian feature maps."""

    def __init__(self, channels: int = 8, grid: int = 40, seed: int = 0) -> None:
        stride = 640 // grid
        spec = DetectorSpec(
            name="synthetic",
            family="yolo",
            layer_name="layer 1",
            channels=channels,
            stride=stride,
            grid_size=(grid, grid),
            default_weights="",
            layer_id="synthetic_layer1",
        )
        super().__init__(spec=spec, device="cpu")
        self.class_names = {0: "person"}
        self.channels = channels
        self.grid = grid
        self.stride = stride
        self.rng = np.random.default_rng(seed)
        self.extract_boxes_calls = 0

    def _make_clean_feature_map(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.rng.normal(loc=0.0, scale=1.0, size=(self.channels, self.grid, self.grid))
        feat[:, 5:20, 5:20] = self.rng.normal(loc=4.0, scale=0.8, size=(self.channels, 15, 15))
        boxes = torch.tensor(
            [[5 * self.stride, 5 * self.stride, 20 * self.stride, 20 * self.stride]],
            dtype=torch.float32,
        )
        cls_ids = torch.tensor([0], dtype=torch.int64)
        return torch.from_numpy(feat.astype(np.float32)), boxes, cls_ids

    def extract_features(self, image_tensor: torch.Tensor) -> torch.Tensor:
        if image_tensor.shape[0] == self.channels:
            return image_tensor.detach().clone()
        feat, _, _ = self._make_clean_feature_map()
        return feat

    def extract_features_and_boxes(
        self, image_tensor: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.extract_boxes_calls += 1
        return self._make_clean_feature_map()


def test_full_pipeline_synthetic(tmp_path: Path) -> None:
    detector = _SyntheticDetectorAdapter(channels=8, grid=40, seed=42)
    stride = detector.stride

    train_imgs = [torch.zeros((3, 640, 640)) for _ in range(15)]
    profiles = fit_profiles(
        detector=detector,
        image_tensors=train_imgs,
        min_profile_cells=200,
        shrinkage_lambda=0.01,
        bg_samples_per_image=250,
        seed=42,
    )
    assert "bg" in profiles.class_ids
    assert "0_person" in profiles.class_ids
    assert detector.extract_boxes_calls == 15

    calib_features = [detector._make_clean_feature_map()[0] for _ in range(50)]
    thresholds = calibrate_thresholds(
        detector=detector,
        image_tensors=calib_features,
        profiles=profiles,
        quantile=0.995,
        min_threshold_cells=100,
    )
    mass_limits = calibrate_mass_limits(
        detector=detector,
        image_tensors=calib_features,
        profiles=profiles,
        class_thresholds=thresholds.class_thresholds,
        default_threshold=thresholds.layer_threshold,
        join_cells=1,
        thicknesses=(0, 1, 2, 3),
        target_clean_fpr=0.02,
    )
    assert mass_limits.clean_images_flagged <= 0.02
    assert detector.extract_boxes_calls == 15

    pkl_path = save_profiles(profiles, tmp_path / "synthetic_profiles.pkl")
    cfg_path = save_calibration_config(
        path=tmp_path / "panel3_config.json",
        layer_id="synthetic_layer1",
        threshold_result=thresholds,
        mass_result=mass_limits,
        join_cells=1,
    )
    loaded_profiles = load_profiles(pkl_path)
    loaded_cfg = load_calibration_config(cfg_path, "synthetic_layer1")

    rng = np.random.default_rng(100)
    patched_samples = []
    latencies = []
    last_vis_data = None

    for _ in range(10):
        clean_feat, _, _ = detector._make_clean_feature_map()
        patched_feat = clean_feat.clone()
        patched_feat[:, 25:31, 22:28] = torch.from_numpy(
            rng.normal(loc=15.0, scale=0.5, size=(8, 6, 6)).astype(np.float32)
        )
        true_patch = (
            22.0 * stride,
            25.0 * stride,
            28.0 * stride,
            31.0 * stride,
        )

        feat = detector.extract_features(patched_feat)
        result = localize_from_features(
            features=feat,
            profiles=loaded_profiles,
            class_thresholds=loaded_cfg["class_thresholds"],
            mass_thresholds=loaded_cfg["mass_thresholds"],
            default_threshold=loaded_cfg["layer_threshold"],
            join_cells=loaded_cfg["join_cells"],
            thicknesses=(0, 1, 2, 3),
            device="cpu",
        )
        patched_samples.append(([true_patch], result.detections))
        latencies.append(result.latency_ms)
        last_vis_data = (true_patch, result)

    assert detector.extract_boxes_calls == 15

    clean_preds = []
    for feat in calib_features[:20]:
        res = localize_from_features(
            features=detector.extract_features(feat),
            profiles=loaded_profiles,
            class_thresholds=loaded_cfg["class_thresholds"],
            mass_thresholds=loaded_cfg["mass_thresholds"],
            default_threshold=loaded_cfg["layer_threshold"],
            join_cells=loaded_cfg["join_cells"],
            thicknesses=(0, 1, 2, 3),
            device="cpu",
        )
        clean_preds.append(res.detections)
        latencies.append(res.latency_ms)

    report = evaluate_predictions(
        patched_samples=patched_samples,
        clean_predictions=clean_preds,
        latencies_ms=latencies,
    )
    assert report.tpr == 1.0
    assert report.fpr <= 0.1
    assert report.mean_latency_ms > 0.0

    assert last_vis_data is not None
    true_patch, res = last_vis_data
    dummy_rgb = np.full((640, 640, 3), 128, dtype=np.uint8)
    vis_path = save_localization_visualization(
        image=dummy_rgb,
        anomaly_map=res.ratio_map,
        true_boxes=[true_patch],
        pred_detections=res.detections,
        output_path=tmp_path / "overlay.png",
        heatmap_label="r(x)",
        title="Synthetic End-to-End Smoke Test",
    )
    assert vis_path.exists()
    assert vis_path.stat().st_size > 1000

    step_paths = save_localization_step_visualizations(
        image=dummy_rgb,
        result=res,
        output_dir=tmp_path / "evaluations" / "synthetic",
        stem="sample",
        class_ids=loaded_profiles.class_ids,
        mass_thresholds=loaded_cfg["mass_thresholds"],
        true_boxes=[true_patch],
        heatmap_label="r(x)",
        title_prefix="synthetic | sample",
    )
    assert tuple(step_paths.keys()) == LOCALIZATION_STEP_NAMES
    for step_name in LOCALIZATION_STEP_NAMES:
        expected = tmp_path / "evaluations" / "synthetic" / step_name / "sample.png"
        assert step_paths[step_name] == expected
        assert expected.exists() and expected.stat().st_size > 1000

