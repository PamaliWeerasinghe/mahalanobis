"""Phase 1, Step 2: Per-class 99.5% quantile thresholds tau_k and tau_layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch

from calibration.step1_profiles import FeatureProfiles
from config import DEFAULT_HPARAMS
from detectors.base import DetectorAdapter
from localization.step1_distance_map import compute_distance_map


@dataclass
class ThresholdResult:
    """Calibrated layer-level and per-class distance thresholds."""

    layer_threshold: float
    class_thresholds: dict[str, float]
    class_cell_counts: dict[str, int]
    quantile: float
    min_threshold_cells: int


def calibrate_thresholds_from_features(
    feature_maps: Iterable[torch.Tensor | np.ndarray],
    profiles: FeatureProfiles,
    quantile: float = DEFAULT_HPARAMS.quantile,
    min_threshold_cells: int = DEFAULT_HPARAMS.min_threshold_cells,
    device: str | torch.device | None = None,
) -> ThresholdResult:
    """Compute ``tau_layer`` and per-class ``tau_k`` from clean feature maps.

    For each clean cell ``x``, computes ``s(x) = min_k d_k(x)`` and
    ``k*(x) = argmin_k d_k(x)``. Sets ``tau_k = Q_quantile({s(x) : k*(x) = k})``
    or falls back to ``tau_layer`` when ``|C_k| < min_threshold_cells``.
    """
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")

    num_classes = len(profiles.class_ids)
    all_chunks: list[np.ndarray] = []
    class_chunks: list[list[np.ndarray]] = [[] for _ in range(num_classes)]

    for features in feature_maps:
        dist_map, nearest_map = compute_distance_map(
            features=features,
            profiles=profiles,
            device=device,
            return_numpy=True,
        )
        s_flat = dist_map.reshape(-1).astype(np.float32, copy=False)
        k_flat = nearest_map.reshape(-1)
        all_chunks.append(s_flat)

        for idx in range(num_classes):
            vals = s_flat[k_flat == idx]
            if vals.size > 0:
                class_chunks[idx].append(vals)

    if not all_chunks:
        raise ValueError("No feature maps provided to calibrate_thresholds.")

    all_distances = np.concatenate(all_chunks, axis=0)
    tau_layer = float(np.quantile(all_distances, quantile))

    class_thresholds: dict[str, float] = {}
    class_cell_counts: dict[str, int] = {}

    for idx, label in enumerate(profiles.class_ids):
        if class_chunks[idx]:
            vals = np.concatenate(class_chunks[idx], axis=0)
            count = int(vals.size)
        else:
            vals = np.empty(0, dtype=np.float32)
            count = 0

        class_cell_counts[label] = count
        if count >= min_threshold_cells:
            class_thresholds[label] = float(np.quantile(vals, quantile))
        else:
            class_thresholds[label] = tau_layer

    return ThresholdResult(
        layer_threshold=tau_layer,
        class_thresholds=class_thresholds,
        class_cell_counts=class_cell_counts,
        quantile=float(quantile),
        min_threshold_cells=int(min_threshold_cells),
    )


def calibrate_thresholds(
    detector: DetectorAdapter,
    image_tensors: Iterable[torch.Tensor],
    profiles: FeatureProfiles,
    quantile: float = DEFAULT_HPARAMS.quantile,
    min_threshold_cells: int = DEFAULT_HPARAMS.min_threshold_cells,
) -> ThresholdResult:
    """Extract frozen features (no boxes) and calibrate distance thresholds."""

    def _feature_stream() -> Iterable[torch.Tensor]:
        for img in image_tensors:
            yield detector.extract_features(img)

    return calibrate_thresholds_from_features(
        feature_maps=_feature_stream(),
        profiles=profiles,
        quantile=quantile,
        min_threshold_cells=min_threshold_cells,
        device=detector.device,
    )

