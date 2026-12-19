"""Phase 1, Step 3: Joint clean-image FPR mass limits L(0)..L(3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch

from calibration.step1_profiles import FeatureProfiles
from config import DEFAULT_HPARAMS
from detectors.base import DetectorAdapter
from localization.step1_distance_map import compute_distance_map
from localization.step2_hot_cells import compute_hot_cells
from localization.step3_join_closing import join_close
from localization.step4_thickness_mass import extract_multiscale_regions


@dataclass
class MassLimitsResult:
    """Calibrated per-thickness mass limits satisfying the joint FPR target."""

    mass_thresholds: dict[str, float]
    clean_images_flagged: float
    selected_q: int
    num_images: int
    max_masses: np.ndarray  # shape [N, T]


def compute_image_max_masses(
    distance_map: np.ndarray,
    nearest_class_map: np.ndarray,
    profiles: FeatureProfiles,
    class_thresholds: Mapping[str, float],
    default_threshold: float | None = None,
    join_cells: int = DEFAULT_HPARAMS.join_cells,
    thicknesses: Sequence[int] = DEFAULT_HPARAMS.thicknesses,
) -> dict[int, float]:
    """Run localization steps 2-4 without mass filtering and return ``m(n, t)``."""
    ratio_map, hot_mask = compute_hot_cells(
        distance_map=distance_map,
        nearest_class_map=nearest_class_map,
        class_ids=profiles.class_ids,
        class_thresholds=class_thresholds,
        default_threshold=default_threshold,
    )
    joined_mask = join_close(hot_mask, join_cells=join_cells)
    regions_by_scale = extract_multiscale_regions(
        joined_mask=joined_mask,
        ratio_map=ratio_map,
        hot_mask=hot_mask,
        thicknesses=thicknesses,
        mass_thresholds=None,
    )

    max_per_t: dict[int, float] = {}
    for t in thicknesses:
        regions = regions_by_scale.get(t, [])
        max_per_t[int(t)] = max((r.mass for r in regions), default=0.0)
    return max_per_t


def select_joint_mass_limits(
    max_masses: np.ndarray,
    thicknesses: Sequence[int] = DEFAULT_HPARAMS.thicknesses,
    target_clean_fpr: float = DEFAULT_HPARAMS.target_clean_fpr,
) -> MassLimitsResult:
    """Select the largest ``q >= 0`` keeping joint clean-image FPR <= target.

    For any integer ``q >= 0``, ``L(t)`` is the ``(q + 1)``-th largest value of
    ``m(., t)``. The joint FPR is:
        ``(1 / N) * sum_n 1[exists t : m(n, t) > L(t)]``.
    """
    arr = np.asarray(max_masses, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(thicknesses):
        raise ValueError(
            f"Expected max_masses of shape [N, {len(thicknesses)}], got {arr.shape}"
        )
    num_images = arr.shape[0]
    if num_images == 0:
        raise ValueError("Cannot select mass limits from 0 images.")
    if not (0.0 <= target_clean_fpr <= 1.0):
        raise ValueError(
            f"target_clean_fpr must be in [0, 1], got {target_clean_fpr}"
        )

    sorted_desc = np.sort(arr, axis=0)[::-1]

    best_q = 0
    best_limits = sorted_desc[0].copy()
    best_fpr = 0.0

    for q in range(num_images):
        limits_q = sorted_desc[q]
        flagged = np.any(arr > limits_q[None, :], axis=1)
        fpr = float(np.mean(flagged))
        if fpr <= target_clean_fpr + 1e-12:
            best_q = q
            best_limits = limits_q.copy()
            best_fpr = fpr
        else:
            break

    mass_thresholds = {
        str(int(t)): float(best_limits[idx]) for idx, t in enumerate(thicknesses)
    }

    return MassLimitsResult(
        mass_thresholds=mass_thresholds,
        clean_images_flagged=best_fpr,
        selected_q=best_q,
        num_images=num_images,
        max_masses=arr,
    )


def calibrate_mass_limits_from_features(
    feature_maps: Iterable[torch.Tensor | np.ndarray],
    profiles: FeatureProfiles,
    class_thresholds: Mapping[str, float],
    default_threshold: float | None = None,
    join_cells: int = DEFAULT_HPARAMS.join_cells,
    thicknesses: Sequence[int] = DEFAULT_HPARAMS.thicknesses,
    target_clean_fpr: float = DEFAULT_HPARAMS.target_clean_fpr,
    device: str | torch.device | None = None,
) -> MassLimitsResult:
    """Record ``m(n, t)`` across clean feature maps and fit joint limits ``L(t)``."""
    rows: list[list[float]] = []

    for features in feature_maps:
        dist_map, nearest_map = compute_distance_map(
            features=features,
            profiles=profiles,
            device=device,
            return_numpy=True,
        )
        max_per_t = compute_image_max_masses(
            distance_map=dist_map,
            nearest_class_map=nearest_map,
            profiles=profiles,
            class_thresholds=class_thresholds,
            default_threshold=default_threshold,
            join_cells=join_cells,
            thicknesses=thicknesses,
        )
        rows.append([max_per_t[int(t)] for t in thicknesses])

    if not rows:
        raise ValueError("No feature maps provided to calibrate_mass_limits.")

    return select_joint_mass_limits(
        max_masses=np.asarray(rows, dtype=np.float64),
        thicknesses=thicknesses,
        target_clean_fpr=target_clean_fpr,
    )


def calibrate_mass_limits(
    detector: DetectorAdapter,
    image_tensors: Iterable[torch.Tensor],
    profiles: FeatureProfiles,
    class_thresholds: Mapping[str, float],
    default_threshold: float | None = None,
    join_cells: int = DEFAULT_HPARAMS.join_cells,
    thicknesses: Sequence[int] = DEFAULT_HPARAMS.thicknesses,
    target_clean_fpr: float = DEFAULT_HPARAMS.target_clean_fpr,
) -> MassLimitsResult:
    """Extract frozen features (no boxes) and fit joint mass limits."""

    def _feature_stream() -> Iterable[torch.Tensor]:
        for img in image_tensors:
            yield detector.extract_features(img)

    return calibrate_mass_limits_from_features(
        feature_maps=_feature_stream(),
        profiles=profiles,
        class_thresholds=class_thresholds,
        default_threshold=default_threshold,
        join_cells=join_cells,
        thicknesses=thicknesses,
        target_clean_fpr=target_clean_fpr,
        device=detector.device,
    )

