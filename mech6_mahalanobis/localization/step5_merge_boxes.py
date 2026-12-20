"""Phase 2, Step 5: Within-scale merge, thickest-first cross-scale NMS, stride scaling."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping, Sequence

import numpy as np
import torch

from config import DEFAULT_HPARAMS
from localization.step1_distance_map import compute_distance_map
from localization.step2_hot_cells import compute_hot_cells
from localization.step3_join_closing import join_close
from localization.step4_thickness_mass import (
    RegionCandidate,
    extract_multiscale_regions,
)

if TYPE_CHECKING:
    from calibration.step1_profiles import FeatureProfiles


@dataclass
class PatchDetection:
    """Final localized adversarial patch candidate in input pixel coordinates."""

    box: tuple[float, float, float, float]  # (x1, y1, x2, y2) in pixels
    mass: float
    scale: int
    score: float
    peak: float
    cells: int


@dataclass
class LocalizationResult:
    """Full output of Phase 2 live localization for a single image."""

    detections: list[PatchDetection]
    distance_map: np.ndarray
    nearest_class_map: np.ndarray
    ratio_map: np.ndarray
    hot_mask: np.ndarray
    joined_mask: np.ndarray
    regions_by_scale: dict[int, list[RegionCandidate]]
    latency_ms: float


def boxes_overlap(
    box_a: tuple[float | int, float | int, float | int, float | int],
    box_b: tuple[float | int, float | int, float | int, float | int],
) -> bool:
    """Return True iff two half-open boxes share positive intersection area."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return min(ax2, bx2) > max(ax1, bx1) and min(ay2, by2) > max(ay1, by1)


def _merge_pair(a: RegionCandidate, b: RegionCandidate) -> RegionCandidate:
    union_box = (
        min(a.box[0], b.box[0]),
        min(a.box[1], b.box[1]),
        max(a.box[2], b.box[2]),
        max(a.box[3], b.box[3]),
    )
    total_mass = a.mass + b.mass
    total_cells = a.cells + b.cells
    total_hot = a.hot_cells + b.hot_cells
    if total_hot > 0:
        score = (a.score * a.hot_cells + b.score * b.hot_cells) / float(total_hot)
    elif total_cells > 0:
        score = (a.score * a.cells + b.score * b.cells) / float(total_cells)
    else:
        score = 0.0

    return RegionCandidate(
        box=union_box,
        mass=total_mass,
        scale=a.scale,
        score=score,
        peak=max(a.peak, b.peak),
        cells=total_cells,
        hot_cells=total_hot,
    )


def merge_within_scale(regions: Sequence[RegionCandidate]) -> list[RegionCandidate]:
    """Iteratively merge overlapping boxes within one scale into union boxes.

    Disjoint connected components contain different hot cells, so their masses
    are summed when merged. Iterates to a fixed point so transitive overlaps
    collapse into a single region.
    """
    current = list(regions)
    changed = True
    while changed:
        changed = False
        merged_out: list[RegionCandidate] = []
        used = [False] * len(current)

        for i in range(len(current)):
            if used[i]:
                continue
            acc = current[i]
            used[i] = True
            for j in range(i + 1, len(current)):
                if used[j]:
                    continue
                if boxes_overlap(acc.box, current[j].box):
                    acc = _merge_pair(acc, current[j])
                    used[j] = True
                    changed = True
            merged_out.append(acc)

        current = merged_out

    current.sort(key=lambda r: r.mass, reverse=True)
    return current


def merge_and_scale_detections(
    regions_by_scale: Mapping[int, Sequence[RegionCandidate]],
    stride: float,
    thicknesses: Sequence[int] = DEFAULT_HPARAMS.thicknesses,
) -> list[PatchDetection]:
    """Merge within scale, suppress across scales thickest-first, and scale to pixels."""
    kept_grid: list[RegionCandidate] = []

    for t in sorted((int(x) for x in thicknesses), reverse=True):
        merged = merge_within_scale(regions_by_scale.get(t, ()))
        for cand in merged:
            if any(boxes_overlap(cand.box, existing.box) for existing in kept_grid):
                continue
            kept_grid.append(cand)

    s = float(stride)
    detections: list[PatchDetection] = []
    for reg in kept_grid:
        c1, r1, c2, r2 = reg.box
        detections.append(
            PatchDetection(
                box=(s * c1, s * r1, s * c2, s * r2),
                mass=float(reg.mass),
                scale=int(reg.scale),
                score=float(reg.score),
                peak=float(reg.peak),
                cells=int(reg.cells),
            )
        )
    return detections


def localize_from_features(
    features: torch.Tensor | np.ndarray,
    profiles: FeatureProfiles,
    class_thresholds: Mapping[str, float],
    mass_thresholds: Mapping[str | int, float],
    default_threshold: float | None = None,
    join_cells: int = DEFAULT_HPARAMS.join_cells,
    thicknesses: Sequence[int] = DEFAULT_HPARAMS.thicknesses,
    device: str | torch.device | None = None,
) -> LocalizationResult:
    """Run all five Phase 2 localization stages on a single frozen feature map."""
    t_start = time.perf_counter()

    distance_map, nearest_class_map = compute_distance_map(
        features=features,
        profiles=profiles,
        device=device,
        return_numpy=True,
    )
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
        mass_thresholds=mass_thresholds,
    )
    detections = merge_and_scale_detections(
        regions_by_scale=regions_by_scale,
        stride=profiles.stride,
        thicknesses=thicknesses,
    )

    latency_ms = (time.perf_counter() - t_start) * 1000.0
    return LocalizationResult(
        detections=detections,
        distance_map=distance_map,
        nearest_class_map=nearest_class_map,
        ratio_map=ratio_map,
        hot_mask=hot_mask,
        joined_mask=joined_mask,
        regions_by_scale=regions_by_scale,
        latency_ms=latency_ms,
    )

