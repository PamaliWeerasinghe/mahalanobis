"""Phase 2, Step 4: Multi-thickness opening, 8-connected components, and mass M(R)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, find_objects, label

from config import DEFAULT_HPARAMS
from localization.step3_join_closing import make_square_se

_CONNECTIVITY_8 = np.ones((3, 3), dtype=int)


@dataclass
class RegionCandidate:
    """Connected component detected at thickness scale ``t`` in grid coordinates."""

    box: tuple[int, int, int, int]  # half-open grid box (c1, r1, c2, r2)
    mass: float
    scale: int
    score: float
    peak: float
    cells: int
    hot_cells: int = 0


def morphological_open(mask: np.ndarray, thickness: int) -> np.ndarray:
    """Apply morphological opening ``O_t = dilation(erosion(J, B_t), B_t)``."""
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {arr.shape}")
    if thickness < 0:
        raise ValueError(f"thickness must be >= 0, got {thickness}")
    if thickness == 0 or not arr.any():
        return arr.copy()

    se = make_square_se(thickness)
    eroded = binary_erosion(arr, structure=se, border_value=0)
    opened = binary_dilation(eroded, structure=se, border_value=0)
    return opened.astype(bool, copy=False)


def extract_regions_at_thickness(
    joined_mask: np.ndarray,
    ratio_map: np.ndarray,
    hot_mask: np.ndarray,
    thickness: int,
    mass_limit: float | None = None,
) -> list[RegionCandidate]:
    """Extract 8-connected regions from ``O_t`` and compute mass over ``R & H``.

    Region mass uses only original hot cells ``H`` (never gap-filled cells added
    by closing):
        ``M(R) = sum(r[x] - 1.0 for x in R & H)``
    """
    joined = np.asarray(joined_mask, dtype=bool)
    ratios = np.asarray(ratio_map, dtype=np.float64)
    hot = np.asarray(hot_mask, dtype=bool)
    if joined.shape != ratios.shape or joined.shape != hot.shape or joined.ndim != 2:
        raise ValueError(
            f"Expected matching 2D arrays, got joined={joined.shape}, "
            f"ratios={ratios.shape}, hot={hot.shape}"
        )

    opened = morphological_open(joined, thickness=thickness)
    if not opened.any():
        return []

    labeled, num_features = label(opened, structure=_CONNECTIVITY_8)
    slices = find_objects(labeled)

    candidates: list[RegionCandidate] = []
    for comp_idx in range(num_features):
        sl = slices[comp_idx]
        if sl is None:
            continue
        sl_r, sl_c = sl
        comp_mask = labeled[sl_r, sl_c] == (comp_idx + 1)
        cells = int(np.sum(comp_mask))
        if cells == 0:
            continue

        comp_hot = comp_mask & hot[sl_r, sl_c]
        hot_cells = int(np.sum(comp_hot))
        if hot_cells > 0:
            r_vals = ratios[sl_r, sl_c][comp_hot]
            mass = float(np.sum(r_vals - 1.0))
            score = float(np.mean(r_vals))
            peak = float(np.max(r_vals))
        else:
            mass = 0.0
            score = 0.0
            peak = 0.0

        if mass_limit is not None and not (mass > float(mass_limit)):
            continue

        r1, r2 = int(sl_r.start), int(sl_r.stop)
        c1, c2 = int(sl_c.start), int(sl_c.stop)
        candidates.append(
            RegionCandidate(
                box=(c1, r1, c2, r2),
                mass=mass,
                scale=int(thickness),
                score=score,
                peak=peak,
                cells=cells,
                hot_cells=hot_cells,
            )
        )

    return candidates


def extract_multiscale_regions(
    joined_mask: np.ndarray,
    ratio_map: np.ndarray,
    hot_mask: np.ndarray,
    thicknesses: Sequence[int] = DEFAULT_HPARAMS.thicknesses,
    mass_thresholds: Mapping[str | int, float] | None = None,
) -> dict[int, list[RegionCandidate]]:
    """Run thickness opening and mass filtering for every ``t in thicknesses``."""
    regions_by_scale: dict[int, list[RegionCandidate]] = {}

    for t in thicknesses:
        t_int = int(t)
        limit: float | None = None
        if mass_thresholds is not None:
            if t_int in mass_thresholds:
                limit = float(mass_thresholds[t_int])
            elif str(t_int) in mass_thresholds:
                limit = float(mass_thresholds[str(t_int)])
            else:
                raise KeyError(
                    f"Missing mass threshold for thickness t={t_int} "
                    f"in {list(mass_thresholds.keys())}"
                )

        regions_by_scale[t_int] = extract_regions_at_thickness(
            joined_mask=joined_mask,
            ratio_map=ratio_map,
            hot_mask=hot_mask,
            thickness=t_int,
            mass_limit=limit,
        )

    return regions_by_scale

