"""Phase 2, Step 2: Per-class ratio map r(x) = s(x)/tau(k*(x)) and hot mask H."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def compute_hot_cells(
    distance_map: np.ndarray,
    nearest_class_map: np.ndarray,
    class_ids: Sequence[str],
    class_thresholds: Mapping[str, float],
    default_threshold: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize distances by each cell's nearest-class threshold.

    Computes:
        ``r(x) = s(x) / tau(k*(x))``
        ``H(x) = r(x) > 1.0``
    """
    s = np.asarray(distance_map, dtype=np.float64)
    k_star = np.asarray(nearest_class_map, dtype=np.int64)
    if s.shape != k_star.shape or s.ndim != 2:
        raise ValueError(
            f"Expected matching 2D maps, got s={s.shape} and k_star={k_star.shape}"
        )

    tau_lut = np.empty(len(class_ids), dtype=np.float64)
    for idx, label in enumerate(class_ids):
        if label in class_thresholds:
            tau = float(class_thresholds[label])
        elif default_threshold is not None:
            tau = float(default_threshold)
        else:
            raise KeyError(
                f"Missing threshold for class '{label}' and no default_threshold given."
            )
        if tau <= 0.0:
            raise ValueError(f"Threshold for class '{label}' must be > 0, got {tau}")
        tau_lut[idx] = tau

    if k_star.size > 0 and (k_star.min() < 0 or k_star.max() >= len(class_ids)):
        raise ValueError(
            f"nearest_class_map indices out of range [0, {len(class_ids) - 1}]"
        )

    tau_map = tau_lut[k_star]
    ratio_map = s / tau_map
    hot_mask = ratio_map > 1.0
    return ratio_map, hot_mask

