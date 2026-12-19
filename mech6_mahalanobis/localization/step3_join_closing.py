"""Phase 2, Step 3: Morphological closing J = (H ⊕ B_1) ⊖ B_1."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion


def make_square_se(radius: int) -> np.ndarray:
    """Create a ``(2 * radius + 1) x (2 * radius + 1)`` all-ones square structuring element."""
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    side = 2 * int(radius) + 1
    return np.ones((side, side), dtype=bool)


def join_close(hot_mask: np.ndarray, join_cells: int = 1) -> np.ndarray:
    """Apply morphological closing with square window ``B_{join_cells}``.

    For ``join_cells = 1`` this uses a ``3 x 3`` window ``B_1``:
        ``J = erosion(dilation(H, B_1), B_1)``

    Uses ``border_value=0`` for dilation and ``border_value=1`` for erosion so
    closing stays extensive (``H ⊆ J``) and preserves hot cells along image edges.
    """
    mask = np.asarray(hot_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D hot_mask, got shape {mask.shape}")
    if join_cells < 0:
        raise ValueError(f"join_cells must be >= 0, got {join_cells}")
    if join_cells == 0 or not mask.any():
        return mask.copy()

    se = make_square_se(join_cells)
    dilated = binary_dilation(mask, structure=se, border_value=0)
    closed = binary_erosion(dilated, structure=se, border_value=1)
    return closed.astype(bool, copy=False)

