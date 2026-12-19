"""Phase 2, Step 1: Vectorized Mahalanobis distance map s(x) and nearest class k*(x)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from config import get_device

if TYPE_CHECKING:
    from calibration.step1_profiles import FeatureProfiles


def compute_distance_map(
    features: torch.Tensor | np.ndarray,
    profiles: FeatureProfiles,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    return_numpy: bool = True,
) -> tuple[np.ndarray, np.ndarray] | tuple[torch.Tensor, torch.Tensor]:
    """Compute per-cell minimum Mahalanobis distance ``s(x)`` and nearest class ``k*(x)``.

    For each profile ``k``:
        ``d_k^2(x) = rowsum(((X - mu_k) @ P_k) * (X - mu_k))``
        ``d_k(x)   = sqrt(clamp(d_k^2(x), min=0.0))``

    Returns:
        ``(distance_map, nearest_class_map)`` each of shape ``[H, W]``, where
        ``nearest_class_map`` contains integer indices into ``profiles.class_ids``.
    """
    target_device = (
        device if isinstance(device, torch.device) else get_device(device)
    )
    if dtype is None:
        compute_dtype = torch.float64 if target_device.type == "cpu" else torch.float32
    else:
        compute_dtype = dtype

    if isinstance(features, torch.Tensor):
        feat_t = features.detach().to(device=target_device, dtype=compute_dtype)
    else:
        feat_t = torch.from_numpy(np.asarray(features)).to(
            device=target_device, dtype=compute_dtype
        )

    if feat_t.ndim != 3:
        raise ValueError(
            f"Expected feature map of shape [C, H, W], got {tuple(feat_t.shape)}"
        )
    channels, height, width = feat_t.shape
    if channels != profiles.C:
        raise ValueError(
            f"Channel mismatch: feature map has C={channels}, profiles expect C={profiles.C}"
        )

    x = feat_t.permute(1, 2, 0).reshape(height * width, channels)
    num_cells = height * width

    with torch.no_grad():
        min_dist = torch.full(
            (num_cells,), float("inf"), dtype=compute_dtype, device=target_device
        )
        nearest_idx = torch.zeros(
            (num_cells,), dtype=torch.int64, device=target_device
        )

        for class_idx, label in enumerate(profiles.class_ids):
            mu = torch.as_tensor(
                profiles.means[label], dtype=compute_dtype, device=target_device
            )
            prec = torch.as_tensor(
                profiles.precisions[label], dtype=compute_dtype, device=target_device
            )
            diff = x - mu
            dist_sq = torch.sum((diff @ prec) * diff, dim=1)
            dist = torch.sqrt(torch.clamp(dist_sq, min=0.0))

            closer = dist < min_dist
            min_dist = torch.where(closer, dist, min_dist)
            nearest_idx = torch.where(closer, class_idx, nearest_idx)

    s_map = min_dist.reshape(height, width)
    k_map = nearest_idx.reshape(height, width)

    if return_numpy:
        return s_map.cpu().numpy(), k_map.cpu().numpy()
    return s_map, k_map

