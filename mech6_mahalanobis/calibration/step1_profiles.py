"""Phase 1, Step 1: Streaming per-class Gaussian profiles with Ledoit-Wolf shrinkage."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
import torch

from config import DEFAULT_HPARAMS, compute_stride
from detectors.base import DetectorAdapter, format_class_key


@dataclass
class FeatureProfiles:
    """Calibrated per-class Mahalanobis profiles for a single tapped layer."""

    class_ids: list[str]
    means: dict[str, np.ndarray]
    precisions: dict[str, np.ndarray]
    cell_counts: dict[str, int]
    stride: float
    C: int
    layer_name: str

    def __post_init__(self) -> None:
        if len(self.class_ids) == 0:
            raise ValueError("FeatureProfiles must contain at least one class profile.")
        for key in self.class_ids:
            if key not in self.means or key not in self.precisions:
                raise ValueError(f"Missing mean or precision matrix for class '{key}'.")


@dataclass
class _RunningStats:
    """Streaming float64 sufficient statistics without storing raw feature vectors."""

    count: int
    sum_x: np.ndarray  # (C,)
    sum_xxT: np.ndarray  # (C, C)


class StreamingProfileAccumulator:
    """Accumulates ``n_k``, ``a = sum(x)``, and ``B = sum(x x^T)`` in float64."""

    def __init__(
        self,
        num_channels: int,
        stride: float,
        layer_name: str,
    ) -> None:
        if num_channels <= 0:
            raise ValueError(f"num_channels must be positive, got {num_channels}")
        self.C = int(num_channels)
        self.stride = float(stride)
        self.layer_name = str(layer_name)
        self._piles: dict[str, _RunningStats] = {}

    def _get_or_create(self, label: str) -> _RunningStats:
        stats = self._piles.get(label)
        if stats is None:
            stats = _RunningStats(
                count=0,
                sum_x=np.zeros(self.C, dtype=np.float64),
                sum_xxT=np.zeros((self.C, self.C), dtype=np.float64),
            )
            self._piles[label] = stats
        return stats

    def update(self, label: str, cells: np.ndarray | torch.Tensor) -> None:
        """Add a batch of feature cells ``[M, C]`` to pile ``label``."""
        if isinstance(cells, torch.Tensor):
            arr = cells.detach().cpu().numpy()
        else:
            arr = np.asarray(cells)

        if arr.size == 0:
            return
        if arr.ndim != 2 or arr.shape[1] != self.C:
            raise ValueError(
                f"Expected cells of shape [M, {self.C}], got {arr.shape}"
            )

        x = arr.astype(np.float64, copy=False)
        stats = self._get_or_create(label)
        stats.count += int(x.shape[0])
        stats.sum_x += np.sum(x, axis=0)
        stats.sum_xxT += x.T @ x

    def update_from_image(
        self,
        features: torch.Tensor | np.ndarray,
        boxes_xyxy: torch.Tensor | np.ndarray,
        class_ids: torch.Tensor | np.ndarray,
        bg_samples_per_image: int = DEFAULT_HPARAMS.bg_samples_per_image,
        rng: np.random.Generator | None = None,
        class_names: Mapping[int, str] | None = None,
    ) -> None:
        """Assign cells inside detected boxes to class piles and sample ``'bg'`` cells."""
        if isinstance(features, torch.Tensor):
            feat_np = features.detach().cpu().numpy()
        else:
            feat_np = np.asarray(features)

        if feat_np.ndim != 3 or feat_np.shape[0] != self.C:
            raise ValueError(
                f"Expected features of shape [{self.C}, H, W], got {feat_np.shape}"
            )

        _, height, width = feat_np.shape
        hwc = np.transpose(feat_np, (1, 2, 0)).astype(np.float64, copy=False)

        if isinstance(boxes_xyxy, torch.Tensor):
            boxes_np = boxes_xyxy.detach().cpu().numpy()
        else:
            boxes_np = np.asarray(boxes_xyxy)

        if isinstance(class_ids, torch.Tensor):
            cls_np = class_ids.detach().cpu().numpy()
        else:
            cls_np = np.asarray(class_ids)

        inside_any_box = np.zeros((height, width), dtype=bool)
        if boxes_np.size > 0:
            boxes_np = boxes_np.reshape(-1, 4)
            cls_np = cls_np.reshape(-1)
            for box, cid in zip(boxes_np, cls_np):
                x1, y1, x2, y2 = (float(v) for v in box)
                c1 = max(0, min(width, int(math.floor(x1 / self.stride))))
                r1 = max(0, min(height, int(math.floor(y1 / self.stride))))
                c2 = max(0, min(width, int(math.ceil(x2 / self.stride))))
                r2 = max(0, min(height, int(math.ceil(y2 / self.stride))))
                if c2 <= c1 or r2 <= r1:
                    continue
                inside_any_box[r1:r2, c1:c2] = True
                label = format_class_key(int(cid), class_names)
                self.update(label, hwc[r1:r2, c1:c2].reshape(-1, self.C))

        if bg_samples_per_image > 0:
            bg_coords = np.argwhere(~inside_any_box)
            num_available = bg_coords.shape[0]
            if num_available > 0:
                generator = rng if rng is not None else np.random.default_rng()
                if num_available > bg_samples_per_image:
                    chosen = generator.choice(
                        num_available, size=bg_samples_per_image, replace=False
                    )
                    bg_coords = bg_coords[chosen]
                bg_cells = hwc[bg_coords[:, 0], bg_coords[:, 1]]
                self.update("bg", bg_cells)

    @property
    def raw_counts(self) -> dict[str, int]:
        """Return cell counts accumulated so far for every pile."""
        return {label: stats.count for label, stats in self._piles.items()}

    def finalize(
        self,
        min_profile_cells: int = DEFAULT_HPARAMS.min_profile_cells,
        shrinkage_lambda: float = DEFAULT_HPARAMS.shrinkage_lambda,
    ) -> FeatureProfiles:
        """Compute regularized precision matrices for all piles meeting count criteria."""
        if not (0.0 <= shrinkage_lambda <= 1.0):
            raise ValueError(
                f"shrinkage_lambda must be in [0, 1], got {shrinkage_lambda}"
            )

        required_cells = max(int(min_profile_cells), 2 * self.C)
        identity = np.eye(self.C, dtype=np.float64)

        kept_ids: list[str] = []
        means: dict[str, np.ndarray] = {}
        precisions: dict[str, np.ndarray] = {}
        cell_counts: dict[str, int] = {}

        ordered_labels = sorted(
            self._piles.keys(), key=lambda lbl: (0 if lbl == "bg" else 1, lbl)
        )

        for label in ordered_labels:
            stats = self._piles[label]
            n_k = stats.count
            if n_k < required_cells or n_k < 2:
                continue

            mu_k = stats.sum_x / float(n_k)
            cov_k = (stats.sum_xxT - float(n_k) * np.outer(mu_k, mu_k)) / float(
                n_k - 1
            )
            cov_k = 0.5 * (cov_k + cov_k.T)

            trace_mean = float(np.trace(cov_k)) / float(self.C)
            sigma_k = (
                (1.0 - shrinkage_lambda) * cov_k
                + shrinkage_lambda * trace_mean * identity
            )
            sigma_k = 0.5 * (sigma_k + sigma_k.T)

            try:
                precision_k = np.linalg.inv(sigma_k)
            except np.linalg.LinAlgError as exc:
                raise ValueError(
                    f"Shrunk covariance matrix for pile '{label}' is singular "
                    f"(trace_mean={trace_mean}, lambda={shrinkage_lambda})."
                ) from exc

            precision_k = 0.5 * (precision_k + precision_k.T)
            kept_ids.append(label)
            means[label] = mu_k
            precisions[label] = precision_k
            cell_counts[label] = n_k

        if not kept_ids:
            raise ValueError(
                f"No pile reached the minimum count of {required_cells} cells. "
                f"Observed counts: {self.raw_counts}"
            )

        return FeatureProfiles(
            class_ids=kept_ids,
            means=means,
            precisions=precisions,
            cell_counts=cell_counts,
            stride=self.stride,
            C=self.C,
            layer_name=self.layer_name,
        )


def compute_shrunk_precision(
    cells: np.ndarray,
    shrinkage_lambda: float = DEFAULT_HPARAMS.shrinkage_lambda,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convenience helper computing ``(mu, S, P)`` directly from ``cells [N, C]``."""
    x = np.asarray(cells, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D array with at least 2 rows, got {x.shape}")
    n, c = x.shape
    mu = np.mean(x, axis=0)
    centered = x - mu
    cov = (centered.T @ centered) / float(n - 1)
    cov = 0.5 * (cov + cov.T)
    sigma = (
        (1.0 - shrinkage_lambda) * cov
        + shrinkage_lambda * (float(np.trace(cov)) / float(c)) * np.eye(c)
    )
    sigma = 0.5 * (sigma + sigma.T)
    precision = np.linalg.inv(sigma)
    precision = 0.5 * (precision + precision.T)
    return mu, cov, precision


def fit_profiles(
    detector: DetectorAdapter,
    image_tensors: Iterable[torch.Tensor],
    min_profile_cells: int = DEFAULT_HPARAMS.min_profile_cells,
    shrinkage_lambda: float = DEFAULT_HPARAMS.shrinkage_lambda,
    bg_samples_per_image: int = DEFAULT_HPARAMS.bg_samples_per_image,
    seed: int = 42,
) -> FeatureProfiles:
    """Fit per-class Mahalanobis profiles from clean training images.

    This is the only calibration step that reads detector bounding boxes.
    """
    rng = np.random.default_rng(seed)
    accumulator: StreamingProfileAccumulator | None = None

    for image_tensor in image_tensors:
        features, boxes_xyxy, class_ids = detector.extract_features_and_boxes(
            image_tensor
        )
        if accumulator is None:
            stride = compute_stride(
                int(features.shape[-1]), DEFAULT_HPARAMS.input_size[1]
            )
            accumulator = StreamingProfileAccumulator(
                num_channels=int(features.shape[0]),
                stride=stride,
                layer_name=detector.spec.layer_name,
            )
        accumulator.update_from_image(
            features=features,
            boxes_xyxy=boxes_xyxy,
            class_ids=class_ids,
            bg_samples_per_image=bg_samples_per_image,
            rng=rng,
            class_names=detector.class_names,
        )

    if accumulator is None:
        raise ValueError("No training images provided to fit_profiles.")

    return accumulator.finalize(
        min_profile_cells=min_profile_cells,
        shrinkage_lambda=shrinkage_lambda,
    )

