"""Detector factory, local weights caching, and public exports."""

from __future__ import annotations

import torch

from config import get_detector_spec
from detectors.base import (
    DetectorAdapter,
    format_class_key,
    image_to_tensor,
    load_image_rgb,
    load_image_tensor,
)
from detectors.weights_manager import download_all_weights, ensure_weights


def build_detector(
    detector_name: str,
    weights: str | None = None,
    device: str | torch.device | None = None,
    conf_threshold: float = 0.25,
) -> DetectorAdapter:
    """Instantiate the appropriate ``DetectorAdapter`` for ``detector_name``."""
    spec = get_detector_spec(detector_name)
    if spec.family == "yolo":
        from detectors.yolo_wrapper import YOLODetectorAdapter

        return YOLODetectorAdapter(
            detector_name=spec.name,
            weights=weights,
            device=device,
            conf_threshold=conf_threshold,
        )
    if spec.family == "faster_rcnn":
        from detectors.faster_rcnn_wrapper import FasterRCNNDetectorAdapter

        return FasterRCNNDetectorAdapter(
            weights=weights,
            device=device,
            conf_threshold=conf_threshold,
        )
    raise ValueError(f"Unsupported detector family: '{spec.family}'")


__all__ = [
    "DetectorAdapter",
    "build_detector",
    "download_all_weights",
    "ensure_weights",
    "format_class_key",
    "image_to_tensor",
    "load_image_rgb",
    "load_image_tensor",
]

