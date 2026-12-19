"""Download-once local weights cache manager for supported object detectors."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import torch

from config import DEFAULT_PATHS, DETECTOR_REGISTRY, DetectorSpec, get_detector_spec

logger = logging.getLogger(__name__)


def _is_valid_weight_file(path: Path) -> bool:
    """Return True iff ``path`` exists, is a regular file, and is non-empty."""
    return path.is_file() and path.stat().st_size > 0


def _download_yolo_weights(spec: DetectorSpec, target_path: Path) -> Path:
    """Download official Ultralytics YOLO weights into ``target_path``."""
    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "ultralytics is required to download YOLO weights. "
            "Install it with `pip install ultralytics`."
        ) from exc

    logger.info("Downloading YOLO weights for '%s' to %s", spec.name, target_path)
    # Passing target_path lets Ultralytics download directly into weights/ when supported.
    model = YOLO(str(target_path))

    # Fallback: if Ultralytics placed the file in cwd or its internal ckpt_path, move/copy it.
    if not _is_valid_weight_file(target_path):
        candidates: list[Path] = [Path.cwd() / spec.default_weights]
        ckpt_path = getattr(model, "ckpt_path", None)
        if ckpt_path:
            candidates.insert(0, Path(str(ckpt_path)))

        for candidate in candidates:
            if _is_valid_weight_file(candidate):
                target_path.parent.mkdir(parents=True, exist_ok=True)
                if candidate.resolve() != target_path.resolve():
                    shutil.move(str(candidate), str(target_path))
                break

    if not _is_valid_weight_file(target_path):
        raise RuntimeError(
            f"Failed to download YOLO weights for '{spec.name}' into {target_path}"
        )
    return target_path


def _download_faster_rcnn_weights(spec: DetectorSpec, target_path: Path) -> Path:
    """Download torchvision Faster R-CNN R50-FPN weights and save state_dict locally."""
    try:
        from torchvision.models.detection import (  # type: ignore[import-not-found]
            FasterRCNN_ResNet50_FPN_Weights,
            fasterrcnn_resnet50_fpn,
        )
    except ImportError as exc:
        raise ImportError(
            "torchvision is required to download Faster R-CNN weights. "
            "Install it with `pip install torchvision`."
        ) from exc

    logger.info(
        "Downloading Faster R-CNN weights for '%s' to %s", spec.name, target_path
    )
    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(target_path))

    if not _is_valid_weight_file(target_path):
        raise RuntimeError(
            f"Failed to save Faster R-CNN weights for '{spec.name}' to {target_path}"
        )
    return target_path


def ensure_weights(
    detector_name: str, weights_dir: str | Path | None = None
) -> Path:
    """Return the local cached weight path, downloading once if missing or empty.

    If the target file already exists and is non-empty inside ``weights_dir``,
    logs ``"Using cached local weights: <path>"`` and returns it directly with
    no network call.
    """
    spec = get_detector_spec(detector_name)
    cache_dir = Path(weights_dir) if weights_dir is not None else DEFAULT_PATHS.weights_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_path = cache_dir / spec.default_weights

    if _is_valid_weight_file(target_path):
        message = f"Using cached local weights: {target_path}"
        logger.info(message)
        print(message)
        return target_path

    if spec.family == "yolo":
        return _download_yolo_weights(spec, target_path)
    if spec.family == "faster_rcnn":
        return _download_faster_rcnn_weights(spec, target_path)
    raise ValueError(f"Unsupported detector family: '{spec.family}'")


def download_all_weights(weights_dir: str | Path | None = None) -> dict[str, Path]:
    """Prefetch pretrained weights for every detector in ``DETECTOR_REGISTRY``."""
    resolved: dict[str, Path] = {}
    for detector_name in DETECTOR_REGISTRY:
        resolved[detector_name] = ensure_weights(detector_name, weights_dir=weights_dir)
    return resolved

