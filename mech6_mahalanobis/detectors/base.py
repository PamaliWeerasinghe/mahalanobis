"""Abstract detector adapter interface and shared image-loading utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
import torch

from config import INPUT_SIZE, DetectorSpec, compute_stride, get_device


class _FeatureCaptured(Exception):
    """Internal control-flow signal to stop forward pass after the tapped layer."""


class DetectorAdapter(ABC):
    """Detector-agnostic interface for early feature extraction.

    Only subclasses in ``detectors/`` should depend on a specific detection
    library or layer path. Calibration, localization, and evaluation code
    interact exclusively through this interface.
    """

    def __init__(
        self,
        spec: DetectorSpec,
        device: str | torch.device | None = None,
        conf_threshold: float = 0.25,
    ) -> None:
        self.spec = spec
        self.device = (
            device if isinstance(device, torch.device) else get_device(device)
        )
        self.conf_threshold = conf_threshold
        self.class_names: dict[int, str] = {}

    @abstractmethod
    def extract_features(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Extract frozen early feature map ``Tensor[C, H, W]`` without boxes.

        Must run under ``torch.no_grad()`` and must not read or decode
        detector bounding boxes. Used during calibration steps 2-3 and live
        test-time localization.
        """

    @abstractmethod
    def extract_features_and_boxes(
        self, image_tensor: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract early features and predicted boxes for Calibration Step 1.

        Returns:
            A tuple ``(features, boxes_xyxy, class_ids)`` where:
            - ``features`` has shape ``[C, H, W]`` (float32).
            - ``boxes_xyxy`` has shape ``[N, 4]`` in input pixel space.
            - ``class_ids`` has shape ``[N]`` (int64).
        """

    def get_stride(self, features: torch.Tensor) -> float:
        """Compute stride ``s = input_width / W`` for the extracted feature map."""
        return compute_stride(int(features.shape[-1]), INPUT_SIZE[1])

    def format_class_label(self, class_id: int) -> str:
        """Format a numeric class ID into a readable profile key."""
        return format_class_key(class_id, self.class_names)


def format_class_key(
    class_id: int | str, class_names: Mapping[int, str] | None = None
) -> str:
    """Format ``'bg'`` or integer class ID as ``'<id>_<name>'`` when available."""
    if isinstance(class_id, str):
        return class_id
    cid = int(class_id)
    if class_names and cid in class_names:
        safe_name = class_names[cid].strip().lower().replace(" ", "_")
        return f"{cid}_{safe_name}"
    return str(cid)


def _prepare_batch_tensor(
    image_tensor: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Normalize input tensor shape to ``[1, 3, H, W]`` float32 on ``device``."""
    if image_tensor.ndim == 3:
        batch = image_tensor.unsqueeze(0)
    elif image_tensor.ndim == 4 and image_tensor.shape[0] == 1:
        batch = image_tensor
    else:
        raise ValueError(
            f"Expected image tensor of shape [3, H, W] or [1, 3, H, W], "
            f"got {tuple(image_tensor.shape)}"
        )
    return batch.to(device=device, dtype=torch.float32)


def load_image_rgb(
    image_path: str | Path, input_size: tuple[int, int] = INPUT_SIZE
) -> np.ndarray:
    """Load an image from disk as an RGB ``uint8`` array resized to ``input_size``."""
    path = Path(image_path)
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    target_h, target_w = input_size
    if rgb.shape[0] != target_h or rgb.shape[1] != target_w:
        rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return rgb


def image_to_tensor(rgb_image: np.ndarray) -> torch.Tensor:
    """Convert an RGB ``uint8`` ``[H, W, 3]`` image to float32 ``[3, H, W]`` in ``[0, 1]``."""
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected RGB image [H, W, 3], got {rgb_image.shape}")
    arr = rgb_image.astype(np.float32)
    if arr.max() > 1.0:
        arr /= 255.0
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def load_image_tensor(
    image_path: str | Path, input_size: tuple[int, int] = INPUT_SIZE
) -> torch.Tensor:
    """Load an image directly into a float32 ``[3, H, W]`` RGB tensor in ``[0, 1]``."""
    return image_to_tensor(load_image_rgb(image_path, input_size=input_size))

