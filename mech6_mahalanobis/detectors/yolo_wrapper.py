"""YOLO detector wrapper hooking layer 1 for YOLOv5s / YOLOv8n / YOLOv9c / YOLO11n."""

from __future__ import annotations

import torch
import torch.nn as nn

from config import DetectorSpec, get_detector_spec
from detectors.base import DetectorAdapter, _FeatureCaptured, _prepare_batch_tensor
from detectors.weights_manager import ensure_weights


def _ultralytics_device_arg(device: torch.device) -> str | int:
    """Convert a ``torch.device`` into a reliable Ultralytics ``device`` argument."""
    if device.type == "cuda":
        return 0 if device.index is None else int(device.index)
    return device.type


def _parse_layer_index(layer_name: str) -> int:
    """Parse a registry string like ``'layer 1'`` into integer module index ``1``."""
    tokens = layer_name.strip().split()
    if len(tokens) == 2 and tokens[0].lower() == "layer" and tokens[1].isdigit():
        return int(tokens[1])
    if layer_name.strip().isdigit():
        return int(layer_name.strip())
    raise ValueError(f"Unsupported YOLO layer specification: '{layer_name}'")


class YOLODetectorAdapter(DetectorAdapter):
    """Adapter for Ultralytics YOLO models tapping an early backbone layer."""

    def __init__(
        self,
        detector_name: str = "yolov8n",
        weights: str | None = None,
        device: str | torch.device | None = None,
        conf_threshold: float = 0.25,
    ) -> None:
        spec: DetectorSpec = get_detector_spec(detector_name)
        if spec.family != "yolo":
            raise ValueError(f"Detector '{detector_name}' is not a YOLO family model.")
        super().__init__(spec=spec, device=device, conf_threshold=conf_threshold)

        try:
            from ultralytics import YOLO  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for YOLODetectorAdapter. "
                "Install it with `pip install ultralytics`."
            ) from exc

        weights_path = (
            weights if weights is not None else str(ensure_weights(spec.name))
        )
        self.yolo = YOLO(weights_path)
        self.model: nn.Module = self.yolo.model.to(self.device)
        self.model.eval()
        # Fuse Conv+BN upfront so Step 1 (yolo.predict) and Phase 2 (extract_features)
        # execute identical layers with zero fused/unfused drift.
        if hasattr(self.model, "fuse"):
            try:
                self.model.fuse(verbose=False)
            except TypeError:
                self.model.fuse()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self.class_names = {
            int(k): str(v) for k, v in getattr(self.model, "names", {}).items()
        }
        self.layer_index = _parse_layer_index(spec.layer_name)
        self._hooked_layer: nn.Module = self.model.model[self.layer_index]
        self._captured: torch.Tensor | None = None
        self._early_exit = False

        self._handle = self._hooked_layer.register_forward_hook(self._hook_fn)

    def _hook_fn(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor | tuple[torch.Tensor, ...],
    ) -> None:
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        self._captured = tensor.detach()
        if self._early_exit:
            raise _FeatureCaptured()

    def _run_prefix_forward(self, batch: torch.Tensor) -> torch.Tensor:
        self._captured = None
        self._early_exit = True
        try:
            self.model(batch)
        except _FeatureCaptured:
            pass
        finally:
            self._early_exit = False

        if self._captured is None:
            raise RuntimeError(
                f"Forward hook on {self.spec.layer_name} did not capture features."
            )
        return self._captured[0].to(dtype=torch.float32)

    def extract_features(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Run frozen backbone up to layer 1 only (never executes detection head)."""
        batch = _prepare_batch_tensor(image_tensor, self.device)
        with torch.no_grad():
            return self._run_prefix_forward(batch)

    def extract_features_and_boxes(
        self, image_tensor: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run full YOLO inference for Calibration Step 1 only."""
        batch = _prepare_batch_tensor(image_tensor, self.device)
        self._captured = None
        self._early_exit = False

        with torch.no_grad():
            results = self.yolo.predict(
                source=batch,
                conf=self.conf_threshold,
                verbose=False,
                device=_ultralytics_device_arg(self.device),
            )

        if self._captured is None:
            raise RuntimeError(
                f"Forward hook on {self.spec.layer_name} did not capture features."
            )
        features = self._captured[0].to(dtype=torch.float32)

        boxes_obj = results[0].boxes if results else None
        if boxes_obj is None or len(boxes_obj) == 0:
            empty_boxes = torch.zeros((0, 4), dtype=torch.float32, device=self.device)
            empty_cls = torch.zeros((0,), dtype=torch.int64, device=self.device)
            return features, empty_boxes, empty_cls

        boxes_xyxy = boxes_obj.xyxy.detach().to(device=self.device, dtype=torch.float32)
        class_ids = boxes_obj.cls.detach().to(device=self.device, dtype=torch.int64)
        return features, boxes_xyxy, class_ids

    def close(self) -> None:
        """Remove the registered PyTorch forward hook."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __del__(self) -> None:
        if hasattr(self, "_handle") and self._handle is not None:
            self._handle.remove()
            self._handle = None

