"""Faster R-CNN R50-FPN detector wrapper hooking backbone.body.layer2."""

from __future__ import annotations

import torch
import torch.nn as nn

from config import DetectorSpec, get_detector_spec
from detectors.base import DetectorAdapter, _FeatureCaptured, _prepare_batch_tensor
from detectors.weights_manager import ensure_weights


def _load_state_dict(path: str) -> dict[str, torch.Tensor]:
    """Load a local PyTorch state dict safely across PyTorch versions."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


class FasterRCNNDetectorAdapter(DetectorAdapter):
    """Adapter for torchvision Faster R-CNN R50-FPN tapping ``backbone.body.layer2``."""

    def __init__(
        self,
        weights: str | None = None,
        device: str | torch.device | None = None,
        conf_threshold: float = 0.25,
    ) -> None:
        spec: DetectorSpec = get_detector_spec("faster_rcnn_r50_fpn")
        super().__init__(spec=spec, device=device, conf_threshold=conf_threshold)

        try:
            from torchvision.models.detection import (  # type: ignore[import-not-found]
                FasterRCNN_ResNet50_FPN_Weights,
                fasterrcnn_resnet50_fpn,
            )
        except ImportError as exc:
            raise ImportError(
                "torchvision is required for FasterRCNNDetectorAdapter. "
                "Install it with `pip install torchvision`."
            ) from exc

        self.model = fasterrcnn_resnet50_fpn(weights=None)
        if weights not in ("NONE", "none"):
            local_path = (
                str(ensure_weights(spec.name)) if weights is None else str(weights)
            )
            self.model.load_state_dict(_load_state_dict(local_path))
            categories = FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta.get(
                "categories", []
            )
            self.class_names = {idx: str(name) for idx, name in enumerate(categories)}

        # Keep fixed 640x640 spatial geometry so backbone.body.layer2 stays 80x80.
        self.model.transform.min_size = (spec.grid_size[0] * spec.stride,)
        self.model.transform.max_size = spec.grid_size[1] * spec.stride
        self.model.transform.size_divisible = 32

        self.model = self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self._hooked_layer: nn.Module = self.model.get_submodule(spec.layer_name)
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

    def extract_features(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Run frozen transform + ResNet body up to ``layer2`` only."""
        batch = _prepare_batch_tensor(image_tensor, self.device)
        self._captured = None
        self._early_exit = True
        try:
            with torch.no_grad():
                image_list, _ = self.model.transform([batch[0]], None)
                self.model.backbone.body(image_list.tensors)
        except _FeatureCaptured:
            pass
        finally:
            self._early_exit = False

        if self._captured is None:
            raise RuntimeError(
                f"Forward hook on {self.spec.layer_name} did not capture features."
            )
        return self._captured[0].to(dtype=torch.float32)

    def extract_features_and_boxes(
        self, image_tensor: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run full Faster R-CNN inference for Calibration Step 1 only."""
        batch = _prepare_batch_tensor(image_tensor, self.device)
        self._captured = None
        self._early_exit = False

        with torch.no_grad():
            outputs = self.model([batch[0]])

        if self._captured is None:
            raise RuntimeError(
                f"Forward hook on {self.spec.layer_name} did not capture features."
            )
        features = self._captured[0].to(dtype=torch.float32)

        pred = outputs[0]
        scores = pred["scores"].detach()
        keep = scores >= self.conf_threshold
        boxes_xyxy = (
            pred["boxes"].detach()[keep].to(device=self.device, dtype=torch.float32)
        )
        class_ids = (
            pred["labels"].detach()[keep].to(device=self.device, dtype=torch.int64)
        )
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

