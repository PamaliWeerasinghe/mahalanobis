"""Offline unit tests for local weight caching and reuse in weights_manager."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DETECTOR_REGISTRY
from detectors import weights_manager


def test_ensure_weights_reuses_existing_non_empty_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cached_file = tmp_path / "yolov8n.pt"
    cached_file.write_bytes(b"fake-yolo-weights")

    mock_yolo_dl = MagicMock(side_effect=AssertionError("Should not download!"))
    monkeypatch.setattr(weights_manager, "_download_yolo_weights", mock_yolo_dl)

    with caplog.at_level(logging.INFO, logger=weights_manager.__name__):
        resolved = weights_manager.ensure_weights("yolov8n", weights_dir=tmp_path)

    assert resolved == cached_file
    mock_yolo_dl.assert_not_called()
    assert f"Using cached local weights: {cached_file}" in caplog.text


def test_ensure_weights_downloads_once_then_reuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[Path] = []

    def fake_yolo_download(spec, target_path: Path) -> Path:
        calls.append(target_path)
        target_path.write_bytes(b"downloaded-bytes")
        return target_path

    monkeypatch.setattr(weights_manager, "_download_yolo_weights", fake_yolo_download)

    first = weights_manager.ensure_weights("yolo11n", weights_dir=tmp_path)
    assert first == tmp_path / "yolo11n.pt"
    assert first.is_file()
    assert len(calls) == 1

    with caplog.at_level(logging.INFO, logger=weights_manager.__name__):
        second = weights_manager.ensure_weights("yolo11n", weights_dir=tmp_path)

    assert second == first
    assert len(calls) == 1  # No second download call
    assert f"Using cached local weights: {first}" in caplog.text


def test_ensure_weights_redownloads_if_existing_file_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_file = tmp_path / "yolov5su.pt"
    empty_file.write_bytes(b"")

    def fake_yolo_download(spec, target_path: Path) -> Path:
        target_path.write_bytes(b"valid-weights")
        return target_path

    monkeypatch.setattr(weights_manager, "_download_yolo_weights", fake_yolo_download)

    resolved = weights_manager.ensure_weights("yolov5s", weights_dir=tmp_path)
    assert resolved == empty_file
    assert resolved.read_bytes() == b"valid-weights"


def test_ensure_weights_faster_rcnn_dispatches_and_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[Path] = []

    def fake_frcnn_download(spec, target_path: Path) -> Path:
        calls.append(target_path)
        target_path.write_bytes(b"fake-state-dict")
        return target_path

    monkeypatch.setattr(
        weights_manager, "_download_faster_rcnn_weights", fake_frcnn_download
    )

    first = weights_manager.ensure_weights("faster_rcnn_r50_fpn", weights_dir=tmp_path)
    assert first == tmp_path / "fasterrcnn_resnet50_fpn.pth"
    assert len(calls) == 1

    with caplog.at_level(logging.INFO, logger=weights_manager.__name__):
        second = weights_manager.ensure_weights(
            "faster_rcnn_r50_fpn", weights_dir=tmp_path
        )

    assert second == first
    assert len(calls) == 1
    assert f"Using cached local weights: {first}" in caplog.text


def test_download_all_weights_covers_full_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_yolo_download(spec, target_path: Path) -> Path:
        target_path.write_bytes(b"yolo")
        return target_path

    def fake_frcnn_download(spec, target_path: Path) -> Path:
        target_path.write_bytes(b"frcnn")
        return target_path

    monkeypatch.setattr(weights_manager, "_download_yolo_weights", fake_yolo_download)
    monkeypatch.setattr(
        weights_manager, "_download_faster_rcnn_weights", fake_frcnn_download
    )

    resolved = weights_manager.download_all_weights(weights_dir=tmp_path)
    assert set(resolved.keys()) == set(DETECTOR_REGISTRY.keys())
    for name, path in resolved.items():
        assert path == tmp_path / DETECTOR_REGISTRY[name].default_weights
        assert path.is_file() and path.stat().st_size > 0


def test_ensure_weights_unknown_detector_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown detector"):
        weights_manager.ensure_weights("nonexistent_detector", weights_dir=tmp_path)


def test_ultralytics_device_arg_mapping() -> None:
    import torch

    from detectors.yolo_wrapper import _ultralytics_device_arg

    assert _ultralytics_device_arg(torch.device("cpu")) == "cpu"
    assert _ultralytics_device_arg(torch.device("mps")) == "mps"
    assert _ultralytics_device_arg(torch.device("cuda")) == 0
    assert _ultralytics_device_arg(torch.device("cuda", 1)) == 1

