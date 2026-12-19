"""CLI entrypoint for Phase 1 offline calibration (clean images only)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calibration.step1_profiles import fit_profiles
from calibration.step2_thresholds import calibrate_thresholds
from calibration.step3_mass_limits import calibrate_mass_limits
from calibration.step4_io import save_calibration_config, save_profiles
from config import DEFAULT_HPARAMS, DEFAULT_PATHS, ensure_directories, get_detector_spec
from detectors import build_detector, download_all_weights, load_image_tensor

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _list_images(directory: str | Path, max_images: int | None = None) -> list[Path]:
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Image directory not found: {root}")
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in _IMAGE_EXTS)
    if max_images is not None:
        paths = paths[:max_images]
    if not paths:
        raise ValueError(
            f"No images found in {root}. Place clean images there before running calibration."
        )
    return paths


def _iter_image_tensors(paths: list[Path], desc: str) -> Iterable[torch.Tensor]:
    for path in tqdm(paths, desc=desc, unit="img"):
        yield load_image_tensor(path, input_size=DEFAULT_HPARAMS.input_size)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Panel 3 Mech-6 Mahalanobis offline calibration."
    )
    parser.add_argument(
        "--download-all-weights",
        action="store_true",
        help="Prefetch pretrained weights for all registered detectors into weights/ and exit.",
    )
    parser.add_argument(
        "--detector",
        choices=["yolov5s", "yolov8n", "yolov9c", "yolo11n", "faster_rcnn_r50_fpn"],
        help="Object detector architecture from the registry.",
    )
    parser.add_argument(
        "--train-dir",
        default=str(DEFAULT_PATHS.data_train_dir),
        help="Clean training images directory for Step 1 (default: data/train).",
    )
    parser.add_argument(
        "--calib-dir",
        default=str(DEFAULT_PATHS.data_test_dir),
        help="Disjoint clean images directory for Steps 2-3 (default: data/test).",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Optional explicit detector weights path (defaults to weights/ cache).",
    )
    parser.add_argument(
        "--weights-dir",
        default=str(DEFAULT_PATHS.weights_dir),
        help="Local cache directory for pretrained weights (default: weights).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device to run on ('auto', 'cpu', 'cuda', 'mps').",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.25,
        help="Confidence threshold for detector boxes used in Step 1 only.",
    )
    parser.add_argument(
        "--profiles-out",
        default=None,
        help="Output .pkl path (default: outputs/profiles/<layer_id>_profiles.pkl).",
    )
    parser.add_argument(
        "--config-out",
        default=None,
        help="Output .json path (default: outputs/configs/panel3_config.json).",
    )
    parser.add_argument(
        "--layer-id",
        default=None,
        help="Override JSON calibrated layer key (defaults to detector layer_id).",
    )
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-calib", type=int, default=None)
    parser.add_argument(
        "--shrinkage-lambda", type=float, default=DEFAULT_HPARAMS.shrinkage_lambda
    )
    parser.add_argument("--quantile", type=float, default=DEFAULT_HPARAMS.quantile)
    parser.add_argument(
        "--min-profile-cells", type=int, default=DEFAULT_HPARAMS.min_profile_cells
    )
    parser.add_argument(
        "--min-threshold-cells",
        type=int,
        default=DEFAULT_HPARAMS.min_threshold_cells,
    )
    parser.add_argument(
        "--bg-samples", type=int, default=DEFAULT_HPARAMS.bg_samples_per_image
    )
    parser.add_argument(
        "--target-clean-fpr", type=float, default=DEFAULT_HPARAMS.target_clean_fpr
    )
    parser.add_argument(
        "--join-cells", type=int, default=DEFAULT_HPARAMS.join_cells
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    ensure_directories(DEFAULT_PATHS)
    args = parse_args()

    if args.download_all_weights:
        paths = download_all_weights(weights_dir=args.weights_dir)
        for name, path in paths.items():
            print(f"{name}: {path}")
        if not args.detector:
            return

    if not args.detector:
        raise SystemExit(
            "Error: --detector is required unless --download-all-weights is passed alone."
        )

    spec = get_detector_spec(args.detector)
    layer_id = args.layer_id or spec.layer_id

    profiles_out = (
        Path(args.profiles_out)
        if args.profiles_out
        else DEFAULT_PATHS.profiles_dir / f"{layer_id}_profiles.pkl"
    )
    config_out = (
        Path(args.config_out)
        if args.config_out
        else DEFAULT_PATHS.configs_dir / "panel3_config.json"
    )

    train_paths = _list_images(args.train_dir, max_images=args.max_train)
    calib_paths = _list_images(args.calib_dir, max_images=args.max_calib)

    detector = build_detector(
        detector_name=args.detector,
        weights=args.weights,
        device=args.device,
        conf_threshold=args.conf_threshold,
    )

    print(f"[Step 1/4] Fitting streaming profiles on {len(train_paths)} clean images...")
    profiles = fit_profiles(
        detector=detector,
        image_tensors=_iter_image_tensors(train_paths, desc="Step 1 profiles"),
        min_profile_cells=args.min_profile_cells,
        shrinkage_lambda=args.shrinkage_lambda,
        bg_samples_per_image=args.bg_samples,
        seed=args.seed,
    )
    print(f"Kept {len(profiles.class_ids)} piles: {profiles.class_ids}")

    print(f"[Step 2/4] Calibrating thresholds on {len(calib_paths)} clean images...")
    thresholds = calibrate_thresholds(
        detector=detector,
        image_tensors=_iter_image_tensors(calib_paths, desc="Step 2 thresholds"),
        profiles=profiles,
        quantile=args.quantile,
        min_threshold_cells=args.min_threshold_cells,
    )
    print(f"tau_layer = {thresholds.layer_threshold:.4f}")

    print(f"[Step 3/4] Calibrating joint mass limits on {len(calib_paths)} clean images...")
    mass_limits = calibrate_mass_limits(
        detector=detector,
        image_tensors=_iter_image_tensors(calib_paths, desc="Step 3 mass limits"),
        profiles=profiles,
        class_thresholds=thresholds.class_thresholds,
        default_threshold=thresholds.layer_threshold,
        join_cells=args.join_cells,
        thicknesses=DEFAULT_HPARAMS.thicknesses,
        target_clean_fpr=args.target_clean_fpr,
    )
    print(
        f"mass_thresholds = {mass_limits.mass_thresholds} | "
        f"q = {mass_limits.selected_q} | "
        f"clean_images_flagged = {mass_limits.clean_images_flagged:.4f}"
    )

    print("[Step 4/4] Saving profiles and calibration JSON...")
    save_profiles(profiles, profiles_out)
    save_calibration_config(
        path=config_out,
        layer_id=layer_id,
        threshold_result=thresholds,
        mass_result=mass_limits,
        join_cells=args.join_cells,
    )
    print(f"Saved profiles -> {profiles_out}")
    print(f"Saved config   -> {config_out}")


if __name__ == "__main__":
    main()

