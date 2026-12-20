"""CLI entrypoint for Phase 2 single-image live patch localization."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calibration.step4_io import load_calibration_config, load_profiles
from config import DEFAULT_HPARAMS, DEFAULT_PATHS, ensure_directories, get_detector_spec
from detectors import build_detector, image_to_tensor, load_image_rgb
from evaluation.visualizer import (
    save_localization_step_visualizations,
    save_localization_visualization,
)
from localization.step5_merge_boxes import localize_from_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run live Panel 3 Mahalanobis localization on a single image."
    )
    parser.add_argument(
        "--detector",
        required=True,
        choices=["yolov5s", "yolov8n", "yolov9c", "yolo11n", "faster_rcnn_r50_fpn"],
    )
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument(
        "--profiles",
        default=None,
        help="Path to calibrated .pkl profiles (default: outputs/profiles/<layer_id>_profiles.pkl).",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_PATHS.configs_dir / "panel3_config.json"),
        help="Path to calibrated .json config (default: outputs/configs/panel3_config.json).",
    )
    parser.add_argument("--weights", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--layer-id", default=None)
    parser.add_argument("--output-json", default=None, help="Optional JSON output for detections.")
    parser.add_argument(
        "--output-vis",
        default=None,
        help="Optional PNG visualization output (e.g., outputs/evaluations/<detector>/overlay.png).",
    )
    parser.add_argument(
        "--vis-dir",
        default=None,
        help="Base directory for per-step localization PNGs (default: outputs/evaluations/<detector>).",
    )
    parser.add_argument(
        "--no-save-steps",
        action="store_true",
        help="Skip saving per-step visualizations under outputs/evaluations/<detector>/step*/.",
    )
    parser.add_argument(
        "--heatmap",
        choices=["r", "s"],
        default="r",
        help="Heatmap to display on right panel: ratio r(x) or distance s(x).",
    )
    return parser.parse_args()


def main() -> None:
    ensure_directories(DEFAULT_PATHS)
    args = parse_args()
    spec = get_detector_spec(args.detector)
    layer_id = args.layer_id or spec.layer_id

    profiles_path = (
        Path(args.profiles)
        if args.profiles
        else DEFAULT_PATHS.profiles_dir / f"{layer_id}_profiles.pkl"
    )
    profiles = load_profiles(profiles_path)
    cfg = load_calibration_config(args.config, layer_id=layer_id)

    detector = build_detector(
        detector_name=args.detector,
        weights=args.weights,
        device=args.device,
    )

    rgb = load_image_rgb(args.image, input_size=DEFAULT_HPARAMS.input_size)
    image_tensor = image_to_tensor(rgb)

    # Strictly box-free test-time extraction.
    features = detector.extract_features(image_tensor)
    result = localize_from_features(
        features=features,
        profiles=profiles,
        class_thresholds=cfg["class_thresholds"],
        mass_thresholds=cfg["mass_thresholds"],
        default_threshold=cfg["layer_threshold"],
        join_cells=cfg["join_cells"],
        thicknesses=DEFAULT_HPARAMS.thicknesses,
        device=detector.device,
    )

    payload = {
        "image": str(args.image),
        "layer_id": layer_id,
        "latency_ms": round(result.latency_ms, 3),
        "num_detections": len(result.detections),
        "detections": [asdict(det) for det in result.detections],
    }
    print(json.dumps(payload, indent=2))

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with out_json.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    label = "r(x)" if args.heatmap == "r" else "s(x)"
    if not args.no_save_steps:
        step_root = (
            Path(args.vis_dir)
            if args.vis_dir
            else DEFAULT_PATHS.evaluations_for(spec.name)
        )
        saved_steps = save_localization_step_visualizations(
            image=rgb,
            result=result,
            output_dir=step_root,
            stem=Path(args.image).stem,
            class_ids=profiles.class_ids,
            mass_thresholds=cfg["mass_thresholds"],
            true_boxes=None,
            heatmap_label=label,
            title_prefix=f"{spec.name} | {Path(args.image).name}",
        )
        print(f"Saved {len(saved_steps)} step visualizations -> {step_root}")

    if args.output_vis:
        hmap = result.ratio_map if args.heatmap == "r" else result.distance_map
        save_localization_visualization(
            image=rgb,
            anomaly_map=hmap,
            true_boxes=None,
            pred_detections=result.detections,
            output_path=args.output_vis,
            heatmap_label=label,
            title=f"{args.detector} ({layer_id}) - {len(result.detections)} detections",
        )
        print(f"Saved visualization -> {args.output_vis}")


if __name__ == "__main__":
    main()

