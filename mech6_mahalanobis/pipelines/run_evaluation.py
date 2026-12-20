"""CLI entrypoint for Phase 3 evaluation (TPR, FPR, latency, and visualizations)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calibration.step4_io import load_calibration_config, load_profiles
from config import DEFAULT_HPARAMS, DEFAULT_PATHS, ensure_directories, get_detector_spec
from detectors import build_detector, image_to_tensor, load_image_rgb
from evaluation.metrics import Box, evaluate_predictions
from evaluation.visualizer import save_localization_step_visualizations
from localization.step5_merge_boxes import PatchDetection, localize_from_features

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _list_images(directory: str | Path) -> list[Path]:
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in _IMAGE_EXTS)


def _load_yolo_boxes(label_path: Path, input_size: tuple[int, int]) -> list[Box]:
    """Parse YOLO normalized ``cls cx cy w h`` lines into pixel ``(x1, y1, x2, y2)``."""
    img_h, img_w = float(input_size[0]), float(input_size[1])
    boxes: list[Box] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        _, cx, cy, bw, bh = (float(v) for v in parts[:5])
        x1 = (cx - 0.5 * bw) * img_w
        y1 = (cy - 0.5 * bh) * img_h
        x2 = (cx + 0.5 * bw) * img_w
        y2 = (cy + 0.5 * bh) * img_h
        boxes.append((x1, y1, x2, y2))
    return boxes


def _load_annotations(
    annot_path: str | Path, input_size: tuple[int, int] = DEFAULT_HPARAMS.input_size
) -> dict[str, list[Box]]:
    """Load ground-truth patch boxes from a JSON file or an annotations directory.

    Supports:
    - Single JSON mapping filename/stem -> list of ``[x1, y1, x2, y2]`` boxes.
    - Directory containing JSON file(s) and/or per-image YOLO ``.txt`` label files.
    """
    path = Path(annot_path)
    mapping: dict[str, list[Box]] = {}
    if not path.exists():
        return mapping

    if path.is_file() and path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        for key, box_list in raw.items():
            mapping[str(key)] = [
                (float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in box_list
            ]
        return mapping

    if path.is_dir():
        for json_file in sorted(path.glob("*.json")):
            raw = json.loads(json_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key, box_list in raw.items():
                    if isinstance(box_list, list):
                        mapping[str(key)] = [
                            (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                            for b in box_list
                        ]
        for txt_file in sorted(path.glob("*.txt")):
            mapping[txt_file.stem] = _load_yolo_boxes(txt_file, input_size=input_size)

    return mapping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Panel 3 Mahalanobis patch localization."
    )
    parser.add_argument(
        "--detector",
        required=True,
        choices=["yolov5s", "yolov8n", "yolov9c", "yolo11n", "faster_rcnn_r50_fpn"],
    )
    parser.add_argument(
        "--patched-dir",
        default=str(DEFAULT_PATHS.data_val_patched_dir),
        help="Directory of patched images (default: data/val/patched).",
    )
    parser.add_argument(
        "--clean-dir",
        default=str(DEFAULT_PATHS.data_val_clean_dir),
        help="Directory of held-out clean images (default: data/val/clean).",
    )
    parser.add_argument(
        "--annotations",
        default=str(DEFAULT_PATHS.data_val_annot_dir),
        help="JSON file or directory of JSON/YOLO annotations (default: data/val/annotations).",
    )
    parser.add_argument(
        "--profiles",
        default=None,
        help="Calibrated .pkl profiles path (default: outputs/profiles/<layer_id>_profiles.pkl).",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_PATHS.configs_dir / "panel3_config.json"),
        help="Calibrated .json config path (default: outputs/configs/panel3_config.json).",
    )
    parser.add_argument("--weights", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--layer-id", default=None)
    parser.add_argument(
        "--output-json",
        default=None,
        help="Save evaluation summary JSON (default: outputs/evaluations/<detector>/eval_report.json).",
    )
    parser.add_argument(
        "--vis-dir",
        default=None,
        help="Directory to save overlay PNGs (default: outputs/evaluations/<detector>).",
    )
    parser.add_argument("--max-vis", type=int, default=10)
    parser.add_argument("--heatmap", choices=["r", "s"], default="r")
    return parser.parse_args()


def main() -> None:
    ensure_directories(DEFAULT_PATHS)
    args = parse_args()
    spec = get_detector_spec(args.detector)
    layer_id = args.layer_id or spec.layer_id

    model_eval_dir = DEFAULT_PATHS.evaluations_for(spec.name)
    model_eval_dir.mkdir(parents=True, exist_ok=True)
    output_json = (
        Path(args.output_json)
        if args.output_json
        else model_eval_dir / "eval_report.json"
    )
    vis_dir = Path(args.vis_dir) if args.vis_dir else model_eval_dir

    profiles_path = (
        Path(args.profiles)
        if args.profiles
        else DEFAULT_PATHS.profiles_dir / f"{layer_id}_profiles.pkl"
    )
    profiles = load_profiles(profiles_path)
    cfg = load_calibration_config(args.config, layer_id=layer_id)
    annotations = _load_annotations(
        args.annotations, input_size=DEFAULT_HPARAMS.input_size
    )

    detector = build_detector(
        detector_name=args.detector,
        weights=args.weights,
        device=args.device,
    )

    patched_paths = _list_images(args.patched_dir)
    clean_paths = _list_images(args.clean_dir)

    patched_samples: list[tuple[list[Box], list[PatchDetection]]] = []
    clean_predictions: list[list[PatchDetection]] = []
    latencies_ms: list[float] = []
    vis_saved = 0

    for img_path in tqdm(patched_paths, desc="Evaluating patched", unit="img"):
        rgb = load_image_rgb(img_path, input_size=DEFAULT_HPARAMS.input_size)
        tensor = image_to_tensor(rgb)

        t0 = time.perf_counter()
        features = detector.extract_features(tensor)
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
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        true_boxes = (
            annotations.get(img_path.name) or annotations.get(img_path.stem) or []
        )
        patched_samples.append((true_boxes, result.detections))

        if vis_dir and vis_saved < args.max_vis:
            label = "r(x)" if args.heatmap == "r" else "s(x)"
            save_localization_step_visualizations(
                image=rgb,
                result=result,
                output_dir=vis_dir,
                stem=img_path.stem,
                class_ids=profiles.class_ids,
                mass_thresholds=cfg["mass_thresholds"],
                true_boxes=true_boxes,
                heatmap_label=label,
                title_prefix=f"{spec.name} | {img_path.name}",
            )
            vis_saved += 1

    for img_path in tqdm(clean_paths, desc="Evaluating clean", unit="img"):
        rgb = load_image_rgb(img_path, input_size=DEFAULT_HPARAMS.input_size)
        tensor = image_to_tensor(rgb)

        t0 = time.perf_counter()
        features = detector.extract_features(tensor)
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
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        clean_predictions.append(result.detections)

    report = evaluate_predictions(
        patched_samples=patched_samples,
        clean_predictions=clean_predictions,
        latencies_ms=latencies_ms,
    )
    summary = asdict(report)
    print(json.dumps(summary, indent=2))

    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_json.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        print(f"Saved evaluation report -> {output_json}")


if __name__ == "__main__":
    main()

