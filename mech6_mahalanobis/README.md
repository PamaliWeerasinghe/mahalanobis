# Panel 3: Mech-6 Mahalanobis Detector (Per-Class)

Modular PyTorch implementation of **Panel 3 of the Mech-6 Mahalanobis Detector (Per-Class)** for adversarial patch localization on object detectors. Only the detector wrapper and tapped layer change across architectures; all calibration, localization, and evaluation stages are detector-agnostic.

## Supported Detectors & Local Weight Cache

Pretrained weights are managed by `detectors/weights_manager.py`. On first run for a detector, weights are downloaded once into `weights/`. On every subsequent run, the existing non-empty file is loaded directly from `weights/` with no network call.

| Detector | Tapped Layer | Channels (`C`) | Stride (`s`) | Grid (`H x W`) | Local Weight File |
| --- | --- | --- | --- | --- | --- |
| `yolov5s` | `layer 1` | `64` | `4` | `160 x 160` | `weights/yolov5su.pt` |
| `yolov8n` | `layer 1` | `32` | `4` | `160 x 160` | `weights/yolov8n.pt` |
| `yolov9c` | `layer 1` | `128` | `4` | `160 x 160` | `weights/yolov9c.pt` |
| `yolo11n` | `layer 1` | `32` | `4` | `160 x 160` | `weights/yolo11n.pt` |
| `faster_rcnn_r50_fpn` | `backbone.body.layer2` | `512` | `8` | `80 x 80` | `weights/fasterrcnn_resnet50_fpn.pth` |

## Data & Output Directory Layout

All paths are centralized in `config.py` and created automatically at startup:

```text
data/
├── train/               # Clean images for Calibration Step 1 (e.g., 7,000 BDD100K train)
├── test/                # Clean images for Calibration Steps 2 & 3 (e.g., 2,000 BDD100K test)
└── val/
    ├── clean/           # Held-out clean images for FPR evaluation (e.g., 100 BDD100K val)
    ├── patched/         # Patched images for TPR evaluation
    └── annotations/     # Ground-truth patch boxes (JSON dict or per-image YOLO .txt files)

weights/                 # Locally cached pretrained weights (.pt / .pth)

outputs/
├── profiles/            # Calibrated .pkl profiles
├── configs/             # Readable panel3_config.json
└── evaluations/         # eval_report.json and side-by-side overlay PNGs
```

- **JSON annotation format**: `{ "img_001.jpg": [[x1, y1, x2, y2], ...] }` in `640x640` pixel coordinates.
- **YOLO annotation format**: one `.txt` file per image stem with normalized lines `cls cx cy w h`.

## Environment Setup

```bash
conda activate yolo_test_bed
cd mech6_mahalanobis
pip install -r requirements.txt
```

## Run Unit Tests

```bash
conda run -n yolo_test_bed pytest -v
```

## CLI Usage

### 0. Prefetch All Pretrained Weights (Optional)

```bash
python pipelines/run_calibration.py --download-all-weights
```

### 1. Offline Calibration (Phase 1)

Defaults read from `data/train/` and `data/test/` and write to `outputs/profiles/` and `outputs/configs/panel3_config.json`:

```bash
python pipelines/run_calibration.py --detector yolov8n
```

### 2. Single-Image Live Localization (Phase 2)

Never executes the detector bounding-box head; only taps the frozen early feature layer:

```bash
python pipelines/run_localization.py \
  --detector yolov8n \
  --image data/val/patched/sample.jpg \
  --output-json outputs/evaluations/detections.json \
  --output-vis outputs/evaluations/overlay.png \
  --heatmap r
```

### 3. Evaluation & Visualization (Phase 3)

Defaults read from `data/val/clean/`, `data/val/patched/`, and `data/val/annotations/`, saving `eval_report.json` and per-step diagnostic PNGs under `outputs/evaluations/<detector>/`:

```text
outputs/evaluations/<detector>/
├── eval_report.json
├── step1_distance_map/     # Input RGB, distance map s(x), nearest class k*(x)
├── step2_hot_cells/        # Ratio map r(x) and binary hot mask H (r > 1)
├── step3_join_closing/     # Before/after 3x3 morphological closing J (bridged cells in cyan)
├── step4_thickness_mass/   # Opened masks O_t (t=0..3) and kept boxes M(R) > L(t)
└── step5_merge_boxes/      # Final side-by-side overlay (cyan GT, magenta detections)
```

```bash
python pipelines/run_evaluation.py --detector yolov8n --max-vis 10
```

`run_localization.py` also saves the same five step folders under `outputs/evaluations/<detector>/` by default (pass `--no-save-steps` to disable or `--vis-dir` to change the base folder).

