"""Configuration, hyperparameters, folder paths, and detector layer registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

PROJECT_ROOT: Path = Path(__file__).resolve().parent

# Centralized relative path constants (as specified) and resolved Path helpers.
DATA_TRAIN_DIR: str = "data/train"
DATA_TEST_DIR: str = "data/test"
DATA_VAL_CLEAN_DIR: str = "data/val/clean"
DATA_VAL_PATCHED_DIR: str = "data/val/patched"
DATA_VAL_ANNOT_DIR: str = "data/val/annotations"
WEIGHTS_DIR: str = "weights"
OUTPUTS_DIR: str = "outputs"
OUTPUTS_PROFILES_DIR: str = "outputs/profiles"
OUTPUTS_CONFIGS_DIR: str = "outputs/configs"
OUTPUTS_EVALUATIONS_DIR: str = "outputs/evaluations"

INPUT_SIZE: tuple[int, int] = (640, 640)  # (H, W)

LOCALIZATION_STEP_NAMES: tuple[str, ...] = (
    "step1_distance_map",
    "step2_hot_cells",
    "step3_join_closing",
    "step4_thickness_mass",
    "step5_merge_boxes",
)


@dataclass(frozen=True)
class DetectorSpec:
    """Metadata describing the tapped feature layer and local weights of a detector."""

    name: str
    family: str  # "yolo" or "faster_rcnn"
    layer_name: str
    channels: int
    stride: int
    grid_size: tuple[int, int]  # (H, W)
    default_weights: str
    layer_id: str


DETECTOR_REGISTRY: dict[str, DetectorSpec] = {
    "yolov5s": DetectorSpec(
        name="yolov5s",
        family="yolo",
        layer_name="layer 1",
        channels=64,
        stride=4,
        grid_size=(160, 160),
        default_weights="yolov5su.pt",
        layer_id="yolov5s_layer1",
    ),
    "yolov8n": DetectorSpec(
        name="yolov8n",
        family="yolo",
        layer_name="layer 1",
        channels=32,
        stride=4,
        grid_size=(160, 160),
        default_weights="yolov8n.pt",
        layer_id="yolov8n_layer1",
    ),
    "yolov9c": DetectorSpec(
        name="yolov9c",
        family="yolo",
        layer_name="layer 1",
        channels=128,
        stride=4,
        grid_size=(160, 160),
        default_weights="yolov9c.pt",
        layer_id="yolov9c_layer1",
    ),
    "yolo11n": DetectorSpec(
        name="yolo11n",
        family="yolo",
        layer_name="layer 1",
        channels=32,
        stride=4,
        grid_size=(160, 160),
        default_weights="yolo11n.pt",
        layer_id="yolo11n_layer1",
    ),
    "faster_rcnn_r50_fpn": DetectorSpec(
        name="faster_rcnn_r50_fpn",
        family="faster_rcnn",
        layer_name="backbone.body.layer2",
        channels=512,
        stride=8,
        grid_size=(80, 80),
        default_weights="fasterrcnn_resnet50_fpn.pth",
        layer_id="faster_rcnn_r50_fpn_layer2",
    ),
}


@dataclass(frozen=True)
class Hyperparameters:
    """Default hand-set hyperparameters for Panel 3 Mahalanobis detection."""

    input_size: tuple[int, int] = INPUT_SIZE
    shrinkage_lambda: float = 0.01
    quantile: float = 0.995
    min_profile_cells: int = 20000
    min_threshold_cells: int = 1000
    bg_samples_per_image: int = 250
    target_clean_fpr: float = 0.02
    join_cells: int = 1
    thicknesses: tuple[int, ...] = (0, 1, 2, 3)

    def effective_min_profile_cells(self, num_channels: int) -> int:
        """Apply rule n_k >= max(min_profile_cells, 2 * C)."""
        return max(self.min_profile_cells, 2 * num_channels)


@dataclass(frozen=True)
class PathsConfig:
    """Resolved project directory layout under ``PROJECT_ROOT``."""

    project_root: Path = field(default_factory=lambda: PROJECT_ROOT)
    data_train_dir: Path = field(default_factory=lambda: PROJECT_ROOT / DATA_TRAIN_DIR)
    data_test_dir: Path = field(default_factory=lambda: PROJECT_ROOT / DATA_TEST_DIR)
    data_val_clean_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / DATA_VAL_CLEAN_DIR
    )
    data_val_patched_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / DATA_VAL_PATCHED_DIR
    )
    data_val_annot_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / DATA_VAL_ANNOT_DIR
    )
    weights_dir: Path = field(default_factory=lambda: PROJECT_ROOT / WEIGHTS_DIR)
    outputs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / OUTPUTS_DIR)

    @property
    def profiles_dir(self) -> Path:
        return self.outputs_dir / "profiles"

    @property
    def configs_dir(self) -> Path:
        return self.outputs_dir / "configs"

    @property
    def evaluations_dir(self) -> Path:
        return self.outputs_dir / "evaluations"

    def evaluations_for(self, detector_name: str) -> Path:
        """Return model-specific evaluation directory ``outputs/evaluations/<detector>``."""
        return self.evaluations_dir / detector_name.lower()

    def evaluation_step_dir(self, detector_name: str, step_name: str) -> Path:
        """Return ``outputs/evaluations/<detector>/<step_name>``."""
        if step_name not in LOCALIZATION_STEP_NAMES:
            raise ValueError(
                f"Unknown localization step '{step_name}'. "
                f"Expected one of: {', '.join(LOCALIZATION_STEP_NAMES)}"
            )
        return self.evaluations_for(detector_name) / step_name

    def ensure_all(self) -> None:
        """Create all required data, weights, and output directories if missing."""
        for directory in (
            self.data_train_dir,
            self.data_test_dir,
            self.data_val_clean_dir,
            self.data_val_patched_dir,
            self.data_val_annot_dir,
            self.weights_dir,
            self.outputs_dir,
            self.profiles_dir,
            self.configs_dir,
            self.evaluations_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


DEFAULT_HPARAMS = Hyperparameters()
DEFAULT_PATHS = PathsConfig()


def ensure_directories(paths: PathsConfig = DEFAULT_PATHS) -> None:
    """Ensure all centralized data, weights, and output directories exist."""
    paths.ensure_all()


# Automatically ensure required directory tree exists at startup.
ensure_directories(DEFAULT_PATHS)


def get_detector_spec(detector_name: str) -> DetectorSpec:
    """Return the registry entry for a supported detector name."""
    key = detector_name.lower()
    if key not in DETECTOR_REGISTRY:
        supported = ", ".join(sorted(DETECTOR_REGISTRY))
        raise ValueError(f"Unknown detector '{detector_name}'. Supported: {supported}")
    return DETECTOR_REGISTRY[key]


def compute_stride(
    feature_width: int, input_width: int = INPUT_SIZE[1]
) -> float:
    """Compute feature-map stride s = input_width / W."""
    if feature_width <= 0:
        raise ValueError(f"feature_width must be positive, got {feature_width}")
    return float(input_width) / float(feature_width)


def get_device(preferred: str | None = None) -> torch.device:
    """Select CUDA, MPS, or CPU device automatically."""
    if preferred is not None and preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

