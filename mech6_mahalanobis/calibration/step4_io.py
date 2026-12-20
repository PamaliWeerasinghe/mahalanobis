"""Phase 1, Step 4: Save/load human-readable JSON config and .pkl profiles."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

from calibration.step1_profiles import FeatureProfiles
from calibration.step2_thresholds import ThresholdResult
from calibration.step3_mass_limits import MassLimitsResult
from config import DEFAULT_HPARAMS

_REQUIRED_PROFILE_KEYS = (
    "class_ids",
    "means",
    "precisions",
    "cell_counts",
    "stride",
    "C",
    "layer_name",
)


def save_profiles(profiles: FeatureProfiles, path: str | Path) -> Path:
    """Serialize ``FeatureProfiles`` to a ``.pkl`` file with required schema keys."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "class_ids": list(profiles.class_ids),
        "means": dict(profiles.means),
        "precisions": dict(profiles.precisions),
        "cell_counts": {k: int(v) for k, v in profiles.cell_counts.items()},
        "stride": float(profiles.stride),
        "C": int(profiles.C),
        "layer_name": str(profiles.layer_name),
    }
    with out_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return out_path


def load_profiles(path: str | Path) -> FeatureProfiles:
    """Load and validate a ``.pkl`` profile file into ``FeatureProfiles``."""
    in_path = Path(path)
    with in_path.open("rb") as handle:
        payload = pickle.load(handle)

    if not isinstance(payload, dict):
        raise ValueError(f"Invalid profiles file format in {in_path}: expected dict.")
    missing = [key for key in _REQUIRED_PROFILE_KEYS if key not in payload]
    if missing:
        raise ValueError(f"Profiles file {in_path} missing keys: {missing}")

    return FeatureProfiles(
        class_ids=list(payload["class_ids"]),
        means=dict(payload["means"]),
        precisions=dict(payload["precisions"]),
        cell_counts={k: int(v) for k, v in payload["cell_counts"].items()},
        stride=float(payload["stride"]),
        C=int(payload["C"]),
        layer_name=str(payload["layer_name"]),
    )


def _format_float(value: float, round_digits: int | None) -> float:
    val = float(value)
    return val if round_digits is None else round(val, round_digits)


def save_calibration_config(
    path: str | Path,
    layer_id: str,
    threshold_result: ThresholdResult,
    mass_result: MassLimitsResult,
    join_cells: int = DEFAULT_HPARAMS.join_cells,
    round_digits: int | None = 6,
) -> Path:
    """Write or update the readable JSON calibration config for ``layer_id``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as handle:
            config: dict[str, Any] = json.load(handle)
    else:
        config = {}

    panel3 = config.setdefault("panel3", {})
    panel3["region"] = {"join_cells": int(join_cells), "mass_thresholds": "auto"}
    calibrated = panel3.setdefault("calibrated", {})

    calibrated[layer_id] = {
        "layer_threshold": _format_float(threshold_result.layer_threshold, round_digits),
        "class_thresholds": {
            key: _format_float(val, round_digits)
            for key, val in threshold_result.class_thresholds.items()
        },
        "region": {
            "mass_thresholds": {
                str(k): _format_float(v, round_digits)
                for k, v in mass_result.mass_thresholds.items()
            },
            "clean_images_flagged": _format_float(
                mass_result.clean_images_flagged, round_digits
            ),
        },
    }

    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    return out_path


def load_calibration_config(path: str | Path, layer_id: str) -> dict[str, Any]:
    """Load calibrated parameters for ``layer_id`` from the JSON config file."""
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    panel3 = config.get("panel3")
    if not isinstance(panel3, dict):
        raise ValueError(f"Missing 'panel3' section in {in_path}")

    calibrated = panel3.get("calibrated", {})
    if layer_id not in calibrated:
        available = ", ".join(sorted(calibrated.keys()))
        raise KeyError(
            f"Layer '{layer_id}' not found in {in_path}. Available: {available}"
        )

    entry = calibrated[layer_id]
    region_global = panel3.get("region", {})
    region_entry = entry.get("region", {})

    return {
        "layer_id": layer_id,
        "join_cells": int(region_global.get("join_cells", DEFAULT_HPARAMS.join_cells)),
        "layer_threshold": float(entry["layer_threshold"]),
        "class_thresholds": {
            str(k): float(v) for k, v in entry["class_thresholds"].items()
        },
        "mass_thresholds": {
            str(k): float(v) for k, v in region_entry["mass_thresholds"].items()
        },
        "clean_images_flagged": float(region_entry.get("clean_images_flagged", 0.0)),
    }

