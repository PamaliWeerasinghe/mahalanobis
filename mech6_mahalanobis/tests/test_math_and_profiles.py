"""Unit tests for streaming stats, Ledoit-Wolf shrinkage, 1D z-score equivalence, and I/O."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calibration.step1_profiles import (
    FeatureProfiles,
    StreamingProfileAccumulator,
    compute_shrunk_precision,
)
from calibration.step2_thresholds import ThresholdResult
from calibration.step3_mass_limits import MassLimitsResult
from calibration.step4_io import (
    load_calibration_config,
    load_profiles,
    save_calibration_config,
    save_profiles,
)
from localization.step1_distance_map import compute_distance_map


def test_streaming_mean_and_covariance_match_batch() -> None:
    rng = np.random.default_rng(123)
    c = 6
    data_a = rng.normal(loc=1.5, scale=2.0, size=(300, c))
    data_b = rng.normal(loc=1.5, scale=2.0, size=(500, c))
    all_data = np.vstack([data_a, data_b])

    acc = StreamingProfileAccumulator(num_channels=c, stride=4.0, layer_name="layer 1")
    acc.update("bg", data_a)
    acc.update("bg", data_b)

    profiles = acc.finalize(min_profile_cells=100, shrinkage_lambda=0.0)
    expected_mu = np.mean(all_data, axis=0)
    expected_cov = np.cov(all_data, rowvar=False, ddof=1)
    expected_prec = np.linalg.inv(expected_cov)

    np.testing.assert_allclose(profiles.means["bg"], expected_mu, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        profiles.precisions["bg"], expected_prec, rtol=1e-9, atol=1e-9
    )
    assert profiles.cell_counts["bg"] == 800


def test_ledoit_wolf_shrinkage_formula_and_spd() -> None:
    rng = np.random.default_rng(7)
    c = 8
    cells = rng.normal(size=(200, c))
    lam = 0.01

    mu, cov, prec = compute_shrunk_precision(cells, shrinkage_lambda=lam)
    expected_mu = np.mean(cells, axis=0)
    expected_cov = np.cov(cells, rowvar=False, ddof=1)
    expected_sigma = (
        (1.0 - lam) * expected_cov
        + lam * (np.trace(expected_cov) / c) * np.eye(c)
    )
    expected_prec = np.linalg.inv(expected_sigma)

    np.testing.assert_allclose(mu, expected_mu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cov, expected_cov, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(prec, expected_prec, rtol=1e-10, atol=1e-10)
    eigvals = np.linalg.eigvalsh(prec)
    assert np.all(eigvals > 0.0)


def test_min_profile_cell_rule_filters_small_piles() -> None:
    rng = np.random.default_rng(99)
    c = 10
    acc = StreamingProfileAccumulator(num_channels=c, stride=4.0, layer_name="layer 1")
    acc.update("bg", rng.normal(size=(100, c)))
    acc.update("0_person", rng.normal(size=(50, c)))
    acc.update("1_car", rng.normal(size=(60, c)))

    profiles = acc.finalize(min_profile_cells=60, shrinkage_lambda=0.01)
    assert profiles.class_ids == ["bg", "1_car"]
    assert "0_person" not in profiles.means


def test_min_profile_cell_rule_uses_two_times_c() -> None:
    rng = np.random.default_rng(5)
    c = 32
    acc = StreamingProfileAccumulator(num_channels=c, stride=4.0, layer_name="layer 1")
    acc.update("bg", rng.normal(size=(63, c)))
    acc.update("0_person", rng.normal(size=(64, c)))

    profiles = acc.finalize(min_profile_cells=10, shrinkage_lambda=0.01)
    assert profiles.class_ids == ["0_person"]


def test_1d_mahalanobis_equals_abs_z_score() -> None:
    rng = np.random.default_rng(2025)
    samples = rng.normal(loc=3.5, scale=2.2, size=(5000, 1))
    mu, cov, prec = compute_shrunk_precision(samples, shrinkage_lambda=0.0)
    sigma = float(np.sqrt(cov[0, 0]))

    profiles = FeatureProfiles(
        class_ids=["bg"],
        means={"bg": mu},
        precisions={"bg": prec},
        cell_counts={"bg": 5000},
        stride=4.0,
        C=1,
        layer_name="layer 1",
    )

    grid = rng.normal(loc=3.5, scale=4.0, size=(1, 10, 12))
    dist_map, nearest_map = compute_distance_map(grid, profiles, device="cpu")
    expected_z = np.abs(grid[0] - float(mu[0])) / sigma

    np.testing.assert_allclose(dist_map, expected_z, rtol=1e-10, atol=1e-10)
    assert np.all(nearest_map == 0)


def test_nearest_class_selection_matches_per_class_min() -> None:
    profiles = FeatureProfiles(
        class_ids=["bg", "0_person"],
        means={
            "bg": np.array([0.0, 0.0]),
            "0_person": np.array([10.0, 0.0]),
        },
        precisions={
            "bg": np.eye(2),
            "0_person": np.diag([1.0, 4.0]),
        },
        cell_counts={"bg": 100, "0_person": 100},
        stride=4.0,
        C=2,
        layer_name="layer 1",
    )
    feat = torch.tensor(
        [
            [[0.0, 9.0]],
            [[3.0, 1.0]],
        ],
        dtype=torch.float64,
    )
    s_map, k_map = compute_distance_map(feat, profiles, device="cpu")
    assert k_map[0, 0] == 0
    assert k_map[0, 1] == 1
    np.testing.assert_allclose(s_map[0, 0], 3.0, rtol=1e-10)
    np.testing.assert_allclose(s_map[0, 1], np.sqrt(5.0), rtol=1e-10)


def test_profiles_and_config_io_round_trip(tmp_path: Path) -> None:
    profiles = FeatureProfiles(
        class_ids=["bg", "0_person"],
        means={"bg": np.zeros(4), "0_person": np.ones(4)},
        precisions={"bg": np.eye(4), "0_person": 2.0 * np.eye(4)},
        cell_counts={"bg": 25000, "0_person": 30000},
        stride=4.0,
        C=4,
        layer_name="layer 1",
    )
    pkl_path = save_profiles(profiles, tmp_path / "profiles.pkl")
    loaded = load_profiles(pkl_path)

    assert loaded.class_ids == profiles.class_ids
    assert loaded.cell_counts == profiles.cell_counts
    assert loaded.stride == 4.0
    assert loaded.C == 4
    assert loaded.layer_name == "layer 1"
    np.testing.assert_allclose(loaded.means["0_person"], np.ones(4))
    np.testing.assert_allclose(loaded.precisions["0_person"], 2.0 * np.eye(4))

    thresh = ThresholdResult(
        layer_threshold=14.4409,
        class_thresholds={"bg": 6.754, "0_person": 2.3872},
        class_cell_counts={"bg": 5000, "0_person": 2000},
        quantile=0.995,
        min_threshold_cells=1000,
    )
    mass = MassLimitsResult(
        mass_thresholds={"0": 40.892, "1": 19.372, "2": 10.652, "3": 4.779},
        clean_images_flagged=0.0195,
        selected_q=39,
        num_images=2000,
        max_masses=np.zeros((2, 4)),
    )
    json_path = save_calibration_config(
        path=tmp_path / "panel3_config.json",
        layer_id="yolov8n_layer1",
        threshold_result=thresh,
        mass_result=mass,
        join_cells=1,
    )

    with json_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    assert raw["panel3"]["region"] == {"join_cells": 1, "mass_thresholds": "auto"}
    layer_entry = raw["panel3"]["calibrated"]["yolov8n_layer1"]
    assert layer_entry["layer_threshold"] == pytest.approx(14.4409)
    assert layer_entry["class_thresholds"]["bg"] == pytest.approx(6.754)
    assert layer_entry["region"]["mass_thresholds"]["0"] == pytest.approx(40.892)
    assert layer_entry["region"]["clean_images_flagged"] == pytest.approx(0.0195)

    parsed = load_calibration_config(json_path, "yolov8n_layer1")
    assert parsed["join_cells"] == 1
    assert parsed["layer_threshold"] == pytest.approx(14.4409)
    assert parsed["mass_thresholds"]["3"] == pytest.approx(4.779)

