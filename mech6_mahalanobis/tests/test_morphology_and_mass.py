"""Unit tests for closing, opening, 8-connectivity, region mass, and joint mass limits."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calibration.step3_mass_limits import select_joint_mass_limits
from localization.step2_hot_cells import compute_hot_cells
from localization.step3_join_closing import join_close
from localization.step4_thickness_mass import (
    extract_regions_at_thickness,
    morphological_open,
)


def test_hot_cells_ratio_and_strict_threshold() -> None:
    s_map = np.array([[2.0, 2.5], [3.0, 1.0]])
    k_map = np.array([[0, 0], [1, 1]])
    class_ids = ["bg", "0_person"]
    thresholds = {"bg": 2.0, "0_person": 1.5}

    ratio, hot = compute_hot_cells(s_map, k_map, class_ids, thresholds)
    expected_ratio = np.array([[1.0, 1.25], [2.0, 1.0 / 1.5]])
    expected_hot = np.array([[False, True], [True, False]])

    np.testing.assert_allclose(ratio, expected_ratio, rtol=1e-12)
    np.testing.assert_array_equal(hot, expected_hot)


def test_join_close_bridges_one_cell_gap_and_is_extensive() -> None:
    hot = np.zeros((7, 7), dtype=bool)
    hot[0, 0] = True
    hot[3, 2] = True
    hot[3, 4] = True

    joined = join_close(hot, join_cells=1)
    assert np.all(joined[hot])
    assert joined[0, 0]
    assert joined[3, 3]
    assert not joined[6, 6]


def test_morphological_opening_thickness_widths() -> None:
    line = np.zeros((9, 9), dtype=bool)
    line[4, 1:8] = True
    assert morphological_open(line, thickness=0).any()
    assert not morphological_open(line, thickness=1).any()

    block3 = np.zeros((9, 9), dtype=bool)
    block3[2:5, 2:5] = True
    assert morphological_open(block3, thickness=1).sum() == 9
    assert not morphological_open(block3, thickness=2).any()

    block5 = np.zeros((11, 11), dtype=bool)
    block5[2:7, 2:7] = True
    assert morphological_open(block5, thickness=2).sum() == 25
    assert not morphological_open(block5, thickness=3).any()

    block7 = np.zeros((11, 11), dtype=bool)
    block7[2:9, 2:9] = True
    assert morphological_open(block7, thickness=3).sum() == 49


def test_8_connectivity_and_mass_excludes_gap_filled_cells() -> None:
    hot = np.zeros((6, 6), dtype=bool)
    ratio = np.full((6, 6), 0.5, dtype=np.float64)

    hot[1, 1] = True
    ratio[1, 1] = 2.5
    hot[2, 2] = True
    ratio[2, 2] = 4.0

    joined = hot.copy()
    joined[1, 2] = True
    ratio[1, 2] = 99.0

    regions = extract_regions_at_thickness(
        joined_mask=joined,
        ratio_map=ratio,
        hot_mask=hot,
        thickness=0,
        mass_limit=None,
    )
    assert len(regions) == 1
    reg = regions[0]
    assert reg.box == (1, 1, 3, 3)
    assert reg.cells == 3
    assert reg.hot_cells == 2
    assert reg.mass == pytest.approx(4.5)
    assert reg.score == pytest.approx(3.25)
    assert reg.peak == pytest.approx(4.0)

    dropped = extract_regions_at_thickness(
        joined_mask=joined,
        ratio_map=ratio,
        hot_mask=hot,
        thickness=0,
        mass_limit=4.5,
    )
    assert dropped == []


def test_select_joint_mass_limits_largest_q_under_target_fpr() -> None:
    masses = np.zeros((100, 4), dtype=np.float64)
    masses[0, 0] = 100.0
    masses[1, 1] = 100.0
    masses[2, 2] = 100.0
    for i in range(3, 100):
        masses[i, :] = float(100 - i)

    res = select_joint_mass_limits(
        max_masses=masses, thicknesses=(0, 1, 2, 3), target_clean_fpr=0.02
    )
    assert res.selected_q == 0
    assert res.clean_images_flagged <= 0.02
    assert res.mass_thresholds["0"] == pytest.approx(100.0)

    aligned = np.arange(100, dtype=np.float64)[:, None].repeat(4, axis=1)
    res2 = select_joint_mass_limits(
        max_masses=aligned, thicknesses=(0, 1, 2, 3), target_clean_fpr=0.02
    )
    assert res2.selected_q == 2
    assert res2.clean_images_flagged == pytest.approx(0.02)
    assert res2.mass_thresholds["0"] == pytest.approx(97.0)

