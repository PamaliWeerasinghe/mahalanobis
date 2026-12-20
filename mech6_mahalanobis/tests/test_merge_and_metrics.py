"""Unit tests for within-scale merging, cross-scale NMS, stride scaling, and metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import (
    evaluate_predictions,
    intersection_with_union_area,
    is_patch_found,
    is_predicted_box_correct,
)
from localization.step4_thickness_mass import RegionCandidate
from localization.step5_merge_boxes import (
    PatchDetection,
    merge_and_scale_detections,
    merge_within_scale,
)


def test_within_scale_transitive_merge_and_mass_sum() -> None:
    a = RegionCandidate(box=(0, 0, 4, 4), mass=10.0, scale=1, score=2.0, peak=3.0, cells=4)
    b = RegionCandidate(box=(3, 0, 7, 4), mass=5.0, scale=1, score=3.0, peak=4.0, cells=4)
    c = RegionCandidate(box=(6, 0, 10, 4), mass=7.0, scale=1, score=1.5, peak=2.5, cells=4)
    d = RegionCandidate(box=(20, 20, 24, 24), mass=12.0, scale=1, score=4.0, peak=5.0, cells=4)

    merged = merge_within_scale([a, c, d, b])
    assert len(merged) == 2
    assert merged[0].box == (0, 0, 10, 4)
    assert merged[0].mass == pytest.approx(22.0)
    assert merged[0].peak == pytest.approx(4.0)
    assert merged[0].cells == 12
    assert merged[1].box == (20, 20, 24, 24)
    assert merged[1].mass == pytest.approx(12.0)


def test_within_scale_merge_score_weighted_by_hot_cells() -> None:
    # Region A: 1 hot cell with r=5.0 -> mass=4.0, score=5.0
    a = RegionCandidate(
        box=(0, 0, 4, 4), mass=4.0, scale=1, score=5.0, peak=5.0, cells=4, hot_cells=1
    )
    # Region B: 4 hot cells with r=1.5 -> mass=2.0, score=1.5
    b = RegionCandidate(
        box=(3, 0, 7, 4), mass=2.0, scale=1, score=1.5, peak=1.5, cells=4, hot_cells=4
    )
    merged = merge_within_scale([a, b])
    assert len(merged) == 1
    assert merged[0].hot_cells == 5
    # Exact mean r over all 5 hot cells = (5.0 + 4 * 1.5) / 5 = 2.2 (NOT mass-weighted 3.833)
    assert merged[0].score == pytest.approx(2.2)
    assert merged[0].mass == pytest.approx(6.0)


def test_cross_scale_thickest_first_and_stride_scaling() -> None:
    regions_by_scale = {
        3: [
            RegionCandidate(
                box=(10, 10, 20, 20), mass=50.0, scale=3, score=3.0, peak=5.0, cells=100
            )
        ],
        2: [
            RegionCandidate(
                box=(15, 15, 25, 25), mass=99.0, scale=2, score=4.0, peak=6.0, cells=100
            ),
            RegionCandidate(
                box=(30, 30, 35, 35), mass=20.0, scale=2, score=2.5, peak=3.0, cells=25
            ),
        ],
        0: [
            RegionCandidate(
                box=(20, 10, 22, 12), mass=5.0, scale=0, score=2.0, peak=2.5, cells=4
            )
        ],
    }

    dets = merge_and_scale_detections(
        regions_by_scale=regions_by_scale, stride=4.0, thicknesses=(0, 1, 2, 3)
    )
    assert len(dets) == 3
    assert [d.scale for d in dets] == [3, 2, 0]
    assert dets[0].box == (40.0, 40.0, 80.0, 80.0)
    assert dets[1].box == (120.0, 120.0, 140.0, 140.0)
    assert dets[2].box == (80.0, 40.0, 88.0, 48.0)


def test_exact_union_area_handles_overlapping_boxes() -> None:
    target = (0.0, 0.0, 10.0, 10.0)
    boxes = [(0.0, 0.0, 6.0, 10.0), (4.0, 0.0, 10.0, 10.0)]
    assert intersection_with_union_area(target, boxes) == pytest.approx(100.0)


def test_box_correctness_and_patch_found_boundaries() -> None:
    true_patch = (10.0, 10.0, 30.0, 30.0)
    half_inside = (0.0, 10.0, 20.0, 30.0)
    assert is_predicted_box_correct(half_inside, [true_patch], min_precision=0.5)

    less_than_half = (0.0, 10.0, 19.0, 30.0)
    assert not is_predicted_box_correct(less_than_half, [true_patch], min_precision=0.5)

    quarter_box = (10.0, 10.0, 20.0, 20.0)
    assert is_patch_found(true_patch, [quarter_box], min_recall=0.25)

    tiny_box = (10.0, 10.0, 19.0, 20.0)
    assert not is_patch_found(true_patch, [tiny_box], min_recall=0.25)


def test_evaluate_predictions_tpr_fpr_latency() -> None:
    patched_samples = [
        (
            [(0.0, 0.0, 20.0, 20.0), (100.0, 100.0, 120.0, 120.0)],
            [
                PatchDetection(box=(0.0, 0.0, 10.0, 10.0), mass=5.0, scale=1, score=2.0, peak=3.0, cells=4),
                PatchDetection(box=(200.0, 200.0, 220.0, 220.0), mass=4.0, scale=0, score=2.0, peak=2.5, cells=4),
            ],
        ),
        (
            [(50.0, 50.0, 90.0, 90.0)],
            [
                PatchDetection(box=(50.0, 50.0, 90.0, 90.0), mass=12.0, scale=2, score=3.0, peak=5.0, cells=16),
            ],
        ),
    ]
    clean_predictions = [
        [],
        [],
        [PatchDetection(box=(0.0, 0.0, 8.0, 8.0), mass=2.0, scale=0, score=1.5, peak=2.0, cells=4)],
        [],
    ]
    report = evaluate_predictions(
        patched_samples=patched_samples,
        clean_predictions=clean_predictions,
        latencies_ms=[10.0, 20.0, 30.0],
    )
    assert report.patches_found == 2
    assert report.total_true_patches == 3
    assert report.tpr == pytest.approx(2.0 / 3.0)
    assert report.correct_boxes == 2
    assert report.total_pred_boxes == 3
    assert report.clean_images_flagged == 1
    assert report.total_clean_images == 4
    assert report.fpr == pytest.approx(0.25)
    assert report.mean_latency_ms == pytest.approx(20.0)

