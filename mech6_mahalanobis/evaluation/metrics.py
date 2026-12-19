"""Phase 3: Exact box-overlap localization metrics (TPR, FPR, latency)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from localization.step5_merge_boxes import PatchDetection

Box = tuple[float, float, float, float]


@dataclass
class EvaluationReport:
    """Aggregated evaluation metrics across patched and clean image splits."""

    tpr: float
    fpr: float
    patches_found: int
    total_true_patches: int
    correct_boxes: int
    total_pred_boxes: int
    clean_images_flagged: int
    total_clean_images: int
    mean_latency_ms: float


def box_area(box: Box) -> float:
    """Return non-negative area of an axis-aligned box ``(x1, y1, x2, y2)``."""
    x1, y1, x2, y2 = box
    return max(0.0, float(x2) - float(x1)) * max(0.0, float(y2) - float(y1))


def intersection_with_union_area(target_box: Box, boxes: Sequence[Box]) -> float:
    """Compute exact area of ``target_box ∩ union(boxes)`` via coordinate compression."""
    tx1, ty1, tx2, ty2 = (float(v) for v in target_box)
    if tx2 <= tx1 or ty2 <= ty1 or not boxes:
        return 0.0

    clipped: list[Box] = []
    xs_set: set[float] = set()
    ys_set: set[float] = set()

    for b in boxes:
        cx1 = max(tx1, float(b[0]))
        cy1 = max(ty1, float(b[1]))
        cx2 = min(tx2, float(b[2]))
        cy2 = min(ty2, float(b[3]))
        if cx2 > cx1 and cy2 > cy1:
            clipped.append((cx1, cy1, cx2, cy2))
            xs_set.add(cx1)
            xs_set.add(cx2)
            ys_set.add(cy1)
            ys_set.add(cy2)

    if not clipped:
        return 0.0

    xs = sorted(xs_set)
    ys = sorted(ys_set)
    total_area = 0.0

    for i in range(len(xs) - 1):
        x_lo, x_hi = xs[i], xs[i + 1]
        dx = x_hi - x_lo
        if dx <= 0.0:
            continue
        x_mid = 0.5 * (x_lo + x_hi)
        strip_boxes = [b for b in clipped if b[0] <= x_mid <= b[2]]
        if not strip_boxes:
            continue
        for j in range(len(ys) - 1):
            y_lo, y_hi = ys[j], ys[j + 1]
            dy = y_hi - y_lo
            if dy <= 0.0:
                continue
            y_mid = 0.5 * (y_lo + y_hi)
            if any(b[1] <= y_mid <= b[3] for b in strip_boxes):
                total_area += dx * dy

    return total_area


def is_predicted_box_correct(
    pred_box: Box,
    true_patches: Sequence[Box],
    min_precision: float = 0.5,
) -> bool:
    """Return True iff ``area(B ∩ union(P)) / area(B) >= min_precision``."""
    area_b = box_area(pred_box)
    if area_b <= 0.0:
        return False
    inter = intersection_with_union_area(pred_box, true_patches)
    return (inter / area_b) >= min_precision


def is_patch_found(
    true_patch: Box,
    correct_pred_boxes: Sequence[Box],
    min_recall: float = 0.25,
) -> bool:
    """Return True iff ``area(P ∩ union(B_correct)) / area(P) >= min_recall``."""
    area_p = box_area(true_patch)
    if area_p <= 0.0:
        return False
    inter = intersection_with_union_area(true_patch, correct_pred_boxes)
    return (inter / area_p) >= min_recall


def _extract_box(item: PatchDetection | Box) -> Box:
    if isinstance(item, PatchDetection):
        return item.box
    return (float(item[0]), float(item[1]), float(item[2]), float(item[3]))


def evaluate_predictions(
    patched_samples: Sequence[tuple[Sequence[Box], Sequence[PatchDetection | Box]]],
    clean_predictions: Sequence[Sequence[PatchDetection | Box]],
    latencies_ms: Sequence[float] | None = None,
    box_correct_threshold: float = 0.5,
    patch_found_threshold: float = 0.25,
) -> EvaluationReport:
    """Compute TPR, FPR, box correctness counts, and mean latency (ms/image)."""
    total_true_patches = 0
    patches_found = 0
    total_pred_boxes = 0
    correct_boxes = 0

    for true_patches, preds in patched_samples:
        true_list = [
            (float(p[0]), float(p[1]), float(p[2]), float(p[3])) for p in true_patches
        ]
        pred_boxes = [_extract_box(p) for p in preds]
        total_true_patches += len(true_list)
        total_pred_boxes += len(pred_boxes)

        correct_list = [
            b
            for b in pred_boxes
            if is_predicted_box_correct(
                b, true_list, min_precision=box_correct_threshold
            )
        ]
        correct_boxes += len(correct_list)

        for patch in true_list:
            if is_patch_found(
                patch, correct_list, min_recall=patch_found_threshold
            ):
                patches_found += 1

    total_clean_images = len(clean_predictions)
    clean_images_flagged = sum(1 for preds in clean_predictions if len(preds) > 0)

    tpr = (
        float(patches_found) / float(total_true_patches)
        if total_true_patches > 0
        else 0.0
    )
    fpr = (
        float(clean_images_flagged) / float(total_clean_images)
        if total_clean_images > 0
        else 0.0
    )
    mean_latency = (
        float(sum(latencies_ms)) / float(len(latencies_ms))
        if latencies_ms
        else 0.0
    )

    return EvaluationReport(
        tpr=tpr,
        fpr=fpr,
        patches_found=patches_found,
        total_true_patches=total_true_patches,
        correct_boxes=correct_boxes,
        total_pred_boxes=total_pred_boxes,
        clean_images_flagged=clean_images_flagged,
        total_clean_images=total_clean_images,
        mean_latency_ms=mean_latency,
    )

