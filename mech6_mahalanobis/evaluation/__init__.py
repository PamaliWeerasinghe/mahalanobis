"""Phase 3: Evaluation and visualization public exports."""

from evaluation.metrics import (
    Box,
    EvaluationReport,
    box_area,
    evaluate_predictions,
    intersection_with_union_area,
    is_patch_found,
    is_predicted_box_correct,
)
from evaluation.visualizer import (
    save_localization_step_visualizations,
    save_localization_visualization,
)

__all__ = [
    "Box",
    "EvaluationReport",
    "box_area",
    "evaluate_predictions",
    "intersection_with_union_area",
    "is_patch_found",
    "is_predicted_box_correct",
    "save_localization_step_visualizations",
    "save_localization_visualization",
]

