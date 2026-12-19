"""Phase 2: Live test-time patch localization public exports."""

from localization.step1_distance_map import compute_distance_map
from localization.step2_hot_cells import compute_hot_cells
from localization.step3_join_closing import join_close, make_square_se
from localization.step4_thickness_mass import (
    RegionCandidate,
    extract_multiscale_regions,
    extract_regions_at_thickness,
    morphological_open,
)
from localization.step5_merge_boxes import (
    LocalizationResult,
    PatchDetection,
    boxes_overlap,
    localize_from_features,
    merge_and_scale_detections,
    merge_within_scale,
)

__all__ = [
    "LocalizationResult",
    "PatchDetection",
    "RegionCandidate",
    "boxes_overlap",
    "compute_distance_map",
    "compute_hot_cells",
    "extract_multiscale_regions",
    "extract_regions_at_thickness",
    "join_close",
    "localize_from_features",
    "make_square_se",
    "merge_and_scale_detections",
    "merge_within_scale",
    "morphological_open",
]

