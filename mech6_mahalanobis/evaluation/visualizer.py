"""Phase 3: Side-by-side visualization of ground-truth patches, heatmap, and detections."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from evaluation.metrics import Box
from localization.step5_merge_boxes import PatchDetection


def _to_display_rgb(image: np.ndarray) -> np.ndarray:
    """Normalize an image array into ``[H, W, 3]`` float in ``[0, 1]``."""
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    arr = arr.astype(np.float32, copy=False)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def save_localization_visualization(
    image: np.ndarray,
    anomaly_map: np.ndarray,
    true_boxes: Sequence[Box] | None,
    pred_detections: Sequence[PatchDetection | Box],
    output_path: str | Path,
    heatmap_label: str = "r(x)",
    title: str | None = None,
    cmap: str = "inferno",
) -> Path:
    """Save a side-by-side localization figure.

    Left panel: original image with cyan ground-truth patch boxes.
    Right panel: ``s(x)`` or ``r(x)`` anomaly heatmap with magenta predicted boxes.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rgb = _to_display_rgb(image)
    img_h, img_w = rgb.shape[:2]
    hmap = np.asarray(anomaly_map, dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), dpi=150)

    ax_left = axes[0]
    ax_left.imshow(rgb)
    ax_left.set_title("Input Image & Ground-Truth Patches")
    ax_left.axis("off")

    if true_boxes:
        for box in true_boxes:
            x1, y1, x2, y2 = (float(v) for v in box)
            rect = mpatches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2.0,
                edgecolor="cyan",
                facecolor="none",
            )
            ax_left.add_patch(rect)

    ax_right = axes[1]
    im = ax_right.imshow(
        hmap,
        cmap=cmap,
        extent=(0.0, float(img_w), float(img_h), 0.0),
        interpolation="nearest",
    )
    ax_right.set_title(f"Anomaly Map {heatmap_label} & Predicted Boxes")
    ax_right.axis("off")
    fig.colorbar(im, ax=ax_right, fraction=0.046, pad=0.04)

    for item in pred_detections:
        if isinstance(item, PatchDetection):
            x1, y1, x2, y2 = item.box
            label_text = f"t={item.scale} M={item.mass:.1f}"
        else:
            x1, y1, x2, y2 = (float(v) for v in item)
            label_text = None

        rect = mpatches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2.0,
            edgecolor="magenta",
            facecolor="none",
        )
        ax_right.add_patch(rect)
        if label_text is not None:
            ax_right.text(
                x1,
                max(0.0, y1 - 3.0),
                label_text,
                color="magenta",
                fontsize=7,
                fontweight="bold",
                va="bottom",
                bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.0, "edgecolor": "none"},
            )

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")

    fig.tight_layout()
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path

