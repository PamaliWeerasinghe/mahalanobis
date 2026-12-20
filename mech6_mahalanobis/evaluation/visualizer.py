"""Phase 3: Side-by-side visualization of ground-truth patches, heatmap, and detections."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from evaluation.metrics import Box
from localization.step4_thickness_mass import morphological_open
from localization.step5_merge_boxes import LocalizationResult, PatchDetection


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
    cmap: str = "turbo",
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


def save_localization_step_visualizations(
    image: np.ndarray,
    result: LocalizationResult,
    output_dir: str | Path,
    stem: str,
    class_ids: Sequence[str] | None = None,
    mass_thresholds: Mapping[str | int, float] | None = None,
    true_boxes: Sequence[Box] | None = None,
    heatmap_label: str = "r(x)",
    title_prefix: str | None = None,
    cmap: str = "turbo",
) -> dict[str, Path]:
    """Save diagnostic visualizations for all five localization stages.

    Creates one subfolder per stage under ``output_dir``:
    - ``step1_distance_map/<stem>.png``: input RGB, distance map ``s(x)``, nearest class ``k*(x)``
    - ``step2_hot_cells/<stem>.png``: ratio map ``r(x)`` and hot mask ``H (r > 1)``
    - ``step3_join_closing/<stem>.png``: hot mask ``H`` and joined mask ``J`` (bridged cells highlighted)
    - ``step4_thickness_mass/<stem>.png``: opened masks ``O_t`` and kept candidate boxes per thickness
    - ``step5_merge_boxes/<stem>.png``: final side-by-side overlay with cyan GT and magenta detections
    """
    base_dir = Path(output_dir)
    rgb = _to_display_rgb(image)
    img_h, img_w = rgb.shape[:2]
    saved: dict[str, Path] = {}
    prefix = f"{title_prefix} | " if title_prefix else ""

    # Step 1: Distance map s(x) and nearest class k*(x).
    step1_path = base_dir / "step1_distance_map" / f"{stem}.png"
    step1_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=130)
    axes[0].imshow(rgb)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    im_s = axes[1].imshow(
        result.distance_map,
        cmap=cmap,
        extent=(0.0, float(img_w), float(img_h), 0.0),
        interpolation="nearest",
    )
    axes[1].set_title("Distance Map s(x)")
    axes[1].axis("off")
    fig.colorbar(im_s, ax=axes[1], fraction=0.046, pad=0.04)

    k_map = result.nearest_class_map
    num_classes = len(class_ids) if class_ids else int(k_map.max()) + 1 if k_map.size else 1
    k_cmap = plt.get_cmap("tab20", max(1, num_classes))
    axes[2].imshow(
        k_map,
        cmap=k_cmap,
        vmin=0,
        vmax=max(1, num_classes) - 1,
        extent=(0.0, float(img_w), float(img_h), 0.0),
        interpolation="nearest",
    )
    axes[2].set_title("Nearest Class k*(x)")
    axes[2].axis("off")
    if class_ids and k_map.size:
        uniq, cnts = np.unique(k_map, return_counts=True)
        order = np.argsort(-cnts)[:8]
        handles = [
            mpatches.Patch(
                color=k_cmap(int(uniq[i])),
                label=f"{class_ids[int(uniq[i])]} ({100.0 * cnts[i] / k_map.size:.1f}%)",
            )
            for i in order
            if 0 <= int(uniq[i]) < len(class_ids)
        ]
        if handles:
            axes[2].legend(
                handles=handles,
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                fontsize=7,
                frameon=True,
            )
    fig.suptitle(f"{prefix}Step 1: Distance Map & Nearest Class", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(step1_path), bbox_inches="tight")
    plt.close(fig)
    saved["step1_distance_map"] = step1_path

    # Step 2: Ratio map r(x) and binary hot mask H.
    step2_path = base_dir / "step2_hot_cells" / f"{stem}.png"
    step2_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=130)
    im_r = axes[0].imshow(
        result.ratio_map,
        cmap=cmap,
        extent=(0.0, float(img_w), float(img_h), 0.0),
        interpolation="nearest",
    )
    axes[0].set_title("Ratio Map r(x) = s(x) / τ(k*(x))")
    axes[0].axis("off")
    fig.colorbar(im_r, ax=axes[0], fraction=0.046, pad=0.04)

    hot_count = int(np.sum(result.hot_mask))
    axes[1].imshow(result.hot_mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_title(f"Hot Mask H (r > 1): {hot_count} cells")
    axes[1].axis("off")
    fig.suptitle(f"{prefix}Step 2: Hot Cells", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(step2_path), bbox_inches="tight")
    plt.close(fig)
    saved["step2_hot_cells"] = step2_path

    # Step 3: Morphological closing J (original hot=white, bridged gap=cyan).
    step3_path = base_dir / "step3_join_closing" / f"{stem}.png"
    step3_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=130)
    axes[0].imshow(result.hot_mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title(f"Before Closing H ({hot_count} cells)")
    axes[0].axis("off")

    bridged = result.joined_mask & ~result.hot_mask
    join_rgb = np.zeros((*result.joined_mask.shape, 3), dtype=np.float32)
    join_rgb[result.hot_mask] = (1.0, 1.0, 1.0)
    join_rgb[bridged] = (0.0, 1.0, 1.0)
    axes[1].imshow(join_rgb, interpolation="nearest")
    axes[1].set_title(
        f"After Closing J ({int(np.sum(result.joined_mask))} cells, "
        f"{int(np.sum(bridged))} bridged in cyan)"
    )
    axes[1].axis("off")
    fig.suptitle(f"{prefix}Step 3: Join Closing", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(step3_path), bbox_inches="tight")
    plt.close(fig)
    saved["step3_join_closing"] = step3_path

    # Step 4: Multi-thickness opening O_t and surviving regions M(R) > L(t).
    step4_path = base_dir / "step4_thickness_mass" / f"{stem}.png"
    step4_path.parent.mkdir(parents=True, exist_ok=True)
    scales = sorted(result.regions_by_scale.keys()) or [0, 1, 2, 3]
    cols = 2
    rows = max(1, (len(scales) + cols - 1) // cols)
    fig, axes_grid = plt.subplots(rows, cols, figsize=(12, 5.0 * rows), dpi=130)
    axes_flat = np.atleast_1d(axes_grid).ravel()

    for ax, t in zip(axes_flat, scales):
        opened = morphological_open(result.joined_mask, thickness=int(t))
        cands = result.regions_by_scale.get(int(t), [])
        ax.imshow(opened, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        limit_str = ""
        if mass_thresholds is not None:
            if int(t) in mass_thresholds:
                limit_str = f", L({t})={float(mass_thresholds[int(t)]):.2f}"
            elif str(int(t)) in mass_thresholds:
                limit_str = f", L({t})={float(mass_thresholds[str(int(t))]):.2f}"
        ax.set_title(
            f"t={t} ({2 * int(t) + 1}x{2 * int(t) + 1}) | "
            f"{int(np.sum(opened))} cells | {len(cands)} kept{limit_str}"
        )
        ax.axis("off")
        for cand in cands:
            c1, r1, c2, r2 = cand.box
            rect = mpatches.Rectangle(
                (c1 - 0.5, r1 - 0.5),
                c2 - c1,
                r2 - r1,
                linewidth=1.5,
                edgecolor="lime",
                facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(
                c1,
                max(0, r1 - 1),
                f"M={cand.mass:.1f}",
                color="lime",
                fontsize=6,
                fontweight="bold",
                va="bottom",
                bbox={"facecolor": "black", "alpha": 0.55, "pad": 0.8, "edgecolor": "none"},
            )

    for ax in axes_flat[len(scales):]:
        ax.axis("off")
    fig.suptitle(f"{prefix}Step 4: Multi-Thickness Opening & Mass", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(step4_path), bbox_inches="tight")
    plt.close(fig)
    saved["step4_thickness_mass"] = step4_path

    # Step 5: Final merged & scaled detections overlay.
    step5_path = base_dir / "step5_merge_boxes" / f"{stem}.png"
    hmap = result.ratio_map if heatmap_label.startswith("r") else result.distance_map
    save_localization_visualization(
        image=rgb,
        anomaly_map=hmap,
        true_boxes=true_boxes,
        pred_detections=result.detections,
        output_path=step5_path,
        heatmap_label=heatmap_label,
        title=f"{prefix}Step 5: Final Boxes ({len(result.detections)} pred"
        + (f" / {len(true_boxes)} true)" if true_boxes is not None else ")"),
        cmap=cmap,
    )
    saved["step5_merge_boxes"] = step5_path

    return saved

