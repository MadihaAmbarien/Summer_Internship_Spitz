"""
Visualization script for the mango segmentation project.
Runs independently of train.py / app.py — only needs the trained
weights (best (1).pt) and the Roboflow dataset. Safe to re-run any time.
"""

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
DATASET_DIR = Path(r"C:\Users\HP\Downloads\mango segmentation final\mango segmentation.v1i.yolov8")
DATA_YAML = DATASET_DIR / "data.yaml"
MODEL_PATH = Path(r"C:\Users\HP\OneDrive\Desktop\MANGO_SEG\best (1).pt")
OUTPUT_DIR = Path(r"C:\Users\HP\OneDrive\Desktop\MANGO_SEG\visualizations")

CLASS_NAMES = ["Ripe mango", "unripe mango"]
SPLITS = ["train", "valid", "test"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _iter_labels():
    """Yield (split, class_id, polygon_coords) for every instance in the dataset."""
    for split in SPLITS:
        label_dir = DATASET_DIR / split / "labels"
        for path in label_dir.glob("*.txt"):
            for line in path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                cls_id = int(parts[0])
                coords = [float(v) for v in parts[1:]]
                yield split, cls_id, coords


def _polygon_area(coords):
    """Shoelace formula. coords is a flat [x1, y1, x2, y2, ...] list, normalized 0..1."""
    xs = coords[0::2]
    ys = coords[1::2]
    n = len(xs)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(area) / 2.0


# -------------------------------------------------
# 1. CLASS DISTRIBUTION ACROSS SPLITS
# -------------------------------------------------
def plot_class_distribution():
    counts = {split: defaultdict(int) for split in SPLITS}

    for split, cls_id, _ in _iter_labels():
        counts[split][cls_id] += 1

    x = np.arange(len(CLASS_NAMES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(7, 5))
    for i, split in enumerate(SPLITS):
        values = [counts[split][c] for c in range(len(CLASS_NAMES))]
        bars = ax.bar(x + (i - 1) * width, values, width, label=split)
        ax.bar_label(bars, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylabel("Instance count")
    ax.set_title("Class Distribution Across Dataset Splits")
    ax.legend()
    fig.tight_layout()

    out_path = OUTPUT_DIR / "class_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


# -------------------------------------------------
# 3 & 4. PER-CLASS METRICS + CONFUSION MATRIX (via model.val on the test split)
# -------------------------------------------------
def run_validation_and_plot_metrics():
    model = YOLO(str(MODEL_PATH))

    # plots=True makes ultralytics save confusion_matrix.png,
    # confusion_matrix_normalized.png, BoxPR_curve.png, MaskPR_curve.png, etc.
    # directly under OUTPUT_DIR/val_run — this covers item 4.
    results = model.val(
        data=str(DATA_YAML),
        split="test",
        project=str(OUTPUT_DIR),
        name="val_run",
        plots=True,
        verbose=False,
    )
    print(f"Saved confusion matrix + PR/F1 curves under {OUTPUT_DIR / 'val_run'}")

    # Item 3: custom per-class bar chart (precision, recall, mAP50, mAP50-95)
    # for both box and mask predictions.
    box, seg = results.box, results.seg
    metric_labels = ["Precision", "Recall", "mAP50", "mAP50-95"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, metric_obj, title in ((axes[0], box, "Box"), (axes[1], seg, "Mask")):
        x = np.arange(len(metric_labels))
        width = 0.35
        for i, cls_idx in enumerate(metric_obj.ap_class_index):
            p, r, ap50, ap = metric_obj.class_result(i)
            values = [p, r, ap50, ap]
            ax.bar(x + (i - 0.5) * width, values, width, label=CLASS_NAMES[cls_idx])
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{title} Metrics per Class (test split)")
        ax.legend()

    fig.tight_layout()
    out_path = OUTPUT_DIR / "per_class_metrics.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


# -------------------------------------------------
# 6. MASK / OBJECT AREA DISTRIBUTION (ground-truth polygons)
# -------------------------------------------------
def plot_mask_area_distribution():
    areas_by_class = defaultdict(list)

    for _, cls_id, coords in _iter_labels():
        areas_by_class[cls_id].append(_polygon_area(coords) * 100)  # % of image area

    fig, ax = plt.subplots(figsize=(8, 5))
    for cls_id, areas in sorted(areas_by_class.items()):
        ax.hist(areas, bins=30, alpha=0.6, label=CLASS_NAMES[cls_id])

    ax.set_xlabel("Mask area (% of image)")
    ax.set_ylabel("Instance count")
    ax.set_title("Ground-Truth Mango Mask Area Distribution")
    ax.legend()
    fig.tight_layout()

    out_path = OUTPUT_DIR / "mask_area_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    plot_class_distribution()
    run_validation_and_plot_metrics()
    plot_mask_area_distribution()
