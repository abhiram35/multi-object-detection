"""
Phase 3: Anchor boxes.

Two jobs:
  1. generate_anchors(): tile a grid of candidate boxes over the image,
     at multiple scales and aspect ratios.
  2. match_anchors_to_gt(): for each anchor, decide whether it's
     responsible for a real object (positive), background (negative),
     or too ambiguous to use in training (ignore).

Terminology:
  - "stride": how many pixels apart the grid cells are. A stride of 16
    on a 128x128 image gives an 8x8 grid of cell centers.
  - "scale": the base size (in pixels) of an anchor at a grid cell.
  - "aspect ratio": width:height ratio of an anchor, e.g. 2.0 means
    twice as wide as tall (good for wide objects), 0.5 means twice as
    tall as wide.
"""

import numpy as np
from PIL import Image, ImageDraw
from box_utils import iou_batch, center_to_corners

IMG_SIZE = 128


# ---------------------------------------------------------------------
# 1. ANCHOR GENERATION
# ---------------------------------------------------------------------
def generate_anchors(img_size=IMG_SIZE, stride=16,
                      scales=(24, 48), aspect_ratios=(1.0, 0.5, 2.0)):
    """
    Returns anchors as a numpy array of shape (N, 4) in CORNER format
    (x1, y1, x2, y2), where N = num_grid_cells * len(scales) * len(aspect_ratios).

    For each grid cell center, we place one anchor per (scale, aspect_ratio)
    combination -- e.g. 2 scales x 3 aspect ratios = 6 anchors per cell.
    """
    anchors = []
    grid_size = img_size // stride  # e.g. 128 // 16 = 8

    for row in range(grid_size):
        for col in range(grid_size):
            # Center of this grid cell, in pixel coordinates
            cx = (col + 0.5) * stride
            cy = (row + 0.5) * stride

            for scale in scales:
                for ratio in aspect_ratios:
                    # Keep area roughly constant across aspect ratios:
                    # w * h = scale^2, w/h = ratio  =>  w = scale*sqrt(ratio)
                    w = scale * np.sqrt(ratio)
                    h = scale / np.sqrt(ratio)
                    anchors.append(center_to_corners((cx, cy, w, h)))

    return np.array(anchors, dtype=np.float32)


# ---------------------------------------------------------------------
# 2. MATCHING ANCHORS TO GROUND TRUTH
# ---------------------------------------------------------------------
def match_anchors_to_gt(anchors, gt_boxes, gt_labels,
                         pos_iou_thresh=0.5, neg_iou_thresh=0.3):
    """
    anchors:   (N, 4) corner-format boxes
    gt_boxes:  (M, 4) corner-format ground-truth boxes
    gt_labels: (M,)   class index per ground-truth box

    Returns:
      matched_labels: (N,) int array.
          -1 = ignore (too ambiguous to train on)
           0 = background (no object)
          1..C = positive match, value is (class_index + 1)
      matched_boxes:  (N, 4) ground-truth box each POSITIVE anchor was
          matched to (meaningless for background/ignore rows -- the
          regression loss in Phase 5 will mask those out).

    Matching strategy (standard for single-stage detectors like SSD/YOLO):
      - For every anchor, find its best-overlapping ground-truth box.
        If that IoU >= pos_iou_thresh -> positive.
        If that IoU <  neg_iou_thresh -> background.
        Otherwise -> ignore (ambiguous zone between the thresholds).
      - Additionally, force the single best anchor for EACH ground-truth
        box to be positive, even if its IoU is below pos_iou_thresh.
        Without this, a small or unusually-shaped object might get
        zero positive anchors and never contribute a training signal.
    """
    n_anchors = anchors.shape[0]
    matched_labels = np.zeros((n_anchors,), dtype=np.int64)
    matched_boxes = np.zeros((n_anchors, 4), dtype=np.float32)

    if len(gt_boxes) == 0:
        return matched_labels, matched_boxes  # everything background

    iou_matrix = iou_batch(anchors, gt_boxes)          # (N, M)
    best_gt_for_anchor = iou_matrix.argmax(axis=1)     # (N,) which GT box, per anchor
    best_iou_for_anchor = iou_matrix.max(axis=1)        # (N,) that IoU value

    # Default: background everywhere
    matched_labels[:] = 0

    # Ambiguous zone -> ignore
    ignore_mask = (best_iou_for_anchor >= neg_iou_thresh) & \
                  (best_iou_for_anchor < pos_iou_thresh)
    matched_labels[ignore_mask] = -1

    # Clear positive zone -> assign class label (+1 so 0 can mean background)
    positive_mask = best_iou_for_anchor >= pos_iou_thresh
    matched_labels[positive_mask] = gt_labels[best_gt_for_anchor[positive_mask]] + 1
    matched_boxes[positive_mask] = gt_boxes[best_gt_for_anchor[positive_mask]]

    # Force-match: guarantee every GT box has at least one positive anchor
    best_anchor_for_gt = iou_matrix.argmax(axis=0)  # (M,) best anchor per GT box
    for gt_idx, anchor_idx in enumerate(best_anchor_for_gt):
        matched_labels[anchor_idx] = gt_labels[gt_idx] + 1
        matched_boxes[anchor_idx] = gt_boxes[gt_idx]

    return matched_labels, matched_boxes


# ---------------------------------------------------------------------
# 3. VISUALIZATION
# ---------------------------------------------------------------------
def visualize_matching(img_size, gt_boxes, anchors, matched_labels, save_path):
    img = Image.new("RGB", (img_size, img_size), color=(25, 25, 25))
    draw = ImageDraw.Draw(img)

    # Draw only a sample of background anchors (drawing all ~hundreds
    # would just be visual noise) -- pick a handful for scale reference.
    background_idx = np.where(matched_labels == 0)[0]
    sample = np.random.choice(background_idx, size=min(15, len(background_idx)),
                               replace=False)
    for idx in sample:
        draw.rectangle(list(anchors[idx]), outline=(80, 80, 80), width=1)

    # Positive anchors in green
    positive_idx = np.where(matched_labels > 0)[0]
    for idx in positive_idx:
        draw.rectangle(list(anchors[idx]), outline=(80, 255, 120), width=1)

    # Ground truth boxes in red, drawn thick on top
    for box in gt_boxes:
        draw.rectangle(list(box), outline=(255, 80, 80), width=3)

    img.save(save_path)
    print(f"Saved {save_path}  "
          f"({len(positive_idx)} positive anchors, "
          f"{len(background_idx)} background, "
          f"{(matched_labels == -1).sum()} ignored)")


if __name__ == "__main__":
    np.random.seed(0)

    anchors = generate_anchors()
    print(f"Generated {anchors.shape[0]} anchors "
          f"(8x8 grid x 2 scales x 3 aspect ratios)")

    # One fake ground-truth box: a medium square-ish object in the
    # upper-left-ish area of the image.
    gt_boxes = np.array([[30, 30, 70, 75]], dtype=np.float32)
    gt_labels = np.array([0])  # class index 0, e.g. "circle"

    matched_labels, matched_boxes = match_anchors_to_gt(anchors, gt_boxes, gt_labels)

    visualize_matching(IMG_SIZE, gt_boxes, anchors, matched_labels,
                        "C:\\Users\\Abhiram\\OneDrive\\Documents\\ne1\\anchor_matching.png")

    # Show exactly which anchors matched, and how well they fit
    positive_idx = np.where(matched_labels > 0)[0]
    print("\nPositive anchor boxes matched to the ground truth:")
    for idx in positive_idx:
        print(f"  anchor {idx}: {anchors[idx].round(1)}  "
              f"IoU={iou_batch(anchors[idx:idx+1], gt_boxes)[0,0]:.3f}")