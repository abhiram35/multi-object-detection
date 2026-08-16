"""
Phase 2: Bounding box math.

Everything downstream (anchors, loss, NMS, mAP) is built on two things:
  1. Converting between box formats
  2. Computing IoU between boxes

Get these right and unit-tested now, because a silent bug here (e.g. a
swapped x/y) will look like "my model isn't learning" three phases from
now and be very hard to trace back.

Box format convention used throughout this project:
  - "corners": (x1, y1, x2, y2)  -- top-left and bottom-right, in pixels
  - "center":  (cx, cy, w, h)    -- center point, width, height, in pixels
"""

import numpy as np
import torch
from PIL import Image, ImageDraw


# ---------------------------------------------------------------------
# 1. FORMAT CONVERSIONS
# ---------------------------------------------------------------------
def corners_to_center(box):
    """(x1,y1,x2,y2) -> (cx,cy,w,h)"""
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2
    cy = y1 + h / 2
    return (cx, cy, w, h)


def center_to_corners(box):
    """(cx,cy,w,h) -> (x1,y1,x2,y2)"""
    cx, cy, w, h = box
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return (x1, y1, x2, y2)


def encode_boxes_np(anchors, gt_boxes):
    """Encode GT boxes relative to anchors using the standard SSD/YOLO-style delta format.
    anchors: (N, 4) corner format
    gt_boxes: (N, 4) corner format
    returns: (N, 4) deltas: (dx, dy, dw, dh)
    """
    anchors = np.asarray(anchors, dtype=np.float32)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float32)

    if anchors.ndim == 1:
        anchors = anchors[None, :]
    if gt_boxes.ndim == 1:
        gt_boxes = gt_boxes[None, :]

    anchor_cx = (anchors[:, 0] + anchors[:, 2]) / 2.0
    anchor_cy = (anchors[:, 1] + anchors[:, 3]) / 2.0
    anchor_w = np.maximum(anchors[:, 2] - anchors[:, 0], 1e-6)
    anchor_h = np.maximum(anchors[:, 3] - anchors[:, 1], 1e-6)

    gt_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2.0
    gt_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2.0
    gt_w = np.maximum(gt_boxes[:, 2] - gt_boxes[:, 0], 1e-6)
    gt_h = np.maximum(gt_boxes[:, 3] - gt_boxes[:, 1], 1e-6)

    dx = (gt_cx - anchor_cx) / anchor_w
    dy = (gt_cy - anchor_cy) / anchor_h
    dw = np.log(gt_w / anchor_w)
    dh = np.log(gt_h / anchor_h)

    return np.stack([dx, dy, dw, dh], axis=1).astype(np.float32)


def decode_boxes_torch(anchors, deltas):
    """Decode anchor deltas back to corner-format boxes for inference."""
    anchors = anchors.to(deltas.device).float()
    deltas = deltas.float()

    anchor_cx = (anchors[:, 0] + anchors[:, 2]) / 2.0
    anchor_cy = (anchors[:, 1] + anchors[:, 3]) / 2.0
    anchor_w = torch.clamp(anchors[:, 2] - anchors[:, 0], min=1e-6)
    anchor_h = torch.clamp(anchors[:, 3] - anchors[:, 1], min=1e-6)

    dx, dy, dw, dh = deltas[:, 0], deltas[:, 1], deltas[:, 2], deltas[:, 3]
    pred_cx = dx * anchor_w + anchor_cx
    pred_cy = dy * anchor_h + anchor_cy
    pred_w = torch.exp(dw) * anchor_w
    pred_h = torch.exp(dh) * anchor_h

    x1 = pred_cx - pred_w / 2.0
    y1 = pred_cy - pred_h / 2.0
    x2 = pred_cx + pred_w / 2.0
    y2 = pred_cy + pred_h / 2.0

    return torch.stack([x1, y1, x2, y2], dim=1)


# ---------------------------------------------------------------------
# 2. IoU (Intersection over Union)
# ---------------------------------------------------------------------
def iou(box_a, box_b):
    """
    Both boxes in "corners" format: (x1, y1, x2, y2).
    Returns a float in [0, 1].

    Geometric idea:
      - The intersection rectangle's left edge is the MAX of the two
        left edges (the overlap can't start before both boxes have
        started).
      - Its right edge is the MIN of the two right edges (the overlap
        can't continue after either box has ended).
      - Same logic for top/bottom.
      - If the resulting width or height is negative, the boxes don't
        overlap at all -> intersection area is 0.
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def iou_batch(boxes_a, boxes_b):
    """
    Vectorized IoU between two SETS of boxes (numpy arrays).
    boxes_a: (N, 4), boxes_b: (M, 4), both in corners format.
    Returns: (N, M) matrix where result[i, j] = IoU(boxes_a[i], boxes_b[j])

    This is the version you actually use in practice -- computing IoU
    one-pair-at-a-time in Python is far too slow once you have hundreds
    of anchors and multiple ground-truth boxes per image.
    """
    boxes_a = np.asarray(boxes_a, dtype=np.float32)
    boxes_b = np.asarray(boxes_b, dtype=np.float32)

    # Expand dims so broadcasting gives us every (i, j) pair at once:
    # a: (N, 1, 4), b: (1, M, 4)
    a = boxes_a[:, None, :]
    b = boxes_b[None, :, :]

    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.clip(inter_x2 - inter_x1, 0, None)
    inter_h = np.clip(inter_y2 - inter_y1, 0, None)
    inter_area = inter_w * inter_h  # shape (N, M)

    area_a = np.clip(boxes_a[:, 2] - boxes_a[:, 0], 0, None) * \
              np.clip(boxes_a[:, 3] - boxes_a[:, 1], 0, None)
    area_b = np.clip(boxes_b[:, 2] - boxes_b[:, 0], 0, None) * \
              np.clip(boxes_b[:, 3] - boxes_b[:, 1], 0, None)

    union = area_a[:, None] + area_b[None, :] - inter_area
    union = np.clip(union, 1e-9, None)  # avoid divide-by-zero

    return inter_area / union


# ---------------------------------------------------------------------
# 3. VISUALIZATION (so you can SEE what IoU numbers mean)
# ---------------------------------------------------------------------
def draw_boxes(img_size, boxes, colors=None, labels=None):
    """
    boxes: list of (x1,y1,x2,y2)
    Draws each box on a blank canvas with its IoU/label printed nearby.
    """
    img = Image.new("RGB", (img_size, img_size), color=(30, 30, 30))
    draw = ImageDraw.Draw(img)
    if colors is None:
        colors = [(255, 80, 80), (80, 160, 255), (80, 255, 120)]

    for i, box in enumerate(boxes):
        color = colors[i % len(colors)]
        draw.rectangle(box, outline=color, width=2)
        if labels:
            draw.text((box[0] + 2, box[1] + 2), labels[i], fill=color)

    return img


if __name__ == "__main__":
    # --- unit-test style sanity checks ---
    # 1. Identical boxes -> IoU should be exactly 1.0
    box = (10, 10, 50, 50)
    assert abs(iou(box, box) - 1.0) < 1e-6, "IoU of identical boxes should be 1.0"

    # 2. Non-overlapping boxes -> IoU should be exactly 0.0
    box_far = (100, 100, 140, 140)
    assert iou(box, box_far) == 0.0, "IoU of non-overlapping boxes should be 0.0"

    # 3. Format round-trip: corners -> center -> corners should return the original
    original = (10, 20, 60, 80)
    round_trip = center_to_corners(corners_to_center(original))
    assert all(abs(a - b) < 1e-6 for a, b in zip(original, round_trip)), \
        "corners -> center -> corners should round-trip exactly"

    print("All sanity checks passed.")

    # --- visualize a few IoU examples ---
    examples = [
        ("high_overlap", (20, 20, 80, 80), (30, 30, 90, 90)),
        ("partial_overlap", (20, 20, 80, 80), (60, 60, 120, 120)),
        ("no_overlap", (20, 20, 80, 80), (150, 150, 200, 200)),
    ]

    for name, a, b in examples:
        score = iou(a, b)
        img = draw_boxes(220, [a, b], labels=[f"A", f"B  IoU={score:.2f}"])
        img.save(f"C:\\Users\\Abhiram\\OneDrive\\Documents\\ne1\\iou_{name}.png")
        print(f"{name}: IoU = {score:.3f}")

    # --- demonstrate the vectorized batch version ---
    boxes_a = np.array([[20, 20, 80, 80], [0, 0, 30, 30]])
    boxes_b = np.array([[30, 30, 90, 90], [150, 150, 200, 200]])
    matrix = iou_batch(boxes_a, boxes_b)
    print("\nBatch IoU matrix (2 boxes vs 2 boxes):")
    print(matrix)
