"""
Phase 6a: Non-Max Suppression (NMS), implemented from scratch.

Problem NMS solves: our detector fires on MANY anchors near each real
object (visible in Phase 5's raw predictions as several overlapping
yellow boxes per circle). We need exactly one box per object.

Algorithm (greedy):
  1. Sort all candidate boxes by confidence score, descending.
  2. Take the highest-scoring box, keep it.
  3. Remove every remaining box whose IoU with the kept box exceeds a
     threshold (they're almost certainly the same object).
  4. Repeat with whatever boxes are left, until none remain.

Important subtlety: NMS should be applied PER CLASS. Two boxes of
DIFFERENT classes that happen to overlap heavily are not duplicates --
imagine a person holding a cup; you want both boxes to survive. Only
same-class overlapping boxes should compete with each other.
"""

import numpy as np
from box_utils import iou_batch


def nms(boxes, scores, iou_threshold=0.4):
    """
    boxes:  (N, 4) numpy array, corner format
    scores: (N,)   numpy array, confidence per box
    Returns: list of indices (into the original boxes/scores arrays) to keep.
    """
    if len(boxes) == 0:
        return []

    order = scores.argsort()[::-1]  # highest score first
    keep = []

    while order.size > 0:
        current = order[0]
        keep.append(current)

        if order.size == 1:
            break

        rest = order[1:]
        # IoU of the current best box against every remaining candidate
        ious = iou_batch(boxes[current:current + 1], boxes[rest])[0]

        # Keep only the boxes that DON'T overlap too much with current
        order = rest[ious <= iou_threshold]

    return keep


def nms_per_class(boxes, scores, classes, iou_threshold=0.4):
    """
    Runs NMS separately within each class, so boxes of different
    classes never suppress each other.
    boxes: (N,4), scores: (N,), classes: (N,) -- all numpy.
    Returns: (kept_boxes, kept_scores, kept_classes)
    """
    keep_all = []
    for c in np.unique(classes):
        class_mask = np.where(classes == c)[0]
        class_keep = nms(boxes[class_mask], scores[class_mask], iou_threshold)
        keep_all.extend(class_mask[class_keep])

    keep_all = np.array(keep_all, dtype=int)
    return boxes[keep_all], scores[keep_all], classes[keep_all]


if __name__ == "__main__":
    # Sanity check: 3 heavily-overlapping boxes (should collapse to 1)
    # + 1 far-away box (should survive independently).
    boxes = np.array([
        [10, 10, 50, 50],
        [12, 11, 52, 49],   # near-duplicate of box 0
        [8, 9, 48, 51],     # also a near-duplicate of box 0
        [200, 200, 240, 240],  # completely separate object
    ], dtype=np.float32)
    scores = np.array([0.9, 0.75, 0.6, 0.95])
    classes = np.array([0, 0, 0, 0])

    keep_idx = nms(boxes, scores, iou_threshold=0.4)
    print(f"Input: {len(boxes)} boxes -> NMS kept indices: {keep_idx}")
    print(f"Kept boxes:\n{boxes[keep_idx]}")
    assert len(keep_idx) == 2, "Expected the 3 duplicates to collapse to 1, plus the separate box"
    print("\nSanity check passed: duplicates collapsed to 1 box, distinct object survived.")

    # Per-class check: same boxes, but the near-duplicates are a
    # DIFFERENT class from a heavily-overlapping box -> both should survive
    classes2 = np.array([0, 1, 0, 0])  # box 1 is now class 1, not class 0
    kb, ks, kc = nms_per_class(boxes, scores, classes2, iou_threshold=0.4)
    print(f"\nPer-class NMS with box 1 as a different class: kept {len(kb)} boxes, classes={kc}")
