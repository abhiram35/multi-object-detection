"""
Phase 7: mean Average Precision (mAP) evaluation.

Standard object detection metric. Implemented following the same logic
used by PASCAL VOC / COCO style evaluation (all-points interpolation).
"""

import numpy as np
from box_utils import iou_batch


def compute_ap(recalls, precisions):
    """
    Computes Average Precision as the area under the precision-recall
    curve, using all-points interpolation:
      - First, make precision monotonically decreasing from right to
        left (at each recall level, use the MAX precision achieved at
        that recall or any higher recall). This removes the "wiggles"
        in the raw curve and reflects the fact that a detector operator
        can always choose a stricter threshold to get any precision
        achieved at a higher recall.
      - Then integrate (sum of rectangle areas) under this corrected curve.
    """
    # Pad with sentinel values so the curve starts at recall=0 and
    # ends at recall=1 cleanly.
    recalls = np.concatenate(([0.0], recalls, [1.0]))
    precisions = np.concatenate(([0.0], precisions, [0.0]))

    # Make precision monotonically decreasing from the right
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    # Integrate: sum (recall_step) * precision, at every point recall changes
    change_points = np.where(recalls[1:] != recalls[:-1])[0]
    ap = np.sum((recalls[change_points + 1] - recalls[change_points]) *
                precisions[change_points + 1])
    return ap


def evaluate_detections(all_predictions, all_ground_truths, num_classes,
                         iou_threshold=0.5):
    """
    all_predictions: list (one per image) of (boxes, scores, classes) --
        the FINAL post-NMS detections from our inference pipeline.
    all_ground_truths: list (one per image) of (gt_boxes, gt_labels).
    num_classes: number of classes.
    iou_threshold: IoU required for a prediction to count as a match.

    Returns: dict with per-class AP and the overall mAP.
    """
    aps = {}

    for c in range(num_classes):
        # --- gather every prediction of this class, across all images ---
        # each entry: (image_idx, box, score)
        class_preds = []
        for img_idx, (boxes, scores, classes) in enumerate(all_predictions):
            for box, score, cls in zip(boxes, scores, classes):
                if cls == c:
                    class_preds.append((img_idx, box, score))

        # --- gather ground truth of this class, per image ---
        # gt_by_image[img_idx] = array of gt boxes of this class
        gt_by_image = {}
        total_gt = 0
        for img_idx, (gt_boxes, gt_labels) in enumerate(all_ground_truths):
            mask = gt_labels == c
            gt_by_image[img_idx] = gt_boxes[mask]
            total_gt += mask.sum()

        if total_gt == 0:
            continue  # no ground truth of this class in the val set at all

        if len(class_preds) == 0:
            aps[c] = 0.0  # objects exist but the model found none of them
            continue

        # sort all predictions of this class by confidence, descending
        class_preds.sort(key=lambda x: -x[2])

        # track which gt boxes have already been "claimed" per image
        matched = {img_idx: np.zeros(len(boxes), dtype=bool)
                   for img_idx, boxes in gt_by_image.items()}

        tp = np.zeros(len(class_preds))
        fp = np.zeros(len(class_preds))

        for i, (img_idx, pred_box, score) in enumerate(class_preds):
            gt_boxes = gt_by_image[img_idx]
            if len(gt_boxes) == 0:
                fp[i] = 1
                continue

            ious = iou_batch(pred_box[None, :], gt_boxes)[0]  # (n_gt,)
            best_gt = ious.argmax()
            best_iou = ious[best_gt]

            if best_iou >= iou_threshold and not matched[img_idx][best_gt]:
                tp[i] = 1
                matched[img_idx][best_gt] = True  # claim this gt box
            else:
                fp[i] = 1  # either poor overlap, or this gt was already claimed

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recalls = cum_tp / total_gt
        precisions = cum_tp / (cum_tp + cum_fp)

        aps[c] = compute_ap(recalls, precisions)

    mean_ap = np.mean(list(aps.values())) if aps else 0.0
    return aps, mean_ap


if __name__ == "__main__":
    # --- sanity check with a hand-built tiny example ---
    # 1 image, 1 class, 2 ground truth boxes, 3 predictions:
    #   pred 0: perfect match with gt 0, high score      -> TP
    #   pred 1: perfect match with gt 1, medium score     -> TP
    #   pred 2: duplicate of gt 0 (already claimed), low score -> FP
    gt_boxes = np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=np.float32)
    gt_labels = np.array([0, 0])

    pred_boxes = np.array([[10, 10, 50, 50], [100, 100, 140, 140], [11, 11, 51, 51]],
                           dtype=np.float32)
    pred_scores = np.array([0.95, 0.85, 0.5])
    pred_classes = np.array([0, 0, 0])

    all_predictions = [(pred_boxes, pred_scores, pred_classes)]
    all_ground_truths = [(gt_boxes, gt_labels)]

    aps, mean_ap = evaluate_detections(all_predictions, all_ground_truths,
                                        num_classes=1, iou_threshold=0.5)
    print(f"Sanity check -- per-class AP: {aps}, mAP: {mean_ap:.4f}")
    # With 2 gt boxes both found (TP, TP) before the FP duplicate,
    # precision stays 1.0 through both true positives -> AP should be 1.0
    assert abs(aps[0] - 1.0) < 1e-6, "Expected AP=1.0 when both GT boxes are found before any FP"
    print("Sanity check passed: perfect early detections give AP=1.0 despite a later FP.")
