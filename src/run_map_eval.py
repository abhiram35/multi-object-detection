"""
Phase 7b: Evaluate the trained detector's mAP on a fresh validation set.
"""

import os
import random
import torch
import numpy as np

from detection import generate_detection_image, image_to_tensor, CLASSES, NUM_CLASSES
from anchor import generate_anchors
from detector_model import DetectorCNN
from inference import detect
from map_eval import evaluate_detections


def run_evaluation(n_images=200, obj_thresh=0.3, nms_thresh=0.2, iou_threshold=0.5, seed=123):
    random.seed(seed)

    anchors_np = generate_anchors()
    anchors_t = torch.from_numpy(anchors_np)

    checkpoint_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "checkpoints", "detector.pt")
    model = DetectorCNN()
    model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
    model.eval()

    all_predictions = []
    all_ground_truths = []

    for _ in range(n_images):
        img, gt_boxes, gt_labels = generate_detection_image(min_objects=1, max_objects=4)
        image_tensor = torch.from_numpy(image_to_tensor(img)).unsqueeze(0)

        boxes, scores, classes = detect(model, anchors_t, image_tensor,
                                          obj_thresh=obj_thresh, nms_thresh=nms_thresh)

        all_predictions.append((boxes, scores, classes))
        all_ground_truths.append((gt_boxes, gt_labels))

    aps, mean_ap = evaluate_detections(all_predictions, all_ground_truths,
                                        NUM_CLASSES, iou_threshold=iou_threshold)

    print(f"Evaluated on {n_images} images | obj_thresh={obj_thresh} "
          f"nms_thresh={nms_thresh} | mAP@{iou_threshold} = {mean_ap:.4f}\n")
    for c, ap in aps.items():
        print(f"  {CLASSES[c]:10s} AP = {ap:.4f}")

    return aps, mean_ap


if __name__ == "__main__":
    print("=== mAP at standard IoU=0.5 ===")
    run_evaluation(n_images=200, iou_threshold=0.5)

    print("\n=== mAP at stricter IoU=0.75 (tighter localization required) ===")
    run_evaluation(n_images=200, iou_threshold=0.75)
