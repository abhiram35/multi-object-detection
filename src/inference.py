"""
Phase 6b: Full inference pipeline.

Ties together everything built so far into one clean function:
  raw image -> model -> decode boxes -> confidence threshold -> NMS
  -> final, clean detections

This is what "running the detector" actually means in production.
"""

import torch
import numpy as np
from PIL import ImageDraw

from detection import CLASSES
from box_utils import decode_boxes_torch
from nms import nms_per_class


def detect(model, anchors_t, image_tensor, obj_thresh=0.5, nms_thresh=0.2):
    """
    model:        trained DetectorCNN
    anchors_t:    (384, 4) torch tensor of anchors, corner format
    image_tensor: (1, 3, H, W) torch tensor, single image
    Returns: (boxes, scores, classes) as numpy arrays -- final, clean detections.
    """
    model.eval()
    with torch.no_grad():
        objectness, class_logits, box_deltas = model(image_tensor)

        obj_scores = torch.sigmoid(objectness)[0]              # (384,)
        class_probs = torch.softmax(class_logits[0], dim=-1)   # (384, NUM_CLASSES)
        decoded_boxes = decode_boxes_torch(anchors_t, box_deltas[0])  # (384, 4)

        # Final confidence = P(object present) * P(class | object present)
        class_conf, class_idx = class_probs.max(dim=-1)
        combined_scores = obj_scores * class_conf

    # Threshold BEFORE NMS -- no point running NMS on boxes we'll discard anyway
    keep_mask = combined_scores > obj_thresh
    if keep_mask.sum() == 0:
        return (np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64))

    boxes_np = decoded_boxes[keep_mask].numpy()
    scores_np = combined_scores[keep_mask].numpy()
    classes_np = class_idx[keep_mask].numpy()

    final_boxes, final_scores, final_classes = nms_per_class(
        boxes_np, scores_np, classes_np, iou_threshold=nms_thresh)

    return final_boxes, final_scores, final_classes


def visualize_detections(img, boxes, scores, classes, save_path):
    vis = img.copy()
    draw = ImageDraw.Draw(vis)
    colors = [(255, 80, 80), (80, 200, 255), (120, 255, 120), (255, 220, 80)]
    for box, score, cls in zip(boxes, scores, classes):
        color = colors[cls % len(colors)]
        draw.rectangle(list(box), outline=color, width=2)
        draw.text((box[0] + 2, box[1] - 10), f"{CLASSES[cls]} {score:.2f}", fill=color)
    vis.save(save_path)


if __name__ == "__main__":
    import os
    import random
    from detection import generate_detection_image, image_to_tensor, visualize_sample
    from anchor import generate_anchors
    from detector_model import DetectorCNN

    random.seed(11)
    anchors_np = generate_anchors()
    anchors_t = torch.from_numpy(anchors_np)

    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "visuals")
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "checkpoints", "detector.pt")

    model = DetectorCNN()
    model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
    model.eval()

    # Run on several test images and compare ground truth vs final detections
    for i in range(4):
        img, gt_boxes, gt_labels = generate_detection_image(min_objects=1, max_objects=4)
        image_tensor = torch.from_numpy(image_to_tensor(img)).unsqueeze(0)

        boxes, scores, classes = detect(model, anchors_t, image_tensor,
                                          obj_thresh=0.5, nms_thresh=0.2)

        print(f"Image {i}: ground truth = {[CLASSES[l] for l in gt_labels]}  "
              f"| detected = {[CLASSES[c] for c in classes]} "
              f"(scores: {[round(s,2) for s in scores]})")

        visualize_sample(img, gt_boxes, gt_labels,
                          os.path.join(output_dir, f"final_gt_{i}.png"))
        visualize_detections(img, boxes, scores, classes,
                            os.path.join(output_dir, f"final_det_{i}.png"))