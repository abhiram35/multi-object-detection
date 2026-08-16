# Object Detection From Scratch

A single-stage object detector (YOLO/SSD-style) built from raw math up, as a learning project. No pretrained detection models, no off-the-shelf detection libraries \-- anchors, matching, the loss function, NMS, and mAP evaluation are all implemented by hand and unit-tested.

## Why from scratch

The goal wasn't to build a production detector \-- it was to actually understand what's happening inside one, by implementing every piece: box math, anchor generation/matching, the detection loss, non-max suppression, and the mAP metric, rather than treating them as a library call.

## Project structure

| File | What it does |
| :---- | :---- |
| `shapes_dataset.py` | Synthetic single-shape dataset (classification warm-up) |
| `phase1_classifier.py` | CNN classifier \-- PyTorch/autograd/training-loop fundamentals |
| `box_utils.py` | Box format conversion, IoU, box encode/decode |
| `anchors.py` | Anchor grid generation \+ ground-truth matching |
| `detection_dataset.py` | Synthetic multi-object dataset (images \+ boxes \+ labels) |
| `detector_model.py` | The detector CNN (backbone \+ head) and detection loss |
| `train_detector.py` | Training loop on synthetic data |
| `nms.py` | Non-Max Suppression, implemented from scratch |
| `inference.py` | Full pipeline: model \-\> decode \-\> threshold \-\> NMS |
| `map_eval.py` | mean Average Precision (mAP) metric |
| `run_map_eval.py` | Runs mAP evaluation on a validation set |
| `real_dataset.py` | Loader for a real photo dataset (COCO128 subset) |
| `train_real.py` | Trains/evaluates on real data |

## How it works, in order

1. **Data**: synthetic shapes (circle/square/triangle) drawn on a canvas with known bounding boxes, used to validate the pipeline before real data.  
2. **Anchors**: a fixed grid of candidate boxes at multiple scales/aspect ratios, tiled over the image. Ground-truth objects are matched to anchors via IoU, turning a variable number of objects per image into a fixed-size training target.  
3. **Model**: a small CNN backbone downsamples the image to match the anchor grid; a 1x1 conv head predicts, per anchor, objectness, class, and box regression offsets.  
4. **Loss**: objectness (BCE, with hard-negative mining), classification (cross-entropy), and box regression (smooth L1) \-- each computed over the appropriate subset of anchors.  
5. **Inference**: decode predicted offsets back into boxes, threshold by confidence, then apply per-class Non-Max Suppression to collapse duplicate detections into one box per object.  
6. **Evaluation**: mean Average Precision (mAP) at IoU=0.5 (and stricter thresholds), computed from scratch following PASCAL VOC-style all-points interpolation.

## Results

- Synthetic shapes: mAP@0.5 ≈ 0.83  
- Real photos (COCO128 subset, 4 classes, trained from scratch, no transfer learning): mAP@0.5 ≈ 0.0-0.5 depending on loss implementation \-- included deliberately, since the gap between synthetic and real performance is itself the most important lesson of the project (see below).

## Known limitations (intentional \-- see "why" for each)

- **No pretrained backbone / transfer learning.** Training a CNN from scratch on \~60 real images doesn't generalize well \-- this is expected, and demonstrates exactly why real-world detection projects use ImageNet-pretrained backbones instead of training from scratch.  
- **Single-scale anchor grid.** Only one 8x8 feature map is used, so very small or very large objects aren't well covered. Real detectors (e.g. RetinaNet, YOLO) use a feature pyramid across multiple resolutions.  
- **No data augmentation.** No flips/crops/color jitter, which limits generalization, especially on the small real-data split.

## Requirements

torch

numpy

pillow

## Usage

Run any phase script directly, e.g.:

python shapes\_dataset.py      \# generate \+ preview synthetic data

python phase1\_classifier.py   \# train the warm-up classifier

python box\_utils.py           \# box math sanity checks

python anchors.py             \# anchor generation \+ matching demo

python train\_detector.py      \# train the full detector on synthetic data

python run\_map\_eval.py        \# evaluate mAP  
