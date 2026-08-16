"""
Phase 4: Multi-object detection dataset.

Extends the Phase 1 idea (draw random shapes) to place SEVERAL shapes on
one canvas, each with its own tight bounding box and class label. This
is the actual training data format object detectors consume:

    image  -> (3, H, W) tensor
    boxes  -> (M, 4) array, one row per object, corner format
    labels -> (M,) array, class index per object

M (number of objects) varies per image, which is exactly why detection
datasets are harder to batch than classification ones -- you can't just
stack a ragged list of boxes into a fixed-size tensor. We deal with that
properly in Phase 5 with a custom collate function.
"""

import random
import numpy as np
from PIL import Image, ImageDraw

IMG_SIZE = 128
CLASSES = ["circle", "square", "triangle"]
NUM_CLASSES = len(CLASSES)


def _random_color():
    return tuple(random.randint(80, 255) for _ in range(3))


def _boxes_overlap(box_a, box_b, margin=4):
    """Quick rejection test used only for placement (not the Phase 2 IoU
    function) -- we just want to know if two boxes touch/overlap at all,
    with a small margin so shapes don't render edge-to-edge."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return not (ax2 + margin < bx1 or bx2 + margin < ax1 or
                ay2 + margin < by1 or by2 + margin < ay1)


def _draw_shape(draw, shape, cx, cy, size, color):
    """Draws one shape and returns its tight bounding box (x1,y1,x2,y2)."""
    if shape == "circle":
        box = (cx - size, cy - size, cx + size, cy + size)
        draw.ellipse(box, fill=color)
    elif shape == "square":
        box = (cx - size, cy - size, cx + size, cy + size)
        draw.rectangle(box, fill=color)
    elif shape == "triangle":
        points = [(cx, cy - size), (cx - size, cy + size), (cx + size, cy + size)]
        draw.polygon(points, fill=color)
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        box = (min(xs), min(ys), max(xs), max(ys))
    return box


def generate_detection_image(img_size=IMG_SIZE, min_objects=1, max_objects=4,
                              max_attempts=50):
    """
    Returns:
      image: PIL.Image
      boxes: (M, 4) float32 array, corner format
      labels: (M,) int64 array, class index
    """
    img = Image.new("RGB", (img_size, img_size), color=(0, 0, 0))
    draw = ImageDraw.Draw(img)

    n_objects = random.randint(min_objects, max_objects)
    placed_boxes = []
    labels = []

    for _ in range(n_objects):
        for attempt in range(max_attempts):
            size = random.randint(img_size // 12, img_size // 6)
            cx = random.randint(size, img_size - size)
            cy = random.randint(size, img_size - size)
            candidate_box = (cx - size, cy - size, cx + size, cy + size)

            # Reject if it overlaps any already-placed object
            if any(_boxes_overlap(candidate_box, b) for b in placed_boxes):
                continue

            class_idx = random.randint(0, NUM_CLASSES - 1)
            shape = CLASSES[class_idx]
            color = _random_color()
            tight_box = _draw_shape(draw, shape, cx, cy, size, color)

            placed_boxes.append(tight_box)
            labels.append(class_idx)
            break  # placed successfully, move to next object
        # if all attempts fail, we just place fewer objects than requested

    boxes = np.array(placed_boxes, dtype=np.float32) if placed_boxes else \
        np.zeros((0, 4), dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)

    return img, boxes, labels


def image_to_tensor(img):
    """PIL Image -> normalized (3, H, W) float32 numpy array."""
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr.transpose(2, 0, 1)


def visualize_sample(img, boxes, labels, save_path):
    vis = img.copy()
    draw = ImageDraw.Draw(vis)
    box_colors = [(255, 80, 80), (80, 200, 255), (120, 255, 120), (255, 220, 80)]
    for i, (box, label) in enumerate(zip(boxes, labels)):
        color = box_colors[i % len(box_colors)]
        draw.rectangle(list(box), outline=color, width=2)
        draw.text((box[0] + 2, box[1] - 10), CLASSES[label], fill=color)
    vis.save(save_path)


if __name__ == "__main__":
    random.seed(3)

    # Generate and visualize a few sample images
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "visuals")
    os.makedirs(output_dir, exist_ok=True)
    for i in range(4):
        img, boxes, labels = generate_detection_image()
        print(f"Image {i}: {len(labels)} objects -> "
              f"{[CLASSES[l] for l in labels]}")
        visualize_sample(img, boxes, labels,
                          os.path.join(output_dir, f"det_sample_{i}.png"))

    # Confirm the tensor conversion shape is what PyTorch expects
    img, boxes, labels = generate_detection_image()
    tensor = image_to_tensor(img)
    print(f"\nImage tensor shape: {tensor.shape}  (should be (3, {IMG_SIZE}, {IMG_SIZE}))")
    print(f"Boxes shape: {boxes.shape}, Labels shape: {labels.shape}")