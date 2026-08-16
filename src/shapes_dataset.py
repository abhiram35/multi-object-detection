"""
Phase 1: Synthetic shape dataset for CLASSIFICATION.

We draw ONE shape (circle, square, or triangle) per image, at a random
position, size, and color, on a blank canvas. The label is just "which
shape is it" -- no bounding box yet. That comes in Phase 4.

Why generate our own data instead of downloading CIFAR-10/MNIST?
1. We can't reach external dataset mirrors from this sandbox.
2. It's genuinely useful: you'll reuse this exact generator (extended with
   bounding boxes) for the detection dataset in Phase 4.
3. You fully control the data distribution, so if training goes wrong,
   you know it's your model/training code, not messy labels.
"""

import os
import numpy as np
from PIL import Image, ImageDraw
import random

IMG_SIZE = 32          # keep it small so training is fast on CPU
CLASSES = ["circle", "square", "triangle"]
NUM_CLASSES = len(CLASSES)


def _random_color():
    # Random-ish bright color so shapes are easy to see against black bg
    return tuple(random.randint(80, 255) for _ in range(3))


def draw_random_shape(img_size=IMG_SIZE):
    """
    Draws one random shape on a blank canvas.
    Returns (PIL.Image, class_index).
    """
    img = Image.new("RGB", (img_size, img_size), color=(0, 0, 0))
    draw = ImageDraw.Draw(img)

    class_idx = random.randint(0, NUM_CLASSES - 1)
    shape = CLASSES[class_idx]
    color = _random_color()

    # random size and position, kept away from edges so the shape
    # is always fully inside the image
    size = random.randint(img_size // 4, img_size // 2)
    cx = random.randint(size, img_size - size)
    cy = random.randint(size, img_size - size)

    if shape == "circle":
        draw.ellipse([cx - size, cy - size, cx + size, cy + size], fill=color)
    elif shape == "square":
        draw.rectangle([cx - size, cy - size, cx + size, cy + size], fill=color)
    elif shape == "triangle":
        points = [
            (cx, cy - size),
            (cx - size, cy + size),
            (cx + size, cy + size),
        ]
        draw.polygon(points, fill=color)

    return img, class_idx


def make_dataset(n_samples, img_size=IMG_SIZE, seed=None):
    """
    Generates n_samples (image, label) pairs and returns them as
    numpy arrays ready to feed into PyTorch:
      images: (N, 3, H, W) float32, normalized to [0, 1]
      labels: (N,) int64
    """
    if seed is not None:
        random.seed(seed)

    images = np.zeros((n_samples, 3, img_size, img_size), dtype=np.float32)
    labels = np.zeros((n_samples,), dtype=np.int64)

    for i in range(n_samples):
        img, label = draw_random_shape(img_size)
        arr = np.array(img, dtype=np.float32) / 255.0   # HWC, [0,1]
        arr = arr.transpose(2, 0, 1)                     # -> CHW (PyTorch format)
        images[i] = arr
        labels[i] = label

    return images, labels


if __name__ == "__main__":
    # Quick sanity check: generate a few images and save a preview grid
    images, labels = make_dataset(9, seed=0)
    grid = Image.new("RGB", (IMG_SIZE * 3, IMG_SIZE * 3))
    for i in range(9):
        arr = (images[i].transpose(1, 2, 0) * 255).astype(np.uint8)
        tile = Image.fromarray(arr)
        x, y = (i % 3) * IMG_SIZE, (i // 3) * IMG_SIZE
        grid.paste(tile, (x, y))
    grid = grid.resize((IMG_SIZE * 3 * 4, IMG_SIZE * 3 * 4), Image.NEAREST)

    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "phase1")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "preview.png")
    grid.save(output_path)

    print("Labels:", [CLASSES[l] for l in labels])
    print(f"Saved preview to {output_path}")
