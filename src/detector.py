"""
Phase 5b: Train the detector end-to-end on synthetic data.

Dataset generates images on the fly (effectively infinite synthetic
data), each one pre-encoded into fixed-size anchor targets so we can
use PyTorch's default batching -- no custom collate needed (see the
note in detection_dataset.py / the Phase 5 writeup for why).
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from detection import generate_detection_image, image_to_tensor, IMG_SIZE
from anchor import generate_anchors, match_anchors_to_gt
from box_utils import encode_boxes_np
from detector_model import DetectorCNN, DetectionLoss


class DetectionDataset(Dataset):
    def __init__(self, n_samples, anchors_np):
        self.n_samples = n_samples
        self.anchors_np = anchors_np

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        img, boxes, labels = generate_detection_image()
        image_tensor = image_to_tensor(img)

        matched_labels, matched_boxes = match_anchors_to_gt(self.anchors_np, boxes, labels)
        deltas = np.zeros((len(self.anchors_np), 4), dtype=np.float32)
        pos = matched_labels > 0
        if pos.any():
            deltas[pos] = encode_boxes_np(self.anchors_np[pos], matched_boxes[pos])

        return (torch.from_numpy(image_tensor),
                torch.from_numpy(matched_labels),
                torch.from_numpy(deltas))


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    anchors_np = generate_anchors()

    train_ds = DetectionDataset(n_samples=800, anchors_np=anchors_np)
    val_ds = DetectionDataset(n_samples=100, anchors_np=anchors_np)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    model = DetectorCNN().to(device)
    loss_fn = DetectionLoss(neg_pos_ratio=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 20
    for epoch in range(epochs):
        model.train()
        total_loss, total_obj, total_cls, total_box, n_batches = 0.0, 0.0, 0.0, 0.0, 0

        for images, target_labels, target_deltas in train_loader:
            images = images.to(device)
            target_labels = target_labels.to(device)
            target_deltas = target_deltas.to(device)

            optimizer.zero_grad()
            objectness, class_logits, box_deltas = model(images)
            loss, parts = loss_fn(objectness, class_logits, box_deltas,
                                   target_labels, target_deltas)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_obj += parts["obj_loss"]
            total_cls += parts["cls_loss"]
            total_box += parts["box_loss"]
            n_batches += 1

        avg_loss = total_loss / n_batches

        # quick validation pass
        model.eval()
        val_loss_sum, val_batches = 0.0, 0
        with torch.no_grad():
            for images, target_labels, target_deltas in val_loader:
                images = images.to(device)
                target_labels = target_labels.to(device)
                target_deltas = target_deltas.to(device)
                objectness, class_logits, box_deltas = model(images)
                v_loss, _ = loss_fn(objectness, class_logits, box_deltas,
                                     target_labels, target_deltas)
                val_loss_sum += v_loss.item()
                val_batches += 1
        val_loss = val_loss_sum / val_batches

        print(f"Epoch {epoch+1:2d}/{epochs} | train_loss={avg_loss:.4f} "
              f"(obj={total_obj/n_batches:.3f} cls={total_cls/n_batches:.3f} "
              f"box={total_box/n_batches:.3f}) | val_loss={val_loss:.4f}")

    torch.save(model.state_dict(), "C:\\Users\\Abhiram\\OneDrive\\Documents\\ne1\\detector.pt")
    print("Saved model weights to detector.pt")
    return model, anchors_np


if __name__ == "__main__":
    train()