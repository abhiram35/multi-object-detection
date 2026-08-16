import torch
import torch.nn as nn
import torch.nn.functional as F


class DetectorCNN(nn.Module):
    """Tiny single-stage detector head for the synthetic shape dataset.

    Output layout per image:
      objectness: (N_anchors,)
      class_logits: (N_anchors, num_classes)
      box_deltas: (N_anchors, 4)

    We generate 8x8 cells with 6 anchors per cell, matching the anchor grid from
    anchor.py (stride=16, scales=(24, 48), ratios=(1.0, 0.5, 2.0)).
    """

    def __init__(self, num_classes=3):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors_per_cell = 6

        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.pred_head = nn.Conv2d(64, self.num_anchors_per_cell * (1 + num_classes + 4), kernel_size=1)

    def forward(self, x):
        # x: (B, 3, 128, 128)
        x = self.backbone(x)          # (B, 64, 16, 16)
        x = nn.functional.adaptive_avg_pool2d(x, (8, 8))
        x = self.pred_head(x)         # (B, 6*(1+C+4), 8, 8)

        # Flatten to (B, num_anchors, 1 + C + 4)
        x = x.permute(0, 2, 3, 1).contiguous().view(x.size(0), -1, 1 + self.num_classes + 4)

        objectness = x[:, :, 0]
        class_logits = x[:, :, 1:1 + self.num_classes]
        box_deltas = x[:, :, 1 + self.num_classes:]

        return objectness, class_logits, box_deltas


class DetectionLoss(nn.Module):
    """Simple detection loss with objectness, class, and box regression terms."""

    def __init__(self, neg_pos_ratio=3, box_loss_weight=1.0):
        super().__init__()
        self.neg_pos_ratio = neg_pos_ratio
        self.box_loss_weight = box_loss_weight

    def forward(self, objectness, class_logits, box_deltas, target_labels, target_deltas):
        # objectness: (B, N)
        # class_logits: (B, N, C)
        # box_deltas: (B, N, 4)
        # target_labels: (B, N), values: -1 ignore, 0 background, 1..C positive
        # target_deltas: (B, N, 4), only used for positive anchors

        B, N = objectness.shape
        pos_mask = target_labels > 0
        neg_mask = target_labels == 0

        if pos_mask.any():
            pos_objectness = objectness[pos_mask]
            pos_targets = torch.ones_like(pos_objectness)
            obj_loss_pos = F.binary_cross_entropy_with_logits(pos_objectness, pos_targets, reduction='sum')
        else:
            obj_loss_pos = torch.zeros((), device=objectness.device, dtype=objectness.dtype)

        if neg_mask.any():
            neg_objectness = objectness[neg_mask]
            neg_targets = torch.zeros_like(neg_objectness)
            neg_count = neg_objectness.numel()
            if neg_count > 0:
                obj_loss_neg = F.binary_cross_entropy_with_logits(neg_objectness, neg_targets, reduction='sum')
            else:
                obj_loss_neg = torch.zeros((), device=objectness.device, dtype=objectness.dtype)
        else:
            obj_loss_neg = torch.zeros((), device=objectness.device, dtype=objectness.dtype)

        # Hard negative mining: keep the top-k hardest negatives by raw objectness score.
        if neg_mask.any():
            neg_scores = objectness[neg_mask]
            topk = min(self.neg_pos_ratio * pos_mask.sum().item(), neg_scores.numel())
            if topk > 0:
                # "Hard" means the model is WRONGLY confident background is an
                # object -- i.e. a large POSITIVE logit. Using raw score (not
                # .abs()) correctly ranks these highest; a very negative logit
                # (confidently, correctly background) should NOT count as hard.
                hard_neg = torch.topk(neg_scores, k=topk, largest=True).indices
                neg_selected = torch.zeros_like(neg_mask, dtype=torch.bool)
                neg_selected[neg_mask] = False
                selected_idx = torch.nonzero(neg_mask, as_tuple=False)
                neg_selected[selected_idx[hard_neg, 0], selected_idx[hard_neg, 1]] = True
                neg_mask = neg_selected

        obj_loss_neg = F.binary_cross_entropy_with_logits(objectness[neg_mask], torch.zeros_like(objectness[neg_mask]), reduction='sum') if neg_mask.any() else torch.zeros((), device=objectness.device, dtype=objectness.dtype)

        if pos_mask.any():
            pos_class_logits = class_logits[pos_mask]
            pos_target_classes = target_labels[pos_mask] - 1
            cls_loss = F.cross_entropy(pos_class_logits, pos_target_classes.long(), reduction='sum')

            pos_box_deltas = box_deltas[pos_mask]
            pos_target_deltas = target_deltas[pos_mask]
            box_loss = F.smooth_l1_loss(pos_box_deltas, pos_target_deltas, reduction='sum')
        else:
            cls_loss = torch.zeros((), device=objectness.device, dtype=objectness.dtype)
            box_loss = torch.zeros((), device=objectness.device, dtype=objectness.dtype)

        # keep overall scale comparable to the number of positives
        num_pos = pos_mask.sum().clamp_min(1)
        obj_loss = (obj_loss_pos + obj_loss_neg) / num_pos
        cls_loss = cls_loss / num_pos
        box_loss = box_loss / num_pos

        loss = obj_loss + cls_loss + self.box_loss_weight * box_loss

        parts = {
            "obj_loss": obj_loss.item(),
            "cls_loss": cls_loss.item(),
            "box_loss": box_loss.item(),
        }
        return loss, parts
