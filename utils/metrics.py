import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score


# ====================== Metric / Utils ======================
def compute_metrics(preds, gts, probs):
    acc = accuracy_score(gts, preds)
    prec = precision_score(gts, preds)
    recall = recall_score(gts, preds)
    f1 = f1_score(gts, preds)
    ap = average_precision_score(gts, probs)

    gts_np = np.array(gts)
    preds_np = np.array(preds)

    fake_mask = gts_np == 0
    real_mask = gts_np == 1

    fake_acc = accuracy_score(gts_np[fake_mask], preds_np[fake_mask]) if fake_mask.sum() > 0 else 0.0
    real_acc = accuracy_score(gts_np[real_mask], preds_np[real_mask]) if real_mask.sum() > 0 else 0.0

    return dict(
        accuracy=acc, precision=prec, recall=recall,
        f1=f1, ap=ap, fake_acc=fake_acc, real_acc=real_acc
    )


def kl_divergence_normal(mu, logvar):
    return 0.5 * torch.mean(torch.exp(logvar) + mu**2 - 1 - logvar, dim=-1)


def csg_independence_loss(s, v):
    if s.size(0) <= 1:
        return torch.tensor(0., device=s.device)
    s_centered = s - s.mean(dim=0, keepdim=True)
    v_centered = v - v.mean(dim=0, keepdim=True)
    cov = (s_centered.T @ v_centered) / (s.size(0) - 1)
    return torch.norm(cov, p='fro')

class SmoothFocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0, smoothing=0.1, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, logits, targets):
        num_classes = logits.size(-1)

        # -------- label smoothing --------
        with torch.no_grad():
            true_dist = torch.zeros_like(logits)
            true_dist.fill_(self.smoothing / (num_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)

        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        ce_loss = -(true_dist * log_probs).sum(dim=1)  # CE with smoothing

        pt = (true_dist * probs).sum(dim=1)  # target prob

        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss