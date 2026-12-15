"""DINO (CLS), iBOT (masked patches), KoLeo and Gram-anchoring losses (DINOv2 / DINOv3 style)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import all_reduce, world


@torch.no_grad()
def sinkhorn_knopp(logits, temp, n_iter=3, n_total=None):
    """Teacher targets with Sinkhorn-Knopp centering over the global batch (all ranks).
    logits [B, K]; n_total = number of samples over all ranks (default B * world)."""
    q = torch.exp(logits.float() / temp).t()  # K x B; DINOHead logits are cosines in [-1, 1], so no overflow
    K = q.shape[0]
    B = n_total if n_total is not None else q.shape[1] * world()
    q /= all_reduce(q.sum())
    for _ in range(n_iter):
        q /= all_reduce(q.sum(dim=1, keepdim=True)).clamp_min(1e-30)
        q /= K
        q /= q.sum(dim=0, keepdim=True).clamp_min(1e-30)
        q /= B
    return (q * B).t()


@torch.no_grad()
def grouped_sinkhorn_knopp(logits, temp, groups, n_groups, n_iter=3, min_group=16):
    """Sinkhorn-Knopp run separately within each group (e.g. modality), over all ranks: the samples of every group
    are spread evenly over the prototypes, so prototypes cannot be spent on telling the groups apart.
    logits [B, K]; groups long [B] in [0, n_groups). Groups with fewer than `min_group` samples (all ranks) are pooled;
    if the pool is still smaller than `min_group` it joins the largest group (an equal split over K prototypes is
    meaningless for a handful of samples)."""
    K = logits.shape[1]
    count = lambda g: all_reduce(F.one_hot(g, n_groups + 1).sum(0).float())
    n = count(groups)
    small = (n < min_group) & (n > 0)
    g = torch.where(small[groups], torch.full_like(groups, n_groups), groups)  # pool = extra group id n_groups
    n = count(g)
    if 0 < n[n_groups] < min_group:
        g = torch.where(g == n_groups, n[:n_groups].argmax().expand_as(g), g)
        n = count(g)
    onehot = F.one_hot(g, n_groups + 1).float()  # B x G
    q = torch.exp(logits.float() / temp).t()  # K x B
    nb = n[g]  # group size of each sample
    for _ in range(n_iter):
        q /= all_reduce(q @ onehot)[:, g].clamp_min(1e-30)  # each prototype: equal mass within each group
        q /= K
        q /= q.sum(dim=0, keepdim=True).clamp_min(1e-30)
        q /= nb
    return (q * nb).t()


class DINOLoss(nn.Module):
    """cross-entropy between teacher targets of each global crop and student predictions of every other crop"""

    def __init__(self, student_temp=0.1):
        super().__init__()
        self.student_temp = student_temp

    def forward(self, student_logits, teacher_probs, n_global):
        """student_logits: list of [B, K] per crop (globals first); teacher_probs: list of [B, K] per global crop"""
        total, n = 0.0, 0
        for ti, t in enumerate(teacher_probs):
            for si, s in enumerate(student_logits):
                if si == ti and si < n_global:
                    continue
                total = total + torch.sum(-t * F.log_softmax(s.float() / self.student_temp, dim=-1), dim=-1).mean()
                n += 1
        return total / n


class IBOTPatchLoss(nn.Module):
    """masked-patch prediction; each image weighted by 1 / its number of masked patches (DINOv2)"""

    def __init__(self, student_temp=0.1):
        super().__init__()
        self.student_temp = student_temp

    def forward(self, student_logits, teacher_probs, weights):
        """student_logits / teacher_probs [M, K] for the M masked patches of the batch; weights [M]"""
        loss = torch.sum(-teacher_probs * F.log_softmax(student_logits.float() / self.student_temp, dim=-1), dim=-1)
        n_img = weights.sum()  # each image's weights sum to 1
        return (loss * weights).sum() / n_img.clamp_min(1.0)


class KoLeoLoss(nn.Module):
    """Kozachenko-Leonenko entropy estimator: spreads the batch's features (DINOv2)"""

    def forward(self, x, eps=1e-8):
        x = F.normalize(x.float(), dim=-1, eps=eps)
        with torch.no_grad():
            d = x @ x.t()
            d.fill_diagonal_(-2)
            nn_idx = d.argmax(dim=1)
        dist = (x - x[nn_idx]).norm(dim=-1)
        return -torch.log(dist + eps).mean()


class GramLoss(nn.Module):
    """Gram anchoring (DINOv3): MSE between the patch-similarity (Gram) matrices of the student and of a frozen
    earlier 'Gram teacher', which keeps dense features local and clean during long / high-resolution training"""

    def forward(self, student_patch, teacher_patch):
        s = F.normalize(student_patch.float(), dim=-1)
        t = F.normalize(teacher_patch.float(), dim=-1)
        return F.mse_loss(s @ s.transpose(1, 2), t @ t.transpose(1, 2))
