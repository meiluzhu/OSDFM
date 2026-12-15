"""Shared evaluation helpers: metrics, segmentation meter, label subsampling, frozen-feature extraction."""
import numpy as np
import torch
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score, mean_absolute_error,
                             roc_auc_score)

from .data.downstream import IGNORE

PRIMARY = {"cls": "auroc", "multilabel": "auroc", "reg": "neg_mae", "seg": "mdice"}


def split_file(split):
    """split name -> file-name part (fold:3 -> fold3, group:centre=Colour1 -> group-centre-Colour1)"""
    return split.replace(":", "") if split.startswith("fold:") else split.replace(":", "-").replace("=", "-")


def split_from_file(part):
    """inverse of split_file"""
    if part.startswith("fold") and part[4:].isdigit():
        return "fold:" + part[4:]
    if part.startswith("group-"):
        col, val = part[6:].split("-", 1)
        return f"group:{col}={val}"
    return "col:" + part[4:] if part.startswith("col-") else part


# ---------------------------------------------------------------- metrics
def cls_metrics(y, prob):
    y, prob = np.asarray(y), np.asarray(prob, float)
    C = prob.shape[1]
    pred = prob.argmax(1)
    out = {"acc": float((pred == y).mean()), "bacc": float(balanced_accuracy_score(y, pred)),
           "f1": float(f1_score(y, pred, average="macro", labels=list(range(C)), zero_division=0)), "n": int(len(y))}
    present = np.unique(y)
    try:
        if C == 2:
            out["auroc"] = float(roc_auc_score(y, prob[:, 1])) if len(present) == 2 else float("nan")
        else:
            # macro one-vs-rest over the classes present in this split
            aucs = [roc_auc_score(y == c, prob[:, c]) for c in present if 0 < (y == c).sum() < len(y)]
            out["auroc"] = float(np.mean(aucs)) if aucs else float("nan")
    except ValueError:
        out["auroc"] = float("nan")
    return out


def multilabel_metrics(y, prob, names=None):
    y, prob = np.asarray(y), np.asarray(prob, float)
    ok = [(y[:, j].min() != y[:, j].max()) for j in range(y.shape[1])]
    aucs = [roc_auc_score(y[:, j], prob[:, j]) for j in range(y.shape[1]) if ok[j]]
    aps = [average_precision_score(y[:, j], prob[:, j]) for j in range(y.shape[1]) if y[:, j].sum() > 0]
    out = {"auroc": float(np.mean(aucs)) if aucs else float("nan"), "map": float(np.mean(aps)) if aps else float("nan"),
           "f1": float(f1_score(y, prob > 0.5, average="macro", zero_division=0)), "n": int(len(y)),
           "n_labels_scored": int(sum(ok))}
    if names is not None:
        out["auroc_per_label"] = {n: (float(roc_auc_score(y[:, j], prob[:, j])) if ok[j] else None)
                                  for j, n in enumerate(names)}
    return out


def reg_metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    r = float(np.corrcoef(y, pred)[0, 1]) if len(y) > 1 and y.std() > 0 and pred.std() > 0 else float("nan")
    ss = ((y - y.mean()) ** 2).sum()
    return {"mae": float(mean_absolute_error(y, pred)), "neg_mae": -float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(((y - pred) ** 2).mean())), "pearson": r,
            "r2": float(1 - ((y - pred) ** 2).sum() / ss) if ss > 0 else float("nan"), "n": int(len(y))}


def task_metrics(kind, y, out, names=None):
    if kind == "cls":
        return cls_metrics(y, out)
    if kind == "multilabel":
        return multilabel_metrics(y, out, names)
    return reg_metrics(y, out)


class SegMeter:
    """per-image Dice / IoU (mean over images with the class in the ground truth) and aggregate Dice (all pixels of
    the split pooled; penalises false positives on images without the class). Pixels / channels = 255 are ignored."""

    def __init__(self, classes, eval_classes, binary):
        self.classes, self.eval, self.binary = classes, list(eval_classes), binary
        self.rows = {c: [] for c in self.eval}  # (image position, inter, |gt|, |pred|) per image
        self.seen = 0

    @torch.no_grad()
    def update(self, logits, target):
        if self.binary:
            pred = logits > 0
            for c in self.eval:
                valid = target[:, c] != IGNORE
                g, p = (target[:, c] == 1) & valid, pred[:, c] & valid
                self._add(c, g, p, valid.flatten(1).any(1))
        else:
            pred = logits.argmax(1)
            valid = target != IGNORE
            for c in self.eval:
                self._add(c, (target == c) & valid, (pred == c) & valid, valid.flatten(1).any(1))
        self.seen += len(target)

    def _add(self, c, g, p, has):
        i = (g & p).flatten(1).sum(1)
        gs, ps = g.flatten(1).sum(1), p.flatten(1).sum(1)
        for k in torch.nonzero(has).flatten().tolist():
            self.rows[c].append((self.seen + k, int(i[k]), int(gs[k]), int(ps[k])))

    def arrays(self):
        """{class name: int64 [n_images, 4] (position in the loader, inter, |gt|, |pred|)}: saved for pooling / CIs"""
        return {self.classes[c]: np.array(self.rows[c], dtype=np.int64).reshape(-1, 4) for c in self.eval}

    def result(self):
        return seg_metrics({self.classes[c]: np.array(self.rows[c], dtype=float).reshape(-1, 4) for c in self.eval})


def seg_metrics(arrays):
    """Dice / IoU from per-image counts {class: [n, 4] (id, inter, |gt|, |pred|)} (SegMeter, or pooled over folds)"""
    out, dices, ious, aggs = {}, [], [], []
    for name, a in arrays.items():
        a = np.asarray(a, dtype=float).reshape(-1, 4)[:, 1:]
        pos = a[a[:, 1] > 0]
        d = float(np.mean(2 * pos[:, 0] / (pos[:, 1] + pos[:, 2]))) if len(pos) else float("nan")
        iou = float(np.mean(pos[:, 0] / (pos[:, 1] + pos[:, 2] - pos[:, 0]))) if len(pos) else float("nan")
        agg = float(2 * a[:, 0].sum() / max(a[:, 1].sum() + a[:, 2].sum(), 1))
        out[f"dice_{name}"], out[f"iou_{name}"], out[f"dice_agg_{name}"] = d, iou, agg
        out[f"n_pos_{name}"] = int(len(pos))
        dices.append(d), ious.append(iou), aggs.append(agg)
    out["mdice"] = float(np.nanmean(dices)) if not np.all(np.isnan(dices)) else float("nan")
    out["miou"] = float(np.nanmean(ious)) if not np.all(np.isnan(ious)) else float("nan")
    out["mdice_agg"] = float(np.mean(aggs))
    return out


# ---------------------------------------------------------------- label subsets
def subsample(rows, y, kind, rng, shots=None, frac=None):
    """k images per class (cls) or a stratified fraction (cls) / random fraction (other kinds) of the train rows"""
    rows = np.asarray(rows)
    if shots is not None:
        assert kind == "cls", "k-shot is defined for single-label classification"
        yy = np.asarray(y)[rows]
        pick = [rng.choice(rows[yy == c], min(shots, (yy == c).sum()), replace=False) for c in np.unique(yy)]
        return np.sort(np.concatenate(pick))
    if frac is None or frac >= 1:
        return rows
    if kind == "cls":
        yy = np.asarray(y)[rows]
        pick = [rng.choice(rows[yy == c], max(1, int(round(frac * (yy == c).sum()))), replace=False)
                for c in np.unique(yy)]
        return np.sort(np.concatenate(pick))
    return np.sort(rng.choice(rows, max(2, int(round(frac * len(rows)))), replace=False))


# ---------------------------------------------------------------- features
@torch.no_grad()
def extract(backbone, loader, device, pool="cls+avg"):
    backbone.eval()
    feats = []
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu",
                                                                                                    enabled=False)
    for x, _ in loader:
        with amp:
            o = backbone(x.to(device, non_blocking=True))
        f = o["cls"] if pool == "cls" else o["patch"].mean(1) if pool == "avg" else \
            torch.cat([o["cls"], o["patch"].mean(1)], 1)
        feats.append(f.float().cpu())
    return torch.cat(feats).numpy()
