"""iBOT block masking (BEiT-style) for the student's global crops."""
import math
import random

import torch


def block_mask(h, w, n_mask, min_patches=4, min_aspect=0.3, rng=random):
    """bool [h, w] with ~n_mask patches covered by random rectangles"""
    mask = torch.zeros(h, w, dtype=torch.bool)
    max_aspect = 1 / min_aspect
    count, fails = 0, 0
    while count < n_mask and fails < 20:
        left = n_mask - count
        area = rng.uniform(min_patches, max(min_patches, left))
        ar = math.exp(rng.uniform(math.log(min_aspect), math.log(max_aspect)))
        bh, bw = int(round(math.sqrt(area * ar))), int(round(math.sqrt(area / ar)))
        if bh < 1 or bw < 1 or bh > h or bw > w:
            fails += 1
            continue
        top, lft = rng.randint(0, h - bh), rng.randint(0, w - bw)
        block = mask[top:top + bh, lft:lft + bw]
        new = int((~block).sum())
        if 0 < new <= left + min_patches:
            block[:] = True
            count += new
        else:
            fails += 1
    return mask


def batch_masks(n_crops, h, w, ratio=(0.1, 0.5), prob=0.5, rng=random):
    """DINOv2 scheme: a fraction `prob` of the crops gets a mask whose ratio is spread over `ratio` (stratified), the
    rest none. -> bool [n_crops, h * w]"""
    n_masked = int(round(n_crops * prob))
    lo, hi = ratio
    edges = [lo + (hi - lo) * i / max(n_masked, 1) for i in range(n_masked + 1)]
    out = [block_mask(h, w, int(h * w * rng.uniform(edges[i], edges[i + 1])), rng=rng).flatten()
           for i in range(n_masked)]
    out += [torch.zeros(h * w, dtype=torch.bool)] * (n_crops - n_masked)
    rng.shuffle(out)
    return torch.stack(out)
