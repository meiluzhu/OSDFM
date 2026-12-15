"""Pretraining data: manifest -> modality / video ids -> sampling weights -> aspect buckets -> multi-crop batches.

Each batch comes from ONE aspect bucket (1:1 / 4:3 / 2:1) and ONE resolution of that bucket, the same on every
rank, so all crops of a batch can be stacked and the token count per step stays roughly constant.
"""
import math
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from .augment import Augment
from .masking import batch_masks
from ..utils import resolve_workers

# ---------------------------------------------------------------- modality (same rules as the dataset figures)
DOMAIN_MOD = {"fluorescein": "fluorescein", "mgd_video": "meibography", "nir_iris": "nir", "surgical": "surgery",
              "sclera_closeup": "closeup", "palpebral_conj": "closeup", "iris_closeup": "closeup"}
CLIP_MOD = {"slitlamp": "slitlamp", "external_eye": "external", "fluorescein": "fluorescein",
            "meibography": "meibography", "nir_iris": "nir", "surgery": "surgery"}
MODALITIES = sorted(set(DOMAIN_MOD.values()) | set(CLIP_MOD.values()) | {"other"})  # integer ids for grouped SK


def modality_of(domain, clip_top):
    """domain rule first; else the CLIP zero-shot class (approximate: used for sampling weights and for switching
    colour augmentations off, never as a label). CLIP 'meibography' outside literature figures = greyscale eye -> nir."""
    if domain in DOMAIN_MOD:
        return DOMAIN_MOD[domain]
    if clip_top == "meibography" and domain != "literature":
        return "nir"
    return CLIP_MOD.get(clip_top, "other")


# ---------------------------------------------------------------- video ids (port of _scripts/video_groups.py)
VIDEO_RULES = [
    (re.compile(r"(?:^|_)(case)_?(\d+)", re.I), lambda g: f"case{g[2]}"),
    (re.compile(r"^(video\d+)_frame", re.I), lambda g: g[1].lower()),
    (re.compile(r"^(\d+)frame_", re.I), lambda g: f"v{g[1]}"),
    (re.compile(r"^(\d+)_\d+$"), lambda g: f"v{g[1]}"),
    (re.compile(r"^(ARAS_ID[\d-]+_\d+)"), lambda g: g[1]),
]
VIDEO_FOLDER = re.compile(r"^((?:[lr]_)?video\d+)_frame_\d+$", re.I)


def _stem(path):
    p = Path(str(path).replace("\\", "/"))
    stem = re.split(r"_(?:jpg|png|jpeg)\.rf\.", p.name, flags=re.I)[0]
    return p, re.sub(r"\.(jpg|png|jpeg)$", "", stem, flags=re.I)


def video_of(path):
    """video id from the original file name; None if it cannot be parsed"""
    p, stem = _stem(path)
    f = VIDEO_FOLDER.match(stem)
    if f:
        return f"{p.parent.name}/{f[1].lower()}"
    for rx, fmt in VIDEO_RULES:
        g = rx.search(stem)
        if g:
            return fmt(g)
    return None


def frame_of(path):
    """frame number = last integer of the file stem (orders the frames of one video)"""
    nums = re.findall(r"\d+", _stem(path)[1])
    return int(nums[-1]) if nums else -1


# ---------------------------------------------------------------- manifest
def load_manifest(dc):
    """dc: data config. Reads manifest.csv (release) or manifest.parquet (local build)."""
    root = Path(dc.root)
    path = root / dc.get("manifest", "manifest.csv")
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, keep_default_na=False,
                                                                            low_memory=False)
    if "modality" not in df.columns:
        clip = df["modality_auto"] if "modality_auto" in df.columns else pd.Series([""] * len(df))
        df["modality"] = [modality_of(d, c) for d, c in zip(df.domain, clip)]
    sw = df["orig_w"] if "orig_w" in df.columns else df["w"]
    sh = df["orig_h"] if "orig_h" in df.columns else df["h"]
    df["short"] = np.minimum(pd.to_numeric(sw), pd.to_numeric(sh))
    n0 = len(df)
    if dc.get("min_short"):
        df = df[df.short >= dc.min_short]
    if dc.get("exclude_domains"):
        df = df[~df.domain.isin(dc.exclude_domains)]
    if dc.get("exclude_md5"):  # e.g. contamination ablation: csv with an md5 column
        drop = set(pd.read_csv(dc.exclude_md5).md5)
        df = df[~df.md5.isin(drop)]
    if dc.get("subset_frac", 1.0) < 1.0:  # data-scaling ablation: fixed random subset (same for every run)
        by, seed = dc.get("subset_by", "image"), dc.get("subset_seed", 0)
        if by == "image":
            df = df.sample(frac=dc.subset_frac, random_state=seed)
        else:  # whole groups (unit = source dataset) in random order, skipping any group that would overshoot the
            # target: about the same number of images as the image-level subset, from far fewer sources
            size = df.groupby(by).size()
            target, keep, n = dc.subset_frac * len(df), [], 0
            for g in np.random.default_rng(seed).permutation(np.sort(size.index.to_numpy())):
                if n + size[g] <= 1.01 * target:
                    keep.append(g)
                    n += size[g]
            df = df[df[by].isin(keep)]
            print(f"[data] subset by {by}: {len(keep)} / {len(size)} groups, {len(df)} images, "
                  f"{df.modality.nunique()} modalities")
    df = df.reset_index(drop=True)
    vid_domains = set(dc.get("video_domains", ["mgd_video", "surgical"]))
    is_vid = df.domain.isin(vid_domains)
    vids = [(video_of(p) if v else None) for p, v in zip(df.source_path, is_vid)]
    df["video"] = [(f"{u}::{v}" if v else (f"{u}::?" if iv else "")) for u, v, iv in zip(df.unit, vids, is_vid)]
    df["frame"] = [frame_of(p) if iv else -1 for p, iv in zip(df.source_path, is_vid)]
    print(f"[data] {path.name}: {n0} rows -> {len(df)} after filters | videos "
          f"{df.loc[df.video != '', 'video'].nunique()}")
    return df


def sample_weights(df, dc):
    """relevance weight x (group size)^-alpha x per-video frame cap"""
    rel = dc.get("relevance_weight", {"core": 1.0, "related": 0.6, "optional": 0.3})
    w = np.array(df.relevance.map(rel).fillna(1.0), float) if "relevance" in df.columns else np.ones(len(df))
    by, alpha = dc.get("balance_by", "modality"), dc.get("balance_alpha", 0.5)
    if by and by != "none" and alpha:
        n = df.groupby(by)[by].transform("size").to_numpy(float)
        w *= n ** -alpha
    cap = dc.get("video_cap", 32)
    if cap:
        nv = df.groupby("video").video.transform("size").to_numpy(float)
        w *= np.where(df.video.to_numpy() != "", np.minimum(1.0, cap / nv), 1.0)
    return w / w.sum()


# ---------------------------------------------------------------- aspect buckets
class Buckets:
    """cfg: list of {ratio: w/h, global: [[h, w], ...], local: [h, w] (multicrop only)}; an image goes to the bucket whose ratio is
    nearest in log space (portrait images -> the square bucket, the crop takes a square part)"""

    def __init__(self, cfg):
        self.ratios = np.array([b["ratio"] for b in cfg], float)
        self.globals = [[tuple(s) for s in b["global"]] for b in cfg]
        self.locals = [tuple(b.get("local", b["global"][0])) for b in cfg]

    def __len__(self):
        return len(self.ratios)

    def assign(self, w, h):
        ar = np.maximum(np.asarray(w, float) / np.asarray(h, float), 1.0)
        return np.abs(np.log(ar)[:, None] - np.log(self.ratios)[None]).argmin(1)

    def is_square(self, b):
        return abs(self.ratios[b] - 1.0) < 1e-3


class BucketBatchSampler(Sampler):
    """weighted sampling with replacement; per step: one bucket (prob. = its weight mass), one resolution, then
    batch_size x world images from that bucket. Identical stream on every rank (shared seed), each rank takes its
    slice. Yields lists of (index, bucket, scale)."""

    def __init__(self, bucket_ids, weights, buckets, batch_size, iters_per_epoch, rank=0, world=1, seed=0):
        self.b, self.bs, self.ipe = bucket_ids, batch_size, iters_per_epoch
        self.rank, self.world, self.seed, self.epoch = rank, world, seed, 0
        self.n_scales = [len(g) for g in buckets.globals]
        self.members, self.cum, mass = [], [], []
        for k in range(len(buckets)):
            idx = np.flatnonzero(bucket_ids == k)
            self.members.append(idx)
            c = np.cumsum(weights[idx])
            self.cum.append(c / c[-1] if len(c) else c)
            mass.append(weights[idx].sum())
        self.mass = np.array(mass) / np.sum(mass)

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return self.ipe

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        n = self.bs * self.world
        for _ in range(self.ipe):
            k = int(rng.choice(len(self.mass), p=self.mass))
            s = int(rng.integers(self.n_scales[k]))
            pick = self.members[k][np.searchsorted(self.cum[k], rng.random(n), side="right").clip(0, len(self.cum[k]) - 1)]
            mine = pick[self.rank * self.bs:(self.rank + 1) * self.bs]
            yield [(int(i), k, s) for i in mine]


# ---------------------------------------------------------------- datasets
class PretrainDataset(Dataset):
    """mode 'multicrop' (DINO / iBOT): 2 global + n_local local crops; with prob. `temporal_p` the second global crop
    is taken from a neighbouring frame (within `temporal_gap` frames in order) of the same video.
    mode 'single' (MAE): one crop at the batch's global size, flip only."""

    def __init__(self, df, dc, buckets, augment: Augment, mode="multicrop"):
        self.df, self.root, self.buckets, self.aug, self.mode = df, Path(dc.root), buckets, augment, mode
        self.files = df.file.tolist()
        self.mods = df.modality.tolist()
        self.n_local = dc.get("n_local", 8)
        self.temporal_p, self.gap = dc.get("temporal_p", 0.0), dc.get("temporal_gap", 4)
        self.neigh = {}
        if self.temporal_p > 0:
            v = df[(df.video != "") & ~df.video.str.endswith("::?")]
            for _, g in v.sort_values("frame").groupby("video"):
                idx = g.index.to_numpy()
                for j, i in enumerate(idx):
                    lo, hi = max(0, j - self.gap), min(len(idx), j + self.gap + 1)
                    nb = [int(idx[t]) for t in range(lo, hi) if t != j]
                    if nb:
                        self.neigh[int(i)] = nb
            print(f"[data] temporal positives available for {len(self.neigh)} frames")

    def __len__(self):
        return len(self.files)

    def load(self, i):
        with Image.open(self.root / self.files[i]) as im:
            return im.convert("RGB")

    def __getitem__(self, key):
        i, b, s = key
        img, mod, sq = self.load(i), self.mods[i], self.buckets.is_square(b)
        g_hw = self.buckets.globals[b][s]
        if self.mode == "single":
            return {"g": [self.aug(img, g_hw, "global1", mod, sq)]}
        img2 = img
        if self.temporal_p and i in self.neigh and random.random() < self.temporal_p:
            img2 = self.load(random.choice(self.neigh[i]))
        out = {"g": [self.aug(img, g_hw, "global1", mod, sq), self.aug(img2, g_hw, "global2", mod, sq)],
               "l": [self.aug(img, self.buckets.locals[b], "local", mod, sq) for _ in range(self.n_local)],
               "mod": MODALITIES.index(mod) if mod in MODALITIES else MODALITIES.index("other")}
        return out


class Collate:
    """-> globals [n_g * B, 3, H, W] (crop-major: all first crops, then all second crops), locals [n_l * B, ...],
    masks bool [n_g * B, N] for the student's global crops, mods long [B] (modality id per image)"""

    def __init__(self, patch=16, mask_ratio=(0.1, 0.5), mask_prob=0.5, masks=True):
        self.patch, self.ratio, self.prob, self.masks = patch, tuple(mask_ratio), mask_prob, masks

    def __call__(self, batch):
        n_g = len(batch[0]["g"])
        g = torch.stack([b["g"][c] for c in range(n_g) for b in batch])
        out = {"globals": g}
        if "l" in batch[0] and batch[0]["l"]:
            out["locals"] = torch.stack([b["l"][c] for c in range(len(batch[0]["l"])) for b in batch])
        if "mod" in batch[0]:
            out["mods"] = torch.tensor([b["mod"] for b in batch], dtype=torch.long)
        if self.masks:
            h, w = g.shape[2] // self.patch, g.shape[3] // self.patch
            out["masks"] = batch_masks(len(g), h, w, self.ratio, self.prob)
        return out


def build_pretrain_loader(cfg, rank=0, world=1, mode="multicrop", mean=None, std=None, patch=16):
    dc = cfg.data
    df = load_manifest(dc)
    buckets = Buckets(dc.buckets)
    bucket_ids = buckets.assign(df.w, df.h)
    w = sample_weights(df, dc)
    if rank == 0:
        mass = pd.Series(w).groupby(df.modality).sum().sort_values(ascending=False)
        print("[data] sampling share by modality: " + ", ".join(f"{k} {v:.3f}" for k, v in mass.items()))
        print("[data] images per bucket: " + str(np.bincount(bucket_ids, minlength=len(buckets)).tolist()))
    aug = Augment(dc.get("augment", "ophthalmic"), mean or (0.485, 0.456, 0.406), std or (0.229, 0.224, 0.225),
                  global_scale=dc.get("global_scale", (0.35, 1.0)), local_scale=dc.get("local_scale", (0.05, 0.35)),
                  aspect_jitter=dc.get("aspect_jitter", (0.8, 1.25)))
    ds = PretrainDataset(df, dc, buckets, aug, mode)
    gbs = cfg.train.batch_size * world
    ipe = cfg.train.get("iters_per_epoch") or max(1, len(df) // gbs)
    sampler = BucketBatchSampler(bucket_ids, w, buckets, cfg.train.batch_size, ipe, rank, world, cfg.get("seed", 0))
    collate = Collate(patch, dc.get("mask_ratio", (0.1, 0.5)), dc.get("mask_prob", 0.5), masks=(mode == "multicrop"))
    nw = resolve_workers(dc.get("num_workers", "auto"))
    if rank == 0:
        print(f"[data] {nw} loader workers per GPU process")
    loader = torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=nw, collate_fn=collate,
                                         pin_memory=torch.cuda.is_available(), persistent_workers=nw > 0,
                                         prefetch_factor=2 if nw > 0 else None)  # multicrop batches are large: limits RAM / shm
    return loader, sampler, ipe
