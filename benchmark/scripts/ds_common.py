"""Shared helpers of the benchmark builders (build_downstream_<task>.py).

Folder layout under OSD_BENCH_ROOT (environment variable; default ./data):
  public/<dataset>/...   the original downloads, unpacked as described in benchmark/README.md
  downstream/<task>/     output: images/ (hard links to the originals, or copies), masks_<what>/, labels.csv, README.md
After building, run apply_splits.py to set the exact split / fold assignment of the paper (benchmark/splits/).
"""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile


ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
ROOT = Path(os.environ.get("OSD_BENCH_ROOT", "data"))
PUBLIC, DOWN = ROOT / "public", ROOT / "downstream"
SEED, K = 0, 5


def lp(p):
    """long-path form for Windows file APIs (unchanged elsewhere)"""
    s = str(Path(p).resolve())
    if os.name != "nt":
        return s
    return s if s.startswith("\\\\?\\") else "\\\\?\\" + s


def md5(p):
    with open(lp(p), "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def link(src, dst):
    """hardlink src -> dst (idempotent)"""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        try:
            os.link(lp(src), lp(dst))
        except OSError:  # other file system: copy instead
            import shutil
            shutil.copy2(lp(src), lp(dst))


def pid(text, salt):
    """stable pseudonymous id for an identifying string (e.g. a patient name): never write the string itself"""
    return hashlib.sha256((salt + "|" + text.strip().lower()).encode("utf-8")).hexdigest()[:10]


# 32x32 DCT pHash under the 8 dihedral transforms (as used for the near-duplicate groups)
_N = 32
_k = np.arange(_N)
DCT = np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / (2 * _N)) * np.sqrt(2 / _N)
DCT[0] /= np.sqrt(2)
BITS = (1 << np.arange(64, dtype=np.uint64)).astype(np.uint64)


def phash(g32):
    d = DCT @ g32 @ DCT.T
    low = d[:8, :8].flatten()
    return np.uint64(((low > np.median(low[1:])).astype(np.uint64) * BITS).sum())


def dihedral2d(a):
    return [a, np.rot90(a, 1), np.rot90(a, 2), np.rot90(a, 3),
            a[:, ::-1], np.rot90(a[:, ::-1], 1), np.rot90(a[:, ::-1], 2), np.rot90(a[:, ::-1], 3)]


POP8 = np.array([bin(i).count("1") for i in range(256)], np.int64)


def popcount64(x):
    x = x.astype(np.uint64)
    return sum(POP8[((x >> np.uint64(s)) & np.uint64(255)).astype(np.int64)] for s in range(0, 64, 8))


def dihedral(a):  # a: [N, H, W] (find_pairs.py, which needs torch and so cannot run under python -I)
    f = a[:, :, ::-1]
    return [a, np.rot90(a, 1, (1, 2)), np.rot90(a, 2, (1, 2)), np.rot90(a, 3, (1, 2)),
            f, np.rot90(f, 1, (1, 2)), np.rot90(f, 2, (1, 2)), np.rot90(f, 3, (1, 2))]


def _thumb(p):
    with Image.open(lp(p)) as im:
        im.draft("L", (256, 256))
        if max(im.size) > 2048:
            im = im.reduce(max(im.size) // 1024)
        return np.asarray(im.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float64)


def near_dup_groups(paths, rule="loose", max_size=None):
    """group id per path: connected components of the loose (or tight) near-duplicate rule of build_clusters.py
    (z-scored 16x16 grey cosine under 8 dihedral transforms + pHash Hamming).
    max_size: merge edges strongest first (sim - ham/64) and refuse a merge that would make a group larger than this;
    needed for sets with one fixed framing (e.g. SLID iris-centred photos chain hundreds of different eyes)."""
    g32 = np.stack([_thumb(p) for p in paths])
    n = len(g32)
    ph = np.array([[np.uint64(phash(np.ascontiguousarray(v))) for v in dihedral2d(x)] for x in g32]
                  ).reshape(n, 8)
    t16 = g32.reshape(n, 16, 2, 16, 2).mean(axis=(2, 4)).astype(np.float32)
    feats = []
    for v in dihedral(t16):
        x = np.ascontiguousarray(v).reshape(n, -1)
        x = x - x.mean(1, keepdims=True)
        feats.append(x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6))
    ea, eb, es = [], [], []
    for k, fk in enumerate(feats):
        for s in range(0, n, 2048):
            sim = feats[0][s:s + 2048] @ fk.T
            r, c = np.nonzero(sim >= 0.90)
            v = sim[r, c]
            r = r + s
            m = r != c
            r, c, v = r[m], c[m], v[m]
            ham = np.minimum(popcount64(ph[r, 0] ^ ph[c, k]), popcount64(ph[c, 0] ^ ph[r, k]))
            if rule == "tight":
                edge = ((v >= 0.98) & (ham <= 12)) | ((v >= 0.90) & (ham <= 8))
            else:
                edge = ((v >= 0.95) & (ham <= 16)) | ((v >= 0.90) & (ham <= 12))
            ea.append(r[edge])
            eb.append(c[edge])
            es.append(v[edge] - ham[edge] / 64)
    ea, eb, es = np.concatenate(ea), np.concatenate(eb), np.concatenate(es)
    parent, size = np.arange(n), np.ones(n, int)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for j in np.argsort(-es, kind="stable"):
        ra, rb = find(ea[j]), find(eb[j])
        if ra != rb and (max_size is None or size[ra] + size[rb] <= max_size):
            parent[max(ra, rb)] = min(ra, rb)
            size[min(ra, rb)] += size[max(ra, rb)]
    roots = np.array([find(i) for i in range(n)])
    return pd.factorize(roots)[0]


def group_folds(groups, strata=None, k=K, seed=SEED):
    """fold 0..k-1 per row; rows sharing a group share a fold; greedy balance of strata (largest groups first)"""
    groups = pd.Series(np.asarray(groups)).astype(str)
    strata = pd.Series(np.zeros(len(groups), int) if strata is None else np.asarray(strata)).astype(str)
    tab = pd.crosstab(groups, strata)
    rng = np.random.default_rng(seed)
    order = tab.index[np.lexsort((rng.random(len(tab)), -tab.sum(1).values))]
    load = np.zeros((k, tab.shape[1]))
    tot = np.maximum(tab.sum(0).values, 1)
    fold_of = {}
    for g in order:
        row = tab.loc[g].values
        # score only the strata this group adds to (scoring all strata starved a fold that once took a rare class)
        f = int(np.argmin(((load + row) / tot)[:, row > 0].max(1) + 1e-9 * load.sum(1)))
        fold_of[g] = f
        load[f] += row
    return groups.map(fold_of).values


def split_from_folds(fold, test_fold=0, val_fold=1):
    """default fixed split derived from the folds: fold 0 test, fold 1 val, rest train"""
    fold = np.asarray(fold)
    return np.where(fold == test_fold, "test", np.where(fold == val_fold, "val", "train"))


def write_eval(task, md5s):
    pd.DataFrame({"md5": sorted(set(md5s)), "task": task}).to_csv(DOWN / f"eval_md5_{task}.csv", index=False)


def counts_md(lab, by, col="split"):
    return lab.groupby([by, col]).size().unstack(fill_value=0).to_markdown()
