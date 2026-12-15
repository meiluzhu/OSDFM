"""Downstream tasks of the OSD release (labels.csv per task folder; task specs in configs/tasks.yaml).

kinds: cls (single label), multilabel, reg, seg.
seg targets:
  index  : one index-mask column, classes 0..C-1                        -> LongTensor [H, W], 255 = ignore
  binary : several 0/1 masks (columns, or masks_<c>/<stem>.png dirs);   -> uint8 [C, H, W], 255 = ignore
           a missing mask = channel not annotated for that image (ignored, not "absent")
  coco   : COCO polygons (annotations_all.json), rasterised to an index mask by category
All images are letterboxed to the task size (padding = ignore in the target).
"""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw, ImageOps
from torch.utils.data import Dataset

from .augment import colour_jitter

IGNORE = 255


# ---------------------------------------------------------------- io
def load_rgb(path):
    """RGB uint8 PIL image, EXIF orientation applied, 16-bit / float images rescaled (1st-99.9th percentile)"""
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.asarray(im, dtype=np.float32)
        lo, hi = np.percentile(a, [1, 99.9])
        a = np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        im = Image.fromarray(a)
    return im.convert("RGB")


def load_mask(path, size):
    """uint8 mask resized (nearest) to the image size if needed"""
    m = Image.open(path)
    if m.mode not in ("L", "P", "1"):
        m = m.convert("L")
    m = Image.fromarray(np.asarray(m).astype(np.uint8))
    if m.size != size:
        m = m.resize(size, Image.NEAREST)
    return m


# ---------------------------------------------------------------- task
class Task:
    def __init__(self, name, spec, roots):
        self.name, self.spec = name, spec
        self.dir = Path(roots[spec["root"]]) / spec.get("dir", name)
        self.kind = spec["kind"]
        df = pd.read_csv(self.dir / "labels.csv", low_memory=False)
        if spec.get("filter"):
            df = df.query(spec["filter"], engine="python")
        self.df = df.reset_index(drop=True)
        self.size = tuple(spec.get("size", (512, 672) if self.kind == "seg" else (384, 512)))
        self.split_col = spec.get("split_col", "split")
        self.external = list(spec.get("external", []))
        # bootstrap resampling unit: the coarsest grouping the release has (patient > eye > near-duplicate group);
        # <= 2 distinct values is laterality (OD / OS), not an id
        self.cluster_col = next((c for c in ("unit", "patient", "patient_id", "eye", "grp")
                                 if c in self.df.columns and self.df[c].nunique() > 2), None)
        if self.kind == "cls":
            t = spec["target"]
            self.df = self.df[self.df[t].notna()].reset_index(drop=True)
            self.classes = [_s(c) for c in (spec.get("classes") or sorted(self.df[t].unique(), key=_natural))]
            self.y = self.df[t].map(lambda v: self.classes.index(_s(v))).to_numpy()
        elif self.kind == "multilabel":
            t = spec["target"]
            cols = [c for c in self.df.columns if c.startswith(t[:-1])] if isinstance(t, str) and t.endswith("*") \
                else list(t)
            self.classes = cols
            self.y = self.df[cols].fillna(0).to_numpy(np.float32)
        elif self.kind == "reg":
            t = spec["target"]
            self.df = self.df[self.df[t].notna()].reset_index(drop=True)
            self.classes = [t]
            self.y = self.df[t].to_numpy(np.float32)
        elif self.kind == "seg":
            sg = spec["seg"]
            self.seg_type = sg["type"]
            if self.seg_type == "index":
                self.df = self.df[self.df[sg["column"]].notna()].reset_index(drop=True)
                self.classes = list(sg["classes"])
            elif self.seg_type == "coco":
                coco = json.loads((self.dir / sg.get("json", "annotations_all.json")).read_text(encoding="utf-8"))
                cats = sorted(coco["categories"], key=lambda c: c["id"])
                self.classes = ["background"] + [c["name"] for c in cats]
                cat_idx = {c["id"]: i + 1 for i, c in enumerate(cats)}
                fname = {im["id"]: im["file_name"] for im in coco["images"]}
                self.coco_size = {im["file_name"]: (im["width"], im["height"]) for im in coco["images"]}
                self.polys = {}
                for a in coco["annotations"]:
                    seg = a["segmentation"]
                    seg = json.loads(seg) if isinstance(seg, str) else seg
                    if isinstance(seg, dict):
                        raise ValueError("RLE segmentation not supported")
                    self.polys.setdefault(fname[a["image_id"]], []).append((cat_idx[a["category_id"]], seg))
            elif self.seg_type == "binary":
                if "columns" in sg:
                    self.channels = dict(sg["columns"])
                else:  # one dir per channel: masks_<c>/<stem>.png
                    dirs = sg.get("dirs") or sorted(p.name[6:] for p in self.dir.glob("masks_*") if p.is_dir())
                    self.channels = {c: f"masks_{c}/{{stem}}.png" for c in dirs}
                self.classes = list(self.channels)
            self.eval_classes = sg.get("eval", list(range(1, len(self.classes))) if self.seg_type != "binary"
                                       else list(range(len(self.classes))))
            self.y = np.zeros(len(self.df))
        self.num_out = len(self.classes)

    # ---------------------------------------------------------------- splits
    def eval_splits(self, extra=False):
        return eval_splits(self.spec, extra)

    def clusters(self):
        """bootstrap unit per row (row index itself when the task has no grouping column)"""
        if self.cluster_col is None:
            return np.arange(len(self.df)).astype(str)
        # missing ids -> own cluster; not astype(str): pandas >= 3 keeps NaN there instead of writing "nan"
        c = np.array(["" if pd.isna(v) else str(v).strip() for v in self.df[self.cluster_col]])
        return np.where(np.isin(c, ["nan", ""]), np.char.add("row", np.arange(len(c)).astype(str)), c)

    def splits(self, mode="official", val_offset=None):
        """-> pd.Series of train / val / test / <external values> / '' (unused) per row.
        mode: 'official' (the split column), 'fold:k' (test = fold k, val = fold k + offset), 'col:<name>'
        (another split column, e.g. split_country), 'group:<col>=<value>' (leave-one-group-out test, val = fold 1
        of the remaining rows)."""
        df = self.df
        if mode == "official":
            s = df[self.split_col].astype(str)
        elif mode.startswith("col:"):
            s = df[mode[4:]].astype(str)
        elif mode.startswith("fold:"):
            k = int(mode[5:])
            off = val_offset if val_offset is not None else self.spec.get("val_offset", 1)
            folds = pd.to_numeric(df["fold"], errors="coerce")
            K = int(folds.max()) + 1
            s = pd.Series(np.where(folds == k, "test", np.where(folds == (k + off) % K, "val",
                                                                np.where(folds >= 0, "train", ""))), index=df.index)
        elif mode.startswith("group:"):
            col, val = mode[6:].split("=", 1)
            folds = pd.to_numeric(df["fold"], errors="coerce")
            s = pd.Series(np.where(df[col].astype(str) == val, "test",
                                   np.where(folds == 1, "val", np.where(folds >= 0, "train", ""))), index=df.index)
        else:
            raise ValueError(mode)
        if self.external and mode != "official":
            ext = df[self.split_col].astype(str).isin(self.external)
            s = s.where(~ext, df[self.split_col].astype(str))
        return s.where(s.isin(["train", "val", "test"] + self.external), "")

    # ---------------------------------------------------------------- targets
    def image_path(self, i):
        return self.dir / self.df.file.iloc[i]

    def masks(self, i, size):
        """list of PIL 'L' masks (index: 1, binary: C, None = missing channel)"""
        row = self.df.iloc[i]
        sg = self.spec["seg"]
        if self.seg_type == "index":
            return [load_mask(self.dir / row[sg["column"]], size)]
        if self.seg_type == "coco":
            fw, fh = self.coco_size.get(row.file, size)
            m = Image.new("L", (fw, fh), 0)
            d = ImageDraw.Draw(m)
            for c, polys in self.polys.get(row.file, []):
                for p in polys:
                    if len(p) >= 6:
                        d.polygon([(p[j], p[j + 1]) for j in range(0, len(p) - 1, 2)], fill=c)
            return [m if m.size == size else m.resize(size, Image.NEAREST)]
        out = []
        stem = Path(row.file).stem
        for c, src in self.channels.items():
            if "{stem}" in src:
                p = self.dir / src.format(stem=stem)
            else:
                v = row.get(src)
                p = self.dir / v if isinstance(v, str) and v else None
            if p is not None and p.exists():
                out.append(Image.fromarray((np.asarray(load_mask(p, size)) > 0).astype(np.uint8)))
            else:
                out.append(None)
        return out


def _s(v):
    return str(int(v)) if isinstance(v, float) and float(v).is_integer() else str(v)


def _natural(v):
    try:
        return (0, float(v))
    except (TypeError, ValueError):
        return (1, str(v))


def eval_splits(spec, extra=False):
    """the splits a paper evaluation runs: the official one, or every CV fold (+ the task's extra analyses)"""
    k = int(spec.get("cv", 0))
    out = [f"fold:{i}" for i in range(k)] if k else ["official"]
    return out + (list(spec.get("extra_splits", [])) if extra else [])


def load_tasks(path):
    import yaml
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return d["roots"], d["tasks"]


def build_task(name, tasks_yaml, roots=None):
    r, specs = load_tasks(tasks_yaml)
    if roots:
        r.update(roots)
    if name not in specs:
        raise KeyError(f"unknown task {name}; known: {', '.join(specs)}")
    return Task(name, specs[name], r)


# ---------------------------------------------------------------- dataset
class TaskDataset(Dataset):
    def __init__(self, task: Task, rows, train=False, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                 scale=(0.8, 1.2), size=None):
        self.t, self.rows, self.train = task, np.asarray(rows), train
        self.size = tuple(size or task.size)
        self.mean, self.std = torch.tensor(mean).view(3, 1, 1), torch.tensor(std).view(3, 1, 1)
        self.fill = tuple(int(round(m * 255)) for m in mean)
        self.scale = scale

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        i = int(self.rows[k])
        img = load_rgb(self.t.image_path(i))
        masks = self.t.masks(i, img.size) if self.t.kind == "seg" else []
        img, masks = self.letterbox(img, masks)
        x = TF.pil_to_tensor(img).float() / 255
        if self.train:
            x = colour_jitter(x, 0.2, 0.2, 0.1, 0.0, random)
        x = (x - self.mean) / self.std
        return x, self.target(i, masks)

    def letterbox(self, img, masks):
        H, W = self.size
        w, h = img.size
        r = min(H / h, W / w) * (random.uniform(*self.scale) if self.train else 1.0)
        nw, nh = max(1, round(w * r)), max(1, round(h * r))
        if self.train:
            ox = random.randint(min(0, W - nw), max(0, W - nw))
            oy = random.randint(min(0, H - nh), max(0, H - nh))
        else:
            ox, oy = (W - nw) // 2, (H - nh) // 2
        flip = self.train and random.random() < 0.5
        canvas = Image.new("RGB", (W, H), self.fill)
        im = img.resize((nw, nh), Image.BICUBIC)
        canvas.paste(im.transpose(Image.FLIP_LEFT_RIGHT) if flip else im, (ox, oy))
        out = []
        for m in masks:
            if m is None:
                out.append(None)
                continue
            mc = Image.new("L", (W, H), IGNORE)
            mm = m.resize((nw, nh), Image.NEAREST)
            mc.paste(mm.transpose(Image.FLIP_LEFT_RIGHT) if flip else mm, (ox, oy))
            out.append(mc)
        return canvas, out

    def target(self, i, masks):
        t = self.t
        if t.kind == "cls":
            return torch.tensor(int(t.y[i]))
        if t.kind in ("multilabel", "reg"):
            return torch.as_tensor(t.y[i], dtype=torch.float32)
        H, W = self.size
        if t.seg_type in ("index", "coco"):
            return torch.from_numpy(np.array(masks[0], dtype=np.int64))  # copy: decoded masks can be read-only
        out = torch.full((len(masks), H, W), IGNORE, dtype=torch.uint8)
        for c, m in enumerate(masks):
            if m is not None:
                out[c] = torch.from_numpy(np.array(m, dtype=np.uint8))
        return out
