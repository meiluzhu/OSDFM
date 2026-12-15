"""Robustness to image degradation (linear probe): the probe is trained on clean features exactly as in eval_linear.py
(full labels, C chosen on clean val), then scored on test (+ external) images degraded at increasing severity.

Degradations act on the resized image content at the task's letterbox size (the padding stays the clean fill), so a
severity means the same number of input pixels for every task; noise is seeded per image, the white-balance shift is
warm for even and cool for odd rows (both directions, same severity):
  blur     Gaussian blur, sigma in px              noise    additive Gaussian noise, sd / 255
  jpeg     JPEG quality                            dark     brightness x factor
  bright   brightness x factor (clipped)           wb       R x (1 + a), B x (1 - a)  (or the reverse)
  lowres   downscale by a factor, bicubic back up
Every CV fold (or the official split) of the task is run; per-row predictions go to <out>/preds/<tag>/<task>.npz
(<split>__<set>__<degradation>__<level>__rows / __y / __p, level 0 = clean); pool the folds as summarize.py does to
summarise them.

  python eval_robust.py --tasks infectious_keratitis slid_lesion_cls --baseline dinov3
  python eval_robust.py --tasks infectious_keratitis --ckpt runs/stageB/teacher_ep020.pth --tag osdfm_B
"""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from eval_linear import fit_predict, run
from osdfm import jsonl
from osdfm.data.downstream import TaskDataset, build_task
from osdfm.evaluation import PRIMARY, extract, task_metrics
from osdfm.models.backbone import Backbone, baseline_args
from osdfm.utils import env_info, resolve_workers

LEVELS = {  # severity 1..5
    "blur": [1, 2, 3, 4, 6],
    "noise": [0.02, 0.05, 0.1, 0.15, 0.2],
    "jpeg": [60, 40, 20, 10, 5],
    "dark": [0.8, 0.65, 0.5, 0.35, 0.2],
    "bright": [1.25, 1.5, 1.75, 2.0, 2.5],
    "wb": [0.05, 0.1, 0.2, 0.3, 0.4],
    "lowres": [2, 3, 4, 6, 8],
}
CLS_TASKS = ["slide_epiphora", "slp_vld", "infectious_keratitis", "sustech_ulcer_cls", "mcoa_opacity_cls",
             "mgd1k_meiboscore", "catscreen_sample", "eyes_defy_anemia_cls", "eyes_defy_anemia_hgb", "slid_lesion_cls"]


def degrade(im, kind, v, seed):
    """PIL RGB -> PIL RGB"""
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(v))
    if kind == "jpeg":
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=int(v))
        return Image.open(buf).convert("RGB")
    if kind == "lowres":
        w, h = im.size
        small = im.resize((max(1, round(w / v)), max(1, round(h / v))), Image.BICUBIC)
        return small.resize((w, h), Image.BICUBIC)
    a = np.asarray(im, dtype=np.float32)
    if kind == "noise":
        a = a + np.random.default_rng(seed).normal(0, v * 255, a.shape)
    elif kind in ("dark", "bright"):
        a = a * v
    elif kind == "wb":
        s = 1 if seed % 2 == 0 else -1
        a = a * np.array([1 + s * v, 1.0, 1 - s * v], np.float32)
    else:
        raise ValueError(kind)
    return Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8))


class DegradedDataset(TaskDataset):
    """eval-mode TaskDataset whose image content is degraded after resizing, before padding"""

    def __init__(self, *a, kind=None, value=None, **kw):
        super().__init__(*a, train=False, **kw)
        self.kind, self.value = kind, value

    def __getitem__(self, k):
        self._i = int(self.rows[k])
        return super().__getitem__(k)

    def letterbox(self, img, masks):
        H, W = self.size
        w, h = img.size
        r = min(H / h, W / w)
        nw, nh = max(1, round(w * r)), max(1, round(h * r))
        im = img.resize((nw, nh), Image.BICUBIC)
        if self.kind:
            im = degrade(im, self.kind, self.value, self._i)
        canvas = Image.new("RGB", (W, H), self.fill)
        canvas.paste(im, ((W - nw) // 2, (H - nh) // 2))
        return canvas, masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=CLS_TASKS)
    ap.add_argument("--tasks-yaml", default="configs/tasks.yaml")
    ap.add_argument("--roots", nargs="*", default=[], help="public=/path private=/path")
    ap.add_argument("--model", default="vit_base_patch16_dinov3.lvd1689m")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--pretrained", action="store_true", help="timm weights (baselines)")
    ap.add_argument("--baseline", default=None, help="name in configs/baselines.yaml")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--degradations", nargs="+", default=list(LEVELS), choices=list(LEVELS))
    ap.add_argument("--pool", default="cls+avg", choices=["cls", "avg", "cls+avg"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=-1)
    ap.add_argument("--out", default="results/robust")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    args.workers = resolve_workers(args.workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roots = dict(r.split("=", 1) for r in args.roots)
    if args.baseline:
        bb = Backbone(**baseline_args(args.baseline)).to(device)
    else:
        bb = Backbone(args.model, pretrained=args.pretrained, ckpt=args.ckpt).to(device)
    tag = args.tag or args.baseline or (Path(args.ckpt).stem if args.ckpt else args.model)
    out = Path(args.out)
    pdir = out / "preds" / tag
    pdir.mkdir(parents=True, exist_ok=True)
    env = env_info()

    def feats(task, rows, kind=None, value=None):
        ds = DegradedDataset(task, rows, mean=bb.mean, std=bb.std, kind=kind, value=value)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, num_workers=args.workers)
        X = np.zeros((len(task.df), bb.embed_dim * (2 if args.pool == "cls+avg" else 1)), np.float32)
        X[rows] = extract(bb, dl, device, args.pool)
        return X

    for name in args.tasks:
        task = build_task(name, args.tasks_yaml, roots)
        if task.kind == "seg":
            print(f"[skip] {name}: segmentation")
            continue
        fnpz = pdir / f"{name}.npz"
        if fnpz.exists() and not args.overwrite:
            print(f"[done] {name}: {fnpz}")
            continue
        t0 = time.time()
        splits = task.eval_splits()
        sps = {s: task.splits(s).to_numpy() for s in splits}
        evals = ["test"] + task.external
        used = np.flatnonzero(np.any([sp != "" for sp in sps.values()], 0))
        ev_rows = np.flatnonzero(np.any([np.isin(sp, evals) for sp in sps.values()], 0))
        X0 = feats(task, used)
        Xd = {(k, l): feats(task, ev_rows, k, v) for k in args.degradations for l, v in enumerate(LEVELS[k], 1)}
        y, prim, arr = task.y, PRIMARY[task.kind], {}
        for split, sp in sps.items():
            train = np.flatnonzero(sp == "train")
            # clean probe (C on clean val); `run` refits on train and returns its predictions on the clean sets
            c, _, pr = run(task.kind, X0, y, sp, train, task.classes, ["val"] + evals, train)
            mu, sd = X0[train].mean(0), X0[train].std(0) + 1e-6
            sets = {s: np.flatnonzero(sp == s) for s in evals}
            sets = {s: r for s, r in sets.items() if len(r)}
            keys = [(k, l) for k in args.degradations for l in range(1, len(LEVELS[k]) + 1)]
            Xev = [(Xd[kl][r] - mu) / sd for kl in keys for r in sets.values()]
            P = iter(fit_predict(task.kind, (X0[train] - mu) / sd, y[train], Xev, c, len(task.classes)))
            res = {(s, "clean", 0): pr[s][2] for s in sets}
            for kl in keys:
                for s in sets:
                    res[(s, *kl)] = next(P)
            for (s, k, l), p in res.items():
                r = sets[s]
                arr[f"{split}__{s}__{k}__{l}__rows"], arr[f"{split}__{s}__{k}__{l}__y"] = r, y[r]
                arr[f"{split}__{s}__{k}__{l}__p"] = p
                m = task_metrics(task.kind, y[r], p)
                jsonl.append(out / "results.jsonl", {"task": name, "model": tag, "split": split, "set": s,
                                                     "degradation": k, "level": l,
                                                     "value": LEVELS[k][l - 1] if l else None, "reg": c, **m,
                                                     "env": env})
            line = " ".join(f"{k}{l}={task_metrics(task.kind, y[sets['test']], res[('test', k, l)])[prim]:.3f}"
                            for k, l in [("clean", 0)] + [(k, len(LEVELS[k])) for k in args.degradations]
                            if "test" in sets)
            print(f"{name:24s} {split:8s} C={c:g} | test {prim}: {line}")
        np.savez_compressed(fnpz, **arr)
        print(f"[time] {name}: {time.time() - t0:.0f}s ({len(used)} clean + {len(Xd)} x {len(ev_rows)} degraded)")


if __name__ == "__main__":
    main()
