"""Frozen-feature evaluation (linear probe) for classification / multi-label / regression tasks.

Features = [CLS, mean patch token] of the frozen backbone at the task's letterbox size (no augmentation), standardised
with the statistics of all train-split images (also in the k-shot / fraction settings; labels unused). Logistic regression (ridge for regression); the regularisation strength is chosen on val, then the
model is scored on test (+ external sets). Optional k-shot and label-fraction settings over several seeds.
--split auto (default): the official split, or all CV folds of tasks with `cv:` in configs/tasks.yaml (--extra adds
their extra_splits). Features are extracted once per task; per-row predictions go to <out>/preds/<tag>/ for
scripts/summarize.py (folds pooled, bootstrap CIs).

  python eval_linear.py --tasks slide_epiphora infectious_keratitis --ckpt runs/stageA/teacher_ep100.pth \
      --model vit_base_patch16_dinov3.lvd1689m --tag osdfm_A --shots 1 5 10 --fracs 0.01 0.1 --seeds 5
Baselines: --baseline <name of configs/baselines.yaml> (e.g. dinov2, biomedclip, ospm), or --model <timm name> --pretrained.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge

from osdfm import jsonl
from osdfm.data.downstream import TaskDataset, build_task
from osdfm.evaluation import PRIMARY, extract, split_file, subsample, task_metrics
from osdfm.models.backbone import Backbone, baseline_args
from osdfm.utils import env_info, resolve_workers

C_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0]
A_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0, 1e4]


def fit_predict(kind, Xtr, ytr, Xev_list, c, n_cls):
    if kind == "reg":
        mu, sd = ytr.mean(), ytr.std() + 1e-8
        m = Ridge(alpha=c).fit(Xtr, (ytr - mu) / sd)
        return [m.predict(X) * sd + mu for X in Xev_list]
    if kind == "multilabel":
        outs = [np.zeros((len(X), ytr.shape[1])) for X in Xev_list]
        for j in range(ytr.shape[1]):
            if ytr[:, j].min() == ytr[:, j].max():  # no positive (or no negative) in train: predict the prior
                for o in outs:
                    o[:, j] = ytr[0, j]
                continue
            m = LogisticRegression(C=c, max_iter=2000).fit(Xtr, ytr[:, j])
            for o, X in zip(outs, Xev_list):
                o[:, j] = m.predict_proba(X)[:, 1]
        return outs
    m = LogisticRegression(C=c, max_iter=3000).fit(Xtr, ytr)
    outs = []
    for X in Xev_list:
        p = np.zeros((len(X), n_cls))
        p[:, m.classes_] = m.predict_proba(X)  # classes missing from a few-shot train set keep probability 0
        outs.append(p)
    return outs


def run(kind, X, y, sp, train_rows, names, eval_sets, norm_rows):
    """sweep C on val, refit on train, score val / test / externals. Standardisation statistics come from norm_rows =
    all train images of the split, labels unused: from the k-shot rows alone a feature's sd is ~0 wherever the few
    images happen to agree, and dividing by it turns those dimensions into noise (1-shot AUROC ~0.5)"""
    mu, sd = X[norm_rows].mean(0), X[norm_rows].std(0) + 1e-6
    Z = (X - mu) / sd
    val = np.flatnonzero(sp == "val")
    grid = A_GRID if kind == "reg" else C_GRID
    best, best_c, prim = -np.inf, grid[0], PRIMARY[kind]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for c in grid:
            (pv,) = fit_predict(kind, Z[train_rows], y[train_rows], [Z[val]], c, len(names))
            s = task_metrics(kind, y[val], pv)[prim]
            if np.isfinite(s) and s > best:
                best, best_c = s, c
        sets = {k: np.flatnonzero(sp == k) for k in eval_sets}
        sets = {k: v for k, v in sets.items() if len(v)}
        preds = fit_predict(kind, Z[train_rows], y[train_rows], [Z[v] for v in sets.values()], best_c,
                            len(names))
    res = {k: task_metrics(kind, y[v], p, names if kind == "multilabel" else None)
           for (k, v), p in zip(sets.items(), preds)}
    return best_c, res, {k: (v, y[v], p) for (k, v), p in zip(sets.items(), preds) if k != "val"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--tasks-yaml", default="configs/tasks.yaml")
    ap.add_argument("--roots", nargs="*", default=[], help="public=/path private=/path")
    ap.add_argument("--model", default="vit_base_patch16_dinov3.lvd1689m")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--pretrained", action="store_true", help="timm weights (baselines)")
    ap.add_argument("--baseline", default=None, help="name in configs/baselines.yaml (sets model / weights / mean)")
    ap.add_argument("--tag", default=None, help="name of this model in the results")
    ap.add_argument("--split", default="auto", help="auto | official | fold:k | col:<name> | group:<col>=<v>")
    ap.add_argument("--extra", action="store_true", help="with --split auto: also the tasks' extra_splits")
    ap.add_argument("--pool", default="cls+avg", choices=["cls", "avg", "cls+avg"])
    ap.add_argument("--shots", nargs="*", type=int, default=[])
    ap.add_argument("--fracs", nargs="*", type=float, default=[])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=-1, help="-1 = auto (allocated CPUs - 1, max 12)")
    ap.add_argument("--out", default="results/linear")
    ap.add_argument("--overwrite", action="store_true", help="re-run splits whose predictions already exist")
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
    out.mkdir(parents=True, exist_ok=True)
    env = env_info()

    for name in args.tasks:
        task = build_task(name, args.tasks_yaml, roots)
        if task.kind == "seg":
            print(f"[skip] {name}: segmentation -> eval_finetune.py --mode frozen")
            continue
        splits = task.eval_splits(args.extra) if args.split == "auto" else [args.split]
        pdir = out / "preds" / tag
        if not args.overwrite:  # resumable: a re-submitted job skips the splits it already finished
            splits = [s for s in splits if not (pdir / f"{name}__{split_file(s)}.npz").exists()]
            if not splits:
                print(f"[done] {name}: all splits already in {pdir}")
                continue
        sps = {s: task.splits(s).to_numpy() for s in splits}
        used = np.flatnonzero(np.any([sp != "" for sp in sps.values()], 0))
        ds = TaskDataset(task, used, train=False, mean=bb.mean, std=bb.std)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, num_workers=args.workers)
        F_used = extract(bb, dl, device, args.pool)
        X = np.zeros((len(task.df), F_used.shape[1]), np.float32)
        X[used] = F_used
        y = task.y
        evals = ["val", "test"] + task.external
        settings = [("full", None, None, 0)]
        settings += [(f"{k}shot", k, None, s) for k in args.shots if task.kind == "cls" for s in range(args.seeds)]
        settings += [(f"frac{f:g}", None, f, s) for f in args.fracs for s in range(args.seeds)]
        pdir.mkdir(parents=True, exist_ok=True)
        for split, sp in sps.items():
            train = np.flatnonzero(sp == "train")
            arr = {}  # <setting>__s<seed>__<set>__rows / __y / __p
            for setting, k, f, seed in settings:
                rows = subsample(train, y, task.kind, np.random.default_rng(seed), shots=k, frac=f)
                c, res, pr = run(task.kind, X, y, sp, rows, task.classes, evals, train)
                for s, (r, yy, pp) in pr.items():
                    key = f"{setting}__s{seed}__{s}"
                    arr[f"{key}__rows"], arr[f"{key}__y"], arr[f"{key}__p"] = r, yy, pp
                rec = {"task": name, "model": tag, "split": split, "setting": setting, "seed": seed,
                       "n_train": int(len(rows)), "reg": c, **{k2: v for k2, v in res.items()}, "env": env}
                jsonl.append(out / "results.jsonl", rec)  # per-process shard: parallel jobs
                prim = PRIMARY[task.kind]
                print(f"{name:24s} {split:8s} {setting:10s} seed {seed} n={len(rows):5d} C={c:g} | " + " ".join(
                    f"{s} {prim}={r[prim]:.4f}" for s, r in res.items() if s != "val"))
            np.savez_compressed(pdir / f"{name}__{split_file(split)}.npz", **arr)


if __name__ == "__main__":
    main()
