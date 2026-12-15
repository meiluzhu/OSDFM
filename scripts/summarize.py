"""Paper numbers from the saved per-row predictions: CV folds pooled, cluster-bootstrap 95% CIs.

  python scripts/summarize.py --roots public=/path private=/path [--boot 1000] [--models a b] [--tasks t1 t2]

Reads results/linear/preds/<model>/<task>__<split>.npz (eval_linear.py) and results/finetune/runs/*.json +
*_preds.npz (eval_finetune.py, finetune and frozen). Writes results/summary.csv (one row per protocol / model / task /
setting / analysis / eval set / metric) and results/boot/<protocol>__<task>__<setting>__<analysis>__<set>/<model>.npy
(bootstrap replicates of every metric, for paired model comparisons: the resamples are identical across models).

Pooling, per analysis (official split / cv = all folds / loo-<col> = leave-one-group-out / an extra split column):
- test: the test sets of all splits are concatenated, so every row is predicted once by a model that never saw it in
  training -> one metric per seed, then the mean over seeds;
- external sets (e.g. ZEH, CAMG) are predicted by every fold model: one metric per fold model and seed, averaged (no
  ensembling, so the number describes a single model);
- CI: percentile bootstrap over clusters (patient / eye / near-duplicate group: Task.cluster_col, else images); each
  replicate draws the clusters once and recomputes the averaged metric, so the CI covers the fold / seed averaging.
fold_mean / fold_sd: the metric of each fold's own test set (seed 0), for the usual "mean +- sd over folds".
"""
import argparse
import json
import sys
import warnings
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from osdfm.data.downstream import build_task, load_tasks  # noqa: E402
from osdfm.evaluation import seg_metrics, split_from_file, task_metrics  # noqa: E402
from osdfm.utils import cpu_count  # noqa: E402

# balanced accuracy on a small test set / resample: a predicted class absent from y_true is left out of the mean
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

KEEP = {"cls": ["auroc", "bacc", "f1", "acc"], "multilabel": ["auroc", "map", "f1"], "reg": ["mae", "pearson", "r2"],
        "seg": ["mdice", "miou", "mdice_agg"]}


def analysis_of(split):
    """fold:3 -> cv, official -> official, group:centre=Colour1 -> loo-centre, col:split_country -> split_country"""
    if split.startswith("fold:"):
        return "cv"
    if split.startswith("group:"):
        return "loo-" + split[6:].split("=")[0]
    if split.startswith("col:"):
        return split[4:]
    return split


# ---------------------------------------------------------------- collect members
def collect(results, models, tasks):
    """{(protocol, model, task, setting, analysis): {"splits": set, "members": {(split, seed, set): data}}}
    data = (rows, y, p) or {class: [n, 4] (row, inter, |gt|, |pred|)} for segmentation"""
    groups = defaultdict(lambda: {"splits": set(), "members": {}})
    for f in sorted((results / "linear" / "preds").glob("*/*.npz")):
        model = f.parent.name
        task, part = f.stem.split("__", 1)
        if (models and model not in models) or (tasks and task not in tasks):
            continue
        split = split_from_file(part)
        z = np.load(f)
        for k in z.files:
            if not k.endswith("__rows"):
                continue
            setting, seed, s, _ = k.split("__")
            g = groups[("linear", model, task, setting, analysis_of(split))]
            g["splits"].add(split)
            pre = k[:-len("__rows")]
            g["members"][(split, int(seed[1:]), s)] = (z[k], z[pre + "__y"], z[pre + "__p"])
    for f in sorted((results / "finetune" / "runs").glob("*.json")):
        pf = f.with_name(f.stem + "_preds.npz")
        if not pf.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        if (models and r["model"] not in models) or (tasks and r["task"] not in tasks):
            continue
        setting = f"frac{r['frac']:g}" if r.get("frac") else f"{r['shots']}shot" if r.get("shots") else "full"
        z = np.load(pf)
        seg = any("__seg__" in k for k in z.files)
        proto = r["mode"] + ("_linhead" if seg and r.get("head") == "linear" else "")  # seg with a linear head
        g = groups[(proto, r["model"], r["task"], setting, analysis_of(r["split"]))]
        g["splits"].add(r["split"])
        sets = {k.split("__")[0] for k in z.files}
        for s in sets:
            if f"{s}__rows" in z.files:
                data = (z[f"{s}__rows"], z[f"{s}__y"], z[f"{s}__p"])
            else:
                data = {k.split("__", 2)[2]: z[k] for k in z.files if k.startswith(f"{s}__seg__")}
            g["members"][(r["split"], int(r["seed"]), s)] = data
    return groups


def pool(datas):
    """concatenate several members' predictions (test sets of different folds)"""
    if isinstance(datas[0], dict):
        return {c: np.concatenate([d[c] for d in datas]) for c in datas[0]}
    return tuple(np.concatenate([d[i] for d in datas]) for i in range(3))


def metrics(kind, data, idx=None):
    """idx: per-item repeat counts (bootstrap) -- for seg a dict per class"""
    if kind == "seg":
        arrs = data if idx is None else {c: np.repeat(a, idx[c], 0) for c, a in data.items()}
        m = seg_metrics(arrs)
        return {k: m[k] for k in KEEP["seg"]} | {k: v for k, v in m.items() if k.startswith("dice_") and
                                                not k.startswith("dice_agg")}
    rows, y, p = data
    if idx is not None:
        y, p = np.repeat(y, idx, 0), np.repeat(p, idx, 0)
    m = task_metrics(kind, y, p)
    return {k: m[k] for k in KEEP[kind]}


def item_rows(data):
    return {c: a[:, 0] for c, a in data.items()} if isinstance(data, dict) else data[0]


# ---------------------------------------------------------------- one group
def summarize(job):
    key, g, kind, cv, clusters, n_boot, boot_dir = job
    proto, model, task, setting, analysis = key
    seeds = sorted({m[1] for m in g["members"]})
    sets = sorted({m[2] for m in g["members"]})
    out = []
    for s in sets:
        members = []  # one per (seed) for test, per (split, seed) for external sets
        if s == "test":
            for sd in seeds:
                ds = [d for (sp, se, ss), d in sorted(g["members"].items()) if se == sd and ss == s]
                members.append(pool(ds))
        else:
            members = [d for (sp, se, ss), d in sorted(g["members"].items()) if ss == s]
        point = [metrics(kind, d) for d in members]
        names = list(point[0])
        value = {k: float(np.nanmean([p[k] for p in point])) for k in names}
        fold_vals = defaultdict(list)
        if s == "test" and analysis == "cv":
            for (sp, se, ss), d in sorted(g["members"].items()):
                if ss == "test" and se == seeds[0]:
                    for k, v in metrics(kind, d).items():
                        fold_vals[k].append(v)
        # cluster bootstrap: the resample depends only on task / analysis / set -> paired across models / protocols
        all_rows = np.unique(np.concatenate([np.concatenate(list(r.values())) if isinstance(r, dict) else r
                                             for r in map(item_rows, members)]))
        uni = np.unique(clusters[all_rows])
        rng = np.random.default_rng(zlib.crc32(f"{task}|{analysis}|{s}".encode()))
        boot = defaultdict(list)
        for _ in range(n_boot):
            cnt = np.bincount(rng.choice(uni, len(uni)), minlength=clusters.max() + 1)
            vals = []
            for d in members:
                r = item_rows(d)
                idx = {c: cnt[clusters[rr]] for c, rr in r.items()} if isinstance(r, dict) else cnt[clusters[r]]
                vals.append(metrics(kind, d, idx))
            for k in names:
                boot[k].append(np.nanmean([v[k] for v in vals]))
        if n_boot and boot_dir:
            d = boot_dir / f"{proto}__{task}__{setting}__{analysis}__{s}"
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{model}.npy", np.array([boot[k] for k in names]))
            (d / "metrics.json").write_text(json.dumps(names), encoding="utf-8")
        n_items = len(all_rows)
        for k in names:
            b = np.array(boot[k], float)
            b = b[np.isfinite(b)]
            lo, hi = (np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan))
            fv = fold_vals.get(k, [])
            out.append(dict(protocol=proto, model=model, task=task, kind=kind, setting=setting, analysis=analysis,
                            set=s, metric=k, value=value[k], ci_lo=lo, ci_hi=hi, n_images=n_items,
                            n_clusters=len(uni), n_members=len(members), n_seeds=len(seeds),
                            n_splits=len(g["splits"]), splits_expected=cv if analysis == "cv" else None,
                            fold_mean=np.nanmean(fv) if fv else None, fold_sd=np.nanstd(fv, ddof=1)
                            if len(fv) > 1 else None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--tasks-yaml", default="configs/tasks.yaml")
    ap.add_argument("--roots", nargs="*", default=[])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--settings", nargs="*", default=None, help="only these settings (full, frac0.1, 5shot, ...)")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap replicates (0 = point estimates only)")
    ap.add_argument("--workers", type=int, default=0, help="0 = all CPUs")
    ap.add_argument("--out", default=None, help="default <results>/summary.csv")
    args = ap.parse_args()

    res = Path(args.results)
    roots = dict(r.split("=", 1) for r in args.roots)
    groups = collect(res, args.models, args.tasks)
    if args.settings:
        groups = {k: v for k, v in groups.items() if k[3] in args.settings}
    _, specs = load_tasks(args.tasks_yaml)
    tasks = {}
    for t in sorted({k[2] for k in groups}):
        task = build_task(t, args.tasks_yaml, roots)
        _, codes = np.unique(task.clusters(), return_inverse=True)
        tasks[t] = (task.kind, int(specs[t].get("cv", 0)), codes)
    jobs = [(k, g, *tasks[k[2]], args.boot, res / "boot") for k, g in sorted(groups.items())]
    print(f"{len(jobs)} groups, {args.boot} bootstrap replicates each")
    rows = []
    with Pool(args.workers or cpu_count()) as pool_:
        for i, out in enumerate(pool_.imap(summarize, jobs), 1):
            rows += out
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i} / {len(jobs)} groups", flush=True)
    df = pd.DataFrame(rows)
    out = Path(args.out or res / "summary.csv")
    df.to_csv(out, index=False)
    bad = df[(df.analysis == "cv") & (df.n_splits != df.splits_expected)].drop_duplicates(
        ["protocol", "model", "task", "setting"])
    for _, r in bad.iterrows():
        print(f"[incomplete] {r.protocol} {r.model} {r.task} {r.setting}: {r.n_splits}/{r.splits_expected} folds")
    print(f"-> {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
