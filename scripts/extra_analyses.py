"""Analyses beyond summary.csv, from the same saved per-row predictions and pooled the same way (scripts/summarize.py:
CV test folds concatenated per seed, metric averaged over seeds / fold models, cluster-bootstrap 95% CIs).

  python scripts/extra_analyses.py calib    --roots public=... private=... [--boot 1000] [--models a b]
  python scripts/extra_analyses.py subgroup --roots public=... private=...
  python scripts/extra_analyses.py clinical --roots public=... private=...

calib     cls / multilabel tasks, setting full, main analysis (cv or official): ECE (15 equal-width bins; top-label
          for cls, mean over labels for multilabel) and Brier score -> results/extra/calibration.csv
subgroup  the main metric of every protocol per sex / age band / country (SUBGROUPS below), levels with fewer than
          --min-clusters patients left out -> results/extra/subgroups.csv
clinical  inhouse_meibography: atrophy = 1 - gland area / eyelid area of the predicted masks (5-fold out-of-fold test
          predictions, mean over seeds), per patient mean over images, against the clinical scores of clinical.csv
          (Spearman; oGVHD+ vs - by Mann-Whitney and AUROC); the same from the ground-truth masks as the reference
          -> results/extra/clinical_meibography.csv (+ _patients.csv: per-patient values, private data, keep local)
"""
import argparse
import sys
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import KEEP, collect, item_rows, metrics, pool  # noqa: E402
from osdfm.data.downstream import build_task, load_tasks  # noqa: E402

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
PRIMARY = {"cls": "auroc", "multilabel": "auroc", "reg": "mae", "seg": "mdice"}

# task -> attributes; an attribute is a column of the task's labels (or of an extra per-image csv in the task folder)
SUBGROUPS = {
    "slp_vld": ["sex", "age"],  # test set = Bijie centre only (68 patients)
    "mcoa_opacity_cls": ["sex", "age"],
    "mcoa_opacity_seg": ["sex", "age"],
    "eyes_defy_anemia_cls": ["sex", "age", "country"],
    "eyes_defy_anemia_hgb": ["sex", "age", "country"],
    "eyes_defy_anemia_seg": ["sex", "age", "country"],
    "mgd1k_seg": ["sex"],  # CAMG external set: children 4-17 (no age bands), sex from camg_clinical.csv
}
EXTRA_CSV = {"mgd1k_seg": ("camg_clinical.csv", {"Gender": "sex", "Age": "age"})}
AGE_BINS, AGE_LABELS = [0, 40, 60, 200], ["<40", "40-59", ">=60"]


def main_analysis(spec):
    return "cv" if spec.get("cv") else "official"


def members_of(g, s):
    """as summarize.summarize: test = one pooled member per seed, external sets = one member per (fold model, seed)"""
    seeds = sorted({m[1] for m in g["members"]})
    if s == "test":
        return [pool([d for (sp, se, ss), d in sorted(g["members"].items()) if se == sd and ss == s]) for sd in seeds]
    return [d for (sp, se, ss), d in sorted(g["members"].items()) if ss == s]


def restrict(d, keep):
    """member data limited to the task rows with keep[row] True"""
    if isinstance(d, dict):
        return {c: a[keep[a[:, 0]]] for c, a in d.items()}
    rows, y, p = d
    k = keep[rows]
    return rows[k], y[k], p[k]


def weights_of(d, cnt, clusters):
    r = item_rows(d)
    return {c: cnt[clusters[rr]] for c, rr in r.items()} if isinstance(r, dict) else cnt[clusters[r]]


def estimate(members, fn, clusters, n_boot, key):
    """point = mean over members of fn(d, None); CI = cluster bootstrap of that mean (resample fixed by key)"""
    point = [fn(d, None) for d in members]
    names = list(point[0])
    value = {k: float(np.nanmean([p[k] for p in point])) for k in names}
    rows = np.unique(np.concatenate([np.concatenate(list(r.values())) if isinstance(r, dict) else r
                                     for r in map(item_rows, members)]))
    uni = np.unique(clusters[rows])
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    boot = {k: [] for k in names}
    for _ in range(n_boot):
        cnt = np.bincount(rng.choice(uni, len(uni)), minlength=clusters.max() + 1)
        vals = [fn(d, weights_of(d, cnt, clusters)) for d in members]
        for k in names:
            boot[k].append(np.nanmean([v[k] for v in vals]))
    ci = {}
    for k in names:
        b = np.array(boot[k], float)
        b = b[np.isfinite(b)]
        ci[k] = tuple(np.percentile(b, [2.5, 97.5])) if len(b) else (np.nan, np.nan)
    return value, ci, len(rows), len(uni)


# ---------------------------------------------------------------- calibration
def ece_binary(y, p, bins=15):
    """|mean(y) - mean(p)| per equal-width bin of p, weighted by the bin's share of rows"""
    b = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    gap = np.abs(np.bincount(b, y, bins) - np.bincount(b, p, bins))
    return float(gap.sum() / max(n.sum(), 1))


def calib_metrics(kind, data, w=None):
    rows, y, p = data
    if w is not None:
        y, p = np.repeat(y, w, 0), np.repeat(p, w, 0)
    p = np.asarray(p, float)
    if kind == "cls":
        conf, pred = p.max(1), p.argmax(1)
        onehot = np.eye(p.shape[1])[y.astype(int)]
        return {"ece": ece_binary((pred == y).astype(float), conf), "brier": float(((p - onehot) ** 2).sum(1).mean())}
    y = np.asarray(y, float)
    ok = [j for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    return {"ece": float(np.mean([ece_binary(y[:, j], p[:, j]) for j in ok])) if ok else float("nan"),
            "brier": float(((p - y) ** 2).mean())}


def run_calib(args, groups, specs, tasks):
    out = []
    for key, g in sorted(groups.items()):
        proto, model, task, setting, analysis = key
        kind, clusters = tasks[task]
        if kind not in ("cls", "multilabel") or setting != "full" or analysis != main_analysis(specs[task]):
            continue
        for s in sorted({m[2] for m in g["members"]}):
            members = members_of(g, s)
            value, ci, n, nc = estimate(members, lambda d, w: calib_metrics(kind, d, w), clusters, args.boot,
                                        f"calib|{task}|{analysis}|{s}")
            for k in value:
                out.append(dict(protocol=proto, model=model, task=task, kind=kind, analysis=analysis, set=s, metric=k,
                                value=value[k], ci_lo=ci[k][0], ci_hi=ci[k][1], n_images=n, n_clusters=nc))
        print(f"  calib {proto} {model} {task}", flush=True)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- subgroups
def attributes(task):
    """DataFrame (one row per task row) of the subgroup columns of the task, normalised"""
    df = task.df.copy()
    if task.name in EXTRA_CSV:
        f, ren = EXTRA_CSV[task.name]
        x = pd.read_csv(task.dir / f).rename(columns=ren)[["file", *ren.values()]]
        df = df.drop(columns=[c for c in ren.values() if c in df], errors="ignore").merge(x, on="file", how="left")
        assert len(df) == len(task.df)
    a = pd.DataFrame(index=df.index)
    for col in SUBGROUPS[task.name]:
        src = "gender" if col == "sex" and "sex" not in df and "gender" in df else col
        v = df[src]
        if col == "sex":
            v = v.astype(str).str.strip().str.upper().str[0].where(v.notna())
            v = v.where(v.isin(["M", "F"]))
        elif col == "age":
            v = pd.cut(pd.to_numeric(v, errors="coerce"), AGE_BINS, labels=AGE_LABELS, right=False).astype(object)
        a[col] = [x if isinstance(x, str) and x not in ("", "nan") else None for x in v.astype(object)]
    return a


def run_subgroup(args, groups, specs, tasks, roots):
    attr = {t: attributes(build_task(t, args.tasks_yaml, roots)) for t in SUBGROUPS if t in tasks}
    out = []
    for key, g in sorted(groups.items()):
        proto, model, task, setting, analysis = key
        if task not in attr or setting != "full" or analysis != main_analysis(specs[task]):
            continue
        kind, clusters = tasks[task]
        prim = PRIMARY[kind]
        for s in sorted({m[2] for m in g["members"]}):
            members = members_of(g, s)
            rows = np.unique(np.concatenate([np.concatenate(list(r.values())) if isinstance(r, dict) else r
                                             for r in map(item_rows, members)]))
            for col in attr[task]:
                lv = attr[task][col].to_numpy()
                for level in sorted({v for v in lv[rows] if isinstance(v, str)}):  # missing: None / NaN
                    keep = lv == level
                    if len(np.unique(clusters[rows[keep[rows]]])) < args.min_clusters:
                        continue
                    sub = [restrict(d, keep) for d in members]
                    value, ci, n, nc = estimate(sub, lambda d, w: {prim: metrics(kind, d, w)[prim]}, clusters,
                                                args.boot, f"sub|{task}|{analysis}|{s}|{col}|{level}")
                    out.append(dict(protocol=proto, model=model, task=task, kind=kind, analysis=analysis, set=s,
                                    attribute=col, level=level, metric=prim, value=value[prim], ci_lo=ci[prim][0],
                                    ci_hi=ci[prim][1], n_images=n, n_clusters=nc))
        print(f"  subgroup {proto} {model} {task}", flush=True)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- in-house meibography clinical
CLIN_TASK = "inhouse_meibography"
CLIN_SCORES = {"4 lids MGD atrophy % avg": "mgd_atrophy_4lid", "NIH severity(0,1,2)": "nih_severity",
               "ICC Average score": "icc_score", "OSDI score": "osdi"}
CLIN_DX = "NIH dx (1+,2-)"


def atrophy_rows(member, which):
    """{task row: 1 - gland / eyelid area} of one pooled member; which = 3 (prediction) or 2 (ground truth)"""
    g, e = member["gland"], member["eyelid"]
    ga = dict(zip(g[:, 0], g[:, which].astype(float)))
    out = {}
    for r, ea in zip(e[:, 0], e[:, which].astype(float)):
        if ea > 0 and r in ga:
            out[r] = float(np.clip(1 - ga[r] / ea, 0, 1))
    return out


def clinical_stats(pt, col, rng, n_boot):
    """pt: per-patient frame with column col (atrophy, 0-1) and the clinical columns"""
    res = []
    for src, name in CLIN_SCORES.items():
        x = pt[[col, src]].dropna()
        if len(x) < 10:
            continue
        rho = spearmanr(x[col], x[src]).statistic
        bs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(x), len(x))
            bs.append(spearmanr(x[col].to_numpy()[i], x[src].to_numpy()[i]).statistic)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        res.append(dict(target=name, stat="spearman", value=rho, ci_lo=lo, ci_hi=hi, n_patients=len(x),
                        p=spearmanr(x[col], x[src]).pvalue))
    x = pt[[col, CLIN_DX]].dropna()
    x = x[x[CLIN_DX].isin([1, 2])]
    pos, neg = x[col][x[CLIN_DX] == 1], x[col][x[CLIN_DX] == 2]
    if len(pos) >= 5 and len(neg) >= 5:
        y = (x[CLIN_DX] == 1).astype(int).to_numpy()
        auc = roc_auc_score(y, x[col])
        bs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(x), len(x))
            if 0 < y[i].sum() < len(i):
                bs.append(roc_auc_score(y[i], x[col].to_numpy()[i]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res.append(dict(target="ogvhd_nih", stat="auroc", value=auc, ci_lo=lo, ci_hi=hi, n_patients=len(x),
                        p=mannwhitneyu(pos, neg).pvalue, mean_pos=pos.mean(), mean_neg=neg.mean(),
                        n_pos=len(pos), n_neg=len(neg)))
    return res


def run_clinical(args, groups, roots):
    task = build_task(CLIN_TASK, args.tasks_yaml, roots)
    clin = pd.read_csv(task.dir / "clinical.csv", encoding="utf-8-sig")
    clin.columns = [c.strip() for c in clin.columns]
    clin = clin.rename(columns={"Study no.": "patient"})
    for c in [*CLIN_SCORES, CLIN_DX]:
        if c in clin:
            clin[c] = pd.to_numeric(clin[c], errors="coerce")
    patient = task.df.patient.to_numpy()
    out, per_pt, gt_done = [], [], False
    for key, g in sorted(groups.items()):
        proto, model, t, setting, analysis = key
        if t != CLIN_TASK or setting != "full" or analysis != "cv":
            continue
        members = members_of(g, "test")
        variants = [(f"{proto}:{model}", 3)] + ([("reference:ground_truth", 2)] if not gt_done else [])
        gt_done = True
        for name, which in variants:
            per_seed = [atrophy_rows(m, which) for m in members]
            r = pd.DataFrame(per_seed).T.mean(axis=1).rename("atrophy")  # mean over seeds, index = task row
            img = pd.DataFrame({"patient": patient[r.index.to_numpy()], "atrophy": r.to_numpy()})
            pt = img.groupby("patient").atrophy.agg(["mean", "size"]).rename(
                columns={"mean": "atrophy", "size": "n_images"}).reset_index().merge(clin, on="patient", how="left")
            pt["atrophy_pct"] = 100 * pt.atrophy
            rng = np.random.default_rng(0)
            for row in clinical_stats(pt, "atrophy_pct", rng, args.boot):
                out.append(dict(source=name, n_images=len(img), **row))
            per_pt.append(pt[["patient", "n_images", "atrophy_pct"]].assign(source=name))
        print(f"  clinical {proto} {model}", flush=True)
    # agreement of predicted with ground-truth atrophy, per patient
    pp = pd.concat(per_pt)
    ref = pp[pp.source == "reference:ground_truth"].set_index("patient").atrophy_pct
    for name, x in pp[pp.source != "reference:ground_truth"].groupby("source"):
        a = x.set_index("patient").atrophy_pct
        a, b = a.align(ref, join="inner")
        out.append(dict(source=name, n_images=None, target="gt_mask_atrophy", stat="spearman",
                        value=spearmanr(a, b).statistic, n_patients=len(a), mae_pct=float((a - b).abs().mean()),
                        bias_pct=float((a - b).mean())))
    clin_cols = [c for c in [*CLIN_SCORES, CLIN_DX] if c in clin]
    wide = pp.pivot(index="patient", columns="source", values="atrophy_pct").reset_index().merge(
        clin[["patient", *clin_cols]], on="patient", how="left")
    return pd.DataFrame(out), wide


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["calib", "subgroup", "clinical"])
    ap.add_argument("--results", default="results")
    ap.add_argument("--tasks-yaml", default="configs/tasks.yaml")
    ap.add_argument("--roots", nargs="*", default=[])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--min-clusters", type=int, default=20, help="subgroup: smallest level reported (patients)")
    args = ap.parse_args()

    res = Path(args.results)
    roots = dict(r.split("=", 1) for r in args.roots)
    _, specs = load_tasks(args.tasks_yaml)
    only = {"clinical": [CLIN_TASK], "subgroup": list(SUBGROUPS)}.get(args.what)
    groups = collect(res, args.models, only)
    tasks = {}
    for t in sorted({k[2] for k in groups}):
        task = build_task(t, args.tasks_yaml, roots)
        tasks[t] = (task.kind, np.unique(task.clusters(), return_inverse=True)[1])
    d = res / "extra"
    d.mkdir(parents=True, exist_ok=True)
    if args.what == "calib":
        df = run_calib(args, groups, specs, tasks)
        df.to_csv(d / "calibration.csv", index=False)
        print(f"-> {d / 'calibration.csv'} ({len(df)} rows)")
    elif args.what == "subgroup":
        df = run_subgroup(args, groups, specs, tasks, roots)
        df.to_csv(d / "subgroups.csv", index=False)
        print(f"-> {d / 'subgroups.csv'} ({len(df)} rows)")
    else:
        df, wide = run_clinical(args, groups, roots)
        df.to_csv(d / "clinical_meibography.csv", index=False)
        wide.to_csv(d / "clinical_meibography_patients.csv", index=False)
        print(f"-> {d / 'clinical_meibography.csv'} ({len(df)} rows), {d / 'clinical_meibography_patients.csv'} "
              "(per patient, private: keep local)")


if __name__ == "__main__":
    main()
