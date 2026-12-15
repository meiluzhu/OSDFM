"""Development score from VALIDATION metrics only (no test / external numbers are read): for choosing among
pretraining variants (merge ratio, distillation weight, Stage B schedule ...) without touching the test sets.

  python scripts/dev_score.py --models osdfm_B osdfm_B_a025 osdfm_B_a050 osdfm_B_a075 dinov3 [--ref osdfm_B]
         [--protocols linear frozen finetune] [--setting full] [--out results/dev_<ref>]

Per run: the primary val metric (cls / multilabel AUROC, reg -MAE, seg mDice) - linear: the val score at the C
picked on val (results/linear/results.jsonl, last record of a run wins); finetune / frozen: val at the best epoch
(results/finetune/runs/*.json; slightly optimistic, the same for every model). Averaged over splits (folds) and
seeds per task, on the (task, split) pairs that every listed model has. Output: per-task table, mean rank per
protocol (1 = best), mean delta vs --ref, wins / losses vs --ref.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from osdfm import jsonl  # noqa: E402

def md(df):
    """markdown table without the tabulate dependency"""
    head = "| | " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * (len(df.columns) + 1)
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    return "\n".join([head, sep] + [f"| {i} | " + " | ".join(fmt(v) for v in r) + " |" for i, r in df.iterrows()])


def prim_of(metrics):
    """primary metric of a val dict whatever the task kind (higher = better)"""
    if "mdice" in metrics:
        return metrics["mdice"]
    if "auroc" in metrics:
        return metrics["auroc"]
    if "neg_mae" in metrics:
        return metrics["neg_mae"]
    if "mae" in metrics:
        return -metrics["mae"]
    return np.nan


def collect(results, models, setting):
    """{(protocol, model, task, split, seed): val primary}"""
    vals = {}
    lj = results / "linear" / "results.jsonl"
    if lj.exists() or (lj.parent / "results.d").is_dir():
        recs, bad = jsonl.read(lj)
        for r in recs:
            if r.get("model") in models and r.get("setting") == setting and "val" in r:
                vals[("linear", r["model"], r["task"], r["split"], r["seed"])] = prim_of(r["val"])
        if bad:
            print(f"warning: {bad} unreadable line(s) in {lj} skipped (records of parallel jobs interleaved before"
                  " 11-09; the affected linear runs may be missing)")
    for f in sorted((results / "finetune" / "runs").glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r["model"] not in models or "val" not in r:
            continue
        st = f"frac{r['frac']:g}" if r.get("frac") else f"{r['shots']}shot" if r.get("shots") else "full"
        if st != setting:
            continue
        seg = "mdice" in r["val"]
        proto = r["mode"] + ("_linhead" if seg and r.get("head") == "linear" else "")
        vals[(proto, r["model"], r["task"], r["split"], r["seed"])] = prim_of(r["val"])
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--ref", default=None, help="default: the first model")
    ap.add_argument("--protocols", nargs="+", default=["linear", "frozen", "finetune"])
    ap.add_argument("--setting", default="full")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None, help="prefix of the .csv / .md outputs (default results/dev_<ref>)")
    args = ap.parse_args()
    ref = args.ref or args.models[0]
    results = Path(args.results)
    vals = collect(results, set(args.models), args.setting)
    out = Path(args.out or results / f"dev_{ref}")
    lines, rows = [f"# Dev score (val only, setting {args.setting}, ref {ref})", ""], []
    for proto in args.protocols:
        # per (task, split): mean over seeds; keep the (task, split) pairs every model has
        per = defaultdict(dict)
        acc = defaultdict(list)
        for (p, m, t, sp, sd), v in vals.items():
            if p == proto and np.isfinite(v):
                acc[(t, sp, m)].append(v)
        for (t, sp, m), vs in acc.items():
            per[(t, sp)][m] = float(np.mean(vs))
        common = {k: d for k, d in per.items() if all(m in d for m in args.models)}
        if not common:
            lines += [f"## {proto}: no task has val results for every model", ""]
            continue
        dropped = sorted({t for (t, sp) in per} - {t for (t, sp) in common})
        task_v = defaultdict(lambda: defaultdict(list))
        for (t, sp), d in common.items():
            for m, v in d.items():
                task_v[t][m].append(v)
        tab = pd.DataFrame({t: {m: float(np.mean(v)) for m, v in d.items()} for t, d in task_v.items()}).T
        tab = tab[args.models].sort_index()
        ranks = tab.rank(axis=1, ascending=False, method="average")
        delta = tab.sub(tab[ref], axis=0)
        summ = pd.DataFrame({"mean_rank": ranks.mean(), "mean_val": tab.mean(),
                             "mean_delta_vs_ref": delta.mean(),
                             "wins_vs_ref": (delta > 0).sum(), "losses_vs_ref": (delta < 0).sum()})
        summ = summ.sort_values("mean_rank")
        for m, r in summ.iterrows():
            rows.append({"protocol": proto, "model": m, "n_tasks": len(tab), **r.to_dict()})
        for t, r in tab.iterrows():
            for m, v in r.items():
                rows.append({"protocol": proto, "model": m, "task": t, "val": v, "rank": ranks.loc[t, m]})
        lines += [f"## {proto} ({len(tab)} tasks)", "", md(summ), "",
                  md(tab), ""]
        if dropped:
            lines += [f"not in every model (left out): {', '.join(dropped)}", ""]
    pd.DataFrame(rows).to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("saved", out.with_suffix(".csv"), out.with_suffix(".md"))


if __name__ == "__main__":
    main()
