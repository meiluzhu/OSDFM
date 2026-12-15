"""Paired comparisons of one reference model against every other model, from the bootstrap replicates of summarize.py.

  python scripts/paired_tests.py --ref osdfm_B                        # after summarize.py (results/summary.csv, results/boot/)
  python scripts/paired_tests.py --ref dinov2 --protocols finetune frozen --out results/paired_dinov2

summarize.py draws the same cluster resamples for every model of a (task, analysis, eval set), so replicate i of two
models is computed on the same resampled patients / eyes: delta_i = ref_i - other_i is the paired bootstrap
distribution of the difference (sign flipped for lower-is-better metrics, so delta > 0 = the reference is better).
- p: two-sided, from the bootstrap standard error: z = delta / sd(delta_i), p = erfc(|z| / sqrt 2). The percentile
  p-value (p_perc = 2 * min(P(delta <= 0), P(delta >= 0)), +1 correction) is also written, but with 1000 replicates it
  cannot go below 0.002, which no Holm family of ~100 tests can pass, so Holm uses p;
- 95% CI of delta: percentiles of delta_i; the point delta comes from summary.csv;
- Holm correction within each family (default: one protocol = all tasks x all compared models of that protocol);
- a pair is tested only when both models were scored on the same rows (same n_images / n_clusters in summary.csv and
  the same number of replicates); otherwise it is reported as "unpaired" (e.g. a fold missing for one model).
Main analysis per task as in analysis/report_summary.py: all CV folds (`cv:` in tasks.yaml) or the official split.
Primary metric: AUROC (cls / multilabel), MAE (reg, lower is better), mDice (seg).
Writes <out>.csv (every pair) and <out>.md (one table per protocol: delta with stars, wins / ties / losses).
"""
import argparse
import math
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PRIMARY = {"cls": "auroc", "multilabel": "auroc", "reg": "mae", "seg": "mdice"}
LOWER_BETTER = {"mae"}
PROTO_ZH = {"finetune": "全量微调", "frozen": "冻结 backbone + 分割 decoder", "linear": "线性探针"}


def perc_pvalue(delta):
    n = len(delta)
    return min(1.0, 2 * min((delta <= 0).sum() + 1, (delta >= 0).sum() + 1) / (n + 1))


def holm(p):
    """Holm step-down adjusted p-values (NaN stays NaN)"""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    m, run = len(order), 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        out[j] = min(1.0, run)
    return out


def load_boot(boot_dir, key, model, metric):
    d = boot_dir / key
    f = d / f"{model}.npy"
    if not f.exists():
        return None
    names = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    return np.load(f)[names.index(metric)] if metric in names else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="reference model tag, e.g. osdfm_B")
    ap.add_argument("--others", nargs="*", default=None, help="default: every other model in summary.csv")
    ap.add_argument("--results", default="results")
    ap.add_argument("--summary", default=None, help="default <results>/summary.csv")
    ap.add_argument("--tasks-yaml", default="configs/tasks.yaml")
    ap.add_argument("--protocols", nargs="*", default=["finetune", "frozen", "linear"])
    ap.add_argument("--setting", default="full")
    ap.add_argument("--sets", default="test", choices=["test", "all"], help="all = external sets too")
    ap.add_argument("--family", default="protocol", choices=["protocol", "model"],
                    help="Holm family: one protocol (all tasks x models), or one protocol x compared model")
    ap.add_argument("--out", default=None, help="output prefix, default <results>/paired_<ref>")
    args = ap.parse_args()

    res = Path(args.results)
    boot_dir = res / "boot"
    d = pd.read_csv(args.summary or res / "summary.csv")
    specs = yaml.safe_load(open(args.tasks_yaml, encoding="utf-8"))["tasks"]
    main_an = {t: ("cv" if s.get("cv") else "official") for t, s in specs.items()}
    d = d[d.analysis.eq(d.task.map(main_an)) & d.protocol.isin(args.protocols) & (d.setting == args.setting)
          & d.metric.eq(d.kind.map(PRIMARY))]
    if args.sets == "test":
        d = d[d.set == "test"]
    if args.ref not in set(d.model):
        raise SystemExit(f"{args.ref} not in summary.csv for these protocols: {sorted(set(d.model))}")
    others = args.others or sorted(set(d.model) - {args.ref})

    rows = []
    for (proto, task, s), g in d.groupby(["protocol", "task", "set"], sort=True):
        g = g.set_index("model")
        if args.ref not in g.index:
            continue
        r = g.loc[args.ref]
        sign = -1.0 if r.metric in LOWER_BETTER else 1.0
        key = f"{proto}__{task}__{args.setting}__{r.analysis}__{s}"
        b_ref = load_boot(boot_dir, key, args.ref, r.metric)
        for m in others:
            if m not in g.index:
                continue
            o = g.loc[m]
            row = dict(protocol=proto, task=task, set=s, kind=r.kind, metric=r.metric, ref=args.ref, other=m,
                       ref_value=r.value, other_value=o.value, delta=sign * (r.value - o.value),
                       delta_lo=np.nan, delta_hi=np.nan, p=np.nan, p_perc=np.nan, n_boot=0, status="ok")
            b_o = load_boot(boot_dir, key, m, r.metric)
            if b_ref is None or b_o is None:
                row["status"] = "no_boot"
            elif (r.n_images, r.n_clusters) != (o.n_images, o.n_clusters) or len(b_ref) != len(b_o):
                row["status"] = "unpaired"
            else:
                delta = sign * (b_ref - b_o)
                delta = delta[np.isfinite(delta)]
                if len(delta) < 100:
                    row["status"] = "too_few_finite"
                else:
                    row.update(delta_lo=np.percentile(delta, 2.5), delta_hi=np.percentile(delta, 97.5),
                               p=math.erfc(abs(row["delta"]) / delta.std(ddof=1) / math.sqrt(2)) if delta.std() > 0
                               else 0.0, p_perc=perc_pvalue(delta), n_boot=len(delta))
            rows.append(row)
    if not rows:
        raise SystemExit("no pairs found")
    t = pd.DataFrame(rows)
    fam = ["protocol"] + (["other"] if args.family == "model" else [])
    t["p_holm"] = t.groupby(fam, group_keys=False)["p"].transform(holm)
    t["result"] = np.where(t.p_holm < 0.05, np.where(t.delta > 0, "better", "worse"),
                           np.where(t.p.notna(), "n.s.", t.status))

    out = Path(args.out or res / f"paired_{args.ref}")
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out.with_suffix(".csv"), index=False)

    lines = [f"# 配对检验：{args.ref} 对比其他模型\n",
             f"- 来源：summary.csv + results/boot/（配对 cluster bootstrap，setting = {args.setting}，"
             f"Holm 校正，family = {'每种评估方式' if args.family == 'protocol' else '每种评估方式 × 每个对比模型'}）。",
             "- 单元格 = Δ（参考模型 − 对比模型；MAE 已取反号，Δ > 0 表示参考模型更好）。"
             "`**` Holm p < 0.01，`*` Holm p < 0.05；`unpaired` = 两个模型的测试行不同，没有做检验。\n"]
    for proto in [p for p in args.protocols if p in set(t.protocol)]:
        x = t[t.protocol == proto]
        lines.append(f"## {PROTO_ZH.get(proto, proto)}（{proto}）\n")
        tab = {}
        for _, r in x.iterrows():
            name = r.task + ("" if r.set == "test" else f" [{r.set}]") + (" ↓" if r.metric in LOWER_BETTER else "")
            if r.status != "ok":
                c = r.status
            else:
                star = "**" if r.p_holm < 0.01 else "*" if r.p_holm < 0.05 else ""
                c = f"{r.delta:+.3f}{star}"
            tab.setdefault(name, {})[r.other] = c
        tab = pd.DataFrame(tab).T.reindex(columns=[m for m in others if m in set(x.other)]).fillna("—")
        lines.append("| 任务 | " + " | ".join(tab.columns) + " |")
        lines.append("|---" * (len(tab.columns) + 1) + "|")
        for i, r in tab.iterrows():
            lines.append(f"| {i} | " + " | ".join(r.values) + " |")
        cnt = x.groupby("other").result.value_counts().unstack(fill_value=0)
        lines.append("\n显著更好 / 无显著差异 / 显著更差（任务数）：\n")
        lines.append("| 对比模型 | 更好 | 无差异 | 更差 | 未检验 |")
        lines.append("|---|---|---|---|---|")
        for m in tab.columns:
            c = cnt.loc[m] if m in cnt.index else pd.Series(dtype=int)
            untested = int(sum(v for k, v in c.items() if k not in ("better", "n.s.", "worse")))
            lines.append(f"| {m} | {c.get('better', 0)} | {c.get('n.s.', 0)} | {c.get('worse', 0)} | {untested} |")
        lines.append("")
    out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(t.groupby(["protocol", "result"]).size().unstack(fill_value=0).to_string())
    print(f"-> {out.with_suffix('.csv')}, {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
