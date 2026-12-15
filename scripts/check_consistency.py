"""Before making paper tables: were all compared runs done on the same GPU type / GPU count / software?
Reads runs/*/env.jsonl (pretraining) and results/{linear,finetune}/results.jsonl (evaluation, `env` field).

  python scripts/check_consistency.py [runs_dir] [results_dir]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from osdfm import jsonl  # noqa: E402

runs = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
results = Path(sys.argv[2] if len(sys.argv) > 2 else "results")


def sig(e, keys):
    return " | ".join(f"{k}={e.get(k)}" for k in keys)


print("== pretraining (one line per launch; resumed segments included)")
pre = defaultdict(set)
for f in sorted(runs.glob("*/env.jsonl")):
    for line in f.read_text(encoding="utf-8").splitlines():
        pre[sig(json.loads(line), ["gpu", "world", "batch_per_gpu", "accum", "torch", "timm"])].add(f.parent.name)
for s, names in pre.items():
    print(f"  {s}\n      {', '.join(sorted(names))}")
if len(pre) > 1:
    print("  [!] runs differ in machine / software: compare only runs that share a line")

for kind in ["linear", "finetune"]:
    recs, bad = jsonl.read(results / kind / "results.jsonl")
    if not recs:
        continue
    print(f"== {kind} evaluation")
    ev = defaultdict(lambda: defaultdict(int))
    for r in recs:
        ev[sig(r.get("env", {}), ["gpu", "torch", "timm"])][r["model"]] += 1
    for s, models in ev.items():
        print(f"  {s}\n      " + ", ".join(f"{m}({n})" for m, n in sorted(models.items())))
    if len(ev) > 1:
        print(f"  [!] {kind} results come from {len(ev)} setups (env=None: results written before env was logged)")
