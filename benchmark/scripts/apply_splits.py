"""Set the exact split / fold assignment of the paper on rebuilt task folders.

  python benchmark/scripts/apply_splits.py [--root data/downstream] [--tasks t1 t2]

For every benchmark/splits/<task>.csv: reads <root>/<task>/labels.csv (written by build_downstream_<task>.py or
build_roboflow_coco.py), keeps only the images listed in the split file (matched by `file`, checked by `md5`), and
overwrites the columns split, fold (and split_country, grp where given) with the published values; grouping
columns of the split file that the builder does not write (e.g. the pseudonymous OSSN patient id) are added. Images missing
from the rebuilt folder are listed; the task is then not identical to the paper. The labels.csv written by the
builder is kept as labels_built.csv.
"""
import argparse
import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SPLITS = HERE.parent / "splits"
SET_COLS = ["split", "fold", "split_country", "grp"]


def apply(task, root):
    sp = pd.read_csv(SPLITS / f"{task}.csv", dtype=str)
    d = root / task
    lab_p = d / "labels.csv"
    if not lab_p.exists():
        return f"{task}: no {lab_p} (build it first)"
    built_p = d / "labels_built.csv"
    lab = pd.read_csv(built_p if built_p.exists() else lab_p, dtype=str, keep_default_na=False)
    if not built_p.exists():
        lab.to_csv(built_p, index=False)
    keep = sp.set_index("file")
    m = lab.file.isin(keep.index)
    out = lab[m].copy()
    bad_md5 = int((out.md5 != out.file.map(keep.md5)).sum()) if "md5" in out else 0
    for c in keep.columns:  # split / fold etc. from the paper; grouping columns the builder does not write are added
        if c in SET_COLS or c not in out:
            out[c] = out.file.map(keep[c])
    missing = sorted(set(keep.index) - set(out.file))
    out.to_csv(lab_p, index=False)
    msg = f"{task}: {len(out)}/{len(sp)} images, {int((~m).sum())} built images not in the paper's set removed"
    if bad_md5:
        msg += f", {bad_md5} md5 mismatches (different file contents)"
    if missing:
        msg += f", {len(missing)} MISSING (e.g. {missing[:3]})"
    return msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(os.environ.get("OSD_BENCH_ROOT", "data")) / "downstream"))
    ap.add_argument("--tasks", nargs="*", default=None)
    a = ap.parse_args()
    for t in a.tasks or sorted(p.stem for p in SPLITS.glob("*.csv")):
        print(apply(t, Path(a.root)))


if __name__ == "__main__":
    main()