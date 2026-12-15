"""CatScreen sample dataset (smartphone slit-lamp, 4032x3024) -> OSD/downstream/catscreen_sample/

Source: public/CatScreen_sample/extracted/Data2025-main (the Data2025-main sample release).
  images/<filename>   hardlinks to the original images (clean train/val/test + noisy)
  labels.csv          file, patient_id, split, eye, diagnosis, cataract_grade, cataract_type, illumination, image_quality, reflection
Split: the official Clean train/val/test (140/20/40, patient-disjoint). The 100 Noisy images are split "noisy_train"
(labels not verified), usable as extra training data. The 100 Unlabelled images are not used here.
fold: 5 patient-disjoint folds over the 200 Clean images, stratified by diagnosis (user 2026-10-26: the 40-image
official test set is too small, the paper uses 5-fold CV; the official split stays as a supplementary analysis).
Noisy images get no fold.
Also writes downstream/eval_md5_catscreen.csv (all Clean md5: every Clean image is a test image in some fold) for
flagging in the pretraining manifest (the whole CatScreen sample is held out of pretraining anyway).
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("OSD_BENCH_ROOT", "data"))
SRC = ROOT / "public" / "CatScreen_sample" / "extracted" / "Data2025-main"
OUT = ROOT / "downstream" / "catscreen_sample"
COLS = {"id": "patient_id", "eye_side": "eye", "diagnosis": "diagnosis", "cataract_grade": "cataract_grade",
        "catataract_type": "cataract_type", "slit_lamp_illumination_type": "illumination",
        "image_quality": "image_quality", "reflection": "reflection"}


def folds(pt, rng, k=5):
    """pt: DataFrame [patient, label, n] -> dict patient -> fold 0..k-1 (per label, largest first, to the lightest fold)"""
    out = {}
    for _, g in pt.groupby("label"):
        g = g.sample(frac=1, random_state=int(rng.integers(1e9))).sort_values("n", ascending=False, kind="stable")
        cur = [0] * k
        for p, n in zip(g.patient, g.n):
            i = min(range(k), key=lambda j: (cur[j], j))
            out[p] = i
            cur[i] += n
    return out


def main():
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    parts = [pd.read_excel(SRC / "Clean" / f"{s}.xlsx").assign(split=s, src=SRC / "Clean" / "Clean images")
             for s in ["train", "val", "test"]]
    parts.append(pd.read_excel(SRC / "Noisy" / "noisy_labels.xlsx").assign(split="noisy_train", src=SRC / "Noisy" / "Noisy images"))
    d = pd.concat(parts, ignore_index=True)
    d["md5"] = [hashlib.md5(open(s / f, "rb").read()).hexdigest() for s, f in zip(d.src, d.filename)]
    for s, f in zip(d.src, d.filename):
        dst = OUT / "images" / f
        if not dst.exists():
            os.link(s / f, dst)
    lab = d.rename(columns=COLS).assign(file="images/" + d.filename)
    clean = lab[lab.split != "noisy_train"]
    pt = clean.groupby("patient_id").agg(label=("diagnosis", lambda s: s.mode()[0]), n=("file", "size")).reset_index()
    fmap = folds(pt.rename(columns={"patient_id": "patient"}), np.random.default_rng(0))
    lab["fold"] = lab.patient_id.where(lab.split != "noisy_train").map(fmap).astype("Int64")
    lab = lab[["file", "split", "fold", "md5", *COLS.values()]]
    lab.to_csv(OUT / "labels.csv", index=False)
    pd.DataFrame({"md5": sorted(set(clean.md5)), "task": "catscreen_sample"}).to_csv(
        ROOT / "downstream" / "eval_md5_catscreen.csv", index=False)
    summary = {c: lab.groupby([c, "split"]).size().unstack(fill_value=0) for c in ["diagnosis", "cataract_grade", "illumination"]}
    summary["diagnosis by fold"] = lab[lab.fold.notna()].groupby(["diagnosis", "fold"]).size().unstack(fill_value=0)
    with open(OUT / "README.md", "w", encoding="utf-8") as fh:
        fh.write("# catscreen_sample\n\nCatScreen sample dataset: smartphone-attached slit-lamp photos (4032x3024), "
                 "one row per image with patient id. Official Clean split train/val/test = 140/20/40 images "
                 "(129/19/37 patients, no patient in two splits). `noisy_train` = 100 images whose labels are marked noisy by the "
                 "providers; use only as extra training data. `fold` = 5 patient-disjoint folds over the 200 Clean images, "
                 "stratified by diagnosis (no fold for noisy_train); the OSD paper evaluates on these folds because the "
                 "official 40-image test set is small, and reports the official split as a supplementary analysis.\n\n"
                 "Suggested tasks: diagnosis (Cataract / Normal / Other, Other = mostly pseudophakia), cataract grade "
                 "(mild / severe, cataract images only), illumination type (diffuse / direct focal / retro).\n\n"
                 "Licence: CatScreen sample release; check the CatScreen data terms before publishing results or sharing images.\n\n")
        for c, t in summary.items():
            fh.write(f"## {c}\n\n{t.to_markdown()}\n\n")
    for t in summary.values():
        print(t, "\n")


if __name__ == "__main__":
    main()
