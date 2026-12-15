"""Eyes-defy-anemia conjunctiva benchmark -> OSD/downstream/eyes_defy_anemia/

Source: public/kaggle/extracted/eyes-defy-anemia/dataset anemia (Dimauro / Maglietta et al., IEEE DataPort
"Eyes-defy-anemia"; Kaggle re-upload). 218 patients (Italy 123, India 95), one smartphone photo each (Samsung S6 with
a macro / LED adapter), lab haemoglobin, sex, age, and hand-segmented palpebral / forniceal / both conjunctiva cut-outs.
  images/<Country>_<nnn>.jpg                 hardlinks to the originals (3984x2988 with EXIF orientation 6)
  masks_{palpebral,forniceal,forniceal_palpebral}/<Country>_<nnn>.png
                                             0/1 masks in display orientation at the source mask size (800x1067
                                             for all but one); align with ImageOps.exif_transpose(img).resize(mask.size)
  labels.csv   file, md5, patient, country, number, hgb, gender, age, anaemia, note, mask_* (empty when missing),
               mask_check (mean |mask RGB - image RGB| inside the mask, 0..255), grp, split_country, split, fold
Anaemia: WHO non-pregnant adult cut-offs, Hb < 12 g/dL (F) or < 13 g/dL (M). Italy #93 has no Hb (NaN, kept for
segmentation). Splits: split_country = Italy train/val (val 20% of Italy, stratified by anaemia, seed 0) and India
test; fold = 5 patient folds stratified by country x anaemia (fold 0 test, fold 1 val -> split).
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
import ds_common as dc  # noqa: E402

TASK = "eyes_defy_anemia"
SRC = dc.PUBLIC / "kaggle" / "extracted" / "eyes-defy-anemia" / "dataset anemia"
OUT = dc.DOWN / TASK
KINDS = {"forniceal_palpebral": r"_forniceal_pal(?:pe|ple)bral(\(1\))?$", "palpebral": r"_pa(?:pe|lpe|lple)bral(\(1\))?$",
         "forniceal": r"_forniceal(\(1\))?$"}


def mask01(p):
    im = Image.open(dc.lp(p))
    a = np.asarray(im.convert("RGBA"))
    if im.mode == "RGBA" and a[..., 3].min() < 255:
        m = a[..., 3] >= 128
    else:  # opaque cut-out on a flat background (black, or white for Italy 1-31): background = border colour
        rgb = a[..., :3].astype(np.int16)
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        bg = np.median(border, axis=0)
        m = np.abs(rgb - bg).max(-1) > 30
    return m, a[..., :3]


def main():
    for d in ["images"] + [f"masks_{k}" for k in KINDS]:
        (OUT / d).mkdir(parents=True, exist_ok=True)
    rows, anomalies = [], []
    for country in ["Italy", "India"]:
        x = pd.read_excel(SRC / country / f"{country}.xlsx")
        x = x.rename(columns={"Unnamed: 6": "flag"})
        for r in x.itertuples():
            n = int(r.Number)
            fd = SRC / country / str(n)
            files = sorted(fd.iterdir())
            jpg = [f for f in files if f.suffix.lower() == ".jpg"]
            assert len(jpg) == 1, fd
            name = f"{country}_{n:03d}"
            dc.link(jpg[0], OUT / "images" / f"{name}.jpg")
            img = ImageOps.exif_transpose(Image.open(dc.lp(jpg[0]))).convert("RGB")
            hgb = pd.to_numeric(str(r.Hgb).replace(",", "."), errors="coerce")
            row = {"file": f"images/{name}.jpg", "md5": dc.md5(jpg[0]), "patient": name, "country": country,
                   "number": n, "hgb": hgb, "gender": r.Gender, "age": r.Age,
                   "note": "; ".join(str(v).strip() for v in [r.Note, getattr(r, "flag", None)] if pd.notna(v)),
                   "orig_name": jpg[0].name}
            checks = []
            for k, pat in KINDS.items():
                c = [f for f in files if f.suffix.lower() == ".png" and re.search(pat, f.stem)
                     and not (k == "palpebral" and "forniceal" in f.stem)]
                row[f"mask_{k}"] = ""
                if not c:
                    continue
                if len(c) > 1:  # India/8: "<x>(1).png" next to "<x>.png"
                    same = len({dc.md5(f) for f in c}) == 1
                    anomalies.append(f"{name} {k}: {len(c)} files, identical={same}; using the one without (1)")
                    c = sorted(c, key=lambda f: "(1)" in f.stem)
                m, rgb = mask01(c[0])
                if m.mean() > 0.5:  # Italy 2 forniceal, Italy 15 palpebral: the file is not a cut-out
                    anomalies.append(f"{name} {k}: source file is not a cut-out (foreground {m.mean():.0%}), dropped")
                    continue
                ref =np.asarray(img.resize(m.shape[::-1], Image.BILINEAR), np.float32)
                checks.append(float(np.abs(ref[m] - rgb[m]).mean()) if m.any() else np.nan)
                Image.fromarray(m.astype(np.uint8)).save(OUT / f"masks_{k}" / f"{name}.png")
                row[f"mask_{k}"] = f"masks_{k}/{name}.png"
                row[f"{k}_frac"] = round(float(m.mean()), 4)
            row["mask_check"] = round(float(np.nanmax(checks)), 1) if checks else np.nan
            rows.append(row)
    lab = pd.DataFrame(rows)
    lab["anaemia"] = np.where(lab.hgb.isna(), np.nan,
                              ((lab.gender == "F") & (lab.hgb < 12)) | ((lab.gender == "M") & (lab.hgb < 13))).astype(float)
    strat = lab.country + "_" + lab.anaemia.map({1.0: "anaemic", 0.0: "normal"}).fillna("unknown")
    # one photo per patient; the near-dup rule only links different patients here (fixed device framing; 18 groups
    # checked visually, different eyes / sex / age / Hb), so folds are grouped by patient
    lab["grp"] = pd.factorize(lab.patient)[0]
    lab["fold"] = dc.group_folds(lab.grp, strat)
    lab["split"] = dc.split_from_folds(lab.fold)
    it = lab[lab.country == "Italy"]
    val = it.groupby(strat[it.index], group_keys=False).apply(lambda d: d.sample(frac=0.2, random_state=dc.SEED))
    lab["split_country"] = np.where(lab.country == "India", "test", "train")
    lab.loc[val.index, "split_country"] = "val"
    lab = lab.drop(columns=["orig_name"])
    lab.to_csv(OUT / "labels.csv", index=False)
    dc.write_eval(TASK, lab.md5)

    bad = lab[lab.mask_check > 40]
    summ = lab.assign(anaemia=lab.anaemia.map({1.0: "anaemic", 0.0: "normal"}).fillna("Hb n/a"))
    with open(OUT / "README.md", "w", encoding="utf-8") as fh:
        fh.write(f"# {TASK}\n\nEyes-defy-anemia (Dimauro, Maglietta et al.; IEEE DataPort, re-uploaded to Kaggle): "
                 f"{len(lab)} patients (Italy {sum(lab.country == 'Italy')}, India {sum(lab.country == 'India')}), "
                 "one everted lower-eyelid smartphone photo each, lab haemoglobin, sex and age.\n\n"
                 "Tasks: Hb regression (`hgb`, g/dL), anaemia classification (`anaemia`: WHO non-pregnant adult "
                 "cut-offs Hb < 12 g/dL for women, < 13 g/dL for men), palpebral / forniceal conjunctiva segmentation.\n\n"
                 "Images are the original JPEGs (3984x2988, EXIF orientation 6). Masks are 0/1 PNGs in display "
                 "orientation at the source mask size (800x1067 for all but one): use "
                 "`ImageOps.exif_transpose(img).resize(mask.size)` to align. The source masks are RGBA cut-outs "
                 "(alpha >= 128 = foreground; RGB cut-outs on black: any channel > 10). `mask_check` = mean |mask RGB "
                 "- image RGB| inside the mask after alignment (low = aligned).\n\n"
                 "Splits (one image per patient, so image = patient):\n- `split_country`: Italy train/val "
                 "(val = 20% of Italy, stratified by anaemia) -> India test (cross-population)\n"
                 "- `fold` / `split`: 5 patient folds stratified by country x anaemia; fold 0 test, fold 1 val\n\n"
                 "Notes: 6 Italian eyes (1, 35, 54, 58, 75, 109) have no forniceal mask (forniceal conjunctiva not "
                 "exposed); Italy #93 has no Hb (marked ELIMINATO in the source sheet), kept for segmentation only; "
                 "Italian Hb values with decimal commas were parsed. Several Roboflow conj_anemia / conjunctiva_seg units "
                 "re-upload these images; they must be dropped from pretraining. The near-duplicate rule links 18 groups "
                 "of different patients only (fixed device framing, checked visually), so `grp` = patient.\n"
                 + ("\nAnomalies:\n" + "\n".join(f"- {a}" for a in anomalies) + "\n" if anomalies else "")
                 + (f"\nMasks with mask_check > 40: {', '.join(bad.patient)} (India_002 checked visually: the alpha "
                   "masks are aligned, the RGB stored in its PNGs is a shifted crop)\n" if len(bad) else "")
                 + "\n## Patients per split_country\n\n" + counts_tab(summ, "split_country")
                 + "\n\n## Patients per fold split\n\n" + counts_tab(summ, "split") + "\n")
    print(summ.groupby(["country", "anaemia", "split_country"]).size().unstack(fill_value=0))
    print(summ.groupby(["country", "anaemia", "split"]).size().unstack(fill_value=0))
    print("anomalies", anomalies, "mask_check", lab.mask_check.describe().round(1).to_dict())
    print("mask_check>40", bad[["patient", "mask_check"]].values.tolist())
    print("missing masks", {k: (lab[f"mask_{k}"] == "").sum() for k in KINDS})


def counts_tab(d, col):
    return d.groupby(["country", "anaemia", col]).size().unstack(fill_value=0).to_markdown()


if __name__ == "__main__":
    main()
