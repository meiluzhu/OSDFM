"""SDCTrans microbial keratitis biomarker segmentation -> OSD/downstream/sdctrans_mk/

Source: public/SDCTrans (Duke; code github.com/Zyun-Y/SDCTrans, "Self-knowledge distillation-empowered directional
connectivity transformer for microbial keratitis biomarkers segmentation on slit-lamp photography", MedIA; data on
Duke Box, licence not stated). Three slit-lamp light settings, one folder per patient:
  extracted/White_light/<pat>/{img/<name>.jpg, gt/<name>/<biomarker>.png}           W  (diffuse white light)
  extracted_blue_scs/Blue_light/<pat>/...                                          B  (cobalt blue, fluorescein)
  extracted_blue_scs/Scs/<pat>/...                                                 ScS (slit beam)
<name> = <pat>_<OD|OS>_D<days since first visit>_<W|B|ScS><magnification><a|b|c..>; <pat> prefix A_ / D_ / DA_ / M_ = cohort
(number ranges 2001-2137 / 5001-5011 / 6001-6251 / 1003-1050), used as the site stratum.
Masks are 1-bit, L or RGB PNGs at image resolution; numbered / misspelt reflex instances ("reflex3", "refex2",
"Reflex 1" ...) are merged into reflex_overall, which the official code uses.

  images/<name>.jpg                  hardlinks
  masks_<biomarker>/<name>.png       0/1 uint8 at full resolution, written for every image of a light that has the
                                     biomarker in CLASSES (all zeros when the annotator drew none)
  labels.csv                         one row per image: file, md5, patient, site, eye, day, light, mag, labels,
                                     other_masks, fold, split, grp, n_* (0/1 drawn), frac_* (mask area fraction)
Classes per light = label_ls of the official train.py plus limbus (the official code crops to the limbus).
Split: the official code does 4-fold patient CV over an unsorted glob, which cannot be reproduced; here 5 patient
folds balanced by cohort prefix (ds_common.group_folds), all lights / visits of a patient in one fold; default split fold 0
test, fold 1 val.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from ds_common import DOWN, PUBLIC, counts_md, group_folds, link, lp, md5, near_dup_groups, split_from_folds, write_eval  # noqa: E402

TASK = "sdctrans_mk"
SRC = PUBLIC / "SDCTrans"
OUT = DOWN / TASK
LIGHTS = {"W": SRC / "extracted" / "White_light", "B": SRC / "extracted_blue_scs" / "Blue_light",
          "ScS": SRC / "extracted_blue_scs" / "Scs"}
CLASSES = {
    "W": ["reflex_overall", "corneal_scar", "corneal_thinning", "pupil", "stromal_infiltrate",
          "surrounding_inflammation", "hypopyon", "limbus"],
    "B": ["reflex_overall", "fluoro_tear_film", "epithelial_defect", "pupil", "limbus"],
    "ScS": ["reflex_overall", "corneal_scar", "pupil", "stromal_infiltrate", "limbus"],
}
NAME = re.compile(r"^(?P<pat>(?:A|D|DA|M)_\d+)_(?P<eye>O[DS])_D(?P<day>\d+)_(?P<light>W|B|ScS)(?P<mag>[\d.]+)(?P<rep>[a-z])$")


def canon(stem):
    s = stem.lower().strip()
    if s == "reflex_overall":
        return s
    if re.fullmatch(r"(\d+-)?(reflex|refex|relex|relflex)(es)?\s*(\d+|i+)?", s):
        return "reflex_overall"
    return {"pupi": "pupil"}.get(s, re.sub(r"\s+", "_", s))


def main():
    for light, cls in CLASSES.items():
        for c in cls:
            (OUT / f"masks_{c}").mkdir(parents=True, exist_ok=True)
    rows = []
    for light, root in LIGHTS.items():
        imgs = sorted(root.glob("*/img/*.jpg"))
        for k, p in enumerate(imgs):
            m = NAME.match(p.stem)
            assert m and m["light"] == light and m["pat"] == p.parent.parent.name, p
            with Image.open(lp(p)) as im:
                w, h = im.size
            union = {c: np.zeros((h, w), bool) for c in CLASSES[light]}
            drawn, other = set(), set()
            for mp in sorted((p.parent.parent / "gt" / p.stem).glob("*.png")):
                c = canon(mp.stem)
                if c not in union:
                    other.add(c)
                    continue
                with Image.open(lp(mp)) as mm:
                    assert mm.size == (w, h), (mp, mm.size, (w, h))
                    union[c] |= np.asarray(mm.convert("L")) > 0
                drawn.add(c)
            link(p, OUT / "images" / p.name)
            row = dict(file=f"images/{p.name}", src=p, patient=m["pat"], site=m["pat"].split("_")[0], eye=m["eye"],
                       day=int(m["day"]), light=light, mag=m["mag"], rep=m["rep"], width=w, height=h,
                       labels=";".join(c for c in CLASSES[light] if union[c].any()),
                       other_masks=";".join(sorted(other)))
            for c in CLASSES[light]:
                Image.fromarray(union[c].astype(np.uint8)).save(OUT / f"masks_{c}" / f"{p.stem}.png")
                row[f"n_{c}"] = int(c in drawn and union[c].any())
                row[f"frac_{c}"] = round(float(union[c].mean()), 6)
            rows.append(row)
            if k % 100 == 0:
                print(light, k, "/", len(imgs), flush=True)
    d = pd.DataFrame(rows)
    assert d.file.is_unique
    d["md5"] = [md5(p) for p in d.src]
    d["grp"] = near_dup_groups(list(d.src), rule="tight", max_size=12)
    d["cross_patient_dup"] = d.grp.map(d.groupby("grp").patient.nunique()) > 1
    d["fold"] = group_folds(d.patient, d.site)
    d["split"] = split_from_folds(d.fold)
    ncols = [c for c in d.columns if c.startswith(("n_", "frac_"))]
    cols = ["file", "md5", "patient", "site", "eye", "day", "light", "mag", "rep", "labels", "other_masks", "fold",
            "split", "grp", "cross_patient_dup", "width", "height"] + ncols
    d[cols].to_csv(OUT / "labels.csv", index=False)
    pres = []
    for light, cls in CLASSES.items():
        s = d[d.light == light]
        for c in cls:
            pres.append(dict(light=light, biomarker=c, images=int(s[f"n_{c}"].sum()),
                             **{sp: int(s[s.split == sp][f"n_{c}"].sum()) for sp in ("train", "val", "test")}))
    pres = pd.DataFrame(pres)
    pat = d.groupby("split").patient.nunique()
    n_xp = int(d.cross_patient_dup.sum())
    with open(OUT / "README.md", "w", encoding="utf-8") as fh:
        fh.write(
            f"# {TASK}\n\nSegmentation of microbial keratitis biomarkers on slit-lamp photos, SDCTrans dataset (Duke; "
            "code https://github.com/Zyun-Y/SDCTrans, MedIA paper \"Self-knowledge distillation-empowered directional "
            "connectivity transformer for microbial keratitis biomarkers segmentation on slit-lamp photography\"; "
            "data on Duke Box, licence not stated). "
            f"{d.patient.nunique()} patients in 4 cohorts by ID prefix (A_, D_, DA_, M_; `site`), up to three light settings per visit: "
            "W = diffuse white light, B = cobalt blue with fluorescein, ScS = slit beam. Patients have follow-up "
            "visits (`day` = days since the first visit) and several magnifications (`mag`).\n\n"
            "## Masks\n`masks_<biomarker>/<name>.png`: 0/1 uint8 at full image resolution, written for every image of a "
            "light whose class list has that biomarker (zeros when none was drawn; `n_<biomarker>` = 1 when drawn). "
            "Class lists per light = `label_ls` of the official train.py, plus `limbus` (the official code crops to "
            "the limbus before segmenting):\n\n"
            + "".join(f"- {k}: {', '.join(v)}\n" for k, v in CLASSES.items()) +
            "\nNumbered or misspelt reflex instance files (reflex1..29, refex, relex, 'Reflex 2' ...) are merged into "
            "`reflex_overall`. Rare masks outside the class lists (W hyphema; ScS hypopyon, surrounding inflammation, "
            "ulcer, epithelial defect) are only listed in `other_masks`.\n\n"
            "## Split\nThe official code runs 4-fold patient CV over an unsorted directory listing (not reproducible). "
            "Here: 5 patient folds balanced by cohort prefix (`site`); every image of a patient (all lights, visits, magnifications) is "
            f"in one fold. Default `split`: fold 0 test, fold 1 val, rest train. Patients per split: {pat.to_dict()}.\n\n"
            "## Caveats\n- Same group as SLIT-Net (`slitnet_mk`); SLIT-Net eyes are anonymised (V000..), so shared "
            "patients cannot be ruled out. No shared or near-duplicate images were found for the white-light part. "
            "Do not train on one and test on the other.\n"
            f"- Near-duplicate groups (`grp`, tight rule, size cap 12) spanning >1 patient: {n_xp} images "
            "(`cross_patient_dup`), almost all slit-beam. Checked by eye: different eyes with the same framing (dark "
            "frame, bright beam), which the grey-thumbnail rule cannot separate; no image is shared between patients "
            "(md5). The split is by patient, so `grp` does not affect it.\n"
            "- Several images of the same eye and visit (magnifications, repeats): report per-patient or per-image "
            "means consistently.\n- Images differ in size (5184x3456, 3648x2432, 2816x1880 ...).\n\n"
            "## Biomarker presence (images)\n\n")
        fh.write(pres.to_markdown(index=False) + "\n\n## Images per split\n\n" + counts_md(d, "light") + "\n")
    write_eval(TASK, d.md5)
    print(pres.to_string())
    print(counts_md(d, "light"))
    print("patients per split", pat.to_dict(), "| sites per split", d.groupby(["split", "site"]).patient.nunique().to_dict())
    print("cross_patient_dup", n_xp, "| other masks", d.other_masks[d.other_masks != ""].str.split(";").explode().value_counts().to_dict())


if __name__ == "__main__":
    main()
