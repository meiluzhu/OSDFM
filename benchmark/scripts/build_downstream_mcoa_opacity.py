"""MCOA corneal opacity: segmentation + normal/opaque classification -> OSD/downstream/mcoa_opacity/

Source: public/MCOA_corneal_opacity ("MCOA" multimodal corneal opacity dataset; anterior segment photographs (ASP)
and AS-OCT of normal and opaque corneas, LabelMe polygons on the opaque ASP photos). Only the ASP photos are used
(AS-OCT is out of the ocular-surface scope).
  images/(normal|opaque)_<n>.jpg   hardlinks (<n> = Serial Number of the demographics workbook)
  masks/opaque_<n>.png             class index: 0 background, 1 cornea, 2 pupil, 3 opacity (drawn in that order,
                                   opacity on top); opaque photos only
  labels.csv                       file, mask, md5, label, patient, eye, sex, age, collection_date, has_cornea,
                                   has_pupil, has_opacity, n_opacity, q_* (ASP quality grades), grp, unit, split, fold
Split: 5 patient-level folds stratified by label (patients from the demographics workbooks, ffilled over the
second-eye rows; numbers restart per class -> N### / O###), fixed split fold 0 test / fold 1 val / rest train.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))  # python -I does not add the script folder
import ds_common as dc  # noqa: E402
from build_downstream_infectious_keratitis import unions  # noqa: E402

SRC = dc.PUBLIC / "MCOA_corneal_opacity" / "extracted" / "MCOA_ Dataset" / "MCOA_ Dataset"
TASK = "mcoa_opacity"
OUT = dc.DOWN / TASK
CLASS_ID = {"cornea": 1, "pupil": 2, "corneal opacity": 3}  # drawing order = this order
IMG = {"normal": SRC / "Images" / "Normal Cornea" / "ASP",
       "opaque": SRC / "Images" / "Opaque Cornea" / "ASP" / "ASP Original Images"}
ANN = SRC / "Images" / "Opaque Cornea" / "ASP" / "ASP Annotated Images"
JOIN_GRP = False  # near-dup groups across patients were checked visually: different eyes (see README)


def demographics(label, fname, prefix):
    x = pd.read_excel(SRC / "Text" / fname)
    x[["Patient", "Gender", "Age", "Collection Date"]] = x[["Patient", "Gender", "Age", "Collection Date"]].ffill()
    return pd.DataFrame({"label": label, "n": x["Serial Number"].astype(int),
                         "patient": [f"{prefix}{int(p):03d}" for p in x.Patient],
                         "eye": x["Eye Laterality"].str.strip(),
                         "sex": x.Gender.str.strip().str.lower().map({"male": "M", "female": "F"}),
                         "age": x.Age, "collection_date": pd.to_datetime(x["Collection Date"]).dt.date.astype(str)})


def quality(label, fname):
    x = pd.read_excel(SRC / "Text" / fname, header=None).iloc[1:, 1:6]  # left block = ASP, right block = AS-OCT
    x.columns = ["n", "q_brightness", "q_contrast", "q_artifacts", "q_field_of_view"]
    x = x[pd.to_numeric(x.n, errors="coerce").notna()]
    return x.astype(int).assign(label=label)


def rasterize(js, size):
    j = json.load(open(js, encoding="utf-8"))
    m = Image.new("L", size, 0)
    dr = ImageDraw.Draw(m)
    for lab in CLASS_ID:
        for s in j["shapes"]:
            if s["label"] == lab and len(s["points"]) >= 3:
                dr.polygon([tuple(p) for p in s["points"]], fill=CLASS_ID[lab])
    labs = [s["label"] for s in j["shapes"]]
    return m, (j["imageWidth"], j["imageHeight"]), labs


def main():
    d = pd.concat([demographics("normal", "MCOA Demographics of the participants_normal cornea.xlsx", "N"),
                   demographics("opaque", "MCOA Demographics of the participants_ opaque cornea.xlsx", "O")])
    q = pd.concat([quality("normal", "MCOA quality assessment_normal cornea.xlsx"),
                   quality("opaque", "MCOA quality assessment_ opaque cornea.xlsx")])
    d = d.merge(q, on=["label", "n"], how="left")
    d["path"] = [str(IMG[lb] / f"{n}.jpg") for lb, n in zip(d.label, d.n)]
    on_disk = {(lb, int(p.stem)) for lb, r in IMG.items() for p in r.glob("*.jpg")}
    assert on_disk == set(zip(d.label, d.n)), on_disk ^ set(zip(d.label, d.n))
    d["md5"] = [dc.md5(p) for p in d.path]
    # byte-identical photos under two patients (normal 32 = 152, N020 / N100): keep the first, join the patients
    dup = d.md5.duplicated()
    first_pat = d.groupby("md5").patient.first()
    links = list(zip(d.patient[dup], d.md5[dup].map(first_pat)))
    (OUT / "masks").mkdir(parents=True, exist_ok=True)
    d[dup].assign(source=lambda x: [Path(p).relative_to(SRC).as_posix() for p in x.path],
                  reason="byte-identical to " + d.md5[dup].map(d.drop_duplicates("md5").set_index("md5").n).astype(str)
                  + " (other patient number)")[["source", "label", "patient", "md5", "reason"]].to_csv(
        OUT / "excluded.csv", index=False)
    d = d[~dup].reset_index(drop=True)
    d["file"] = "images/" + d.label + "_" + d.n.astype(str) + ".jpg"
    d["mask"] = np.where(d.label == "opaque", "masks/" + d.label + "_" + d.n.astype(str) + ".png", "")

    flags, size_mismatch = [], []
    for r in d.itertuples():
        dc.link(r.path, OUT / r.file)
        if r.label != "opaque":
            flags.append((0, 0, 0, 0))
            continue
        with Image.open(r.path) as im:
            size = im.size
        m, jsize, labs = rasterize(ANN / f"{r.n}.json", size)
        if jsize != size:
            size_mismatch.append((r.n, size, jsize))
        m.save(OUT / r.mask)
        flags.append((int("cornea" in labs), int("pupil" in labs), int("corneal opacity" in labs),
                      labs.count("corneal opacity")))
    d[["has_cornea", "has_pupil", "has_opacity", "n_opacity"]] = flags
    d.loc[d.label == "normal", ["has_cornea", "has_pupil", "has_opacity", "n_opacity"]] = pd.NA

    d["grp"] = dc.near_dup_groups(d.path.tolist())
    cross = d.groupby("grp").patient.nunique()
    cross = cross[cross > 1]
    ka, kb = [a for a, _ in links], [b for _, b in links]
    if JOIN_GRP:
        ka, kb = ka + list(d.patient), kb + ["g%d" % g for g in d.grp]
    comp = unions(ka + list(d.patient), kb + list(d.patient))
    d["unit"] = d.patient.map(comp)
    d["fold"] = dc.group_folds(d.unit, strata=d.label)
    d["split"] = dc.split_from_folds(d.fold)
    cols = ["file", "mask", "md5", "label", "patient", "eye", "sex", "age", "collection_date", "has_cornea",
            "has_pupil", "has_opacity", "n_opacity", "q_brightness", "q_contrast", "q_artifacts", "q_field_of_view",
            "grp", "unit", "split", "fold"]
    lab = d[cols].sort_values(["label", "file"], key=lambda s: s.str.extract(r"(\d+)")[0].astype(float)
                              if s.name == "file" else s)
    lab.to_csv(OUT / "labels.csv", index=False)
    pats = lab.groupby(["split", "label"]).patient.nunique().unstack(fill_value=0)
    dates = lab.groupby("label").collection_date.agg(["min", "max"])
    op = lab[lab.label == "opaque"]
    with open(OUT / "README.md", "w", encoding="utf-8") as fh:
        fh.write(
            "# mcoa_opacity\n\nCorneal opacity from anterior segment photographs (ASP): (1) segmentation of cornea, "
            "pupil and opacity on the opaque photos, (2) normal vs opaque classification.\n\n"
            "Source: public/MCOA_corneal_opacity, *MCOA* multimodal corneal opacity dataset (ASP + AS-OCT of normal and "
            "opaque corneas, demographics and quality-grading workbooks). Only ASP is used here.\n\n"
            "Masks (`masks/opaque_<n>.png`, opaque photos only): class index 0 background, 1 cornea, 2 pupil, 3 opacity, "
            "rasterized from the LabelMe polygons in that order (pupil over cornea, opacity on top).\n\n"
            "Split: 5 patient-level folds stratified by label (`group_folds(patient)`), fixed split fold 0 = test, "
            "fold 1 = val, rest train. Patients come from the demographics workbooks (Patient forward-filled over each "
            "patient's second-eye row, Serial Number = image file name); numbers restart per class, so `N###` and `O###` "
            "are separate patients (whether a person appears in both classes cannot be checked).\n\n"
            "Caveats:\n"
            f"- Collection-date confound: normal {dates.loc['normal', 'min']} to {dates.loc['normal', 'max']}, opaque "
            f"{dates.loc['opaque', 'min']} to {dates.loc['opaque', 'max']}. Camera settings / period may separate the "
            "classes; a classifier can learn acquisition time instead of opacity. Prefer the segmentation task, or "
            "report classification together with a date-matched check.\n"
            f"- Annotation completeness (opaque, {len(op)} photos): {int((op.has_opacity == 0).sum())} without an "
            f"opacity polygon, {int((op.has_pupil == 0).sum())} without pupil, {int((op.has_cornea == 0).sum())} without "
            f"cornea; {int((op.n_opacity > 1).sum())} with several opacity polygons (merged into class 3). Use "
            "`has_*` to restrict per-class metrics.\n"
            f"- {len(cross)} near-duplicate groups (loose rule) span different patients; checked visually they are "
            "different eyes photographed with the same framing, so they are not used for folding (`grp` informational).\n"
            f"- JSON image size differs from the photo for {len(size_mismatch)} images.\n"
            "- `q_*`: ASP quality grades of the release workbook (left block; the right block is AS-OCT).\n"
            f"- {len(links)} photo is a byte-identical copy filed under another patient number (normal 152 = 32, "
            "N100 / N020, same sex, age and eye): excluded (excluded.csv), the two patient numbers share one fold.\n"
            "- The workbooks hold no names; sex is spelled Male/FeMale in the source.\n\n"
            "Images per split:\n\n" + dc.counts_md(lab, "label") + "\n\nPatients per split:\n\n" + pats.to_markdown() + "\n")
    dc.write_eval(TASK, lab.md5)
    print(dc.counts_md(lab, "label"), "\n", pats, "\n", dates, "\nsize mismatch", size_mismatch[:5], len(size_mismatch))
    print("cross-patient near-dup groups", len(cross), "patients", lab.groupby("label").patient.nunique().to_dict())
    print(d[d.grp.isin(cross.index)][["grp", "file", "patient", "eye", "collection_date"]].sort_values("grp").to_string())


if __name__ == "__main__":
    main()
