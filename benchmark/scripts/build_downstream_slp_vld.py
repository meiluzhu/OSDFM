"""SLP-VLD slit-lamp report generation + multi-label diagnosis -> OSD/downstream/slp_vld/

Source: public/SLP-VLD (anonymized SD release, figshare; README_release.md). Diffuse-light anterior segment photos with
a free-text examination description and a comma-separated diagnosis (translated to English by the release).
  zhaohui (training_dataset.json, 2129 images, 916 patients) = official training/validation centre
  bijie   (test_dataset.json, 99 images) = official external test centre
  images/<image_id>.jpg   hardlinks (image_id = P####_(OD|OS)<date>, already anonymized)
  labels.csv              file, md5, image_id, patient, eye, date, sex, age, centre, description, diagnosis,
                          one 0/1 column per frequent diagnosis (dx_*), grp, unit, split, fold
  reports.jsonl           file, split, eye, description, diagnosis (the JSON answer of the release)
  excluded.csv            images without a label row
Split: official centres are kept: bijie = test. zhaohui gets 5 patient-level folds (near-duplicate
groups are informational only), stratified by the rarest frequent diagnosis of each image; fold 0 = val, the rest train.
The workbooks' hospital ID column is never copied (P#### is the release's own pseudonym).
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))  # python -I does not add the script folder
import ds_common as dc  # noqa: E402

SRC = dc.PUBLIC / "SLP-VLD" / "extracted" / "SLP-VLD_anonymized_SD_dataset" / "SLP-VLD_anonymized_SD_dataset"
TASK = "slp_vld"
OUT = dc.DOWN / TASK
# frequent diagnoses (>= 10 zhaohui images after merging synonyms / subtypes) -> exact tokens
DX = {
    "cataract": lambda t: "cataract" in t.lower(),
    "conjunctivitis": lambda t: t == "Conjunctivitis",
    "post_iol": lambda t: t in ("Status post intraocular lens implantation",
                                "Status post phakic intraocular lens implantation"),
    "normal": lambda t: t == "Normal eye",
    "glaucoma": lambda t: t in ("Glaucoma", "Secondary glaucoma", "Glaucomatocyclitic crisis",
                                "Neovascular glaucoma (Status post valve implantation)"),
    "pterygium": lambda t: t == "Pterygium",
    "post_pterygium_surgery": lambda t: t in ("Status post pterygium surgery", "Status post pterygium excision"),
    "keratitis": lambda t: t == "Keratitis",
    "corneal_opacity": lambda t: t in ("Corneal opacity", "Corneal nebula", "Corneal leukoma", "Corneal scar"),
    "trichiasis": lambda t: t == "Trichiasis",
    "aphakia": lambda t: t in ("Aphakia", "Aphakic eye"),
    "uveitis": lambda t: t == "Uveitis",
    "corneal_injury": lambda t: t in ("Corneal injury", "Corneal epithelial injury"),
    "hyphema": lambda t: t in ("Hyphema", "Traumatic hyphema"),
    "eyelid_mass": lambda t: t == "Eyelid mass",
}


def tokens(s):
    return [t.strip() for t in str(s).replace("，", ",").split(",") if t.strip()]


def main():
    rows = []
    for centre, js in [("zhaohui", "training_dataset.json"), ("bijie", "test_dataset.json")]:
        for e in json.load(open(SRC / js, encoding="utf-8")):
            ans = json.loads(e["conversations"][1]["value"])
            p = SRC / e["images"][0]
            rows.append((centre, p.stem, str(p), ans["description"], ans["diagnosis"]))
    d = pd.DataFrame(rows, columns=["centre", "image_id", "path", "description", "diagnosis"])
    meta = pd.concat([
        pd.read_excel(SRC / "training_validation_dataset_zhaohui" / "zhaohui_description.xlsx", sheet_name="Diffuse Light")
        .rename(columns={"Gender (male 1, female 0)": "g"}).assign(sex=lambda x: x.g.map({1: "M", 0: "F"})),
        pd.read_excel(SRC / "external_test_dataset_bijie" / "bijie_description.xlsx")
        .rename(columns={"Gender (male 1, female 2)": "g"}).assign(sex=lambda x: x.g.map({1: "M", 2: "F"}))])
    meta = meta.drop_duplicates("image_id").set_index("image_id")
    d["sex"], d["age"] = d.image_id.map(meta.sex), d.image_id.map(meta.Age)
    on_disk = [p for c in ["training_validation_dataset_zhaohui/zhaohui_images", "external_test_dataset_bijie/bijie_images"]
               for p in sorted((SRC / c).iterdir())]
    OUT.mkdir(parents=True, exist_ok=True)
    d["md5"] = [dc.md5(p) for p in d.path]
    dup = d.md5.duplicated(keep=False)  # P0818 OD and OS are the same file: eye unknown
    pd.concat([pd.DataFrame({"source": [p.relative_to(SRC).as_posix() for p in on_disk if p.stem not in set(d.image_id)],
                             "reason": "image without description / diagnosis (not in the release JSON nor the workbook)"}),
               pd.DataFrame({"source": [Path(p).relative_to(SRC).as_posix() for p in d.path[dup]],
                             "reason": "same file released as both eyes of one patient"})]
              ).to_csv(OUT / "excluded.csv", index=False)
    d = d[~dup].reset_index(drop=True)
    m = d.image_id.str.extract(r"^(P\d{4})_(OD|OS)(\d{8})")
    d["patient"], d["eye"], d["date"] = m[0], m[1], m[2]
    assert not d.md5.duplicated().any() and d.patient.notna().all()
    toks = d.diagnosis.map(tokens)
    for k, f in DX.items():
        d["dx_" + k] = toks.map(lambda ts: int(any(f(t) for t in ts)))
    d["dx_other"] = toks.map(lambda ts: int(any(not any(f(t) for f in DX.values()) for t in ts)))

    # informational only: on this uniformly framed set even tight near-dup groups join different eyes of different
    # patients (checked visually), and the loose rule chains 142 patients; P#### is reliable, so folds are by patient
    d["grp"] = dc.near_dup_groups(d.path.tolist(), rule="tight")
    d["near_dup_other_centre"] = d.grp.map(d.groupby("grp").centre.nunique()) > 1
    d["unit"] = d.patient
    freq = d[d.centre == "zhaohui"][["dx_" + k for k in DX]].sum()
    rarest = d[["dx_" + k for k in DX]].apply(lambda r: min((c for c in r.index if r[c]), key=freq.get, default="none"),
                                                axis=1)
    d["fold"], d["split"] = -1, "test"
    z = d.centre == "zhaohui"
    d.loc[z, "fold"] = dc.group_folds(d.unit[z], strata=rarest[z])
    d.loc[z, "split"] = (d.fold[z] == 0).map({True: "val", False: "train"})
    d["file"] = "images/" + d.image_id + ".jpg"
    for f, p in zip(d.file, d.path):
        dc.link(p, OUT / f)
    cols = ["file", "md5", "image_id", "patient", "eye", "date", "sex", "age", "centre", "description", "diagnosis"] + \
           [c for c in d if c.startswith("dx_")] + ["grp", "unit", "near_dup_other_centre", "split", "fold"]
    lab = d[cols].sort_values(["split", "image_id"])
    lab.to_csv(OUT / "labels.csv", index=False, encoding="utf-8")
    with open(OUT / "reports.jsonl", "w", encoding="utf-8") as fh:
        for r in lab.itertuples():
            fh.write(json.dumps({"file": r.file, "split": r.split, "eye": r.eye, "description": r.description,
                                 "diagnosis": r.diagnosis}, ensure_ascii=False) + "\n")
    dxs = lab.groupby("split")[[c for c in lab if c.startswith("dx_")]].sum().T
    pat = lab.groupby("split").patient.nunique()
    cross = lab[lab.split != "test"].groupby("patient").split.nunique().gt(1).sum()
    prompt = json.load(open(SRC / "training_dataset.json", encoding="utf-8"))[0]["conversations"][0]["value"]
    with open(OUT / "README.md", "w", encoding="utf-8") as fh:
        fh.write(
            "# slp_vld\n\nSLP-VLD: diffuse-light slit-lamp anterior segment photos with an examination description and "
            "diagnosis (vision-language). Tasks: report generation (`description` + `diagnosis`, reports.jsonl) and "
            "multi-label diagnosis (`dx_*`).\n\nSource: public/SLP-VLD, *SLP-VLD anonymized SD dataset* figshare release "
            "(README_release.md). Text was translated to English by the release; the Chinese originals are not public. "
            "Two centres: zhaohui (training/validation) and bijie (external test).\n\n"
            "Split: official centres kept. `test` = bijie (99 images). zhaohui: 5 patient-level folds (by P####; near-duplicate "
            "groups are not used for folding: on this uniformly framed set they join different eyes of different patients, "
            "checked visually; `grp` = tight-rule groups, informational), stratified by each image's rarest frequent diagnosis; fold 0 = `val`, "
            f"folds 1-4 = `train`. Patients are disjoint between zhaohui and bijie (no shared P####); "
            f"{cross} zhaohui patients straddle train/val (should be 0).\n\n"
            "Diagnosis columns: tokens of `diagnosis` (comma-separated) mapped to 15 frequent labels; merges: any token "
            "containing 'cataract' -> cataract; corneal opacity/nebula/leukoma/scar -> corneal_opacity; aphakia/aphakic "
            "eye; pterygium surgery/excision; hyphema/traumatic hyphema; glaucoma incl. secondary/glaucomatocyclitic/"
            "neovascular; phakic IOL -> post_iol. `dx_other` = any remaining token (about 80 rare diagnoses).\n\n"
            "Caveats:\n"
            "- Many patients have several visits (dates) and both eyes; cataract (60%) and conjunctivitis (44%) dominate.\n"
            "- The zhaohui workbook also has Narrow Band (234) and Fluorescein (210) sheets; those photos are not in the "
            "release, only diffuse light.\n"
            "- 1 zhaohui image has no label (excluded.csv); 1 workbook row has no image.\n"
            f"- {int(lab.near_dup_other_centre.sum())} images have a near-duplicate in the other centre.\n"
            "- The release workbook still carries an original hospital ID column; it is not copied here.\n\n"
            "Images per split:\n\n" + lab.groupby(["centre", "split"]).size().to_frame("images").to_markdown() +
            "\n\nPatients per split:\n\n" + pat.to_frame("patients").to_markdown() +
            "\n\nDiagnosis counts:\n\n" + dxs.to_markdown() + "\n\nPrompt used by the release (left eye example):\n\n```\n"
            + prompt.replace("<image>", "") + "\n```\n")
    dc.write_eval(TASK, lab.md5)
    print(lab.groupby(["centre", "split"]).size(), "\n", pat, "\n", dxs, "\ncross train/val patients", cross,
          "cross-centre near-dups", int(lab.near_dup_other_centre.sum()))
    print("unmapped tokens:", pd.Series([t for ts in toks for t in ts if not any(f(t) for f in DX.values())]
                                        ).value_counts().head(8).to_dict())


if __name__ == "__main__":
    main()
