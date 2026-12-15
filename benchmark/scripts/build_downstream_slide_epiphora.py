"""SLID-E epiphora grading benchmark -> OSD/downstream/slide_epiphora/

Source: public/SLID-E_epiphora ("SLID-E: Slit Lamp Image Dataset for Epiphora", figshare 10.6084/m9.figshare.26172919,
CC BY 4.0; 2,999 slit-lamp images of 1,563 patients, normal / mild / moderate / severe).
  images/<name>.jpg   hardlinks to the originals (spaces in 4 names replaced by "_")
  labels.csv          labelled images: file, md5, epiphora_stage, label (0-3), patient, visit, eye, split (official
                      partition_group), fold, grp, cross_split_dup, orig_name
  unlabelled.csv      images on disk whose row in SLID_E_information.csv has an empty Filename (labels unrecoverable)
Patient: the 10-hex prefix of the file name (<hash><yyyymmdd><nnn>S_<k><L|R>.jpg); it never crosses partitions, so
the official split is treated as patient-level. `fold`: optional 5-fold CV grouped by patient, stratified by stage.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from ds_common import DOWN, PUBLIC, counts_md, group_folds, link, md5, near_dup_groups, write_eval  # noqa: E402

TASK = "slide_epiphora"
SRC = PUBLIC / "SLID-E_epiphora"
OUT = DOWN / TASK
STAGES = ["normal", "mild", "moderate", "severe"]


def main():
    info = pd.read_csv(SRC / "SLID_E_information.csv")
    disk = {p.name: (p, p.parent.name) for p in (SRC / "extracted").rglob("*.jpg")}
    d = pd.DataFrame([(n, p, part) for n, (p, part) in disk.items()], columns=["orig_name", "src", "split"])
    named = info.dropna(subset=["Filename"]).set_index("Filename")
    assert named.index.isin(d.orig_name).all()
    d["epiphora_stage"] = d.orig_name.map(named.epiphora_stage)
    assert (d.dropna(subset=["epiphora_stage"]).split.values ==
            named.loc[d.dropna(subset=["epiphora_stage"]).orig_name, "partition_group"].values).all()
    m = d.orig_name.str.replace(" ", "", regex=False).str.extract(r"^([0-9a-f]{10})(\d{8})(\d{3})S_(\d+)([LR])\.jpg$")
    assert m[0].notna().all()
    d["patient"], d["visit"], d["eye"] = m[0], m[0] + "_" + m[1] + "_" + m[2], m[4]
    d["date"] = m[1]
    assert (d.groupby("patient").split.nunique() == 1).all()
    d["name"] = d.orig_name.str.replace(" ", "_", regex=False)
    d = d.sort_values("name").reset_index(drop=True)
    d["md5"] = [md5(p) for p in d.src]
    # fixed framing chains hundreds of different eyes under the loose rule (one 378-image group); cap as for SLID
    d["grp"] = near_dup_groups(list(d.src), max_size=12)
    d["cross_split_dup"] = d.grp.map(d.groupby("grp").split.nunique()) > 1
    d["cross_patient_dup"] = d.grp.map(d.groupby("grp").patient.nunique()) > 1
    d["grp_tight"] = near_dup_groups(list(d.src), rule="tight")
    d["cross_split_dup_tight"] = d.grp_tight.map(d.groupby("grp_tight").split.nunique()) > 1
    for r in d.itertuples():
        link(r.src, OUT / "images" / r.name)
    d["file"] = "images/" + d.name
    lab = d[d.epiphora_stage.notna()].copy()
    lab["label"] = lab.epiphora_stage.map(STAGES.index)
    lab["labels"] = lab.epiphora_stage
    # patient-level worst stage as stratum
    worst = lab.groupby("patient").label.max()
    lab["fold"] = group_folds(lab.patient.values, lab.patient.map(worst).values)
    cols = ["file", "md5", "labels", "epiphora_stage", "label", "patient", "visit", "date", "eye", "split", "fold", "grp",
            "cross_split_dup", "cross_patient_dup", "grp_tight", "cross_split_dup_tight", "orig_name"]
    lab[cols].to_csv(OUT / "labels.csv", index=False)
    un = d[d.epiphora_stage.isna()]
    un[[c for c in cols if c not in ("labels", "epiphora_stage", "label", "fold")]].to_csv(OUT / "unlabelled.csv", index=False)
    blank = info[info.Filename.isna()]
    n_xs, n_xp, n_xt = int(d.cross_split_dup.sum()), int(d.cross_patient_dup.sum()), int(d.cross_split_dup_tight.sum())
    g_xs = int((d.groupby("grp").split.nunique() > 1).sum())
    with open(OUT / "README.md", "w", encoding="utf-8") as fh:
        fh.write(
            f"# {TASK}\n\nEpiphora (tear overflow) grading on slit-lamp photos: normal / mild / moderate / severe "
            "(label 0-3). Source: SLID-E, figshare https://doi.org/10.6084/m9.figshare.26172919 (CC BY 4.0); the record "
            "states 2,999 images of 1,563 patients graded by ophthalmologists.\n\n"
            "## Split\nOfficial `partition_group` (train / val / test) from SLID_E_information.csv. `patient` = the "
            f"10-hex prefix of the file name ({d.patient.nunique()} distinct, vs 1,563 patients stated); no patient "
            "prefix occurs in two partitions, so the official split is patient-disjoint under this reading. "
            "`fold` = optional 5-fold CV grouped by patient, stratified by the patient's worst stage (seed 0).\n\n"
            "## Caveats\n"
            f"- {len(blank)} rows of SLID_E_information.csv have an empty Filename, and the same number of images "
            f"on disk ({len(un)}) are not listed; their labels cannot be matched, so they are left out of labels.csv "
            f"and listed in unlabelled.csv (stage counts of the blank rows: "
            f"{blank.epiphora_stage.value_counts().to_dict()}). Their images are still linked under images/ and held "
            "out of pretraining.\n"
            f"- Near-duplicates (`grp`: loose rule, groups capped at 12 images because the fixed framing otherwise "
            f"chains hundreds of different eyes): {n_xs} images in {g_xs} groups straddle official partitions "
            f"(`cross_split_dup`); {n_xp} images sit in groups spanning >1 patient prefix (`cross_patient_dup`). "
            "Since patient prefixes never cross partitions, these are mostly look-alike framing, not repeats; the "
            f"tight rule (`grp_tight`, uncapped) flags {n_xt} images (`cross_split_dup_tight`), the better estimate "
            "of real leakage. The official split is kept unchanged.\n"
            f"- {d.patient.nunique()} hash prefixes over all images vs 1,563 patients stated, so a patient may carry "
            "more than one prefix; patient-level leakage across partitions cannot be ruled out.\n"
            "- Strong class imbalance (normal ~85%).\n- Four file names contain a space; it is replaced by `_`.\n\n"
            "## Counts (labelled)\n\n")
        fh.write(counts_md(lab, "epiphora_stage") + "\n")
    write_eval(TASK, d.md5)
    print(lab.groupby(["epiphora_stage", "split"]).size().unstack(fill_value=0))
    print("unlabelled", len(un), un.split.value_counts().to_dict(), "patients", d.patient.nunique(),
          "cross_split_dup imgs", n_xs, "groups", g_xs, "cross_patient_dup imgs", n_xp, "tight", n_xt,
          "tight grp max", int(d.groupby("grp_tight").size().max()))
    print(d[d.cross_split_dup_tight].sort_values("grp_tight")[["name", "split", "patient", "grp_tight"]].head(20).to_string())


if __name__ == "__main__":
    main()
