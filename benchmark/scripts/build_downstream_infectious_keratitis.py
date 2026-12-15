"""Infectious keratitis aetiology benchmark -> OSD/downstream/infectious_keratitis/

Source: public/Infectious_Keratitis_Multimodal (figshare 10.6084/m9.figshare.28578860, Li 2025, CC BY 4.0):
slit-lamp photos (slit beam, diffuse white light, cobalt blue + fluorescein) of corneal disease patients, 2018-2023,
two hospitals: AGEH (Aier Guangming Eye Hospital) and ZEH (Zhejiang Eye Hospital).
Layout <centre>_Dataset/<class>/<1|2|3>/<Prefix>_<patient>_<image>(L|R).jpg; the meaning of 1/2/3 is not documented
(not the illumination: each mixes all three), kept as `subset`.
  images/<md5>.jpg   hardlinks (one per distinct file)
  labels.csv         file, md5, label (BK/FK/HSK/other), centre, subset, patient, eye, img_idx, n_copies, grp, unit,
                     split, fold, source
  excluded.csv       byte-identical files filed under two classes
Split: AGEH = internal set, 5 patient-level folds (patients joined when they share a file or a near-duplicate group),
stratified by class; fixed split fold 0 test / fold 1 val / rest train. ZEH = external test (split "external", fold -1).
Patient numbers are per class and per centre (BK_105 and Others_105 are different patients).
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))  # python -I does not add the script folder
import ds_common as dc  # noqa: E402

SRC = dc.PUBLIC / "Infectious_Keratitis_Multimodal" / "extracted"
TASK = "infectious_keratitis"
OUT = dc.DOWN / TASK
CLS = {"BK": "BK", "FK": "FK", "HSK": "HSK", "other_corneal_abnormalities": "other"}


def unions(keys_a, keys_b):
    """connected components over pairs of hashable keys -> dict key -> component id"""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(keys_a, keys_b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {k: find(k) for k in list(parent)}


def main():
    rows = []
    for f in sorted(SRC.rglob("*.jpg")):
        centre, cls, sub = f.parts[-5].split("_")[0], f.parts[-3], f.parts[-2]
        m = re.fullmatch(r"([A-Za-z]+)_(\d+)_(\d+)([LR])", f.stem.strip())
        if m:
            patient, idx, eye = f"{centre}_{CLS[cls]}_{int(m[2]):03d}", m[3], "OS" if m[4] == "L" else "OD"
        else:  # 3 AGEH 'other' files without the naming scheme: own patient
            patient, idx, eye = f"{centre}_{CLS[cls]}_x{f.stem.strip()}", "", ""
        rows.append((str(f), centre, CLS[cls], sub, patient, idx, eye, f.relative_to(SRC).as_posix()))
    d = pd.DataFrame(rows, columns=["path", "centre", "label", "subset", "patient", "img_idx", "eye", "source"])
    d["md5"] = [dc.md5(p) for p in d.path]

    # byte-identical files: under two classes -> excluded; same class -> one row, patients joined
    ncls = d.groupby("md5").label.nunique()
    bad = d[d.md5.map(ncls) > 1]
    OUT.mkdir(parents=True, exist_ok=True)
    bad[["md5", "centre", "label", "subset", "source"]].assign(reason="same file under two classes").to_csv(
        OUT / "excluded.csv", index=False)
    d = d[d.md5.map(ncls) == 1]
    same = d[d.md5.duplicated(keep=False)]
    first_pat = d.groupby("md5").patient.first()
    pairs_a, pairs_b = list(same.patient), list(same.md5.map(first_pat))
    d["n_copies"] = d.md5.map(d.md5.value_counts())
    u = d.drop_duplicates("md5").reset_index(drop=True).copy()
    u["source"] = u.md5.map(d.groupby("md5").source.agg(" | ".join))
    u["subset"] = u.md5.map(d.groupby("md5").subset.agg(lambda s: "".join(sorted(set(s)))))

    u["grp"] = dc.near_dup_groups(u.path.tolist())
    g_centres = u.groupby("grp").centre.nunique()
    u["near_dup_other_centre"] = u.grp.map(g_centres) > 1
    # patient units: patient ids joined by shared files and by near-dup groups
    comp = unions(pairs_a + list(u.patient), pairs_b + ["g%d" % g for g in u.grp])
    u["unit"] = pd.factorize(u.patient.map(comp))[0]

    u["fold"], u["split"] = -1, "external"
    a = u.centre == "AGEH"
    u.loc[a, "fold"] = dc.group_folds(u.unit[a], strata=u.label[a])
    u.loc[a, "split"] = dc.split_from_folds(u.fold[a])
    u["file"] = "images/" + u.md5 + ".jpg"
    for f, p in zip(u.file, u.path):
        dc.link(p, OUT / f)
    lab = u[["file", "md5", "label", "centre", "subset", "patient", "eye", "img_idx", "n_copies", "grp", "unit",
             "near_dup_other_centre", "split", "fold", "source"]].sort_values(["centre", "label", "patient", "img_idx"])
    lab.to_csv(OUT / "labels.csv", index=False)
    pats = lab.groupby(["split", "label"]).patient.nunique().unstack(fill_value=0)
    mp = (lab.groupby("unit").patient.nunique() > 1).sum()
    with open(OUT / "README.md", "w", encoding="utf-8") as fh:
        fh.write(
            "# infectious_keratitis\n\nInfectious keratitis aetiology classification from slit-lamp photos: BK (bacterial), "
            "FK (fungal), HSK (herpes simplex), other (dystrophy, filamentary keratitis, opacity, degeneration).\n\n"
            "Source: *Infectious Keratitis Dataset Based on Multimodal Slit-Lamp Images*, figshare "
            "10.6084/m9.figshare.28578860 (Li 2025, CC BY 4.0). AGEH = Aier Guangming Eye Hospital, ZEH = Zhejiang Eye "
            "Hospital (names from the figshare description). Each image is one of slit beam, diffuse white light or "
            "cobalt blue + fluorescein; the modality is not labelled.\n\n"
            "Split: AGEH is the internal set with 5 patient-level folds (stratified by class; fixed split fold 0 = test, "
            "fold 1 = val, rest train). ZEH is the external test set (`split = external`, `fold = -1`). Folds are by `unit`: "
            "patient IDs joined when they share a byte-identical file or a near-duplicate group "
            f"({mp} units hold more than one patient ID).\n\n"
            "Caveats:\n"
            "- Patient IDs are `<centre>_<class>_<number>` from the file names; numbers restart per class, so the "
            "same person filed under two classes cannot be linked except through shared/near-duplicate images.\n"
            f"- {len(bad)} files are byte-identical copies filed under two classes (AGEH HSK_14 = Others_14): "
            "excluded (excluded.csv).\n"
            "- Sub-folders 1/2/3 are undocumented and not the illumination; kept as `subset` (a file in two sub-folders "
            "lists both).\n"
            "- The figshare text gives ZEH as 475 images / 380 eyes, the archive holds 944 files: use the archive.\n"
            f"- {int(u.near_dup_other_centre.sum())} images have a near-duplicate in the other centre "
            "(`near_dup_other_centre`).\n"
            "- 3 AGEH 'other' files lack the naming scheme (no patient/eye): each is its own patient.\n\n"
            "Images per split:\n\n" + dc.counts_md(lab, "label") + "\n\nPatients per split:\n\n" + pats.to_markdown() + "\n")
    dc.write_eval(TASK, lab.md5)
    print(dc.counts_md(lab, "label"), "\n", pats, "\nexcluded", len(bad), "multi-patient units", mp,
          "cross-centre near-dups", int(u.near_dup_other_centre.sum()))
    print(lab.groupby("centre").patient.nunique())


if __name__ == "__main__":
    main()
