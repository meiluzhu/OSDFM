"""SLIT-Net microbial keratitis biomarker segmentation -> OSD/downstream/slitnet_mk/

Source: public/SLIT-Net_Duke (Loo J. et al., "Deep learning-based classification and segmentation of corneal ulcers
(SLIT-Net)", IEEE JBHI 25(1):88-99, 2021, doi 10.1109/JBHI.2020.2983549; data https://doi.org/10.7910/DVN/BWJJRP):
133 eyes (V000-V132) with microbial keratitis, one white-light and one blue-light (fluorescein) slit-lamp photo each.
  images/V###_{white,blue}.tif         hardlinks to the TIFFs
  masks_<class>/V###_<light>.png       0/1 union of all instances of that biomarker, full resolution; written for
                                       every image of that light (all zeros when absent)
  labels.csv                           one row per image: file, md5, eye, light, labels, n_<class>, fold, split, grp
annotations.mat (v7.3/HDF5): data.{PATH,LABEL,MASK}[i] (white) and *_BLUE (blue); MASK cells are stored transposed.
Class codes as in SLITNet_utils.py (github jessicaloohw/SLIT-Net).
Split: the official 7-fold CV from idxs.mat (k1..k7, 0-based eye indices); `fold` 0-6 = k1..k7. As in
SLITNet_splitDatasets.m, CV fold i tests on k_i and validates on k_(i-1); the default `split` is CV fold 1:
test = k1 (fold 0), val = k7 (fold 6), rest train. Both images of an eye always share a fold.
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from ds_common import DOWN, PUBLIC, counts_md, link, lp, md5, near_dup_groups, split_from_folds, write_eval  # noqa: E402

TASK = "slitnet_mk"
SRC = PUBLIC / "SLIT-Net_Duke"
OUT = DOWN / TASK
CLASSES = {
    "white": {1: "stromal_infiltrate", 2: "white_cells", 3: "hypopyon", 4: "edema", 5: "reflex", 6: "pupil",
              7: "limbus"},
    "blue": {1: "epithelial_defect", 2: "reflex", 3: "pupil", 4: "limbus"},
}
KEYS = {"white": ("PATH", "LABEL", "MASK"), "blue": ("PATH_BLUE", "LABEL_BLUE", "MASK_BLUE")}


def deref(f, o):
    return f[o] if isinstance(o, h5py.Reference) else o


def is_empty(o):
    return bool(o.attrs.get("MATLAB_empty", 0))


def cell(f, o):
    o = deref(f, o)
    if is_empty(o):
        return []
    assert o.attrs["MATLAB_class"] == b"cell", o.attrs["MATLAB_class"]
    return [f[r] for r in np.array(o).ravel()]


def text(f, o):
    o = deref(f, o)
    return "".join(map(chr, np.array(o).ravel()))


def find_tif(light, eye):
    dirs = ([SRC / "extracted" / "White_Light_0-66", SRC / "extracted" / "White_Light_67-132"] if light == "white"
            else [SRC / "extracted" / "Blue_Light" / "Blue_Light"])
    hits = [d / f"{eye}.tif" for d in dirs if (d / f"{eye}.tif").exists()]
    assert len(hits) == 1, (light, eye, hits)
    return hits[0]


def main():
    with h5py.File(lp(SRC / "idxs.mat"), "r") as fi:
        fold_of = {}
        for k in range(7):
            for e in np.array(fi[f"k{k + 1}"]).ravel().astype(int):
                assert e not in fold_of
                fold_of[e] = k
    assert sorted(fold_of) == list(range(133))
    f = h5py.File(lp(SRC / "annotations.mat"), "r")
    data = f["data"]
    n = data["PATH"].shape[0]
    assert n == 133
    for light, cls in CLASSES.items():
        for c in cls.values():
            (OUT / f"masks_{c}_{light}").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        eye = f"V{i:03d}"
        for light, (kp, kl, km) in KEYS.items():
            path = text(f, data[kp][i, 0])
            assert path.endswith(f"{eye}.tif"), (i, path)
            src = find_tif(light, eye)
            with Image.open(lp(src)) as im:
                w, h = im.size
            labs = [int(np.array(o).ravel()[0]) for o in cell(f, data[kl][i, 0])]
            masks = cell(f, data[km][i, 0])
            assert len(labs) == len(masks), (eye, light, len(labs), len(masks))
            union = {c: np.zeros((h, w), bool) for c in CLASSES[light]}
            for c, mo in zip(labs, masks):
                m = np.array(mo).T.astype(bool)
                assert m.shape == (h, w), (eye, light, m.shape, (h, w))
                union[c] |= m
            name = f"{eye}_{light}"
            link(src, OUT / "images" / f"{name}.tif")
            row = dict(file=f"images/{name}.tif", eye=eye, light=light, src=src, width=w, height=h,
                       labels=";".join(CLASSES[light][c] for c in sorted(set(labs))))
            for c, cname in CLASSES[light].items():
                Image.fromarray(union[c].astype(np.uint8)).save(OUT / f"masks_{cname}_{light}" / f"{name}.png")
                row[f"n_{cname}"] = labs.count(c)
                row[f"frac_{cname}"] = round(float(union[c].mean()), 6)
            rows.append(row)
        if i % 20 == 0:
            print("eye", i, flush=True)
    f.close()
    d = pd.DataFrame(rows)
    d["md5"] = [md5(p) for p in d.src]
    d["grp"] = near_dup_groups(list(d.src))
    d["cross_eye_dup"] = d.grp.map(d.groupby("grp").eye.nunique()) > 1
    d["fold"] = d.eye.str[1:].astype(int).map(fold_of)
    d["split"] = split_from_folds(d.fold, test_fold=0, val_fold=6)
    ncols = [c for c in d.columns if c.startswith(("n_", "frac_"))]
    cols = ["file", "md5", "eye", "light", "labels", "fold", "split", "grp", "cross_eye_dup", "width", "height"] + ncols
    d[cols].to_csv(OUT / "labels.csv", index=False)
    pres = []
    for light, cls in CLASSES.items():
        s = d[d.light == light]
        for cname in cls.values():
            pres.append(dict(light=light, biomarker=cname, mask_dir=f"masks_{cname}_{light}",
                             images=int((s[f"n_{cname}"] > 0).sum()), instances=int(s[f"n_{cname}"].sum()),
                             **{sp: int((s[s.split == sp][f"n_{cname}"] > 0).sum()) for sp in ("train", "val", "test")}))
    pres = pd.DataFrame(pres)
    n_xe = int(d.cross_eye_dup.sum())
    with open(OUT / "README.md", "w", encoding="utf-8") as fh:
        fh.write(
            f"# {TASK}\n\nSegmentation of microbial keratitis biomarkers on slit-lamp photos, SLIT-Net dataset "
            "(Loo J. et al., IEEE JBHI 25(1):88-99, 2021, https://doi.org/10.1109/JBHI.2020.2983549; data "
            "https://doi.org/10.7910/DVN/BWJJRP). 133 eyes (V000-V132), each with a white-light and a blue-light "
            "(fluorescein) image.\n\n"
            "## Masks\n`masks_<biomarker>_<light>/<eye>_<light>.png`: 0/1 uint8 at full image resolution, union of all "
            "annotated instances of that biomarker (instance counts in `n_<biomarker>`). Written for every image of "
            "that light, all zeros when the biomarker is absent. Class codes from SLITNet_utils.py: white 1 stromal "
            "infiltrate, 2 white blood cell border (`white_cells`), 3 hypopyon, 4 edema, 5 light reflex, 6 pupil, "
            "7 limbus; blue 1 epithelial defect, 2 reflex, 3 pupil, 4 limbus. MASK cells in annotations.mat are stored "
            "transposed (HDF5) and were transposed back.\n\n"
            "## Split\nOfficial 7-fold CV (idxs.mat k1..k7, 19 eyes each): `fold` 0-6 = k1..k7. SLITNet_splitDatasets.m "
            "uses test = k_i, val = k_(i-1), train = rest for CV fold i; default `split` = CV fold 1 (test k1 = fold 0, "
            "val k7 = fold 6). White and blue images of one eye always share fold and split. For full CV, report the "
            "mean over the 7 rotations.\n\n"
            f"## Caveats\n- Near-duplicate groups (`grp`, loose rule) spanning >1 eye: {n_xe} images "
            "(`cross_eye_dup`). Eyes are not mapped to patients in the release; both eyes of a patient may sit in "
            "different folds.\n- Small data (133 eyes); several biomarkers are rare (see table).\n"
            "- Images differ in size (3888x2592, 3648x2432, 5184x3456).\n\n## Biomarker presence (images)\n\n")
        fh.write(pres.to_markdown(index=False) + "\n\n## Images per split\n\n" + counts_md(d, "light") + "\n")
    write_eval(TASK, d.md5)
    print(pres.to_string())
    print(counts_md(d, "light"))
    print("cross_eye_dup", n_xe, "multi grps", int((d.groupby("grp").size() > 1).sum()),
          "sizes", d.groupby(["width", "height"]).size().to_dict())
    print(d[d.cross_eye_dup].sort_values("grp")[["file", "grp", "fold"]].head(20).to_string())


if __name__ == "__main__":
    main()
