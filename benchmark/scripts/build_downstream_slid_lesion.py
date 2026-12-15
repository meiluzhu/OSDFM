"""SLID slit-lamp lesion / anatomy benchmark -> OSD/downstream/slid_lesion/

Source: public/SLID (xumingyu-hub/SLID on GitHub; 2,617 slit-lamp PNGs, VIA-style Annotations.csv).
Every annotation row has attributes {region, lesion} and one shape (circle / ellipse / polygon / rect):
  region rows (Pupil / Cornea / Conjunctiva) outline anatomy; lens lesions (cataract, IOL, lens dislocation) are pupil
  outlines that carry a lesion; conjunctival injection is a conjunctiva polygon that carries a lesion; all other
  lesions are rectangles with no region.
  images/<n>.png              hardlinks to the originals
  masks_region/<n>.png        0 background, 1 conjunctiva, 2 cornea, 3 pupil (painted in that order)
  annotations_lesion.json     COCO: 13 lesion categories, bbox for every lesion, segmentation polygon (circles and
                              ellipses as 64-gons; rectangles as their 4 corners, "shape": "rect")
  labels.csv                  file, md5, w, h, n_lesions, lesions (;-joined types), one 0/1 column per lesion,
                              dominant_lesion, has_region_{conjunctiva,cornea,pupil}, grp, split, fold
Lesion boxes are mostly rectangles, so no lesion masks are made (detection task). "Lens dislocation/Cataract"
(4 ellipses) is mapped to Lens dislocation with "also_cataract": true.
Split: no patient IDs -> 5 folds grouped by near-duplicate group (loose rule, groups capped at 12: unlimited
chaining puts 599 different iris-centred eyes in one group; sampled edges are consecutive shots of one eye), stratified by the image's rarest lesion
(dominant_lesion); fold 0 test, fold 1 val.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import ds_common as dc  # noqa: E402

TASK = "slid_lesion"
SRC = dc.PUBLIC / "SLID"
IMGS = SRC / "extracted" / "Original_Slit-lamp_Images" / "Original_Slit-lamp_Images"
OUT = dc.DOWN / TASK
LESIONS = ["Corneal / Conjunctival tumor", "Pigmented nevus", "Pinguecula", "Conjunctival injection",
           "Corneal dystrophy", "Subconjunctival hemorrhage", "Keratitis", "Cataract", "Pterygium",
           "Conjunctival cyst", "Intraocular lens", "Corneal scarring", "Lens dislocation"]
REGION = {"Conjunctiva": 1, "Cornea": 2, "Pupil": 3}


def outline(s):
    """shape dict -> list of (x, y)"""
    t = s["name"]
    if t == "polygon":
        return list(zip(s["all_points_x"], s["all_points_y"]))
    if t == "rect":
        x, y, w, h = s["x"], s["y"], s["width"], s["height"]
        return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    if t == "circle":
        rx = ry = s["r"]
        th = 0.0
    else:
        rx, ry, th = s["rx"], s["ry"], s.get("theta", 0.0)
    x, y = rx * np.cos(a), ry * np.sin(a)
    return list(zip(s["cx"] + x * np.cos(th) - y * np.sin(th), s["cy"] + x * np.sin(th) + y * np.cos(th)))


def main():
    a = pd.read_csv(SRC / "Annotations.csv")
    at = a.attributes.map(json.loads)
    a["shape"] = a.shape_coordinates.map(json.loads)
    a["region"] = at.map(lambda d: d.get("region", ""))
    a["lesion"] = at.map(lambda d: d.get("lesion", ""))
    a["also_cataract"] = a.lesion == "Lens dislocation/Cataract"
    a.loc[a.also_cataract, "lesion"] = "Lens dislocation"
    assert set(a.lesion) - {""} == set(LESIONS), set(a.lesion) - {""}

    names = sorted({p.name for p in IMGS.glob("*.png")}, key=lambda s: int(Path(s).stem))
    assert set(a.filename) <= set(names)
    for d in ["images", "masks_region"]:
        (OUT / d).mkdir(parents=True, exist_ok=True)
    rows, coco_imgs, coco_anns = [], [], []
    for i, n in enumerate(names):
        src = IMGS / n
        dc.link(src, OUT / "images" / n)
        with Image.open(dc.lp(src)) as im:
            w, h = im.size
        g = a[a.filename == n]
        m = Image.new("L", (w, h), 0)
        dr = ImageDraw.Draw(m)
        for reg in ["Conjunctiva", "Cornea", "Pupil"]:
            for s in g[g.region == reg]["shape"]:
                dr.polygon([tuple(map(float, p)) for p in outline(s)], fill=REGION[reg])
        m.save(OUT / "masks_region" / n)
        coco_imgs.append({"id": i + 1, "file_name": f"images/{n}", "width": w, "height": h})
        for r in g[g.lesion != ""].itertuples():
            pts = np.array(outline(r.shape), float)
            pts[:, 0] = pts[:, 0].clip(0, w)
            pts[:, 1] = pts[:, 1].clip(0, h)
            x0, y0 = pts.min(0)
            x1, y1 = pts.max(0)
            area = 0.5 * abs(np.dot(pts[:, 0], np.roll(pts[:, 1], 1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], 1)))
            ann = {"id": len(coco_anns) + 1, "image_id": i + 1, "category_id": LESIONS.index(r.lesion) + 1,
                   "bbox": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)],
                   "segmentation": [[round(v, 1) for v in pts.flatten()]], "area": round(float(area), 1),
                   "iscrowd": 0, "shape": r.shape["name"]}
            if r.also_cataract:
                ann["also_cataract"] = True
            coco_anns.append(ann)
        les = g[g.lesion != ""].lesion
        rows.append({"file": f"images/{n}", "mask_region": f"masks_region/{n}", "md5": dc.md5(src), "w": w, "h": h,
                     "n_lesions": len(les), "lesions": ";".join(sorted(set(les))),
                     **{f"has_region_{k.lower()}": int((g.region == k).any()) for k in REGION},
                     **{L: int((les == L).any()) for L in LESIONS}})
    lab = pd.DataFrame(rows)
    freq = lab[LESIONS].sum()
    lab["dominant_lesion"] = [min((L for L in LESIONS if r[L]), key=lambda L: freq[L], default="none")
                              for _, r in lab.iterrows()]
    lab["grp"] = dc.near_dup_groups([IMGS / Path(f).name for f in lab.file], max_size=12)
    lab["fold"] = dc.group_folds(lab.grp, lab.dominant_lesion)
    lab["split"] = dc.split_from_folds(lab.fold)
    lab.to_csv(OUT / "labels.csv", index=False)
    fold_of = dict(zip(lab.file, lab.fold))
    for im in coco_imgs:
        im["fold"] = int(fold_of[im["file_name"]])
    coco = {"info": {"description": "SLID lesions (xumingyu-hub/SLID), converted by build_downstream_slid_lesion.py"},
            "images": coco_imgs, "annotations": coco_anns,
            "categories": [{"id": k + 1, "name": L} for k, L in enumerate(LESIONS)]}
    (OUT / "annotations_lesion.json").write_text(json.dumps(coco), encoding="utf-8")
    dc.write_eval(TASK, lab.md5)

    per_cls = pd.DataFrame({s: lab[lab.split == s][LESIONS].sum() for s in ["train", "val", "test"]})
    per_cls["annotations"] = [(a.lesion == L).sum() for L in LESIONS]
    dup_md5 = lab.md5.duplicated().sum()
    with open(OUT / "README.md", "w", encoding="utf-8") as fh:
        fh.write(f"# {TASK}\n\nSLID slit-lamp image dataset (xumingyu-hub/SLID, GitHub): {len(lab)} slit-lamp photos, "
                 "13 lesion types (boxes; lens lesions and conjunctival injection as outlines) and anatomy outlines "
                 "(conjunctiva / cornea / pupil).\n\nTasks:\n- lesion detection, 13 classes: annotations_lesion.json (COCO)\n"
                 "- multi-label lesion classification: 0/1 lesion columns in labels.csv\n"
                 "- anatomy segmentation: masks_region (0 bg, 1 conjunctiva, 2 cornea, 3 pupil; "
                 "images lacking an outline have has_region_*=0, e.g. "
                 f"{(lab.has_region_pupil == 0).sum()} without pupil, {(lab.has_region_cornea == 0).sum()} without cornea)\n\n"
                 "Split: **image-level** — the dataset has no patient IDs, so images of the same patient/eye may fall "
                 "in different folds. Folds are grouped by near-duplicate group (loose rule of build_clusters.py, "
                 "strongest edges first, groups capped at 12 images because the fixed iris-centred framing otherwise "
                 "chains hundreds of different eyes; sampled edges are consecutive shots of the same eye) "
                 "and stratified by the image's rarest lesion; fold 0 = test, fold 1 = val, rest = train.\n\n"
                 "\"Lens dislocation/Cataract\" (4 ellipses) is counted as Lens dislocation with also_cataract=true. "
                 f"Images without any lesion: {(lab.n_lesions == 0).sum()}. Duplicate files (md5): {dup_md5}. "
                 f"Near-dup groups with >1 image: {(lab.grp.value_counts() > 1).sum()}.\n\n"
                 "The Kaggle copy (public/kaggle/slit-lamp-eye-dataset) is the same image set and is held out with it.\n\n"
                 "## Images with each lesion, per split\n\n" + per_cls.to_markdown() + "\n\n## Images per fold\n\n"
                 + lab.fold.value_counts().sort_index().to_frame("images").to_markdown() + "\n")
    print(per_cls, "\n", lab.split.value_counts().to_dict(), "groups>1:", (lab.grp.value_counts() > 1).sum(),
          "dup md5:", dup_md5)


if __name__ == "__main__":
    main()
