"""SUSTech-SYSU corneal ulcer benchmark -> OSD/downstream/sustech_ulcer/

Source: public/SUSTech-SYSU_corneal_ulcer (Deng L. et al., "The SUSTech-SYSU dataset for automatically segmenting
and classifying corneal ulcers", Sci Data 7:23, 2020; 712 fluorescein-stained slit-lamp images, 2592x1728).
  images/<i>.jpg            hardlinks to rawImages/<i>.jpg
  masks_cornea/<i>.png      0/1 cornea mask (all 712)
  masks_ulcer/<i>.png       0/1 ulcer mask (images 359-712 only: point-flaky mixed and flaky)
  labels.csv                file, md5, category (+ _name), type (+ _name), grade, cornea_mask, ulcer_mask, grp, fold, split
Source masks are inverted (object = black): mask = pixel < 128. No patient IDs: 5 folds grouped by near-duplicate
group, stratified by category (ulcer pattern); fold 0 test, fold 1 val, rest train.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from ds_common import DOWN, PUBLIC, counts_md, group_folds, link, lp, md5, near_dup_groups, split_from_folds, write_eval  # noqa: E402

TASK = "sustech_ulcer"
SRC = (PUBLIC / "SUSTech-SYSU_corneal_ulcer" / "extracted" /
       "The-SUSTech-SYSU-dataset-for-automatically-segmenting-and-classifying-corneal-ulcers")
OUT = DOWN / TASK
CATEGORY = {0: "point-like", 1: "point-flaky_mixed", 2: "flaky"}
TYPE = {0: "no_ulcer", 1: "micro-punctate", 2: "macro-punctate", 3: "coalescent_macro-punctate", 4: "patch"}


def read_mask(p, size):
    with Image.open(lp(p)) as im:
        assert im.size == size, (p, im.size, size)
        m = np.asarray(im.convert("L")) < 128
    return m


def main():
    x = pd.read_excel(SRC / "Category information.xlsx").rename(columns={"Unnamed: 0": "orig"})
    x.columns = [c.lower() for c in x.columns]
    x["id"] = x.orig.str.replace(".jpg", "", regex=False).astype(int)
    x = x.sort_values("id").reset_index(drop=True)
    assert list(x.id) == list(range(1, 713)), "expected images 1..712"
    x["src"] = [SRC / "rawImages" / f"{i}.jpg" for i in x.id]
    assert x.src.map(Path.exists).all()
    x["category_name"], x["type_name"] = x.category.map(CATEGORY), x.type.map(TYPE)
    x["md5"] = [md5(p) for p in x.src]
    # uniform framing chains different eyes under the loose rule (one 97-image group uncapped); cap as for SLID
    x["grp"] = near_dup_groups(list(x.src), max_size=12)
    x["fold"] = group_folds(x.grp.values, x.category.values)
    x["split"] = split_from_folds(x.fold)
    for sub in ("masks_cornea", "masks_ulcer"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    cfr, ufr, outside, umask = [], [], [], []
    for r in x.itertuples():
        link(r.src, OUT / "images" / f"{r.id}.jpg")
        with Image.open(lp(r.src)) as im:
            size = im.size
        c = read_mask(SRC / "corneaLabels" / f"{r.id}.png", size)
        assert not (c[0, 0] or c[0, -1] or c[-1, 0] or c[-1, -1]), f"cornea mask {r.id}: corner is foreground"
        Image.fromarray(c.astype(np.uint8)).save(OUT / "masks_cornea" / f"{r.id}.png")
        cfr.append(c.mean())
        up = SRC / "ulcerLabels" / f"{r.id}.png"
        if up.exists():
            u = read_mask(up, size)
            Image.fromarray(u.astype(np.uint8)).save(OUT / "masks_ulcer" / f"{r.id}.png")
            ufr.append(u.mean())
            outside.append((u & ~c).sum() / max(u.sum(), 1))
            umask.append(f"masks_ulcer/{r.id}.png")
        else:
            ufr.append(np.nan)
            outside.append(np.nan)
            umask.append("")
    x["file"] = "images/" + x.id.astype(str) + ".jpg"
    x["cornea_mask"] = "masks_cornea/" + x.id.astype(str) + ".png"
    x["ulcer_mask"] = umask
    x["cornea_frac"], x["ulcer_frac"] = np.round(cfr, 5), np.round(ufr, 5)
    x["ulcer_outside_cornea"] = np.round(outside, 4)
    x["labels"] = x.category_name
    cols = ["file", "md5", "labels", "category", "category_name", "type", "type_name", "grade", "cornea_mask",
            "ulcer_mask", "cornea_frac", "ulcer_frac", "ulcer_outside_cornea", "grp", "fold", "split", "orig"]
    x[cols].to_csv(OUT / "labels.csv", index=False)
    has_u = x.ulcer_mask != ""
    multi = int((x.groupby("grp").size() > 1).sum())
    with open(OUT / "README.md", "w", encoding="utf-8") as fh:
        fh.write(
            f"# {TASK}\n\nCorneal ulcer classification and segmentation on fluorescein-stained slit-lamp photos "
            "(SUSTech-SYSU; Deng L. et al., Sci Data 7:23, 2020, https://doi.org/10.1038/s41597-020-0360-7). "
            "712 images from patients with corneal ulcers.\n\n"
            "## Labels (all from `Category information.xlsx`, Sheet1)\n"
            "- `category` (ulcer pattern, main classification target; `labels` = its name): 0 point-like, "
            "1 point-flaky mixed, 2 flaky.\n"
            "- `type` (TG pattern): 0 no ulcer, 1 micro-punctate, 2 macro-punctate, 3 coalescent macro-punctate, "
            "4 patch (>= 1 mm).\n"
            "- `grade`: 0-4 as given in the sheet (severity grade by ulcer location relative to the pupil/central "
            "cornea in the paper; check the paper before using the code meanings).\n"
            f"- `masks_cornea/` for all 712 images; `masks_ulcer/` only for {int(has_u.sum())} images (ids 359-712, "
            "point-flaky mixed + flaky; point-like images have no ulcer mask in the source). Masks are 0/1 uint8 PNG at "
            "full resolution; the source masks are inverted (object black) and were thresholded at 128.\n\n"
            "## Split\nNo patient IDs. 5 folds (seed 0) grouped by near-duplicate group (`grp`, loose rule with groups "
            "capped at 12 images; uncapped, the uniform framing chains ~100 different eyes into one group), "
            "stratified by `category`; `split` = fold 0 test, fold 1 val, rest train.\n\n"
            f"## Caveats\n- {multi} near-dup groups contain >1 image; other images of the same patient may still "
            "cross folds.\n- Category is tied to image id ranges (1-358, 359-621, 622-712); do not use ids as features.\n"
            f"- Max share of ulcer pixels outside the cornea mask: {np.nanmax(outside):.4f}.\n\n## Counts\n\n")
        fh.write(counts_md(x, "category_name") + "\n\n" + counts_md(x, "type_name") + "\n\n" + counts_md(x, "grade") + "\n")
    write_eval(TASK, x.md5)
    for c in ("category_name", "type_name", "grade"):
        print(x.groupby([c, "split"]).size().unstack(fill_value=0))
    print("ulcer masks", int(has_u.sum()), "multi grps", multi, "max outside", np.nanmax(outside),
          "cornea_frac", x.cornea_frac.describe().round(3).to_dict(), "empty ulcer", int((x.ulcer_frac == 0).sum()))


if __name__ == "__main__":
    main()
