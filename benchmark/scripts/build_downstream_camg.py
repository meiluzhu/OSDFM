"""CAMG infrared meibography -> external test of OSD/downstream/mgd1k_meibography/ (user 2026-10-22)

Source: public/CAMG_meibography (figshare 27601101), 100 images 888x414 with a tarsal-plate mask (roi/) and a gland mask
(seg/), both 740x350 JPEG covering the whole image frame (checked by overlay), plus per-ID clinical sheet.
  images/camg/<CAMG_###>.jpg        hardlinks to the original images
  masks_gland/camg/, masks_eyelid/camg/  0/1 PNG at the image size (bilinear upscale, threshold 128, as MGD-1K)
  labels.csv                        CAMG rows appended with split = external, source = CAMG (re-running replaces them)
  camg_clinical.csv                 ID, age, gender and the gland metrics of "CAMG dataset.xlsx"
No CAMG photo has a near-duplicate in MGD-1K, the pool or other tasks (cross_pairs.parquet); CAMG is held out of the
pool via build_pretrain.HELD_OUT. Writes downstream/eval_md5_camg.csv.
"""
import hashlib
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(os.environ.get("OSD_BENCH_ROOT", "data"))
SRC = ROOT / "public" / "CAMG_meibography" / "extracted" / "CAMG dataset" / "CAMG dataset"
OUT = ROOT / "downstream" / "mgd1k_meibography"


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def mask(p, size):
    return Image.fromarray((np.array(Image.open(p).convert("L").resize(size, Image.BILINEAR)) >= 128).astype(np.uint8))


def main():
    for d in ["images", "masks_gland", "masks_eyelid"]:
        (OUT / d / "camg").mkdir(parents=True, exist_ok=True)
    clin = pd.read_excel(SRC / "CAMG dataset.xlsx")
    # file names are irregular ("Seg 1 .jpg", "ROI 32 (2).jpg"): the first number is the ID, one file per ID.
    # "Image 449" is image 49 (overlay with Seg / ROI 49 checked); "Image / Seg / ROI 1113" are taken as ID 42, the
    # only ID without files (42.csv exists; 16 gland components = xlsx "Number of glands" 16) -- clinical row assumed
    fix = {449: 49, 1113: 42}
    img, seg, roi = ({fix.get(k, k): p for p in (SRC / d).iterdir() for k in [int(re.search(r"\d+", p.stem)[0])]}
                     for d in ("img", "seg", "roi"))
    assert set(img) == set(seg) == set(roi) == set(clin.ID) and len(clin) == 100
    rows = []
    for i in clin.ID:
        name = f"CAMG_{i:03d}"
        dst = OUT / "images" / "camg" / f"{name}.jpg"
        if not dst.exists():
            os.link(img[i], dst)
        size = Image.open(img[i]).size
        mask(seg[i], size).save(OUT / "masks_gland" / "camg" / f"{name}.png")
        mask(roi[i], size).save(OUT / "masks_eyelid" / "camg" / f"{name}.png")
        rows.append(dict(file=f"images/camg/{name}.jpg", mask_gland=f"masks_gland/camg/{name}.png",
                         mask_eyelid=f"masks_eyelid/camg/{name}.png", split="external", md5=md5(img[i]), source="CAMG"))
    new = pd.DataFrame(rows)
    lab = pd.read_csv(OUT / "labels.csv")
    if "source" not in lab:
        lab["source"] = "MGD-1K"
    lab = pd.concat([lab[lab.source != "CAMG"], new], ignore_index=True)
    lab["meiboscore"] = lab.meiboscore.astype("Int64")
    lab.to_csv(OUT / "labels.csv", index=False)
    readme = (OUT / "README.md").read_text(encoding="utf-8").split("\n## CAMG external test")[0].rstrip() + "\n"
    (OUT / "README.md").write_text(readme + (
        "\n## CAMG external test\n\n"
        f"{len(new)} rows with `split = external`, `source = CAMG` (figshare 27601101): infrared meibography of children "
        f"aged {clin.Age.min()}-{clin.Age.max()} ({clin.Gender.value_counts().to_dict()}), 888x414, a different device "
        "and population from MGD-1K. Gland and tarsal-plate (eyelid) masks only, no meiboscore. Masks were 740x350 JPEGs "
        "covering the whole frame; upscaled and thresholded to 0/1 PNG at the image size. `camg_clinical.csv` has age, "
        "gender and gland metrics per image. Source file names are irregular: image 449 = ID 49; the files numbered 1113 "
        "are taken as ID 42 (the only ID without files), so its clinical row is an assumption. No CAMG photo is a "
        "near-duplicate of MGD-1K, the pretraining pool or other tasks. Built by `_scripts/build_downstream_camg.py`; "
        "re-run it after `build_downstream_mgd1k.py`, which rewrites labels.csv and this README.\n"), encoding="utf-8")
    clin.insert(1, "file", [f"images/camg/CAMG_{i:03d}.jpg" for i in clin.ID])
    clin.to_csv(OUT / "camg_clinical.csv", index=False)
    pd.DataFrame({"md5": new.md5, "task": "mgd1k_meibography"}).to_csv(ROOT / "downstream" / "eval_md5_camg.csv", index=False)
    print(lab.groupby(["source", "split"]).size(), "\nage", clin.Age.min(), "-", clin.Age.max(), clin.Gender.value_counts().to_dict())


if __name__ == "__main__":
    main()
