"""MGD-1K infrared meibography benchmark -> OSD/downstream/mgd1k_meibography/

Source: public/MGD-1K (Saha et al., arXiv 2205.15543; MGD1k-main release).
  images/<name>.jpg         hardlinks to the original images
  masks_gland/<name>.png    meibomian gland mask, 0/1 (source masks are anti-aliased, thresholded at 128)
  masks_eyelid/<name>.png   eyelid (tarsal plate) mask, 0/1
  labels.csv                file, meiboscore (0-3 ground truth), eye (OD/OS), lid (UPPER/LOWER), split, 6 expert gradings
Split: the official 200 meiboscore test images are the test set; the remaining images are split 700/100 train/val
(stratified by meiboscore, seed 0), dropping train/val images that are near-duplicates (loose edges) of a test image.
Also writes downstream/eval_md5_mgd1k.csv for flagging in the pretraining manifest.
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(os.environ.get("OSD_BENCH_ROOT", "data"))
SRC = ROOT / "public" / "MGD-1K" / "MGD1k-main" / "Expore MGD1k Dataset"
OUT = ROOT / "downstream" / "mgd1k_meibography"


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def main():
    for d in ["images", "masks_gland", "masks_eyelid"]:
        (OUT / d).mkdir(parents=True, exist_ok=True)
    g = pd.read_excel(SRC / "Graded Meiboscore" / "6 Round Meiboscore by MGD Experts.xlsx")
    g["stem"] = g.name.str.replace(".png", "", regex=False)
    test = {n.replace(".png", "") for n in open(SRC / "Graded Meiboscore" / "200 test Images used for Meiboscore Classification.txt").read().split()}
    imgs = {p.stem: p for p in (SRC / "Original Images").iterdir()}
    g = g[g.stem.isin(imgs)].copy()
    g["md5"] = [md5(imgs[s]) for s in g.stem]
    g["eye"], g["lid"] = g.stem.str.split("_").str[1], g.stem.str.split("_").str[2]

    # near-duplicate neighbours of the test images via the index of the authors' image pool (_index/, not released):
    # without it, the exact train images are taken from benchmark/splits/ by apply_splits.py
    g["node"] = np.arange(len(g))
    nb, tn = set(), set()
    if (ROOT / "_index" / "pairs.parquet").exists():
        cl = pd.read_parquet(ROOT / "_index" / "clusters.parquet", columns=["md5", "node"])
        node = cl.drop_duplicates("md5").set_index("md5").node
        pairs = pd.read_parquet(ROOT / "_index" / "pairs.parquet")
        sim, ham = pairs.sim.values, pairs.ham.values
        loose = ((sim >= 0.95) & (ham <= 16)) | ((sim >= 0.90) & (ham <= 12))
        nodes = cl.node.values
        ea, eb = nodes[pairs.i.values[loose]], nodes[pairs.j.values[loose]]
        g["node"] = g.md5.map(node)
        tn = set(g[g.stem.isin(test)].node.dropna())
        nb = set(eb[np.isin(ea, list(tn))]) | set(ea[np.isin(eb, list(tn))])

    g["split"] = np.where(g.stem.isin(test), "test", "train")
    # drop exact copies of test images (the source has one duplicated file) and test near-duplicates
    rest = g[(g.split == "train") & ~g.md5.isin(g[g.split == "test"].md5) & ~g.node.isin(nb | tn)]
    dropped = len(g) - len(rest) - (g.split == "test").sum()
    rest = rest.drop_duplicates("md5")
    val = rest.groupby("Ground Truth", group_keys=False).apply(
        lambda d: d.sample(frac=100 / len(rest), random_state=0))
    g.loc[val.index, "split"] = "val"
    g = g.loc[list(g[g.split == "test"].index) + list(rest.index)]

    for s in g.stem:
        dst = OUT / "images" / f"{s}.jpg"
        if not dst.exists():
            os.link(imgs[s], dst)
        for src_dir, out_dir in [("Meibomian Gland Labels", "masks_gland"), ("Eyelid Lebels", "masks_eyelid")]:
            m = np.array(Image.open(SRC / src_dir / f"{s}.png").convert("L")) >= 128
            Image.fromarray(m.astype(np.uint8)).save(OUT / out_dir / f"{s}.png")
    lab = pd.DataFrame({"file": "images/" + g.stem + ".jpg", "mask_gland": "masks_gland/" + g.stem + ".png",
                        "mask_eyelid": "masks_eyelid/" + g.stem + ".png", "meiboscore": g["Ground Truth"],
                        "eye": g.eye, "lid": g.lid, "split": g.split, "md5": g.md5})
    for c in ["O1R1", "O1R2", "O1R3", "O2R1", "O2R2", "O2R3"]:
        lab[c] = g[c].values
    lab.sort_values(["split", "file"]).to_csv(OUT / "labels.csv", index=False)
    summary = lab.groupby(["meiboscore", "split"]).size().unstack(fill_value=0)
    with open(OUT / "README.md", "w", encoding="utf-8") as fh:
        fh.write("# mgd1k_meibography\n\nMGD-1K infrared meibography (LipiView, 320 patients). Tasks: meibomian gland segmentation, "
                 "eyelid segmentation, meiboscore 0-3 classification (ground truth from 2 experts x 3 rounds; columns O1R1..O2R3).\n\n"
                 "Test = official 200 meiboscore test images. Train/val images that are near-duplicates of test were dropped "
                 f"({dropped}). Patient IDs are not available, so upper/lower lids of the same patient may fall in different splits.\n\n"
                 "Masks are 0/1 PNG (thresholded from anti-aliased source masks). Paper: Saha et al., arXiv 2205.15543.\n\n")
        fh.write(summary.to_markdown() + "\n")
    ev = set(g[g.split != "train"].md5)
    if nb or tn:  # plus their near-duplicates anywhere in the pool (only with the pool index)
        ev |= set(cl[cl.node.isin(nb | set(g[g.split != "train"].node))].md5)
    ev = pd.Series(sorted(ev))
    pd.DataFrame({"md5": ev, "task": "mgd1k_meibography"}).to_csv(ROOT / "downstream" / "eval_md5_mgd1k.csv", index=False)
    print(summary, "\ndropped near-dup of test:", dropped)


if __name__ == "__main__":
    main()
