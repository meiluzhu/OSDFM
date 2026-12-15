"""Multicentre tear meniscus segmentation benchmark -> OSD/downstream/tear_meniscus_seg/

Source: public/Tear_Meniscus_Multicentre ("Pixel-Level Tear Meniscus Segmentation Dataset with Multimodal Imaging",
Chen, Wang, Xu, Xiao, Wang, Huang, Yang, Dai; figshare 10.6084/m9.figshare.28650536, CC BY 4.0): 1693 colour +
1739 infrared images from five centres, Open DataSet2/<subset>/{Original,Label}/<name>.PNG.
  images/<name>.png             hardlinks to the originals
  masks/<name>.png              class index: 0 background, 1 tear meniscus, 2 central disc (labels thresholded at 128)
  labels.csv                    file, md5, mask, centre, modality, grp, fold, split, label_format, n_disc, ...
Every source label holds the meniscus strip plus one filled disc (~70-90 px) near the corneal centre (a reference mark
drawn by the annotators, probably for height measurement); the two are told apart by shape (round, <= 150 px).
Splits: leave-one-centre-out on column `centre` (the five subsets, taken to be the five centres) and, within each
centre, 5 folds grouped by near-duplicate group (fold 0 test, fold 1 val, rest train -> `split`).
Colour1 labels are not PNGs: 730 are LZW TIFFs (predictor 2) on which Pillow's TIFF decoders crash the process, 92
are JPEGs. The TIFFs are decoded here with a pure-Python LZW decoder (strip layout from the header, which Pillow
parses safely); never call Image.load() on them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from ds_common import DOWN, PUBLIC, counts_md, group_folds, link, lp, md5, near_dup_groups, write_eval  # noqa: E402

TASK = "tear_meniscus_seg"
SRC = PUBLIC / "Tear_Meniscus_Multicentre" / "extracted" / "Open DataSet" / "Open DataSet2"
OUT = DOWN / TASK
SUBSETS = {"Colour1": "colour", "Colour2": "colour", "Infrared1": "infrared", "Infrared2": "infrared",
           "Infrared3": "infrared"}


def lzw_decode(data):
    """TIFF LZW (MSB-first codes, 9-12 bits, early change)"""
    table = [bytes([i]) for i in range(256)] + [b"", b""]
    out, prev = bytearray(), None
    pos, nbits, total = 0, 9, len(data) * 8
    data = bytes(data) + b"\0\0\0"
    while pos + nbits <= total:
        b = pos >> 3
        code = (int.from_bytes(data[b:b + 3], "big") >> (24 - (pos & 7) - nbits)) & ((1 << nbits) - 1)
        pos += nbits
        if code == 256:
            table, nbits, prev = table[:258], 9, None
            continue
        if code == 257:
            break
        if prev is None:
            entry = table[code]
        else:
            entry = table[code] if code < len(table) else prev + prev[:1]
            table.append(prev + entry[:1])
        out += entry
        prev = entry
        if len(table) + 1 >= (1 << nbits) and nbits < 12:
            nbits += 1
    return bytes(out)


def read_lzw_tiff(p):
    im = Image.open(lp(p))  # header only
    t = im.tag_v2
    w, h, spp = t[256], t[257], t.get(277, 1)
    assert t[259] == 5 and t.get(284, 1) == 1 and set(t[258]) == {8}, (p, dict(t))
    rows = t.get(278, h)
    raw = open(lp(p), "rb").read()
    buf = bytearray()
    for off, n in zip(t[273], t[279]):
        s = lzw_decode(raw[off:off + n])
        r = min(rows, h - len(buf) // (w * spp))
        buf += s[:r * w * spp].ljust(r * w * spp, b"\0")
    a = np.frombuffer(bytes(buf), np.uint8).reshape(h, w, spp)
    if t.get(317, 1) == 2:
        a = np.cumsum(a, axis=1, dtype=np.uint8)  # horizontal differencing, wraps mod 256
    return a


def read_label(p):
    head = open(lp(p), "rb").read(4)
    if head[:2] in (b"II", b"MM"):
        return read_lzw_tiff(p).mean(-1) >= 128, "tiff_lzw"
    with Image.open(lp(p)) as im:
        fmt = "png" if head.startswith(b"\x89PNG") else "jpeg"
        return np.asarray(im.convert("L")) >= 128, fmt


def split_disc(m):
    """class-index mask: round compact components -> 2 (central disc), the rest -> 1 (meniscus)"""
    lab, n = ndimage.label(m)
    out = m.astype(np.uint8)
    n_disc = 0
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        fill = (lab[sl] == i).sum() / (h * w)
        if max(h, w) <= 150 and abs(h - w) <= max(4, 0.12 * max(h, w)) and 0.68 <= fill <= 0.9 and h >= 30:
            out[lab == i] = 2
            n_disc += 1
    return out, n_disc, n - n_disc


def main():
    rows = []
    for s, mod in SUBSETS.items():
        for p in sorted((SRC / s / "Original").iterdir()):
            rows.append(dict(name=p.stem, centre=s, modality=mod, src=p, label=SRC / s / "Label" / p.name))
    d = pd.DataFrame(rows)
    assert d.label.map(Path.exists).all()
    d["md5"] = [md5(p) for p in d.src]
    # fixed framing chains most of the set into one group under the loose rule (2080 images uncapped); cap as for SLID
    d["grp"] = near_dup_groups(list(d.src), max_size=12)
    d["fold"] = -1
    for c in SUBSETS:
        m = d.centre == c
        d.loc[m, "fold"] = group_folds(d.grp[m].values)
    d["split"] = np.where(d.fold == 0, "test", np.where(d.fold == 1, "val", "train"))
    (OUT / "masks").mkdir(parents=True, exist_ok=True)
    fmts, area, bad, discs, men = [], [], [], [], []
    for r in d.itertuples():
        link(r.src, OUT / "images" / f"{r.name}.png")
        m, fmt = read_label(r.label)
        with Image.open(lp(r.src)) as im:
            if m.shape != im.size[::-1]:
                bad.append(r.name)
        cm, nd, nm = split_disc(m)
        Image.fromarray(cm).save(OUT / "masks" / f"{r.name}.png")
        fmts.append(fmt)
        area.append((cm == 1).mean())
        discs.append(nd)
        men.append(nm)
    d["label_format"], d["mask_frac"], d["n_disc"], d["n_meniscus_parts"] = fmts, np.round(area, 5), discs, men
    lab = pd.DataFrame({"file": "images/" + d.name + ".png", "md5": d.md5,
                        "labels": np.where(d.n_disc > 0, "tear_meniscus;central_disc", "tear_meniscus"),
                        "mask": "masks/" + d.name + ".png", "centre": d.centre, "modality": d.modality,
                        "grp": d.grp, "fold": d.fold, "split": d.split, "label_format": d.label_format,
                        "mask_frac": d.mask_frac, "n_disc": d.n_disc, "n_meniscus_parts": d.n_meniscus_parts})
    lab.to_csv(OUT / "labels.csv", index=False)
    cross = d.groupby("grp").centre.nunique()
    n_cross = int((cross > 1).sum())
    multi = int((d.groupby("grp").size() > 1).sum())
    empty = int((d.mask_frac == 0).sum())
    print("n_disc", d.n_disc.value_counts().to_dict(), "meniscus parts", d.n_meniscus_parts.value_counts().to_dict())
    with open(OUT / "README.md", "w", encoding="utf-8") as fh:
        fh.write(
            f"# {TASK}\n\nTear meniscus segmentation, colour and infrared tear-meniscus photos from five centres "
            "(\"Pixel-Level Tear Meniscus Segmentation Dataset with Multimodal Imaging\", Chen X, Wang K, Xu K, Xiao C, "
            "Wang Y, Huang S, Yang W, Dai Q; figshare https://doi.org/10.6084/m9.figshare.28650536, CC BY 4.0). "
            "Labels by ophthalmologists.\n\n"
            "Masks: `masks/<name>.png`, class index 0 background / 1 tear meniscus / 2 central disc. Every source label "
            "contains the meniscus strip plus one filled disc of ~70-90 px near the corneal centre (an annotation "
            "reference mark, presumably for meniscus-height measurement); the disc is separated by shape "
            "(round, <= 150 px). Evaluate meniscus segmentation on class 1; `mask_frac` = class-1 area fraction. "
            f"Labels with n_disc != 1: {int((d.n_disc != 1).sum())}; with >1 meniscus component: "
            f"{int((d.n_meniscus_parts > 1).sum())}; with no meniscus pixel: {int((d.n_meniscus_parts == 0).sum())}.\n\n"
            "## Splits\n- **Leave-one-centre-out** (main protocol): column `centre` = source subset "
            "(Colour1, Colour2, Infrared1, Infrared2, Infrared3). The figshare record says five centres and has five "
            "subsets; the subset-to-centre mapping is assumed, not documented.\n"
            "- **Within-centre 5-fold** (`fold`, seed 0), grouped by near-duplicate group (`grp`, loose rule of "
            "build_clusters.py, groups capped at 12 images: uncapped, the fixed framing chains 2,080 images into one "
            "group); `split` = fold 0 test, fold 1 val, rest train.\n\n"
            "## Caveats\n- No patient IDs; consecutive frames of one eye may sit in different folds unless they are "
            f"near-duplicates. {multi} near-dup groups have >1 image; {n_cross} groups span more than one centre.\n"
            "- Colour1 labels are mislabelled files: 730 LZW TIFFs and 92 JPEGs with a .PNG extension "
            "(`label_format`). Pillow's TIFF decoders crash on the TIFFs; they were decoded with a pure-Python LZW "
            "decoder. JPEG labels are lossy, so their mask edges are slightly noisy after thresholding.\n"
            f"- Images with an empty mask: {empty}. Size mismatches image/mask: {len(bad)}.\n\n## Counts\n\n")
        fh.write(counts_md(lab, "centre") + "\n")
    write_eval(TASK, d.md5)
    print(lab.groupby(["centre", "split"]).size().unstack(fill_value=0))
    print(pd.Series(fmts).value_counts().to_dict(), "multi-groups", multi, "cross-centre groups", n_cross,
          "empty masks", empty, "size mismatch", bad[:5], len(bad))
    print(d.groupby(["centre", "label_format"]).mask_frac.describe().round(4))


if __name__ == "__main__":
    main()
