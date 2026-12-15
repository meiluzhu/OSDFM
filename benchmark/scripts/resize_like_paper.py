"""Resize rebuilt task folders exactly as for the paper: downstream/<task> -> downstream_paper/<task>.

  python benchmark/scripts/resize_like_paper.py [--root $OSD_BENCH_ROOT] [--tasks t1 t2]

Run after apply_splits.py. Images: short side 512 px (tear_meniscus_seg: long side 1024 px, to keep the thin
meniscus), bicubic, never upscaled, JPEG q95, file names and formats kept, raw pixel orientation (only the
eyes_defy_anemia photos carry an EXIF orientation and are rotated upright, as their masks are). Masks: nearest
neighbour to their image's new size. COCO polygons / boxes / areas and width / height columns are scaled
(orig_* = original). `resize.csv` lists the sizes. md5 columns stay the md5 of the original file.
Then evaluate with --roots public=$OSD_BENCH_ROOT/downstream_paper.
"""
import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile, ImageOps

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True  # one sdctrans_mk image lacks its last bytes (as published)
DOWN_SHORT, DOWN_LONG, JPEG_Q = 512, 1024, 95
DOWN_LONG_TASKS = {"tear_meniscus_seg"}
SIZE_COLS = [("width", "height"), ("w", "h")]
TEXT = {".csv", ".md", ".json", ".jsonl", ".txt", ".tif", ".tiff"}


def lp(p):
    s = str(Path(p).resolve())
    return s if os.name != "nt" or s.startswith("\\\\?\\") else "\\\\?\\" + s


def new_size(w, h, s):
    return max(1, round(w * s)), max(1, round(h * s))


def save_like(im, dst, ext):
    if ext in (".jpg", ".jpeg"):
        im = im.convert("RGB") if im.mode not in ("RGB", "L") else im
        im.save(dst, "JPEG", quality=JPEG_Q, optimize=True)
    elif ext in (".tif", ".tiff"):
        im.save(dst, "TIFF")  # uncompressed: any libtiff-encoded save kills the process (Pillow 12.3 / libtiff 4.7.1)
    else:
        im.save(dst, optimize=False)


def resize_any(im, size, nearest):
    if im.size == size:
        return im
    if im.mode in ("I;16", "I;16B") and not nearest:
        a = np.asarray(im).astype(np.float32)
        r = np.asarray(Image.fromarray(a, "F").resize(size, Image.BILINEAR))
        return Image.fromarray(np.clip(r + 0.5, 0, 65535).astype(np.uint16))
    if nearest or im.mode in ("1", "P", "I", "F"):
        return im.resize(size, Image.NEAREST)
    return im.resize(size, Image.BICUBIC, reducing_gap=3.0)


def down_image(args):
    """-> (w, h of the upright original, new w, new h, rotated by its EXIF orientation)"""
    src, dst, long_side = args
    with Image.open(lp(src)) as im:
        exif = im.getexif() if hasattr(im, "getexif") else {}
        o = exif.get(0x0112, 1)
        rot = o not in (0, 1)  # only eyes_defy_anemia (orientation 6, masks drawn on the upright view)
        w, h = im.size[::-1] if o in (5, 6, 7, 8) else im.size
        s = min(1.0, DOWN_LONG / max(w, h)) if long_side else min(1.0, DOWN_SHORT / min(w, h))
        dst.parent.mkdir(parents=True, exist_ok=True)
        if s == 1 and not exif:
            shutil.copyfile(lp(src), lp(dst))
            return w, h, w, h, False
        size = new_size(w, h, s)
        im.load()
        save_like(resize_any(ImageOps.exif_transpose(im) if rot else im, size, nearest=False), dst, src.suffix.lower())
        return w, h, size[0], size[1], rot


def down_mask(args):
    src, dst, size = args
    with Image.open(lp(src)) as im:
        w, h = im.size
        if size is None or (w, h) == size:
            shutil.copyfile(lp(src), lp(dst))
            return w, h, w, h
        im.load()
        out = resize_any(im, size, nearest=True)
        out.save(dst, optimize=False)
        return w, h, size[0], size[1]


def scale_coco(d, scale, sizes):
    """scale a COCO dict in place; scale / sizes keyed by image file_name"""
    ids = {}
    for im in d["images"]:
        s = scale[im["file_name"]]
        ids[im["id"]] = s
        im["width"], im["height"] = sizes[im["file_name"]]
    for a in d["annotations"]:
        s = ids[a["image_id"]] if a["image_id"] in ids else ids[int(a["image_id"])]
        if s == 1:
            continue
        num = lambda v: float(v) if isinstance(v, str) else v  # noqa: E731  slid stores numbers as strings
        bbox = json.loads(a["bbox"]) if isinstance(a["bbox"], str) else a["bbox"]
        a["bbox"] = [round(num(v) * s, 2) for v in bbox]
        seg = json.loads(a["segmentation"]) if isinstance(a.get("segmentation"), str) else a.get("segmentation")
        if seg is not None:
            assert isinstance(seg, list), "RLE segmentation not handled"
            a["segmentation"] = [[round(num(v) * s, 2) for v in poly] for poly in seg]
        if "area" in a:
            a["area"] = round(num(a["area"]) * s * s, 2)
    return d


def export_task(task, src_root, out_root):
    src, out = src_root / task, out_root / task
    imgs = sorted(p for p in (src / "images").rglob("*") if p.is_file())
    with ThreadPoolExecutor(8) as ex:
        r = list(ex.map(down_image, [(p, out / p.relative_to(src), task in DOWN_LONG_TASKS) for p in imgs],
                        chunksize=16))
    rel = [p.relative_to(src).as_posix() for p in imgs]
    sizes = {k: (v[2], v[3]) for k, v in zip(rel, r)}
    scale = {k: v[2] / v[0] for k, v in zip(rel, r)}
    by_stem = {}
    for k in rel:
        by_stem.setdefault(Path(k).stem, []).append(k)
    jobs, unmatched = [], 0
    for d in sorted(p for p in src.iterdir() if p.is_dir() and p.name.startswith("mask")):
        for m in sorted(q for q in d.rglob("*") if q.is_file()):
            k = by_stem.get(m.stem, [])
            size = None
            if len(k) == 1:
                with Image.open(lp(m)) as mm:
                    mw, mh = mm.size
                ow, oh = r[rel.index(k[0])][:2]
                same_shape = abs(mw / mh - ow / oh) < 0.01 * ow / oh  # e.g. eyes_defy masks at 800x1067
                size = sizes[k[0]] if same_shape else new_size(mw, mh, scale[k[0]])
            else:
                unmatched += 1
            dst = out / m.relative_to(src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            jobs.append((m, dst, size))
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(down_mask, jobs, chunksize=16))
    assert unmatched == 0, (task, unmatched, "masks without a unique image of the same stem")
    for f in sorted(p for p in src.iterdir() if p.is_file()):
        dst = out / f.name
        if f.suffix.lower() == ".csv":
            d = pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
            if "file" in d.columns and d.file.isin(sizes).any():
                for cw, ch in SIZE_COLS:
                    if cw in d.columns and ch in d.columns:
                        d[f"orig_{cw}"], d[f"orig_{ch}"] = d[cw], d[ch]
                        d[cw] = [sizes.get(x, (a, b))[0] for x, a, b in zip(d.file, d[cw], d[ch])]
                        d[ch] = [sizes.get(x, (a, b))[1] for x, a, b in zip(d.file, d[cw], d[ch])]
            d.to_csv(dst, index=False, encoding="utf-8-sig")
        elif f.suffix.lower() == ".json" and f.name.startswith("annotations"):
            d = json.loads(f.read_text(encoding="utf-8"))
            dst.write_text(json.dumps(scale_coco(d, scale, sizes), ensure_ascii=False), encoding="utf-8")
        elif f.suffix.lower() in TEXT or f.name == "labels_built.csv":
            shutil.copyfile(f, dst)
        else:
            raise ValueError(f"unexpected file {f}")
    n_rot = sum(v[4] for v in r)
    if n_rot:
        with open(out / "README.md", "a", encoding="utf-8") as fh:
            fh.write(f"\n## Release preprocessing note\n\n{n_rot} images carried an EXIF orientation tag; they were "
                     "rotated upright before resizing (no EXIF in the exported files), and every mask with the shape "
                     "of its upright image was resized to exactly that image's size. Image and masks therefore align "
                     "directly: no exif_transpose and no resize to the mask size are needed (this replaces the "
                     "alignment recipe above). `resize.csv` orig_w / orig_h are the upright original sizes.\n")
    rs = pd.DataFrame(dict(file=rel, orig_w=[v[0] for v in r], orig_h=[v[1] for v in r], w=[v[2] for v in r],
                           h=[v[3] for v in r], exif_rotated=[v[4] for v in r]))
    rs.to_csv(out / "resize.csv", index=False)
    print(f"{task:24s} images {len(imgs):5d} | resized {(rs.w != rs.orig_w).sum():5d} | masks {len(jobs):6d}", flush=True)
    return rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("OSD_BENCH_ROOT", "data"))
    ap.add_argument("--tasks", nargs="*", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    tasks = a.tasks or sorted(p.stem for p in (Path(__file__).resolve().parent.parent / "splits").glob("*.csv"))
    for t in tasks:
        out = root / "downstream_paper" / t
        if out.exists():
            shutil.rmtree(out)
        export_task(t, root / "downstream", root / "downstream_paper")


if __name__ == "__main__":
    main()
