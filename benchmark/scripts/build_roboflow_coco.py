"""Pterygium and OSSN segmentation (Roboflow Universe, CC BY 4.0) -> downstream/<task>/

  python benchmark/scripts/build_roboflow_coco.py pterygium_seg <export folder>
  python benchmark/scripts/build_roboflow_coco.py ossn_seg <export folder>

<export folder>: the COCO export of the Roboflow project (sub-folders train/, valid/, test/, each with
_annotations.coco.json): pterygium_seg = workspace master-fokss, project Pterygium_Segmentation, version 1;
ossn_seg = workspace test-dataset-4iewx, project OSSN, version 2. Roboflow adds augmented copies and duplicates;
only the images of the paper (benchmark/splits/<task>.csv, matched by file MD5) are kept, one per MD5.
Images are renamed images/<md5>.<ext>: the original OSSN file names contain patient names and are never written.
Output: images/, annotations_all.json (COCO, one category, a "fold" per image) and labels.csv (file, md5, label,
split, fold). Coordinates stay in the exported image size.
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import ds_common as dc  # noqa: E402

SPLITS = Path(__file__).resolve().parent.parent / "splits"
CAT = {"pterygium_seg": "pterygium", "ossn_seg": "ossn"}


def main():
    task, src = sys.argv[1], Path(sys.argv[2])
    sp = pd.read_csv(SPLITS / f"{task}.csv", dtype=str).set_index("md5")
    out = dc.DOWN / task
    images, anns, rows, seen = [], [], [], set()
    for part in ["train", "valid", "test"]:
        coco = json.loads((src / part / "_annotations.coco.json").read_text(encoding="utf-8"))
        by_img = {}
        for a in coco["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        for im in coco["images"]:
            p = src / part / im["file_name"]
            m = hashlib.md5(p.read_bytes()).hexdigest()
            if m not in sp.index or m in seen:
                continue
            seen.add(m)
            fn = f"images/{m}{p.suffix.lower()}"
            dc.link(p, out / fn)
            iid = len(images) + 1
            images.append(dict(id=iid, file_name=fn, width=im["width"], height=im["height"], fold=int(sp.fold[m])))
            for a in by_img.get(im["id"], []):
                anns.append(dict(id=len(anns) + 1, image_id=iid, category_id=1, bbox=a["bbox"], area=a["area"],
                                 segmentation=a["segmentation"], iscrowd=a.get("iscrowd", 0)))
            rows.append(dict(file=fn, md5=m, label="seg", split=sp.split[m], fold=sp.fold[m]))
    (out / "annotations_all.json").write_text(
        json.dumps(dict(images=images, annotations=anns, categories=[dict(id=1, name=CAT[task])])), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "labels.csv", index=False)
    print(f"{task}: {len(rows)}/{len(sp)} images, {len(anns)} annotations")


if __name__ == "__main__":
    main()