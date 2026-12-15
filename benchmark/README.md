# Benchmark data: download, build, apply the paper's splits

The evaluation images and labels are not redistributed here. This folder lets you rebuild the 20 public tasks of the
paper (14 task folders) from the original downloads, with exactly the paper's images, splits and folds.

- `splits/<task>.csv`: the images of each task and their split / fold assignment, plus grouping columns (patient,
  eye, near-duplicate group) used for the cluster bootstrap. No labels.
- `scripts/build_downstream_<task>.py`: reads the original download, writes `downstream/<task>/` with `images/`,
  masks, `labels.csv` and a `README.md` describing the task.
- `scripts/build_roboflow_coco.py`: the same for the two Roboflow Universe sets (pterygium, OSSN).
- `scripts/apply_splits.py`: keeps only the paper's images and writes the paper's split / fold into every
  `labels.csv` (the builder's own file is kept as `labels_built.csv`).
- `scripts/resize_like_paper.py`: resizes images, masks and COCO annotations exactly as for the paper.

## 1. Download

Unpack every dataset under `$OSD_BENCH_ROOT/public/` (default `./data/public/`) in the folder given below.
Please cite the original publications and respect each dataset's licence.

| Task folder | Dataset (licence) | Source | Place the unpacked download in |
|---|---|---|---|
| infectious_keratitis | Multimodal slit-lamp infectious keratitis (CC BY 4.0) | https://doi.org/10.6084/m9.figshare.28578860 | `public/Infectious_Keratitis_Multimodal/extracted/` |
| sustech_ulcer | SUSTech-SYSU (see source) | https://doi.org/10.6084/m9.figshare.c.4526675 | `public/SUSTech-SYSU_corneal_ulcer/extracted/` |
| mcoa_opacity | MCOA (CC BY) | https://doi.org/10.6084/m9.figshare.28123088 | `public/MCOA_corneal_opacity/extracted/` |
| slide_epiphora | SLID-E (CC BY 4.0) | https://doi.org/10.6084/m9.figshare.26172919 | `public/SLID-E_epiphora/` |
| slp_vld | SLP-VLD (CC BY 4.0) | https://doi.org/10.6084/m9.figshare.32592837 | `public/SLP-VLD/extracted/` |
| slid_lesion | SLID (see source) | https://github.com/xumingyu-hub/SLID | `public/SLID/` |
| catscreen_sample | CatScreen sample release (see source) | https://openreview.net/forum?id=cF7tSNAVQ6 | `public/CatScreen_sample/extracted/Data2025-main/` |
| mgd1k_meibography | MGD-1K (see source) | https://doi.org/10.1016/j.jtos.2022.06.006 | `public/MGD-1K/MGD1k-main/` |
| mgd1k_meibography (external) | CAMG (CC BY 4.0) | https://doi.org/10.6084/m9.figshare.27601101 | `public/CAMG_meibography/extracted/` |
| eyes_defy_anemia | Eyes-defy-anemia (CC BY-SA) | https://ieee-dataport.org/documents/eyes-defy-anemia | `public/kaggle/extracted/eyes-defy-anemia/` |
| slitnet_mk | SLIT-Net (CC BY-NC 4.0) | https://doi.org/10.7910/DVN/BWJJRP | `public/SLIT-Net_Duke/` |
| sdctrans_mk | SDCTrans (see source) | https://doi.org/10.1016/j.media.2025.103533 | `public/SDCTrans/` |
| tear_meniscus_seg | Multi-centre tear meniscus (CC BY 4.0) | https://doi.org/10.6084/m9.figshare.28650536 | `public/Tear_Meniscus_Multicentre/extracted/` |
| pterygium_seg | Roboflow Universe, workspace master-fokss, project Pterygium_Segmentation v1, COCO export (CC BY 4.0) | https://universe.roboflow.com | any folder (passed on the command line) |
| ossn_seg | Roboflow Universe, workspace test-dataset-4iewx, project OSSN v2, COCO export (CC BY 4.0) | https://universe.roboflow.com | any folder (passed on the command line) |

The exact sub-folders each builder expects are written at the top of the script (`SRC = ...`).

## 2. Build

```bash
export OSD_BENCH_ROOT=/path/to/data          # contains public/; downstream/ is created
pip install h5py openpyxl tabulate           # in addition to requirements.txt
cd benchmark/scripts
for t in infectious_keratitis sustech_ulcer mcoa_opacity slide_epiphora slp_vld slid_lesion catscreen \
         mgd1k camg eyes_defy_anemia slitnet_mk sdctrans_mk tear_meniscus_seg; do
  python build_downstream_$t.py                # camg after mgd1k: it adds the external set to mgd1k_meibography
done
python build_roboflow_coco.py pterygium_seg /path/to/Pterygium_Segmentation.v1.coco
python build_roboflow_coco.py ossn_seg /path/to/OSSN.v2i.coco
python apply_splits.py                       # prints, per task, how many of the paper's images were found
python resize_like_paper.py                  # -> $OSD_BENCH_ROOT/downstream_paper/
```

Then point the evaluation at `$OSD_BENCH_ROOT/downstream_paper` (`--roots public=...` or `roots.public` in
`configs/tasks.yaml`). As for the paper, images are resized to a short side of 512 pixels (tear meniscus: long side
1,024 pixels, to keep the thin meniscus), never upscaled, and masks and COCO annotations are resized with them.
