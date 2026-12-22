# OSDFM: a foundation model for label-efficient analysis of ocular surface images

**OSDFM** is a ViT-B/16 image encoder for ocular surface images: slit-lamp photographs (white light and cobalt blue),
fluorescein-stained images, external eye photographs, infrared meibography, near-infrared and surgical images.
It was obtained by continuing the self-supervised pretraining of DINOv3 ViT-B/16 (DINO + iBOT + KoLeo objective) on
123,703 curated ocular surface images from seven imaging modalities, in two stages (stage A: low resolution,
aspect-ratio buckets; stage B: high resolution with Gram anchoring), followed by weight interpolation with the
original DINOv3 (0.7 x stage B model + 0.3 x DINOv3, ratio chosen on validation data only).

This repository contains the code for pretraining, the downstream benchmark (linear probing, frozen-backbone
segmentation, full fine-tuning, label-efficient and robustness evaluation) and the statistics used in the paper.

- Paper: *A foundation model for label-efficient analysis of ocular surface images*, arXiv:2612.33899 (https://arxiv.org/abs/2612.33899)
- Weights: https://huggingface.co/lobsterzml/OSDFM
- Code archive (Zenodo, v1.0): https://doi.org/10.5281/zenodo.25225534

## Key results

OSDFM was compared with 11 general-purpose, biomedical and ophthalmic models (12 models in total) on 23
classification, grading, regression and segmentation tasks from 16 datasets.

| | OSDFM | DINOv3 | DINOv2 |
|---|---|---|---|
| Linear probing, mean rank among 12 models (lower is better) | **2.0** | 7.5 | 7.5 |
| Frozen-backbone segmentation, mean rank | **1.8** | 4.2 | 2.4 |
| Full fine-tuning, mean rank | **2.9** | 3.0 | **2.9** |
| Fine-tuning with 10% of labels, mean AUROC (10 classification tasks) | **0.805** | 0.726 | 0.672 |
| Retained discriminative performance under the strongest degradation | **91%** | 79% | 78% |

- With frozen features, OSDFM ranked first in both linear probing and frozen segmentation.
- After full fine-tuning with all labels it matched the strongest baselines (mean rank 2.9, the same as DINOv2, within
  the critical difference of 3.5); it is not better than them in this setting.
- Ablations showed that the initialisation and the diversity of the pretraining data mattered more than its volume.

On linear probing, OSDFM was significantly better than DINOv3 on all 11 tasks (paired bootstrap, Holm-corrected).

See the paper for all tasks, 95% confidence intervals and paired tests.

## Installation

Tested with Python 3.11, PyTorch 2.6 and timm 1.0.30 on Linux with NVIDIA GPUs. timm >= 1.0.20 is required for the
DINOv3 architecture (`vit_base_patch16_dinov3.lvd1689m`).

```bash
git clone https://github.com/meiluzhu/OSDFM.git
cd OSDFM
conda create -n osdfm python=3.11 -y && conda activate osdfm
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # pick the build for your CUDA
pip install -r requirements.txt
pip install huggingface_hub    # optional: weight download
```

## Quick start: load OSDFM and extract features

The released file `osdfm_B_a070.pth` is a plain state dict (162 tensors, no classification head) for the timm model
`vit_base_patch16_dinov3.lvd1689m` (ViT-B/16 with rotary position embeddings, one class token and four register
tokens).

```python
import timm, torch
import torchvision.transforms.functional as TF
from huggingface_hub import hf_hub_download
from PIL import Image

path = hf_hub_download("lobsterzml/OSDFM", "osdfm_B_a070.pth")
model = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=False, num_classes=0,
                          dynamic_img_size=True)
model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
model.eval()

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # ImageNet normalisation (as DINOv3)

def letterbox(img, size=(384, 512)):
    """Resize with the aspect ratio kept and pad to size (H, W); both multiples of 16."""
    H, W = size
    r = min(H / img.height, W / img.width)
    nw, nh = round(img.width * r), round(img.height * r)
    canvas = Image.new("RGB", (W, H), tuple(round(m * 255) for m in MEAN))
    canvas.paste(img.resize((nw, nh), Image.BICUBIC), ((W - nw) // 2, (H - nh) // 2))
    return canvas

img = Image.open("slit_lamp.jpg").convert("RGB")
x = TF.normalize(TF.to_tensor(letterbox(img)), MEAN, STD).unsqueeze(0)

with torch.no_grad():
    tokens = model.forward_features(x)                 # [1, 5 + 24*32, 768]: class, 4 registers, patches
n = model.num_prefix_tokens                            # 5
cls_token = tokens[:, 0]                               # [1, 768]
patch_tokens = tokens[:, n:]                           # [1, 768, 768], row-major 24 x 32 grid
feature = torch.cat([cls_token, patch_tokens.mean(1)], dim=1)   # [1, 1536]: the linear-probing feature
```

Notes:

- Any input size that is a multiple of 16 works (rotary position embeddings). In the paper, images were letterboxed
  to a task-specific size, e.g. 384 x 512 for classification and 512 x 672 for segmentation.
- With `num_classes=0`, timm's `forward_head(tokens, pre_logits=True)` returns the **mean of the patch tokens**
  (timm's default pooling for this model), not the class token. Take `tokens[:, 0]` for the class token.
- The same file can be passed to every script of this repository with `--ckpt osdfm_B_a070.pth`.

## Downstream evaluation

### Task registry

Every downstream task is a folder with a `labels.csv` (one row per image) plus images and masks, declared in
[`configs/tasks.yaml`](configs/tasks.yaml):

```yaml
roots:                      # dataset roots; override with --roots public=/path
  public: /path/to/OSD_downstream_public
tasks:
  my_task:                  # classification
    root: public
    dir: my_task            # folder under the root (default: the task name)
    kind: cls               # cls | multilabel | reg | seg
    cv: 5                   # optional: use the `fold` column (0..K-1); otherwise the `split` column
    target: label           # label column (multilabel: list of columns or "prefix_*")
    classes: [a, b, c]      # optional, fixes the class order
    size: [384, 512]        # letterbox H W (default 384x512 for cls/reg, 512x672 for seg)
    external: [external]    # optional: `split` values reported as external test sets
  my_seg_task:              # segmentation
    root: public
    kind: seg
    cv: 5
    seg: {type: binary, columns: {lesion: mask_lesion}}   # or {type: index, column: mask, classes: [...]},
                                                          # or {type: coco} (annotations_all.json)
```

`labels.csv` columns:

| column | meaning |
|---|---|
| `file` | image path relative to the task folder |
| `split` | `train` / `val` / `test` (official split), or an external-set name |
| `fold` | cross-validation fold 0..K-1 (for tasks with `cv:`); test = fold k, validation = fold k+1 |
| target columns | class label, multi-label 0/1 columns, regression value, or mask paths (segmentation) |
| `patient` / `eye` / `unit` (optional) | grouping column used for the cluster bootstrap of the confidence intervals |

To add a new dataset, create such a folder and add an entry to `configs/tasks.yaml`; no code changes are needed.
Masks: `binary` = one 0/1 PNG per structure (missing file = not annotated, ignored in the loss);
`index` = one PNG of class indices; `coco` = COCO polygons. Pixels outside the image (letterbox padding) are ignored.

### Running the protocols

```bash
CKPT=osdfm_B_a070.pth

# Linear probing (classification / multi-label / regression): all CV folds or the official split,
# plus 1/5/10-shot and 1%/10% label settings over 5 random subsets
python eval_linear.py --tasks infectious_keratitis slide_epiphora --ckpt $CKPT --tag osdfm \
    --roots public=/path/to/OSD_downstream_public --shots 1 5 10 --fracs 0.01 0.1 --seeds 5

# Frozen-backbone segmentation (only the light decoder is trained); one run per split
python eval_finetune.py --task mgd1k_seg --mode frozen --ckpt $CKPT --tag osdfm \
    --roots public=/path/to/OSD_downstream_public

# Full fine-tuning; --split fold:k for one cross-validation fold, --frac 0.1 for 10% of the labels
python eval_finetune.py --task infectious_keratitis --mode finetune --split fold:0 --ckpt $CKPT --tag osdfm \
    --roots public=/path/to/OSD_downstream_public

# Robustness of linear probes to 7 image degradations x 5 severities
python eval_robust.py --tasks infectious_keratitis slid_lesion_cls --ckpt $CKPT --tag osdfm
```

- Comparison models are listed in [`configs/baselines.yaml`](configs/baselines.yaml) and selected with
  `--baseline <name>` (e.g. `dinov3`, `dinov2`, `biomedclip`); any timm model can be used with
  `--model <timm name> --pretrained`. `python scripts/download_weights.py --baselines all` fetches their weights
  (some must be downloaded by hand; see the comments in `configs/baselines.yaml`).
- All models use **one fine-tuning recipe without per-model tuning**, adapted from RETFound: AdamW, base learning
  rate 5e-3 x batch / 256 (frozen segmentation: 3e-2), layer-wise decay 0.65, weight decay 0.05, drop path 0.2,
  10 warm-up epochs and cosine decay, label smoothing 0.1, 50 epochs (segmentation 100); the epoch with the best
  validation score is evaluated on the test and external sets.
- `bash scripts/eval_all.sh <tag> <ckpt>` runs every protocol on every task (all folds) as a work queue shared by all
  visible GPUs (`MODES="linear frozen finetune"`, `TASKS=...`, `PUB=/path`); several processes or cluster jobs can
  share the same queue.
- Statistics: `python scripts/summarize.py` pools the folds' test predictions and computes cluster-bootstrap 95% CIs
  (`results/summary.csv`); `python scripts/paired_tests.py --ref <tag>` runs paired bootstrap tests against every
  other model with Holm correction.

## Pretraining

Pretraining reads a folder with `manifest.csv` and the images (`data.root` in the config, or `DATA=/path`). The
manifest has one row per image with at least `file`, `w`, `h`, `domain`, `unit` (source dataset) and `source_path`;
optional `modality`, `relevance` (`core` / `related` / `optional`) and `md5`. The pretraining images themselves are not
redistributed in full (see Data availability).

```bash
# Stage A: 100 epochs, aspect-ratio buckets (1:1, 4:3, 2:1), 128-256 tokens per global crop, global batch 512
bash scripts/pretrain.sh stageA                                   # = torchrun train_dino.py --config configs/dino_stageA.yaml
# Stage B: 20 epochs at high resolution (576-1024 tokens) with Gram anchoring, global batch 128
bash scripts/pretrain.sh stageB init_from=runs/stageA/last.pt
# Weight interpolation with the DINOv3 initialisation: theta = a * theta_B + (1 - a) * theta_DINOv3
python scripts/merge_weights.py runs/stageB/teacher_ep020.pth runs/merge/osdfm_B --alphas 0.7
#   -> runs/merge/osdfm_B_a070.pth (plain timm state dict, the released model)
```

- Any config value can be overridden on the command line (`train.epochs=50 data.temporal_p=0`). Runs resume from
  `out_dir/last.pt`; teacher snapshots are saved as `teacher_epXXX.pth` and can be evaluated directly with `--ckpt`.
- The global batch is fixed; with fewer GPUs, gradient accumulation is added automatically. The paper used a single
  48 GB GPU with bfloat16 and gradient checkpointing (stage A about 46 h, stage B about 17 h).
- `python export_backbone.py <checkpoint> <out.pth>` exports the teacher backbone of a training checkpoint as a timm
  state dict.
- `bash scripts/pretrain.sh mae` trains the MAE-OSD baseline (MAE continued on the same pool);
  `bash scripts/ablations.sh <name>` runs the 30-epoch stage A ablations (augmentations, temporal positives,
  modality balancing, aspect-ratio buckets, relevance weighting, data subsets, initialisation).
- The interpolation ratio 0.7 was selected among 0.25-0.9 with validation scores only (`scripts/dev_score.py`).

## Repository layout

```
configs/      dino_stageA.yaml, dino_stageB.yaml, mae.yaml   pretraining configs
              tasks.yaml                                     downstream task registry
              baselines.yaml                                 comparison models
osdfm/        data/ (pretraining sampler, augmentations, iBOT masks, downstream tasks)
              models/ (timm backbone wrapper, DINO/iBOT heads, segmentation decoder, MAE)
              losses.py (DINO, iBOT, KoLeo, Gram, Sinkhorn-Knopp), evaluation.py, utils.py
train_dino.py, train_mae.py                                  pretraining
eval_linear.py, eval_finetune.py, eval_robust.py             downstream protocols
export_backbone.py                                           checkpoint -> timm state dict
scripts/      pretrain.sh, ablations.sh, eval_all.sh, merge_weights.py, summarize.py, paired_tests.py,
              dev_score.py, extra_analyses.py, download_weights.py
benchmark/    download links, preprocessing scripts and split files of the evaluation datasets
```

## Data availability

- **Evaluation data.** The 16 public evaluation datasets are available from their original sources and are not
  redistributed here. [`benchmark/`](benchmark/) lists the download links and contains the preprocessing scripts and
  the paper's split files (images, splits and folds of every task, without labels), so that the 20 public tasks can be
  rebuilt exactly as in the paper.
- **Pretraining data.** The pretraining images whose licences permit redistribution, the list of all pretraining
  sources (URLs, DOIs or PubMed Central identifiers) and the file hashes of all pretraining images are available on
  Zenodo: https://doi.org/10.5281/zenodo.24588588.
- **In-house data.** The three in-house evaluation datasets of the paper are not publicly available because they
  contain patient data; de-identified data can be requested from the corresponding author for non-commercial academic
  research, subject to ethics approval and a data use agreement.
- **Weights.** All models of the paper (OSDFM, OSDFM-A, OSDFM-B, MAE-OSD and the ablation models) are available at
  https://huggingface.co/lobsterzml/OSDFM.
## License

- Code: MIT License (see [`LICENSE`](LICENSE)).
- Weights: OSDFM is derived from DINOv3 and its weights are released under the
  [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/); use is subject to its terms.
  Weights of the comparison models are subject to their own licences.
- OSDFM is intended for research. It is not a medical device and has not been validated for clinical decision-making.

## Citation

```bibtex
@misc{zhu2026osdfm,
  title   = {A foundation model for label-efficient analysis of ocular surface images},
  author  = {Zhu, Meilu and Wang, Zhiwei and Li, Yuxing and Mao, Axiu and Mou, Pei and Chen, Liang and Tang, Shiyi and Song, Jian and Liu, Zhiyong and Liu, Min and Tam, Vincent and Lee, Allie and Lam, Edmund Y.},
  year    = {2026},
  eprint  = {2612.33899},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi     = {10.48550/arXiv.2612.33899},
  url     = {https://arxiv.org/abs/2612.33899}
}
```

## Acknowledgements

OSDFM builds on [DINOv3](https://github.com/facebookresearch/dinov3) (initialisation, Gram anchoring) and the DINOv2
training objective, and uses [timm](https://github.com/huggingface/pytorch-image-models) for the model definitions.
The fine-tuning recipe follows [RETFound](https://github.com/rmaphoh/RETFound_MAE). We thank the providers of the
public datasets listed above.
