#!/usr/bin/env bash
# Stage-A ablations (shorter schedule: 30 epochs each), all against the same full recipe.
#   bash scripts/ablations.sh [name ...]      (default: all, one after another)
# Then evaluate each runs/abl_<name>/teacher_epXXX.pth (last epoch) with scripts/eval_all.sh (MODES=linear is enough for a first look).
cd "$(dirname "$0")/.."
set -f   # overrides contain [ ] : no filename globbing
EP=${EP:-30}
declare -A ABL=(
  [full]=""
  [std_aug]="data.augment=standard"                       # DINOv2 augmentation instead of the ophthalmic one
  [no_temporal]="data.temporal_p=0"                       # no neighbouring-frame positives
  [no_balance]="data.balance_by=none data.video_cap=0"    # uniform sampling over images
  [no_buckets]='data.buckets=[{"ratio":1.0,"global":[[224,224]],"local":[96,96]}]'   # square crops only, single size
  [no_relevance]='data.relevance_weight={"core":1.0,"related":1.0,"optional":1.0}'
  # design candidates (11-05): Sinkhorn-Knopp within each modality (cf. CDCL, MIDL 2024); Gram anchoring to the
  # original DINOv3 (cf. NVIDIA TAO teacher_source=pretrained). Not in the default list: run by name.
  [sk_mod]="loss.sk_group=modality"
  [gram_src]="gram.weight=1.0 gram.ckpt=source"
  [sk_mod_gram_src]="loss.sk_group=modality gram.weight=1.0 gram.ckpt=source"
  # anti-forgetting (11-08): feature distillation to the frozen DINOv3 (1 - cos, CLS + unmasked patches). By name.
  [distill1]="distill.weight=1.0"
  [distill03]="distill.weight=0.3"
  # anti-forgetting by the optimiser (11-08): half the learning rate / stronger layer-wise decay. By name.
  [lr_half]="optim.lr=2.5e-4"
  [ld08]="optim.layer_decay=0.8"
  # contamination check: without the 5% of the pool most similar to any downstream image (DINOv2 cosine >= 0.868,
  # list from _scripts/contamination_exclude.py); compare with full. Not in the default list: run by name.
  [no_nearest5]="data.exclude_md5=configs/exclude_nearest5.csv"
  # data scaling: random image subsets, same number of iterations as `full`
  [data10]="data.subset_frac=0.1"
  [data25]="data.subset_frac=0.25"
  [data50]="data.subset_frac=0.5"
  # data diversity (11-07): about as many images as data10 / data25, but from a random subset of whole source
  # datasets (units) instead of a random subset of images. Not in the default list: run by name.
  [src10]="data.subset_frac=0.1 data.subset_by=unit"
  [src25]="data.subset_frac=0.25 data.subset_by=unit"
  # initialisation (11-07): an ophthalmic / medical ViT-B instead of DINOv3 (weights, mean / std from
  # configs/baselines.yaml; plain ViT with absolute position embedding). Not in the default list: run by name.
  # Evaluate with the 4th argument of submit_eval.sh = vit_base_patch16_224 (mean / std are read from the teacher).
  [init_visionfm_ext]="model.baseline=visionfm_external"
  [init_biomedclip]="model.baseline=biomedclip"
)
# epoch multiplier (an epoch is subset size / batch iterations): every epoch-based schedule is scaled with it
declare -A EPX=([data10]=10 [data25]=4 [data50]=2 [src10]=10 [src25]=4)
# WU = warmup epochs before the multiplier (stage A itself uses 5); TAG = suffix of the run folder.
# Long-schedule check (11-07): EP=100 WU=5 TAG=_ep100 bash scripts/ablations.sh data10 -> runs/abl_data10_ep100,
# the same schedule as the main stage A run (runs/stageA) on a 10% image subset.
WU=${WU:-3}
TAG=${TAG:-}
NAMES=${*:-full std_aug no_temporal no_balance no_buckets no_relevance data10 data25 data50}
for n in $NAMES; do
  [ -z "${ABL[$n]+x}" ] && { echo "unknown ablation $n: ${!ABL[*]}"; exit 1; }
  m=${EPX[$n]:-1}
  SCHED="train.epochs=$(( EP * m )) train.keep_every_epochs=$(( EP * m )) optim.warmup_epochs=$(( WU * m ))"
  SCHED="$SCHED optim.freeze_backbone_epochs=$m optim.freeze_last_layer_epochs=$m teacher.temp_warmup_epochs=$(( 10 * m ))"
  bash scripts/pretrain.sh stageA out_dir=runs/abl_$n$TAG $SCHED ${ABL[$n]}
done
