#!/usr/bin/env bash
# Evaluate one backbone on all downstream tasks. Items: linear probe per cls / multilabel / reg task (all its splits in
# one process), frozen-backbone segmentation and full fine-tuning per (task, split) -- every CV fold of the tasks with
# `cv:` in configs/tasks.yaml, else the official split; EXTRA=1 adds their extra_splits (country / leave-one-centre-out).
#   bash scripts/eval_all.sh <tag> <ckpt|none|baseline> [timm model name]
#   bash scripts/eval_all.sh osdfm_B runs/stageB/osdfm_vitb16.pth
#   bash scripts/eval_all.sh dinov2 baseline                     # a baseline of configs/baselines.yaml (tag = its name)
#   bash scripts/eval_all.sh dinov3 none vit_base_patch16_dinov3.lvd1689m     # any timm model with timm weights
#   bash scripts/eval_all.sh mae_osd runs/mae/encoder_ep100.pth vit_base_patch16_224.mae
# Work queue: every visible GPU takes the next unclaimed item (claim = mkdir logs/eval/claims/<tag>/<item>, atomic), so
# any number of processes / Slurm jobs can drain the same list together. Finished items
# are marked done; items of a crashed or timed-out job are taken again by the next worker; the python scripts also skip
# runs whose predictions exist (--overwrite to redo). Start over for a model: rm -r logs/eval/claims/<tag>
# env: PUB=... MODES="linear frozen finetune" EXTRA=1 TASKS="t1 t2" (subset) NGPU
#      FT_FRACS="0.1 0.01" FT_SEEDS=3 -> also label-fraction fine-tuning of the cls / multilabel / reg tasks on their
#      main splits (CV folds or official, never extra_splits), seeds 0..FT_SEEDS-1 (the subset differs per seed)
#      EVAL_LIST=1 -> print the items;  EVAL_INDEX=i -> run item i only, in the foreground, without claiming
set -e
cd "$(dirname "$0")/.."
TAG=${1:?tag}; CKPT=${2:?ckpt, none or baseline}; MODEL=${3:-vit_base_patch16_dinov3.lvd1689m}
PUB=${PUB:?set PUB=/path/to/OSD_downstream_public}
# GPU ids: those Slurm / the user exposed in CUDA_VISIBLE_DEVICES, else all on the machine
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"; else GPUS=($(seq 0 $(( $(nvidia-smi -L | wc -l) - 1 )))); fi
NGPU=${NGPU:-${#GPUS[@]}}
MODES=${MODES:-"linear frozen finetune"}
ROOTS="--roots public=$PUB"
if [ "$CKPT" = "baseline" ]; then W="--baseline $TAG"
elif [ "$CKPT" = "none" ]; then W="--model $MODEL --pretrained"; else W="--model $MODEL --ckpt $CKPT"; fi
CPUS=$(python -c "from osdfm.utils import cpu_count; print(cpu_count())")
[ -n "$EVAL_INDEX" ] && NGPU=1
WORKERS=$(( CPUS / NGPU - 1 )); [ $WORKERS -gt 12 ] && WORKERS=12; [ $WORKERS -lt 1 ] && WORKERS=1

CLS="slide_epiphora slp_vld infectious_keratitis sustech_ulcer_cls mcoa_opacity_cls mgd1k_meiboscore catscreen_sample
     eyes_defy_anemia_cls eyes_defy_anemia_hgb slid_lesion_cls"
SEG="sustech_ulcer_seg slitnet_mk sdctrans_mk tear_meniscus_seg eyes_defy_anemia_seg mcoa_opacity_seg mgd1k_seg
     slid_region_seg pterygium_seg ossn_seg"
TASKS=${TASKS:-$(echo $CLS $SEG)}
mkdir -p logs/eval

# kind, has-extra-splits flag and evaluation splits of every task
declare -A KIND XTRA SPLITS MAIN
while read -r t k x s; do s=${s%$'\r'}; KIND[$t]=$k; XTRA[$t]=$x; SPLITS[$t]=${s%%|*}; MAIN[$t]=${s##*|}; done < <(python -c "
import sys
from osdfm.data.downstream import eval_splits, load_tasks
ex = bool(sys.argv[1])
for t, v in load_tasks('configs/tasks.yaml')[1].items():
    print(t, v['kind'], int(ex and bool(v.get('extra_splits'))), ' '.join(eval_splits(v, ex)) + '|' + ' '.join(eval_splits(v, False)))" "${EXTRA:-}")

# item list: NAMES[i] / CMDS[i]
NAMES=(); CMDS=()
add() { NAMES+=("$1"); CMDS+=("$2"); }
for m in $MODES; do
  for t in $TASKS; do
    [ -z "${KIND[$t]}" ] && { echo "unknown task $t"; exit 1; }
    case $m in
      linear)   # features are extracted once per task; few-shot + label fractions, 5 seeds
        # with EXTRA=1 a task with extra_splits is its own item (lin_<task>_extra): lin_<task> may already be done
        # without them; eval_linear.py skips the splits whose predictions exist
        if [ "${KIND[$t]}" != seg ]; then
          add lin_$t$([ "${XTRA[$t]}" = 1 ] && echo _extra) "python eval_linear.py --tasks $t $W $ROOTS --tag $TAG --workers $WORKERS --shots 1 5 10 --fracs 0.01 0.1 --seeds 5 ${EXTRA:+--extra}"
        fi ;;
      frozen|finetune)   # frozen: segmentation only (frozen backbone + light decoder)
        if [ $m = finetune ] || [ "${KIND[$t]}" = seg ]; then
          for sp in ${SPLITS[$t]}; do
            add $([ $m = frozen ] && echo fz || echo ft)_${t}_${sp//[:=]/-} "python eval_finetune.py --task $t --mode $m --split $sp $W $ROOTS --tag $TAG --workers $WORKERS"
          done
        fi
        if [ $m = finetune ] && [ "${KIND[$t]}" != seg ] && [ -n "$FT_FRACS" ]; then   # label-fraction fine-tuning
          for f in $FT_FRACS; do for s in $(seq 0 $(( ${FT_SEEDS:-1} - 1 ))); do for sp in ${MAIN[$t]}; do
            add ft_${t}_${sp//[:=]/-}_frac${f}_s$s "python eval_finetune.py --task $t --mode finetune --split $sp --frac $f --seed $s $W $ROOTS --tag $TAG --workers $WORKERS"
          done; done; done
        fi ;;
    esac
  done
done

if [ -n "$EVAL_LIST" ]; then for i in "${!NAMES[@]}"; do echo "$i ${NAMES[$i]}"; done; echo "${#NAMES[@]} items"; exit 0; fi
if [ -n "$EVAL_INDEX" ]; then
  [ "$EVAL_INDEX" -ge ${#NAMES[@]} ] && { echo "EVAL_INDEX $EVAL_INDEX: only ${#NAMES[@]} items"; exit 0; }
  echo "[item $EVAL_INDEX] ${NAMES[$EVAL_INDEX]}"
  ${CMDS[$EVAL_INDEX]} 2>&1 | tee "logs/eval/${TAG}_${NAMES[$EVAL_INDEX]}.log"
  exit ${PIPESTATUS[0]}
fi

CLAIMS=logs/eval/claims/$TAG
mkdir -p "$CLAIMS"
owner() { echo "${SLURM_JOB_ID:--} $(hostname) $BASHPID" > "$1/owner"; }   # job id "-" outside Slurm
claim() {  # 0 = this process now owns item $1
  local d=$CLAIMS/$1 jid host pid
  mkdir "$d" 2>/dev/null && { owner "$d"; return 0; }
  [ -e "$d/done" ] && return 1
  read -r jid host pid 2>/dev/null < "$d/owner" || return 1       # owner file not written yet: busy
  if [ "$jid" != - ]; then   # owned by a Slurm job: free again once that job has left the queue
    squeue -h -j "$jid" 2>/dev/null | grep -q . && return 1
  else                     # owned by a plain process: free again once it is gone (only checkable on its host)
    { [ "$host" != "$(hostname)" ] || kill -0 "$pid" 2>/dev/null; } && return 1
  fi
  rm -rf "$d" && mkdir "$d" 2>/dev/null && { echo "[retry] $1 (previous owner: job $jid on $host)"; owner "$d"; }
}
drain() {  # one loop per GPU: run every item nobody else has taken
  local gpu=$1 i n
  for i in "${!NAMES[@]}"; do
    n=${NAMES[$i]}
    claim "$n" || continue
    echo "$(date '+%m-%d %H:%M') [gpu $gpu] $n"
    if CUDA_VISIBLE_DEVICES=$gpu ${CMDS[$i]} > "logs/eval/${TAG}_$n.log" 2>&1; then touch "$CLAIMS/$n/done"
    else echo "$(date '+%m-%d %H:%M') [failed] $n -> logs/eval/${TAG}_$n.log"; fi
  done
}
for g in "${GPUS[@]:0:$NGPU}"; do drain "$g" & sleep 1; done
wait
done_n=0; for n in "${NAMES[@]}"; do [ -e "$CLAIMS/$n/done" ] && done_n=$(( done_n + 1 )); done
echo "$TAG: $done_n / ${#NAMES[@]} items done (claims: $CLAIMS) -> results/linear, results/finetune, logs/eval/${TAG}_*.log"
