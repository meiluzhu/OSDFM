#!/usr/bin/env bash
# Pretraining launcher.  bash scripts/pretrain.sh <stageA|stageB|mae> [key=value overrides ...]
#   NGPU (default: all visible GPUs), GPU_PROFILE=48g|24g (default: from GPU memory), DATA=/path/to/OSD_pretrain
# The global batch (per-GPU batch x NGPU x accum) is kept fixed whatever the GPU count, by gradient accumulation,
# so a run can be resumed with a different number of GPUs (e.g. whatever the queue gives) without changing the recipe.
# Examples:
#   bash scripts/pretrain.sh stageA
#   bash scripts/pretrain.sh stageB init_from=runs/stageA/last.pt
#   CUDA_VISIBLE_DEVICES=0,1 NGPU=2 bash scripts/pretrain.sh stageA out_dir=runs/stageA_2gpu
set -e
cd "$(dirname "$0")/.."
STAGE=${1:?stageA|stageB|mae}; shift
# GPUs: those Slurm / the user exposed in CUDA_VISIBLE_DEVICES, else all on the machine
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then NVIS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .); else NVIS=$(nvidia-smi -L | wc -l); fi
NGPU=${NGPU:-$NVIS}
MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "${MEM_MB:-0}" -ge 40000 ]; then PROFILE=${GPU_PROFILE:-48g}; else PROFILE=${GPU_PROFILE:-24g}; fi
DATA=${DATA:?set DATA=/path/to/OSD_pretrain}
case $STAGE in
  stageA) SCRIPT=train_dino.py; CFG=configs/dino_stageA.yaml ;;
  stageB) SCRIPT=train_dino.py; CFG=configs/dino_stageB.yaml ;;
  mae)    SCRIPT=train_mae.py;  CFG=configs/mae.yaml ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
# stage B starts from the FINISHED stage A: a stage B chain queued with AFTER=<last stage A job> (afterany) would
# otherwise also start after a timed-out stage A. The last epoch's teacher snapshot exists only once A is done.
if [ "$STAGE" = stageB ] && [ -z "$ALLOW_PARTIAL_A" ] && [ ! -f runs/stageB/last.pt ]; then
  EPA=$(python -c "import yaml; print(yaml.safe_load(open('configs/dino_stageA.yaml'))['train']['epochs'])")
  FIN=runs/stageA/teacher_ep$(printf %03d "$EPA").pth
  [ -f "$FIN" ] || { echo "[stop] $FIN missing: stage A has not finished (ALLOW_PARTIAL_A=1 to start anyway)"; exit 1; }
fi
# per-GPU batch by memory (48 GB: L40S / L40 / A6000 / A100-40+, 24 GB: RTX 4090 / 3090) and global batch per stage
case $STAGE in
  stageA) GBS=512;  [ "$PROFILE" = 48g ] && BS=128 || BS=64 ;;
  stageB) GBS=128;  [ "$PROFILE" = 48g ] && BS=32  || BS=16 ;;
  mae)    GBS=1024; [ "$PROFILE" = 48g ] && BS=256 || BS=128 ;;
esac
GBS=${GBS_OVERRIDE:-$GBS}
ACCUM=$(( GBS / (BS * NGPU) )); [ $ACCUM -lt 1 ] && ACCUM=1
[ $(( BS * NGPU * ACCUM )) -ne $GBS ] && echo "[warn] global batch $(( BS * NGPU * ACCUM )) != $GBS (GPU count does not divide it)"
GPU_ARGS="train.batch_size=$BS train.accum=$ACCUM"
[ "$PROFILE" = 24g ] && export NCCL_P2P_DISABLE=1   # consumer cards: no PCIe P2P
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}   # less fragmentation (bucket sizes vary per step)
mkdir -p logs
LOG=logs/${STAGE}_$(date +%m%d_%H%M).log
echo "[launch] $STAGE on $NGPU GPU(s) ($PROFILE): batch $BS x $NGPU GPU x accum $ACCUM = $(( BS * NGPU * ACCUM )), log $LOG"
torchrun --standalone --nproc_per_node "$NGPU" $SCRIPT --config $CFG data.root=$DATA $GPU_ARGS "$@" 2>&1 | tee "$LOG"
