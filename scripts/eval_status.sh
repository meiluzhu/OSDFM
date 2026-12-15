#!/usr/bin/env bash
# Progress of the evaluation queue (scripts/eval_all.sh): per model the items done / running / failed / interrupted /
# not started, then every failed item with the last line of its log. Read-only; run from OSDFM/ on the login node.
#   bash scripts/eval_status.sh                          # every model of configs/eval_models.txt
#   bash scripts/eval_status.sh dinov3 ospm              # some models
#   VERBOSE=1 bash scripts/eval_status.sh dinov3         # also list running / interrupted items
# failed      = log ends in a Python traceback (a released claim is retried by the next worker, which rewrites the log)
# interrupted = claimed by a job that has left the queue without finishing (time limit, scancel, node failure); the
#               next worker takes it again
# Same env as the workers for the item list: MODES, EXTRA, TASKS.
cd "$(dirname "$0")/.."
TAGS=("$@")
[ ${#TAGS[@]} -eq 0 ] && TAGS=($(grep -v -e '^[[:space:]]*#' -e '^[[:space:]]*$' configs/eval_models.txt | awk '{print $1}'))
ALIVE=" $(command -v squeue >/dev/null && squeue -u "$USER" -h -o %i | tr '\n' ' ') "

printf "%-20s %6s %8s %7s %12s %12s %6s\n" model done running failed interrupted not_started total
FAILED=(); OTHER=()
for tag in "${TAGS[@]}"; do
  items=$(NGPU=1 EVAL_LIST=1 bash scripts/eval_all.sh "$tag" none 2>/dev/null | awk 'NF == 2 && $2 != "items" {print $2}')
  [ -z "$items" ] && { echo "$tag: no item list (check configs/tasks.yaml / the python env)"; continue; }
  nd=0 nr=0 nf=0 ni=0 np=0 nt=0
  for n in $items; do
    nt=$((nt + 1)); d=logs/eval/claims/$tag/$n; log=logs/eval/${tag}_$n.log
    if [ -e "$d/done" ]; then nd=$((nd + 1))
    elif [ -f "$log" ] && grep -q '^Traceback' "$log"; then
      nf=$((nf + 1)); FAILED+=("$tag/$n | $(grep -v '^[[:space:]]*$' "$log" | tail -1 | cut -c1-150)")
    elif [ -d "$d" ]; then
      jid=; read -r jid _ 2>/dev/null < "$d/owner"   # no owner line yet: just claimed, counted as running
      if [ -z "$jid" ] || [ "$jid" = - ] || [[ "$ALIVE" == *" $jid "* ]]; then nr=$((nr + 1)); OTHER+=("running     $tag/$n (job $jid)")
      else ni=$((ni + 1)); OTHER+=("interrupted $tag/$n (job $jid)"); fi
    else np=$((np + 1)); fi
  done
  printf "%-20s %6d %8d %7d %12d %12d %6d\n" "$tag" $nd $nr $nf $ni $np $nt
done
if [ ${#FAILED[@]} -gt 0 ]; then echo; echo "failed (${#FAILED[@]}):"; printf '  %s\n' "${FAILED[@]}"; fi
if [ -n "$VERBOSE" ] && [ ${#OTHER[@]} -gt 0 ]; then echo; printf '  %s\n' "${OTHER[@]}"; fi
