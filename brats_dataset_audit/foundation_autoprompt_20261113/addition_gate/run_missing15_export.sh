#!/usr/bin/env bash
# Export LegacyV2Loss300 masks + probabilities for 15 modality subsets, sharded over GPUs.
# Usage: bash run_missing15_export.sh SPLIT ["0 1 2 3 4 5"]
# Per-(mask,case) file locks; rerunning skips finished jobs.
set -euo pipefail
SPLIT=${1:?split: train|validation|test}
GPUS=(${2:-0 1 2 3 4 5})
PER_CASE=${3:-0}   # train320: 6 -> each mask code on 128 cases
HERE=/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113/addition_gate
PY=/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python
mkdir -p "$HERE/logs"
N=${#GPUS[@]}
cd /tmp
for i in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} "$PY" -I -u "$HERE/export_missing15.py" --split "$SPLIT" \
    --shard-index "$i" --num-shards "$N" --per-case "$PER_CASE" 2>&1 | grep --line-buffered -vi warning \
    > "$HERE/logs/missing15_${SPLIT}_gpu${GPUS[$i]}.log" &
done
wait
OUT=/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113/sam_protocol/legacy_prob_missing15/$SPLIT
for d in "$OUT"/mask_*; do echo "$(basename "$d") $(ls "$d"/*.json 2>/dev/null | wc -l)"; done
