#!/usr/bin/env bash
# Export LegacyV2Loss300 masks + probabilities for 15 modality subsets, sharded over GPUs.
# Usage: bash run_missing15_export.sh SPLIT ["0 1 2 3 4 5"]
# Per-(mask,case) file locks; rerunning skips finished jobs.
set -euo pipefail
SPLIT=${1:?split: train|validation|test}
GPUS=(${2:-0 1 2 3 4 5})
PER_CASE=${3:-0}   # train320: 6 -> each mask code on 128 cases
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=${BRATS_PROJECT:-/data02/chujingyi/data/SAM_unet/foundation_autoprompt_20261113}
PY=${EXPORT_PYTHON:-/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python}
export R3D_DISABLE_CUDNN=${R3D_DISABLE_CUDNN:-1}
LOGS="$PROJECT/addition_gate/logs"
mkdir -p "$LOGS"
N=${#GPUS[@]}
cd /tmp
for i in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} "$PY" -I -u "$HERE/export_missing15.py" --split "$SPLIT" \
    --project "$PROJECT" --shard-index "$i" --num-shards "$N" --per-case "$PER_CASE" \
    > "$LOGS/missing15_${SPLIT}_gpu${GPUS[$i]}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
((status == 0)) || exit "$status"
OUT=$PROJECT/sam_protocol/legacy_prob_missing15/$SPLIT
for d in "$OUT"/mask_*; do echo "$(basename "$d") $(ls "$d"/*.json 2>/dev/null | wc -l)"; done
