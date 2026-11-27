#!/usr/bin/env bash
set -euo pipefail

RUN=$(cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(cd -- "$RUN/../../.." && pwd)
COHORT="$ROOT/sam_protocol/balanced_errors_v6/cohort.json"
SAM_PY=/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python
SAM_CLI=/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/foundation_sam_protocol.py
DISPATCH="${SAM_CLI%/*}/dispatch_foundation_sam_gpus.py"
GPUS=${SAM_GPU_IDS:-0,1,2,3,4,5}
EXPERTS="$RUN/experts.json"
RAW="$RUN/dense_multislice"
EXPANDED="$RUN/dense_expanded"
METHOD=${1:-hard}
case "$METHOD" in
  hard) options=() ;;
  margin2) options=(--native-margin 2) ;;
  *) echo "Expected hard or margin2" >&2; exit 2 ;;
esac
OUT="$RUN/$METHOD"
mkdir -p "$OUT/logs"
export PYTHONPATH= PYTHONNOUSERSITE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/brats_sam_mpl

wait_all() {
  local p failed=0
  for p in "$@"; do wait "$p" || failed=1; done
  return "$failed"
}

cpu_shards() {
  local stage="$1" label="$2" i
  shift 2
  local pids=()
  for i in 0 1 2 3; do
    "$SAM_PY" -u "$SAM_CLI" "$stage" --cohort "$COHORT" --num-shards 4 --shard-index "$i" "$@" \
      >>"$OUT/logs/${label}_$i.log" 2>&1 &
    pids+=("$!")
  done
  wait_all "${pids[@]}"
}

while [[ "$(find "$RAW" -mindepth 2 -name sam.json 2>/dev/null | wc -l || :)" -lt 125 ]]; do
  sleep 30
done

# Concurrent pilot variants share the exact, immutable SAM3 evidence.
mkdir -p "$RUN/logs"
(
  flock 9
  for split in train validation; do
    cpu_shards expert-expand "expand_$split" --split "$split" --dense "$RAW" --experts "$EXPERTS" --output "$EXPANDED"
  done
) 9>>"$RUN/logs/expand.lock"

for split in train validation; do
  /usr/bin/python3 "$DISPATCH" --gpus "$GPUS" --workers 4 --min-mib 5520 --index-argument=--shard-index \
    --log-prefix "$OUT/logs/nninteractive_$split" -- "$SAM_PY" -u "$SAM_CLI" expert-responses \
    --cohort "$COHORT" --split "$split" --dense "$EXPANDED" --output "$OUT/responses" \
    --min-free-mib 5200 --num-shards 4 "${options[@]}"
done

cpu_shards sample sample --dense "$EXPANDED" --responses "$OUT/responses" --output "$OUT/samples"
/usr/bin/python3 "$DISPATCH" --gpus "$GPUS" --workers 3 --min-mib 3072 --index-argument=--head \
  --log-prefix "$OUT/logs/fit" -- "$SAM_PY" -u "$SAM_CLI" fit-gpu --cohort "$COHORT" \
  --dense "$EXPANDED" --responses "$OUT/responses" --samples "$OUT/samples" --output "$OUT/models"

cpu_shards predict predict --dense "$EXPANDED" --responses "$OUT/responses" --model "$OUT/models" \
  --output "$OUT/validation"

"$SAM_PY" -u "$SAM_CLI" score-validation --cohort "$COHORT" --truth "$ROOT/manifests/val80.json" \
  --dense "$EXPANDED" --responses "$OUT/responses" --model "$OUT/models" \
  --predictions "$OUT/validation" --output "$OUT/evaluation"
