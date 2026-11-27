#!/usr/bin/env bash
set -euo pipefail

RUN=$(cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(cd -- "$RUN/../../.." && pwd)
COHORT="$ROOT/sam_protocol/balanced_errors_v6/cohort.json"
SAM_PY=/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python
SAM_CLI=/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/foundation_sam_protocol.py
DISPATCH="${SAM_CLI%/*}/dispatch_foundation_sam_gpus.py"
GPUS=${SAM_GPU_IDS:-0,1,2,3,4,5}
PARENT="$ROOT/sam_protocol/expanded_expert_support_v9/train100_val25/dense_expanded"
ARCHIVE="$RUN/expert_masks"
DENSE="$RUN/dense"
RESPONSES="$RUN/responses"
FEATURES="$RUN/features"
SAMPLES="$RUN/samples"
MODELS="$RUN/models"
VAL="$RUN/validation"
mkdir -p "$RUN/logs"
export PYTHONPATH= PYTHONNOUSERSITE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/brats_sam_mpl

cpu_shards() {
  local stage="$1" scope="$2" index pid failed=0
  shift 2
  local pids=()
  for index in 0 1 2 3; do
    "$SAM_PY" -u "$SAM_CLI" "$stage" --cohort "$COHORT" --num-shards 4 \
      --shard-index "$index" "$@" >"$RUN/logs/${scope}_$index.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  return "$failed"
}

gpu_shards() {
  local stage="$1" scope="$2"
  shift 2
  /usr/bin/python3 "$DISPATCH" --gpus "$GPUS" --workers 4 --min-mib 5520 --index-argument=--shard-index \
    --log-prefix "$RUN/logs/$scope" -- "$SAM_PY" -u "$SAM_CLI" "$stage" \
    --cohort "$COHORT" --num-shards 4 --min-free-mib 5200 "$@"
}

prepare_split() {
  local split="$1" expected="$2"
  while [[ "$(find "$ARCHIVE/predictions" -name 'BraTS*.json' 2>/dev/null | wc -l || :)" -lt "$expected" ]]; do
    sleep 30
  done
  cpu_shards expert-modality-expand "expand_$split" --split "$split" --dense "$PARENT" \
    --archive "$ARCHIVE" --output "$DENSE"
  gpu_shards expert-responses "native_$split" --split "$split" --dense "$DENSE" \
    --output "$RESPONSES" --native-margin 2
  gpu_shards collect-expert-features "confidence_$split" --split "$split" --dense "$DENSE" \
    --responses "$RESPONSES" --output "$FEATURES"
}

prepare_split train 400
cpu_shards sample sample --dense "$DENSE" --responses "$RESPONSES" --features "$FEATURES" --output "$SAMPLES"
/usr/bin/python3 "$DISPATCH" --gpus "$GPUS" --workers 3 --min-mib 3072 --index-argument=--head \
  --log-prefix "$RUN/logs/fit" -- "$SAM_PY" -u "$SAM_CLI" fit-gpu --cohort "$COHORT" --dense "$DENSE" \
  --responses "$RESPONSES" --features "$FEATURES" --samples "$SAMPLES" --output "$MODELS"

prepare_split validation 500
cpu_shards predict predict --dense "$DENSE" --responses "$RESPONSES" --features "$FEATURES" \
  --model "$MODELS" --output "$VAL"
"$SAM_PY" -u "$SAM_CLI" score-validation --cohort "$COHORT" --truth "$ROOT/manifests/val80.json" \
  --dense "$DENSE" --responses "$RESPONSES" --model "$MODELS" --predictions "$VAL" --output "$RUN/evaluation"
