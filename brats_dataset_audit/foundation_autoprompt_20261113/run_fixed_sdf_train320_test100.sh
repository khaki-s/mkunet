#!/usr/bin/env bash
set -euo pipefail

ROOT=/data02/chujingyi/data/SAM_unet/foundation_autoprompt_20261113
REPO=/data02/chujingyi/nnUNet
SAM_PY=/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python
CLI="$REPO/scripts/brats2021_audit_v2/interactive/foundation_fixed_sdf.py"
DISPATCH="${CLI%/*}/dispatch_foundation_sam_gpus.py"
RUN=${SAM_FIXED_RUN:-"$ROOT/sam_protocol/fixed_sdf_train320_val80_test100"}
PERMIT="$RUN/method.json"
COMPARISON=${SAM_VOXEL_SCORE:-"$ROOT/sam_protocol/voxel_probability_fusion_v15/score.json"}
BASELINES=/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres/fold_0/test100_15_modalities
GPUS=${SAM_GPU_IDS:-0,1,2,3,4,5}
SHARDS=${SAM_FIXED_SHARDS:-4}
mkdir -p "$RUN/logs"
export PYTHONPATH="$REPO" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export nnUNet_raw=/data02/chujingyi/data/nnUNet_raw
export nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed
export nnUNet_results=/data02/chujingyi/data/nnUNet_results

run() {
  "$SAM_PY" -u "$CLI" "$@" --root "$ROOT" --output "$RUN" --permit "$PERMIT"
}

prepare() {
  run prepare --comparison "$COMPARISON" --baselines "$BASELINES"
}

dispatch() {
  local stage="$1" workers="$2" memory="$3" label="$4"
  shift 4
  local dispatch_args=(
    --gpus "$GPUS" --workers "$workers" --min-mib "$memory"
    --index-argument=--shard-index --log-prefix "$RUN/logs/$label"
    -- "$SAM_PY" -u "$CLI" "$stage" --root "$ROOT" --output "$RUN" --permit "$PERMIT"
    --num-shards "$workers" "$@"
  )
  /usr/bin/python3 "$DISPATCH" "${dispatch_args[@]}"
}

process() {
  local split="$1" code="$2" truth="$3" id rc=0
  local pids=() label="${split}_$code"
  for id in 0 1 2; do
    dispatch expert 2 5600 "${label}_expert_$id" --split "$split" --mask-code "$code" --expert-index "$id" &
    pids+=("$!")
  done
  for id in "${pids[@]}"; do wait "$id" || rc=1; done
  ((rc==0)) || return "$rc"
  dispatch sam "$SHARDS" 3300 "${label}_sam" --split "$split" --mask-code "$code"
  # Allow CUDA context overhead beyond the measured 5.26 GiB reserved peak.
  dispatch respond "$SHARDS" 6100 "${label}_native192" --split "$split" --mask-code "$code"
  run score --split "$split" --mask-code "$code" --truth "$ROOT/manifests/$truth.json"
}

train320() { process train 15 train320; }
val80() { process validation 15 val80; }
test_mask() { process test "${1:?Provide a modality mask code 1–15}" test100; }
summary() { run summary; }

all() {
  prepare
  test_mask 15
  train320
  val80
  local code
  for code in {1..14}; do test_mask "$code"; done
  summary
}

case "${1:-all}" in
  prepare|train320|val80|summary|all) "$1" ;;
  test_mask) test_mask "${2:-}" ;;
  *) echo 'Usage: run_fixed_sdf_train320_test100.sh [prepare|train320|val80|test_mask CODE|summary|all]' >&2; exit 2 ;;
esac
