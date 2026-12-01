#!/usr/bin/env bash
# Run from any working directory. GPU numbers are physical CUDA IDs.
set -euo pipefail

ROOT=/data02/chujingyi/data/SAM_unet/foundation_autoprompt_20261113
SAM_PY=/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python
SAM_CLI=/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/foundation_sam_protocol.py
GPU_DISPATCH="${SAM_CLI%/*}/dispatch_foundation_sam_gpus.py"
SAM_BASELINES=/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres/fold_0/test100_15_modalities
RUN_DIR=${SAM_FORMAL_RUN:-"$ROOT/sam_protocol/train320_val80_test100_v1"}
DEFAULT_PERMIT="$ROOT/sam_protocol/balanced_errors_v6/formal_permit.json"
for trial in balanced_errors_v6 multimodal_prompt_v5 train100_val25_boundary_v3 train100_val25_spatial_v2 train100_val25_v1/gpu_readout; do
  candidate="$ROOT/sam_protocol/$trial/formal_permit.json"
  if [[ -f "$candidate" ]]; then
    DEFAULT_PERMIT="$candidate"
    break
  fi
done
PILOT_PERMIT=${SAM_PILOT_PERMIT:-"$DEFAULT_PERMIT"}
IFS=, read -ra GPU_IDS <<< "${SAM_GPU_IDS:-0,1,2,3,4,5}"
COHORT="$RUN_DIR/cohort.json"
DENSE="$RUN_DIR/dense"
RESPONSES="$RUN_DIR/responses"
SAMPLES="$RUN_DIR/samples"
NATIVE_TRAIN="$RUN_DIR/native_train"
NATIVE_VAL="$RUN_DIR/native_validation"
DISTANCE_TRAIN="$RUN_DIR/distance_train"
DISTANCE_VAL="$RUN_DIR/distance_validation"
MODELS="$RUN_DIR/models"
VAL_PREDICTIONS="$RUN_DIR/val80_predictions"
VAL="$RUN_DIR/val80"
TEST="$RUN_DIR/test100_15_modalities"
MATRIX="$TEST/manifest.json"
PERMIT="$RUN_DIR/test_permit.json"
export PYTHONPATH= PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/brats_sam_mpl
mkdir -p "$RUN_DIR/logs"

for i in "${!GPU_IDS[@]}"; do
  [[ "${GPU_IDS[$i]}" =~ ^[0-9]+$ ]] || { echo 'SAM_GPU_IDS requires physical GPU IDs' >&2; exit 2; }
  for ((j=0; j<i; j++)); do
    [[ "${GPU_IDS[$i]}" != "${GPU_IDS[$j]}" ]] || { echo 'Duplicate GPU ID' >&2; exit 2; }
  done
done

wait_all() {
  local failed=0 pid
  for pid in "$@"; do wait "$pid" || failed=1; done
  return "$failed"
}

prepare() {
  "$SAM_PY" "$SAM_CLI" prepare --root "$ROOT" --study formal \
    --pilot-permit "$PILOT_PERMIT" --output "$COHORT"
}

require_cohort() {
  [[ -f "$COHORT" ]] || { echo 'Run prepare with the passed validation authorization first' >&2; exit 2; }
}

trainer_settings() {
  "$SAM_PY" - "$COHORT" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    cohort = json.load(stream)
with open(cohort['pilot_permit']['path']) as stream:
    permit = json.load(stream)
print(permit['trainer'], permit.get('trainer_settings', {}).get('epochs', 0))
PY
}

shards() {
  local stage="$1" domain="$2" label="$3" i min_mib=8704
  shift 3
  if [[ "$domain" == gpu ]]; then
    case "$stage:$label" in
      cache-formal:*|test-predict:*_sam) min_mib=4608 ;;
      respond:*|test-predict:*_interactive) min_mib=5888 ;;
      predict-spatial:*) min_mib=4096 ;;
    esac
    /usr/bin/python3 "$GPU_DISPATCH" --gpus "$(IFS=,; echo "${GPU_IDS[*]}")" --workers "${#GPU_IDS[@]}" \
      --min-mib "$min_mib" --index-argument=--shard-index --log-prefix "$RUN_DIR/logs/$label" \
      -- "$SAM_PY" -u "$SAM_CLI" "$stage" "$@" --num-shards "${#GPU_IDS[@]}"
    return
  fi
  local pids=()
  for i in "${!GPU_IDS[@]}"; do
    "$SAM_PY" -u "$SAM_CLI" "$stage" "$@" \
      --num-shards "${#GPU_IDS[@]}" --shard-index "$i" >> "$RUN_DIR/logs/${label}_$i.log" 2>&1 &
    pids+=("$!")
  done
  wait_all "${pids[@]}"
}

cache() {
  require_cohort
  "$SAM_PY" "$SAM_CLI" reuse-pilot-cache --cohort "$COHORT" --run-dir "$RUN_DIR"
  shards cache-formal gpu formal_sam --cohort "$COHORT" --output "$DENSE" --vision-only
}

respond() {
  require_cohort
  shards respond gpu formal_interactive --cohort "$COHORT" --dense "$DENSE" --output "$RESPONSES" \
    --min-free-mib 5376
}

sample() {
  require_cohort
  local trainer epochs config
  config=$(trainer_settings)
  read -r trainer epochs <<< "$config"
  if [[ "$trainer" == gpu_spatial || "$trainer" == gpu_shape_prompt ]]; then
    shards prepare-spatial cpu native_train --cohort "$COHORT" --dense "$DENSE" --responses "$RESPONSES" \
      --output "$NATIVE_TRAIN" --split train
    shards prepare-spatial cpu native_validation --cohort "$COHORT" --dense "$DENSE" --responses "$RESPONSES" \
      --output "$NATIVE_VAL" --split validation
    if [[ "$trainer" == gpu_shape_prompt ]]; then
      shards prepare-shape cpu distance_train --cohort "$COHORT" --volumes "$NATIVE_TRAIN" \
        --output "$DISTANCE_TRAIN" --split train
      shards prepare-shape cpu distance_validation --cohort "$COHORT" --volumes "$NATIVE_VAL" \
        --output "$DISTANCE_VAL" --split validation
    fi
  else
    shards sample cpu formal_samples --cohort "$COHORT" --dense "$DENSE" --responses "$RESPONSES" --output "$SAMPLES"
  fi
}

fit() {
  require_cohort
  local trainer epochs config min_mib=4096 params=()
  config=$(trainer_settings)
  read -r trainer epochs <<< "$config"
  case "$trainer" in
    gpu_shape_prompt)
      params=(fit-shape --volumes "$NATIVE_TRAIN" --distances "$DISTANCE_TRAIN" --epochs "$epochs")
      min_mib=8704
      ;;
    gpu_spatial) params=(fit-spatial --volumes "$NATIVE_TRAIN" --epochs "$epochs") ;;
    gpu_readout)
      params=(fit-gpu --dense "$DENSE" --responses "$RESPONSES" --samples "$SAMPLES")
      min_mib=3072
      ;;
    *) echo 'Unsupported approved trainer' >&2; return 2 ;;
  esac
  /usr/bin/python3 "$GPU_DISPATCH" --gpus "$(IFS=,; echo "${GPU_IDS[*]}")" --workers 3 \
    --min-mib "$min_mib" --index-argument=--head --log-prefix "$RUN_DIR/logs/fit" \
    -- "$SAM_PY" -u "$SAM_CLI" "${params[@]}" --cohort "$COHORT" --output "$MODELS"
}

validate() {
  require_cohort
  local trainer epochs config
  config=$(trainer_settings)
  read -r trainer epochs <<< "$config"
  if [[ "$trainer" == gpu_shape_prompt ]]; then
    shards predict-shape gpu val80 --cohort "$COHORT" --volumes "$NATIVE_VAL" --distances "$DISTANCE_VAL" \
      --model "$MODELS" --output "$VAL_PREDICTIONS"
  elif [[ "$trainer" == gpu_spatial ]]; then
    shards predict-spatial gpu val80 --cohort "$COHORT" --volumes "$NATIVE_VAL" \
      --model "$MODELS" --output "$VAL_PREDICTIONS"
  else
    shards predict cpu val80 --cohort "$COHORT" --dense "$DENSE" --responses "$RESPONSES" \
      --model "$MODELS" --output "$VAL_PREDICTIONS"
  fi
  "$SAM_PY" "$SAM_CLI" score-validation --cohort "$COHORT" --truth "$ROOT/manifests/val80.json" \
    --model "$MODELS" --predictions "$VAL_PREDICTIONS" --dense "$DENSE" --responses "$RESPONSES" --output "$VAL"
  "$SAM_PY" "$SAM_CLI" permit-test --cohort "$COHORT" --model "$MODELS" --score "$VAL/score.json" --output "$PERMIT"
}

prepare_test() {
  "$SAM_PY" "$SAM_CLI" prepare-test --manifest "$ROOT/manifests/test100.deployment.json" \
    --baselines "$SAM_BASELINES" --permit "$PERMIT" --output "$MATRIX"
}

test_mask() {
  local code="${1:?Expected mask code (1–15)}" phase domain config trainer params
  [[ "$code" =~ ^([1-9]|1[0-5])$ ]] || { echo 'Invalid modality subset' >&2; exit 2; }
  require_cohort
  config=$(trainer_settings)
  read -r trainer _ <<< "$config"
  for phase in sam interactive export; do
    params=()
    domain=gpu
    if [[ "$phase" == sam ]]; then params+=(--vision-only); fi
    if [[ "$phase" == interactive ]]; then params+=(--min-free-mib 5376); fi
    if [[ "$phase" == export && "$trainer" == gpu_readout ]]; then domain=cpu; fi
    shards test-predict "$domain" "test_mask_${code}_$phase" --matrix "$MATRIX" --permit "$PERMIT" \
      --model "$MODELS" --output "$TEST" --mask-code "$code" --phase "$phase" "${params[@]}"
  done
  "$SAM_PY" "$SAM_CLI" test-score --matrix "$MATRIX" --permit "$PERMIT" --truth "$ROOT/manifests/test100.json" \
    --output "$TEST" --mask-code "$code"
}

test_all() {
  local code
  for code in 15 {1..14}; do test_mask "$code"; done
}

aggregate() {
  "$SAM_PY" "$SAM_CLI" test-summary --matrix "$MATRIX" --permit "$PERMIT" --output "$TEST"
  "$SAM_PY" - "$TEST/summary.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    result = json.load(stream)
for head in ('WT', 'TC', 'ET'):
    value = result['primary_results'][head]
    gain = result['primary_gain_pp'][head]
    print(f'mask_15 {head}: mean Dice gain {gain!s} pp '
          f'({value["n_paired"]} paired Dice, {value["n_cases"]} cases, '
          f'target {result["target_pp"][head]} pp)')
print(f'Saved test100 reports: {sys.argv[1]}')
if not result['all_targets_passed']:
    raise SystemExit(3)
PY
}

case "${1:-all}" in
  prepare|cache|respond|sample|fit|validate|prepare_test|test_all|aggregate) "$1" ;;
  test_mask) test_mask "${2:-}" ;;
  all) prepare; cache; respond; sample; fit; validate; prepare_test; test_all; aggregate ;;
  *) echo 'Usage: train320_val80_test100.sh [all|prepare|cache|respond|sample|fit|validate|prepare_test|test_all|test_mask CODE|aggregate]' >&2; exit 2 ;;
esac
