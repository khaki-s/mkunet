#!/usr/bin/env bash
set -euo pipefail

root=/data02/chujingyi/data/SAM_unet/foundation_autoprompt_20261113
run_name=${1:?Usage: bash run_sam_components.sh RUN_NAME GPU_IDS [shared|independent-directions]}
[[ "$run_name" =~ ^[a-zA-Z0-9_-]+$ ]]
IFS=, read -ra gpus <<< "${2:?Specify comma-separated physical GPU IDs}"
run="$root/sam_components/$run_name"
routing=${3:-shared}
case "$routing" in
  shared) result="$run" ;;
  independent-directions) result="$run/independent_directions" ;;
  *) exit 2 ;;
esac
py=/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python
cli=/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/foundation_sam_components.py
export PYTHONPATH= PYTHONNOUSERSITE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/brats_sam_mpl
mkdir -p "$run/logs" "$result"
profile=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("component_profile","atlas"))' "$run/correction.json")

wait_all() {
  local failed=0 pid
  for pid in "$@"; do
    wait "$pid" || failed=1
  done
  return "$failed"
}

pids=()
for split in train validation; do
  for shard in 0 1 2; do
    "$py" -u "$cli" features --cohort "$run/cohort.json" --dense "$run/dense" \
      --split "$split" --output "$run/features_$split" --num-shards 3 --shard-index "$shard" \
      --profile "$profile" --wait 3600 >> "$run/logs/features_${split}_$shard.log" 2>&1 &
    pids+=("$!")
  done
done
wait_all "${pids[@]}"

if [[ ! -f "$run/direction.joblib" ]]; then
  "$py" -u "$cli" direction --cohort "$run/cohort.json" --features "$run/features_train" \
    --output "$run/direction.joblib" 2>&1 | tee "$run/logs/direction.log"
fi

pids=()
for shard in "${!gpus[@]}"; do
  CUDA_VISIBLE_DEVICES="${gpus[$shard]}" "$py" -u "$cli" feedback --cohort "$run/cohort.json" \
    --direction "$run/direction.joblib" --config "$run/correction.json" --output "$run/feedback" \
    --num-shards "${#gpus[@]}" --shard-index "$shard" >> "$run/logs/feedback_$shard.log" 2>&1 &
  pids+=("$!")
done
wait_all "${pids[@]}"

if [[ ! -f "$result/policy.joblib" ]]; then
  "$py" -u "$cli" policy --cohort "$run/cohort.json" --direction "$run/direction.joblib" \
    --config "$run/correction.json" --feedback "$run/feedback" \
    --routing "$routing" --output "$result/policy.joblib" 2>&1 | tee "$result/policy.log"
fi
pids=()
for shard in "${!gpus[@]}"; do
  CUDA_VISIBLE_DEVICES="${gpus[$shard]}" "$py" -u "$cli" predict --cohort "$run/cohort.json" \
    --direction "$run/direction.joblib" --policy "$result/policy.joblib" --features "$run/features_validation" \
    --config "$run/correction.json" --output "$result/predictions" \
    --num-shards "${#gpus[@]}" --shard-index "$shard" >> "$result/predict_$shard.log" 2>&1 &
  pids+=("$!")
done
wait_all "${pids[@]}"

"$py" -u "$cli" score --cohort "$run/cohort.json" --policy "$result/policy.joblib" \
  --manifest "$root/manifests/val80.json" --predictions "$result/predictions" --output "$result/score.json"
