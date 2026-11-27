#!/usr/bin/env bash
# Full train320/val80 run. No test predictions are launched by this script.
# Usage: bash run_sam_domain_train_val.sh GPU_A GPU_B NEW_RUN_DIRECTORY
set -euo pipefail
if [[ $# -ne 3 || "$1" == "$2" || ! "$1" =~ ^[0-9]+$ || ! "$2" =~ ^[0-9]+$ ]]; then
  echo "Usage: bash $0 GPU_A GPU_B NEW_RUN_DIRECTORY" >&2
  exit 2
fi
BRATS_GPU_A="$1"
BRATS_GPU_B="$2"
BRATS_RUN="$3"
BRATS_ROOT=/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113
BRATS_PY=/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python
BRATS_CLI=/data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/foundation_sam_domain.py
if [[ -e "$BRATS_RUN/decoder" ]]; then
  echo "Training output already exists: $BRATS_RUN/decoder. Preserve it and choose a new run directory." >&2
  exit 2
fi
mkdir -p "$BRATS_RUN/logs"
export PYTHONPATH=""
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
BRATS_CHILDREN=()
stop_children() {
  for brats_pid in "${BRATS_CHILDREN[@]}"; do
    kill -TERM "$brats_pid" 2>/dev/null || true
  done
}
trap 'stop_children; exit 130' INT TERM
run_step() {
  "$@" &
  local brats_pid=$!
  BRATS_CHILDREN=("$brats_pid")
  local brats_status=0
  wait "$brats_pid" || brats_status=$?
  BRATS_CHILDREN=()
  return "$brats_status"
}
cache_split() {
  local brats_name="$1" brats_manifest="$2"
  echo "Caching $brats_name: GPUs $BRATS_GPU_A,$BRATS_GPU_B, official SAM1008, complete native slices."
  CUDA_VISIBLE_DEVICES="$BRATS_GPU_A" "$BRATS_PY" -u "$BRATS_CLI" cache \
    --manifest "$brats_manifest" --output "$BRATS_RUN/cache_$brats_name/shard0" \
    --heads WT --num-shards 2 --shard-index 0 \
    > "$BRATS_RUN/logs/cache_${brats_name}_0.log" 2>&1 &
  local brats_pid_a=$!
  CUDA_VISIBLE_DEVICES="$BRATS_GPU_B" "$BRATS_PY" -u "$BRATS_CLI" cache \
    --manifest "$brats_manifest" --output "$BRATS_RUN/cache_$brats_name/shard1" \
    --heads WT --num-shards 2 --shard-index 1 \
    > "$BRATS_RUN/logs/cache_${brats_name}_1.log" 2>&1 &
  local brats_pid_b=$!
  BRATS_CHILDREN=("$brats_pid_a" "$brats_pid_b")
  local brats_status=0
  wait "$brats_pid_a" || { brats_status=1; stop_children; }
  wait "$brats_pid_b" || brats_status=1
  BRATS_CHILDREN=()
  if [[ "$brats_status" -ne 0 ]]; then
    echo "Cache failed. Inspect $BRATS_RUN/logs/cache_${brats_name}_*.log; completed features remain reusable." >&2
    exit 1
  fi
  "$BRATS_PY" "$BRATS_CLI" merge-cache \
    --caches "$BRATS_RUN/cache_$brats_name/shard0/cache.json" "$BRATS_RUN/cache_$brats_name/shard1/cache.json" \
    --output "$BRATS_RUN/cache_$brats_name/cache.json"
}
cache_split train "$BRATS_ROOT/manifests/train320.json"
cache_split val "$BRATS_ROOT/manifests/val80.deployment.json"
echo "Training the same SAM decoder with two-rank DDP; global batch 2 x 4 = 8."
run_step env CUDA_VISIBLE_DEVICES="$BRATS_GPU_A,$BRATS_GPU_B" "$BRATS_PY" -m torch.distributed.run \
  --standalone --nproc_per_node=2 "$BRATS_CLI" train \
  --train-cache "$BRATS_RUN/cache_train/cache.json" \
  --val-cache "$BRATS_RUN/cache_val/cache.json" \
  --val-manifest "$BRATS_ROOT/manifests/val80.json" \
  --output "$BRATS_RUN/decoder" --epochs 30 --accumulate 4 \
  > "$BRATS_RUN/logs/train.log" 2>&1
run_step env CUDA_VISIBLE_DEVICES="$BRATS_GPU_A" "$BRATS_PY" "$BRATS_CLI" predict \
  --cache "$BRATS_RUN/cache_val/cache.json" \
  --checkpoint "$BRATS_RUN/decoder/checkpoint_best.pth" \
  --output "$BRATS_RUN/val80" > "$BRATS_RUN/logs/predict_val80.log" 2>&1
"$BRATS_PY" "$BRATS_CLI" score --predictions "$BRATS_RUN/val80/predictions.json" \
  --manifest "$BRATS_ROOT/manifests/val80.json" --output "$BRATS_RUN/val80_scores"
echo "Completed: $BRATS_RUN/val80_scores/score.json. WT gain must be positive; alpha=0 is no improvement."
