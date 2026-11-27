#!/usr/bin/env bash
# Step 0: export LegacyV2Loss300 (fold_0, checkpoint_best) probabilities for train320 / val80 / test100.
# 3 GPUs x 3 shards; per-case file locks make shards safe; finished cases are skipped.
# Usage: bash run_step0_export.sh [GPU list, default "2 3 4"]
set -euo pipefail
GPUS=(${1:-2 3 4})
PY=/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python
HERE=/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113/addition_gate
OUT=/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113/sam_protocol/legacy_prob_v21/probabilities
MODEL=/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres
TRAINER=nnunetv2.training.nnUNetTrainer.variants.brats2021_audit.nnUNetTrainer_BraTSAgentGeneralistV2Loss300
mkdir -p "$HERE/logs"
N=${#GPUS[@]}
for i in "${!GPUS[@]}"; do
  (
    for split in train validation test; do
      PYTHONPATH=/data02/chujingyi/nnUNet CUDA_VISIBLE_DEVICES=${GPUS[$i]} "$PY" -u "$HERE/export_probabilities.py" \
        --model "$MODEL" --trainer-module "$TRAINER" --checkpoint checkpoint_best.pth --save-probabilities \
        --split "$split" --shard-index "$i" --num-shards "$N" --output "$OUT/$split"
    done
  ) > "$HERE/logs/step0_gpu${GPUS[$i]}.log" 2>&1 &
done
wait
for split in train validation test; do
  echo "$split: $(ls "$OUT/$split"/*.json 2>/dev/null | wc -l) receipts"
done
