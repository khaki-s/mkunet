#!/usr/bin/env bash
# Step 2: SAM3 + nnInteractive features on 3 GPUs (shards). Usage: bash run_step2_features.sh ["2 3 4"] [tau]
set -euo pipefail
GPUS=(${1:-2 3 4}); TAU=${2:-0.2}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LOGS=/data02/chujingyi/data/SAM_unet/foundation_autoprompt_20261113/addition_gate/logs
PY=/data02/chujingyi/.venvs/brats_foundation_prompt/bin/python
cd "$HERE"
mkdir -p "$LOGS"
N=${#GPUS[@]}
for i in "${!GPUS[@]}"; do
  ( for split in validation train test; do
      PYTHONPATH=/data02/chujingyi/nnUNet CUDA_VISIBLE_DEVICES=${GPUS[$i]} "$PY" -u features.py --split $split --tau $TAU \
        --shard-index $i --num-shards $N
    done ) 2>&1 | grep --line-buffered -v "interaction\|zoom\|refinement\|Total time\|initial prediction\|PER CENTER" \
      > "$LOGS/step2_gpu${GPUS[$i]}.log" &
done
wait
EOF_MARK=done; echo "$EOF_MARK"
