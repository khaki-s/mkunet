#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
cd "$BRATS_REPO"
BRATS_LEGACY_LIB=$(dirname -- "$(dirname -- "$BRATS_LEGACY_PYTHON")")/lib
env LD_LIBRARY_PATH="$BRATS_LEGACY_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  PYTHONPATH="$BRATS_REPO" CUDA_VISIBLE_DEVICES="$BRATS_GPU" \
  "$BRATS_LEGACY_PYTHON" scripts/brats2021_audit_v2/evaluate_generalist_15_modalities.py \
  --dataset 137 --trainer nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300 \
  --model-folder "$BRATS_MODEL" --fold 0 --split val \
  --checkpoint checkpoint_best.pth --masks 15 \
  --manifest "$BRATS_SOURCE_MANIFESTS/val80_full.json" --gt "$BRATS_RAW/labelsTr" \
  --output "$BRATS_OUTPUT_ROOT/legacy_best_val80_mask15" --device cuda
