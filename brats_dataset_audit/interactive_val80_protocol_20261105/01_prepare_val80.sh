#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
run_nni check --protocol "$BRATS_PROTOCOL" --device cuda:0
if [[ ! -f "$BRATS_OUTPUT_ROOT/manifests/val80.json" ]]; then
  run_nni prepare --split validation --source-manifest "$BRATS_SOURCE_MANIFESTS/val80_full.json" \
    --splits-file "$BRATS_SPLITS" --fold 0 \
    --predictions "$BRATS_OUTPUT_ROOT/legacy_best_val80_mask15/predictions/mask_15" \
    --prediction-provenance "$BRATS_OUTPUT_ROOT/legacy_best_val80_mask15/manifest.json" \
    --gt "$BRATS_RAW/labelsTr" --output "$BRATS_OUTPUT_ROOT/manifests/val80.json"
else
  echo 'Prepared val80 manifest already exists. run will verify its input hashes.'
fi
