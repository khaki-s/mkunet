#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
run_nni run --manifest "$BRATS_OUTPUT_ROOT/manifests/val80.json" --protocol "$BRATS_PROTOCOL" \
  --kind box --device cuda:0 --resume --save-predictions budgets \
  --output "$BRATS_OUTPUT_ROOT/runs/val80_boxes"
