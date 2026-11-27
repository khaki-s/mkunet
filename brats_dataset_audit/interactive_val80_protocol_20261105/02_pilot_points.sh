#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
run_nni run --manifest "$BRATS_OUTPUT_ROOT/manifests/val80.json" --protocol "$BRATS_PROTOCOL" \
  --kind point --limit 2 --device cuda:0 --resume --save-predictions budgets \
  --output "$BRATS_OUTPUT_ROOT/runs/pilot2_points"
