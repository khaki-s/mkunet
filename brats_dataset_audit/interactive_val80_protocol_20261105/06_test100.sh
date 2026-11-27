#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
BRATS_TEST_KIND=${1:-point}
case "$BRATS_TEST_KIND" in
  point) BRATS_TEST_RUN=test100_points; BRATS_LOCK_NAME=locked_points.json ;;
  box) BRATS_TEST_RUN=test100_boxes; BRATS_LOCK_NAME=locked_boxes.json ;;
  *) echo 'Usage: bash 06_test100.sh point|box' >&2; exit 2 ;;
esac
if [[ ! -f "$BRATS_OUTPUT_ROOT/$BRATS_LOCK_NAME" ]]; then
  echo 'Finish val80 and freeze that prompt protocol first.' >&2; exit 2
fi
if [[ ! -f "$BRATS_OUTPUT_ROOT/manifests/test100.json" ]]; then
  run_nni prepare --split test --source-manifest "$BRATS_SOURCE_MANIFESTS/test100_full.json" \
    --test-manifest "$BRATS_SOURCE_MANIFESTS/test100_full.json" \
    --splits-file "$BRATS_SPLITS" --fold 0 \
    --predictions "$BRATS_MODEL/fold_0/test100_15_modalities/predictions/mask_15" \
    --prediction-provenance "$BRATS_MODEL/fold_0/test100_15_modalities/manifest.json" \
    --gt "$BRATS_RAW/labelsTs" --output "$BRATS_OUTPUT_ROOT/manifests/test100.json"
fi
run_nni run --manifest "$BRATS_OUTPUT_ROOT/manifests/test100.json" --protocol "$BRATS_PROTOCOL" \
  --kind "$BRATS_TEST_KIND" --device cuda:0 --resume --save-predictions budgets \
  --locked-protocol "$BRATS_OUTPUT_ROOT/$BRATS_LOCK_NAME" \
  --output "$BRATS_OUTPUT_ROOT/runs/$BRATS_TEST_RUN"
