#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
BRATS_FREEZE_KIND=${1:-point}
case "$BRATS_FREEZE_KIND" in
  point) BRATS_VALIDATION_RUN=val80_points; BRATS_LOCK_NAME=locked_points.json ;;
  box) BRATS_VALIDATION_RUN=val80_boxes; BRATS_LOCK_NAME=locked_boxes.json ;;
  *) echo 'Usage: bash 05_freeze_protocol.sh point|box' >&2; exit 2 ;;
esac
run_nni freeze --validation-run "$BRATS_OUTPUT_ROOT/runs/$BRATS_VALIDATION_RUN" \
  --output "$BRATS_OUTPUT_ROOT/$BRATS_LOCK_NAME"
