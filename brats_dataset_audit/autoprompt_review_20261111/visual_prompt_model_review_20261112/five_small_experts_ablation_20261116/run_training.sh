#!/usr/bin/env bash
set -Eeuo pipefail
exec /data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/train_five_small_experts_legacy_v2.sh "$@"
