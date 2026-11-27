#!/usr/bin/env bash
# 默认快速版：train320 / val80 / test100，1轮教师，提示器10epochs。
# 完整教程版：./run_to_test100.sh --full --gpu 1
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${BRATS_PY:-/database2/chujingyi_env/nninteractive/bin/python}"
exec env PYTHONPATH= PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 \
  "$PYTHON_BIN" -u "$SCRIPT_DIR/pipeline.py" "$@"
