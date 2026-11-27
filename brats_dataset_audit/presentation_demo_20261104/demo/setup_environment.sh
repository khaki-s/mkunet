#!/usr/bin/env bash
set -euo pipefail
# Execute on the GPU host. Does not modify lightmunet or download model weights.
PROMPT_ENV=/data02/chujingyi/envs/nninteractive
PROMPT_CONDA=/database2/chujingyi_env/miniconda3/bin/conda
PROMPT_ROOT=/data02/chujingyi/brats_dataset_audit/presentation_demo_20261104/demo
if ! nvidia-smi; then
  echo 'NVIDIA driver/GPU not available. Run on the GPU host or repair driver visibility first.' >&2
  exit 2
fi
if [[ -e "$PROMPT_ENV" ]]; then
  echo "Environment already exists: $PROMPT_ENV. Reuse it; do not overwrite." >&2
  exit 2
fi
"$PROMPT_CONDA" create -y -p "$PROMPT_ENV" python=3.11
"$PROMPT_ENV/bin/python" -m pip install --upgrade pip
"$PROMPT_ENV/bin/python" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
"$PROMPT_ENV/bin/python" -m pip install -c "$PROMPT_ROOT/constraints.txt" -r "$PROMPT_ROOT/requirements.txt"
"$PROMPT_ENV/bin/python" -m pip check
"$PROMPT_ENV/bin/python" -m pip freeze > "$PROMPT_ROOT/installed_environment.txt"
"$PROMPT_ENV/bin/python" /data02/chujingyi/nnUNet/scripts/brats2021_audit_v2/interactive/demo.py preflight --require-qwen
