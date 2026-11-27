#!/usr/bin/env bash
set -euo pipefail
BRATS_SETUP_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BRATS_NNI_ENV=${BRATS_NNI_ENV:-/database2/chujingyi_env/nninteractive}
BRATS_CONDA=${BRATS_CONDA:-/database2/chujingyi_env/miniconda3/bin/conda}
if [[ -e "$BRATS_NNI_ENV" ]]; then
  echo "Environment exists: $BRATS_NNI_ENV. Reuse it with BRATS_NNI_PYTHON; no overwrite." >&2
  exit 2
fi
"$BRATS_CONDA" create -y -p "$BRATS_NNI_ENV" python=3.11
env PYTHONPATH= PYTHONNOUSERSITE=1 "$BRATS_NNI_ENV/bin/python" -m pip install --upgrade pip
env PYTHONPATH= PYTHONNOUSERSITE=1 "$BRATS_NNI_ENV/bin/python" -m pip install \
  torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
env PYTHONPATH= PYTHONNOUSERSITE=1 "$BRATS_NNI_ENV/bin/python" -m pip install \
  -c "$BRATS_SETUP_ROOT/constraints.txt" -r "$BRATS_SETUP_ROOT/requirements.txt"
env PYTHONPATH= PYTHONNOUSERSITE=1 "$BRATS_NNI_ENV/bin/python" -m pip check
env PYTHONPATH= PYTHONNOUSERSITE=1 "$BRATS_NNI_ENV/bin/python" -m pip freeze > "$BRATS_SETUP_ROOT/installed_environment.txt"
echo "Environment ready. No model weights downloaded; no patient inference run."
