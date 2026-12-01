#!/usr/bin/env bash
# Source from the numbered scripts. Each script runs only when the user invokes it.
set -euo pipefail
BRATS_REPORT_ROOT=/data02/chujingyi/data/SAM_unet/interactive_val80_protocol_20261105
BRATS_REPO=/data02/chujingyi/nnUNet
BRATS_RAW=/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021
BRATS_SPLITS=/data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json
BRATS_SOURCE_MANIFESTS=/data02/chujingyi/data/SAM_unet/interactive_et_experiment_20261021/manifests
BRATS_MODEL=/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres
BRATS_OUTPUT_ROOT=${BRATS_OUTPUT_ROOT:-$BRATS_REPORT_ROOT}
BRATS_PROTOCOL=${BRATS_PROTOCOL:-$BRATS_REPORT_ROOT/protocol.json}
BRATS_NNI_PYTHON=${BRATS_NNI_PYTHON:-/database2/chujingyi_env/nninteractive/bin/python}
BRATS_LEGACY_PYTHON=${BRATS_LEGACY_PYTHON:-/database2/chujingyi_env/lightmunet/bin/python}
BRATS_GPU=${BRATS_GPU:-3}
BRATS_EVALUATOR=$BRATS_REPO/scripts/brats2021_audit_v2/interactive/evaluate_regions.py
export nnUNet_raw=/data02/chujingyi/data/nnUNet_raw
export nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed
export nnUNet_results=/data02/chujingyi/data/nnUNet_results

run_nni() {
  env PYTHONPATH= PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="$BRATS_GPU" \
    "$BRATS_NNI_PYTHON" "$BRATS_EVALUATOR" "$@"
}
