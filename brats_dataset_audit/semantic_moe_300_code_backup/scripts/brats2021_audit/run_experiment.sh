#!/usr/bin/env bash
set -euo pipefail

# One requested experiment per invocation. No training is started by code setup.
# Example: bash scripts/brats2021_audit/run_experiment.sh moe
experiment=${1:?Usage: run_experiment.sh baseline|hard|hardloss|loss|lossgate|gate|moe|moe_uniform|moe_no_prior|moe_no_prior_loss|moe_uniform_loss|frequency|mamba|moe_mamba [nnUNet training flags]}
shift
case "$experiment" in
  baseline) trainer=nnUNetTrainer_BraTSAuditBaseline200 ;;
  hard) trainer=nnUNetTrainer_BraTSHard200 ;;
  hardloss) trainer=nnUNetTrainer_BraTSHardLoss200 ;;
  loss) trainer=nnUNetTrainer_BraTSExclusiveLoss200 ;;
  lossgate) trainer=nnUNetTrainer_BraTSModGateLoss200 ;;
  gate) trainer=nnUNetTrainer_BraTSModGate200 ;;
  moe) trainer=nnUNetTrainer_BraTSMoE200 ;;
  moe_uniform) trainer=nnUNetTrainer_BraTSMoEUniform200 ;;
  moe_no_prior) trainer=nnUNetTrainer_BraTSMoENoPrior200 ;;
  moe_no_prior_loss) trainer=nnUNetTrainer_BraTSMoENoPriorLoss200 ;;
  moe_uniform_loss) trainer=nnUNetTrainer_BraTSMoEUniformLoss200 ;;
  frequency) trainer=nnUNetTrainer_BraTSFreqSkip200 ;;
  mamba) trainer=nnUNetTrainer_BraTSMamba200 ;;
  moe_mamba) trainer=nnUNetTrainer_BraTSMoEMamba200 ;;
  *) printf 'Unknown experiment: %s\n' "$experiment" >&2; exit 2 ;;
esac

export PATH="/root/miniconda3/envs/lightmunet/bin:$PATH"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export nnUNet_raw="${nnUNet_raw:-/root/autodl-tmp/data/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-/root/autodl-tmp/data/nnUNet_preprocessed}"
export nnUNet_results="${nnUNet_results:-/root/autodl-tmp/data/nnUNet_results}"
export nnUNet_compile=False
export BRATS_AUDIT_SEED="${BRATS_AUDIT_SEED:-0}"
cd /root/nnUNet

if [[ "$experiment" == hard || "$experiment" == hardloss ]]; then
  python -m nnunetv2.utilities.brats2021_audit.sampling --prepare \
    --root "$nnUNet_preprocessed/Dataset137_BraTS2021" --fold 0
fi

set +e
nnUNetv2_train 137 3d_fullres 0 --npz -tr "$trainer" "$@"
train_status=$?

/usr/bin/shutdown -h now

exit "$train_status"