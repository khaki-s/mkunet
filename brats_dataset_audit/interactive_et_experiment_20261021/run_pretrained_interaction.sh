#!/usr/bin/env bash
# Manual stages only. Never trains, downloads, installs, or deletes anything.
set -eo pipefail
if [[ $# -ne 1 ]]; then
  printf '%s\n' 'Usage: bash run_pretrained_interaction.sh check|predict-val|prepare-val|points-val|llm-val|predict-test|prepare-test|points-test|llm-test'
  exit 2
fi
cd /data02/chujingyi/nnUNet
export PYTHONPATH=/data02/chujingyi/nnUNet
export nnUNet_raw=/data02/chujingyi/data/nnUNet_raw
export nnUNet_preprocessed=/data02/chujingyi/data/nnUNet_preprocessed
export nnUNet_results=/data02/chujingyi/data/nnUNet_results
RUN=/data02/chujingyi/brats_dataset_audit/interactive_et_experiment_20261021
BASE=/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres
SPLIT=/data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json
NMODEL=/data02/chujingyi/model/nnInteractive/nnInteractive_v1.0
QMODEL=/data02/chujingyi/model/Qwen2.5-7B-Instruct
LLM_DEVICE=cuda:1
if [[ -n "$BRATS_LLM_DEVICE" ]]; then LLM_DEVICE="$BRATS_LLM_DEVICE"; fi

predict_group() {
  local group=$1
  exec python scripts/brats2021_audit_v2/predict_generalist_missing_modalities.py \
    --manifest "$RUN/manifests/"$group"_full.json" \
    --model-folder "$BASE" --checkpoint checkpoint_best.pth --fold 0 \
    --output "$RUN/predictions/$group" --device cuda --save-probabilities
}

evaluate_group() {
  local eval_split=$1 group=$2 controller=$3 output=$4
  shift 4
  local gt=/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTr
  if [[ "$eval_split" == test ]]; then
    gt=/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021/labelsTs
  fi
  exec python scripts/brats2021_audit_v2/interactive/validate_corrector.py \
    --manifest "$RUN/manifests/"$group"_full.json" \
    --prepared "$RUN/prepared/$group" --gt "$gt" \
    --splits-file "$SPLIT" --fold 0 --split "$eval_split" \
    --nninteractive-model "$NMODEL" --nninteractive-modality 1 \
    --click-budgets 1 3 5 --roi-size 64 64 64 --seed 0 \
    --controller "$controller" --device cuda:0 \
    --output "$RUN/pretrained/$output" "$@"
}

case "$1" in
  check)
    python - <<'PY'
import inspect
import json
from pathlib import Path
import torch
import nnunetv2
from transformers import AutoTokenizer, AutoModelForCausalLM
from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
root = Path("/data02/chujingyi/model")
qwen = root / "Qwen2.5-7B-Instruct"
model = root / "nnInteractive/nnInteractive_v1.0"
index = json.loads((qwen / "model.safetensors.index.json").read_text())
for file in set(index["weight_map"].values()):
    assert (qwen / file).is_file(), file
for file in ["config.json", "tokenizer_config.json", "tokenizer.json"]:
    assert (qwen / file).is_file(), file
for file in ["dataset.json", "plans.json", "fold_0/checkpoint_final.pth"]:
    assert (model / file).is_file(), file
required = ["initialize_from_trained_model_folder", "set_image", "set_target_buffer",
            "add_initial_seg_interaction", "add_point_interaction"]
for method in required:
    assert hasattr(nnInteractiveInferenceSession, method), method
signature = inspect.signature(nnInteractiveInferenceSession)
signature.bind(device=torch.device("cpu"), use_torch_compile=False, verbose=False,
               torch_n_threads=4, do_autozoom=True)
print("Imports, local model files and nnInteractive API: OK")
print("torch:", torch.__version__, "CUDA:", torch.cuda.is_available())
print("nnunetv2:", nnunetv2.__file__)
print("No weights loaded, inference or training performed by this check.")
PY
    ;;
  predict-val) predict_group val80 ;;
  prepare-val) exec python "$RUN/prepare_group.py" --group val80 --execute ;;
  points-val)
    evaluate_group validation val80 rule val80_nninteractive_points
    ;;
  llm-val)
    evaluate_group validation val80 qwen-text val80_nninteractive_qwen \
      --llm-path "$QMODEL" --llm-device "$LLM_DEVICE" \
      --replay-dir "$RUN/pretrained/val80_nninteractive_points"
    ;;
  predict-test) predict_group test100 ;;
  prepare-test) exec python "$RUN/prepare_group.py" --group test100 --execute ;;
  points-test)
    evaluate_group test test100 rule test100_nninteractive_points \
      --test-manifest "$RUN/manifests/test100_full.json" \
      --protocol-from "$RUN/pretrained/val80_nninteractive_points/manifest.json"
    ;;
  llm-test)
    evaluate_group test test100 qwen-text test100_nninteractive_qwen \
      --llm-path "$QMODEL" --llm-device "$LLM_DEVICE" \
      --replay-dir "$RUN/pretrained/test100_nninteractive_points" \
      --test-manifest "$RUN/manifests/test100_full.json" \
      --protocol-from "$RUN/pretrained/val80_nninteractive_qwen/manifest.json"
    ;;
  *)
    printf '%s\n' "Unknown stage: $1"
    exit 2
    ;;
esac
