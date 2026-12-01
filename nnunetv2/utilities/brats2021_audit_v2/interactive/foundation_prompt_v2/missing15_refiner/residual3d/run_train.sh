#!/usr/bin/env bash
# Usage: run_train.sh GPU_CSV [extra train3d args, e.g. --steps 30000 --batch 2]
#   DDP over the listed GPUs; resumes from training3d/checkpoint_last.pth.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
gpu_csv=${1:?GPU indices, e.g. 2,4}
shift
IFS=, read -ra gpus <<< "$gpu_csv"
exec 8>"$R3D_OUTPUT/train3d.lock"
flock -n 8 || { echo "Another process owns R3D training"; exit 1; }
nccl_env=()
if ((${#gpus[@]} > 1)); then
    nccl_lib=${R3D_NCCL_LIB:-}
    if [[ -z $nccl_lib && $python_bin == /database2/chujingyi_env/nninteractive/bin/python ]]; then
        cu118_nccl="$(dirname "$repo")/.venvs/brats_foundation_prompt/nccl-cu118-2.21.5/libnccl.so.2"
        if [[ -r $cu118_nccl ]]; then nccl_lib=$cu118_nccl; fi
    fi
    if [[ -n $nccl_lib ]]; then
        [[ -r $nccl_lib ]] || { echo "Cannot read R3D_NCCL_LIB: $nccl_lib" >&2; exit 1; }
        # PyTorch's wheel RPATH otherwise takes priority over LD_LIBRARY_PATH.
        nccl_env=("LD_PRELOAD=$nccl_lib${LD_PRELOAD:+:$LD_PRELOAD}")
        stage "R3D NCCL: $nccl_lib"
    fi
fi
stage "train3d on GPUs $gpu_csv"
CUDA_VISIBLE_DEVICES=$gpu_csv env "${nccl_env[@]}" "$python_bin" -B -u -m torch.distributed.run --standalone \
    --nproc_per_node="${#gpus[@]}" --module "$module.train3d" \
    --project "$BRATS_PROJECT" --output "$R3D_OUTPUT" "$@" >> "$R3D_OUTPUT/logs/train3d.log" 2>&1
stage "train3d done: $(cat "$R3D_OUTPUT/training3d/completed.json" | head -c 200)"
