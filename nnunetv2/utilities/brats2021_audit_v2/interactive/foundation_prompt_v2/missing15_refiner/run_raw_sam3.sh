#!/usr/bin/env bash
# Usage: run_raw_sam3.sh PILOT_GPU FULL_GPU_CSV
set -euo pipefail

here=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../../../../.." && pwd)
python_bin=${BRATS_PYTHON:-/database2/chujingyi_env/nninteractive/bin/python}
deps_dir="$(dirname "$(dirname "$python_bin")")/sam3_refiner_deps"
data_root=/data02/chujingyi/data/SAM_unet
project=${BRATS_PROJECT:-$data_root/foundation_autoprompt_20261113}
old=${R3D_OUTPUT:-$project/sam_protocol/refiner/residual3d_v2_3gpu_20261128}
output=${RAW_SAM3_OUTPUT:-$data_root/sam3_raw_localization_20261203}
pilot_gpu=${1:?Set the physical GPU for the short comparison}
full_gpus=${2:?Set comma-separated physical GPUs for the full run}
module=nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.missing15_refiner
export PYTHONPATH="$repo:$deps_dir" PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
export MPLCONFIGDIR="$output/.matplotlib"
mkdir -p "$output/logs"
exec 9>"$output/pipeline.lock"
flock -n 9 || { echo "Already running: $output" >&2; exit 1; }
printf '%s\n' "$$" > "$output/pipeline.pid"
rm -f "$output/pipeline.exit"
trap 'printf "%s\n" "$?" > "$output/pipeline.exit"' EXIT

run() {
    local label=$1
    shift
    "$@" 2>&1 | tee -a "$output/logs/$label.log"
}

prepare() {
    local split=$1 limit=$2 path=$3
    if [[ ! -f $path ]]; then
        "$python_bin" -B -u - "$module" "$project" "$old" "$split" "$limit" "$path" <<'PY'
from importlib import import_module
from pathlib import Path
import sys

module, project, old, split, limit, path = sys.argv[1:]
data = import_module(module + '.raw_sam3_data')
common = import_module(module.rsplit('.', 1)[0] + '.common')
rows = data.build_schedule(Path(project), Path(old), split, case_limit=int(limit), slices_per_kind=2)
p = Path(path)
common.write_json(p, {'split': split, 'rows': rows})
print(f'{split} {len({row["case_id"] for row in rows})} patients / {len(rows)} queries -> {p}', flush=True)
PY
    fi
}

if [[ ! -s "$output/val_pilot/summary.json" ]]; then
    run prepare_pilot prepare train 12 "$output/pilot_train.json"
    run prepare_val prepare validation 8 "$output/val_panel.json"
    export CUDA_VISIBLE_DEVICES="$pilot_gpu"
    pilot_checkpoints=()
    for loss in focal balanced; do
        run "pilot_$loss" "$python_bin" -B -u -m "$module.raw_sam3_train" \
            --project "$project" --old-output "$old" --schedule "$output/pilot_train.json" \
            --features "$output" --output "$output/pilot_$loss" --loss "$loss" \
            --steps 100 --epochs 3 --snapshots 0 40 100
        for step in 40 100; do
            printf -v snapshot 'step_%05d.pth' "$step"
            pilot_checkpoints+=(--checkpoint "${loss}_${step}=$output/pilot_$loss/$snapshot")
        done
    done
    run val_pilot "$python_bin" -B -u -m "$module.raw_sam3_eval" \
        --project "$project" --old-output "$old" --schedule "$output/val_panel.json" \
        --features "$output" --output "$output/val_pilot" "${pilot_checkpoints[@]}"
fi

# Gate against another raw collapse. The fixed diagnostic panel is small;
# select for automatic box Dice, with oracle-box Dice and nonempty guardrails.
loss=$("$python_bin" -B - "$output" <<'PY'
import json
from pathlib import Path
import statistics
import sys

out = Path(sys.argv[1])
rows = json.loads((out / 'val_pilot/summary.json').read_text())['rows']
by = {(r['model'], r['prompt_type'], r['region']): r for r in rows}
heads = ('WT', 'TC', 'ET')

def mean(model, prompt, key):
    return statistics.mean(by[model, prompt, h][key] for h in heads)

scored = []
for name in ('focal_40', 'focal_100', 'balanced_40', 'balanced_100'):
    oracle = mean(name, 'gt_jitter_box', 'dice_pct')
    auto = mean(name, 'r3d_box', 'dice_pct')
    nonempty = [by[name, 'gt_jitter_box', h]['nonempty_pct'] for h in heads]
    eligible = (min(nonempty) >= 75
                and oracle >= mean('original', 'gt_jitter_box', 'dice_pct') - 3
                and auto >= mean('original', 'r3d_box', 'dice_pct') - 3)
    scored.append(dict(model=name, eligible=eligible, oracle_dice=oracle,
                       automatic_dice=auto, oracle_nonempty_by_head=nonempty))
passed = [row for row in scored if row['eligible']]
selected = max(passed, key=lambda row: row['automatic_dice'])['model'] if passed else None
(out / 'pilot_selection.json').write_text(json.dumps({'selected': selected, 'candidates': scored}, indent=2) + '\n')
if selected is None:
    raise SystemExit('Raw SAM3 localization gate did not pass. See pilot_selection.json and val_pilot.')
print(selected.split('_')[0])
PY
)

run prepare_full prepare train 0 "$output/train320.json"
echo "Launching train320 on physical GPUs $full_gpus with loss=$loss"
export CUDA_VISIBLE_DEVICES="$full_gpus"
IFS=, read -ra cards <<< "$full_gpus"
run train320 "$python_bin" -B -u -m torch.distributed.run --standalone \
    --nproc-per-node="${#cards[@]}" --module "$module.raw_sam3_train" \
    --project "$project" --old-output "$old" --schedule "$output/train320.json" \
    --features "$output" --output "$output/train320" --loss "$loss" --epochs 1

shopt -s nullglob
snapshots=("$output/train320/"step_*.pth)
final=${snapshots[${#snapshots[@]}-1]}
export CUDA_VISIBLE_DEVICES="$pilot_gpu"
run val_train320 "$python_bin" -B -u -m "$module.raw_sam3_eval" \
    --project "$project" --old-output "$old" --schedule "$output/val_panel.json" \
    --features "$output" --output "$output/val_train320" --checkpoint "train320=$final"
