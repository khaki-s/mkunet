#!/usr/bin/env bash
# Replay the fixed val80 GT-oracle protocols on the original test100 mask_15.
# BRATS_GPU sets the default physical GPU. BRATS_ORACLE_{POINT,BOX,POINT_BOX}_GPU
# can assign modes to separate GPUs. Modes on a shared GPU run serially.
set -euo pipefail

case "${1:-}" in
  ""|--prepare-only) ;;
  *) echo "Usage: bash $0 [--prepare-only]" >&2; exit 2 ;;
esac

here=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$here/common.sh"
protocol="$BRATS_REPORT_ROOT/protocol_local_correction_v2.json"
historical="$BRATS_REPORT_ROOT/runs/local_v2_pointbox"
package="$here/../foundation_autoprompt_20261113/archive/source_paths/nnUNet/nnunetv2/utilities/brats2021_audit_v2/interactive"
output=${BRATS_ORACLE_OUTPUT:-/data02/chujingyi/data/SAM_unet/nninteractive_gt_oracle_test100_20261201}
device=${BRATS_ORACLE_DEVICE:-cuda:0}
baseline="$BRATS_MODEL/fold_0/test100_15_modalities"
source_manifest="$BRATS_SOURCE_MANIFESTS/test100_full.json"
prepared="$output/test100.json"
disable_cudnn=${BRATS_ORACLE_DISABLE_CUDNN:-1}
case "$disable_cudnn" in
  0|1) ;;
  *) echo 'BRATS_ORACLE_DISABLE_CUDNN must be 0 or 1.' >&2; exit 2 ;;
esac
kinds=(point box point_box)
declare -A run_folders=(
  [point]="$output/test100_points" [box]="$output/test100_boxes"
  [point_box]="$output/test100_point_box"
)
declare -A mode_gpus=(
  [point]="${BRATS_ORACLE_POINT_GPU:-$BRATS_GPU}"
  [box]="${BRATS_ORACLE_BOX_GPU:-$BRATS_GPU}"
  [point_box]="${BRATS_ORACLE_POINT_BOX_GPU:-$BRATS_GPU}"
)
mkdir -p "$output/locks" "$output/logs"
exec 9>"$output/pipeline.lock"
flock -n 9 || { echo "Already running: $output" >&2; exit 1; }
if [[ -f "$output/test100_boxs/run.json" ]]; then
  if [[ -f "${run_folders[box]}/run.json" ]]; then
    echo "Both box output directories have a run.json under $output. Select the existing run to keep before resuming." >&2
    exit 2
  fi
  run_folders[box]="$output/test100_boxs"
  echo "Resuming the existing box output: ${run_folders[box]}"
fi
ordered_folders=("${run_folders[point]}" "${run_folders[box]}" "${run_folders[point_box]}")

oracle() {
  env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="$BRATS_GPU" MPLCONFIGDIR="$output/.matplotlib" \
    BRATS_ORACLE_DISABLE_CUDNN="$disable_cudnn" \
    "$BRATS_NNI_PYTHON" -I -B -u - "$package" "$@" <<'PY'
import csv
import importlib
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np

package = Path(sys.argv[1]).resolve()
name = 'brats_gt_oracle_val80_snapshot'
spec = importlib.util.spec_from_file_location(
    name, package / '__init__.py', submodule_search_locations=[str(package)])
sys.modules[name] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules[name])
evaluator = importlib.import_module(name + '.evaluation')
identity = importlib.import_module(name + '.evaluation_manifest')
kinds = {'point': 'points', 'box': 'boxes', 'point_box': 'point_box'}


def register_locks(output, historical, protocol_path, checkpoint):
    manifest = identity.read_json(output / 'test100.json')
    config = identity.load_protocol(protocol_path)
    case_ids = [row['case_id'] for row in manifest['cases']]
    initialization = manifest['initialization']
    if (manifest['split'] != 'test' or manifest['fold'] != 0 or len(set(case_ids)) != 100
            or len(case_ids) != 100 or not initialization['verified']
            or Path(initialization['checkpoint']).resolve() != checkpoint.resolve()
            or initialization['checkpoint_sha256'] != identity.digest(checkpoint)
            or initialization['input_protocol'] != 'available_files'):
        raise ValueError('Expected the original 100 cases and fold_0/checkpoint_best.pth, available_files')
    for path in ('splits_file', 'source_manifest', 'prediction_provenance', 'test_whitelist'):
        identity.check_file(manifest[path])
    for kind, suffix in kinds.items():
        source = historical / f'val80_{suffix}'
        run = identity.read_json(source / 'run.json')
        summary = identity.read_json(source / 'summary.json')
        if (run['split'] != 'validation' or run['pilot'] or run['status'] != 'complete'
                or len(set(run['case_ids'])) != 80 or not run['verified_initialization']
                or not summary['valid_for_full_cohort_reporting']
                or summary['run_identity'] != run['identity']):
            raise ValueError(f'Cannot reuse an incomplete validation run: {source}')
        science = identity.scientific_identity(manifest, config, kind)
        science['runtime_versions'] = {
            package_name: evaluator.version(package_name)
            for package_name in run['science']['runtime_versions']}
        evaluator.assert_locked(run, science)
        lock = {
            'schema_version': 1, 'science': run['science'],
            'validation_run': str(source.resolve()), 'validation_run_identity': run['identity'],
            'validation_summary_sha256': identity.digest(source / 'summary.json'),
            'annotation': 'GT supplies finite prompts. This is a simulated interactive test.',
        }
        path = output / 'locks' / f'{kind}.json'
        if path.exists():
            if identity.read_json(path) != lock:
                raise ValueError(f'Protocol lock changed: {path}')
        else:
            identity.write_json(path, lock)
        print(f'Protocol verified against {source.name}: {path}', flush=True)


def complete_mean(values):
    values = values[np.isfinite(values)]
    return float(values.mean() * 100) if values.size else None


def completed_run(output, folder, kind, cases):
    if not (folder / 'run.json').is_file() or not (folder / 'summary.json').is_file():
        return False
    run = identity.read_json(folder / 'run.json')
    result = identity.read_json(folder / 'summary.json')
    lock = identity.read_json(output / 'locks' / f'{kind}.json')
    return (run['status'] == 'complete' and result['valid_for_full_cohort_reporting']
            and result['run_identity'] == run['identity'] and result['split'] == 'test'
            and result['prompt_kind'] == kind and set(run['case_ids']) == set(cases)
            and run['science'] == lock['science'])


def pending(output, folders):
    cases = [row['case_id'] for row in identity.read_json(output / 'test100.json')['cases']]
    for kind, folder in zip(kinds, folders, strict=True):
        if not completed_run(output, folder, kind, cases):
            print(kind)


def report(output, folders):
    manifest = identity.read_json(output / 'test100.json')
    cases = [row['case_id'] for row in manifest['cases']]
    regions = ('WT', 'TC', 'ET')
    budgets = (0, 1, 3, 5)
    expected = {(case, budget, region) for case in cases for budget in budgets for region in regions}
    summary = []
    reference = None
    for kind, folder in zip(kinds, folders, strict=True):
        if not completed_run(output, folder, kind, cases):
            raise ValueError(f'Incomplete test100 results: {folder}')
        with (folder / 'per_case_metrics.csv').open(newline='') as handle:
            rows = [row for row in csv.DictReader(handle)
                    if row['target'] == 'joint' and row['region'] in regions]
        values = {(row['case_id'], int(row['budget']), row['region']):
                  float(row['dice']) if row['dice'] else np.nan for row in rows}
        if set(values) != expected or len(rows) != len(expected):
            raise ValueError(f'Missing or repeated joint observations: {folder}')

        def by_budget(budget):
            return np.asarray([[values[case, budget, region] for region in regions] for case in cases])

        baseline = by_budget(0)
        if reference is None:
            reference = baseline
        elif not np.array_equal(reference, baseline, equal_nan=True):
            raise ValueError(f'Baseline observations differ across conditions: {folder}')
        baseline = np.column_stack((baseline, baseline.mean(axis=1)))
        for budget in budgets:
            scores = by_budget(budget)
            scores = np.column_stack((scores, scores.mean(axis=1)))
            for i, region in enumerate((*regions, 'Macro')):
                before, after = baseline[:, i], scores[:, i]
                changes = after - before
                changes = changes[np.isfinite(changes)]
                improvement = changes > 1e-6
                decline = changes < -1e-6
                summary.append(dict(kind=kind, budget=budget, region=region,
                    baseline_pct=complete_mean(before), dice_pct=complete_mean(after),
                    paired_delta_pp=complete_mean(changes), baseline_n=int(np.isfinite(before).sum()),
                    dice_n=int(np.isfinite(after).sum()), paired_n=len(changes),
                    improved=int(improvement.sum()), worsened=int(decline.sum()),
                    unchanged=int((~(improvement | decline)).sum())))
    evaluator.write_csv(output / 'test100_joint_summary.csv', summary)

    titles = {'point': '点', 'box': '框', 'point_box': '点＋框'}
    headline = ['# nnInteractive GT 模拟提示｜test100', '',
        '沿用 val80 的 joint 协议、原 test100 的 100 例和四模态 mask_15。',
        '五专家初始分割来自 `checkpoint_best.pth`，输入协议为 `available_files`。',
        'GT 用于模拟有限提示和评分。每轮点＋框包含两个标注。', '',
        'Dice 为患者等权百分比。Δ、样本数与改善计数见下表和 CSV。',
        '双方皆空的区域 Dice 记为未定义。Δ 仅比较两端均有 Dice 的病例。',
        'Macro 对每位患者三个有效区域等权平均，缺少任一区域时不进入 Macro。', '',
        '| 条件 | WT | TC | ET | Macro |', '| --- | ---: | ---: | ---: | ---: |']

    def fmt(value, *, signed=False):
        return 'NA' if value is None else format(value, '+.3f' if signed else '.3f')

    def row_group(kind, budget):
        return [row for row in summary if row['kind'] == kind and row['budget'] == budget]

    initial = row_group('point', 0)
    headline.append('| 未提示 | ' + ' | '.join(fmt(row['dice_pct']) for row in initial) + ' |')
    for kind, title in titles.items():
        final = row_group(kind, 5)
        cells = [f"{fmt(row['dice_pct'])} ({fmt(row['paired_delta_pp'], signed=True)} pp)"
                 for row in final]
        headline.append(f'| 5 次/轮 {title} | ' + ' | '.join(cells) + ' |')
    headline.extend(['', '| 条件 | 区域 | 配对 n | 改善 | 退步 | 不变 |',
                     '| --- | --- | ---: | ---: | ---: | ---: |'])
    for kind, title in titles.items():
        for row in row_group(kind, 5):
            headline.append(f"| {title} | {row['region']} | {row['paired_n']} | "
                            f"{row['improved']} | {row['worsened']} | {row['unchanged']} |")
    headline.extend(['', '[0/1/3/5 完整预算 CSV](test100_joint_summary.csv)', ''])
    (output / 'test100整体Dice结果.md').write_text('\n'.join(headline), encoding='utf-8')


command, *arguments = sys.argv[2:]
if command == 'register':
    register_locks(*map(Path, arguments))
elif command == 'pending':
    pending(Path(arguments[0]), map(Path, arguments[1:]))
elif command == 'report':
    report(Path(arguments[0]), map(Path, arguments[1:]))
else:
    if command == 'run':
        enabled = os.environ['BRATS_ORACLE_DISABLE_CUDNN'] == '0'
        evaluator.torch.backends.cudnn.enabled = enabled
        print(f"cuDNN {'enabled' if enabled else 'disabled'} for this process.", flush=True)
    raise SystemExit(evaluator.main([command, *arguments]))
PY
}

if [[ ! -f "$prepared" ]]; then
  oracle prepare --split test --source-manifest "$source_manifest" --test-manifest "$source_manifest" \
    --splits-file "$BRATS_SPLITS" --fold 0 --predictions "$baseline/predictions/mask_15" \
    --prediction-provenance "$baseline/manifest.json" --gt "$BRATS_RAW/labelsTs" \
    --output "$prepared" | tee "$output/logs/prepare.log"
fi
oracle register "$output" "$historical" "$protocol" "$BRATS_MODEL/fold_0/checkpoint_best.pth"
if [[ ${1:-} == --prepare-only ]]; then
  exit 0
fi

needed=$(oracle pending "$output" "${ordered_folders[@]}")
if [[ -n $needed ]]; then
  declare -A pending_modes=() seen_gpus=()
  while IFS= read -r kind; do pending_modes["$kind"]=1; done <<< "$needed"
  gpus=()
  for kind in "${kinds[@]}"; do
    [[ -v pending_modes[$kind] ]] || continue
    if [[ $device == cpu ]]; then mode_gpus[$kind]=$BRATS_GPU; fi
    gpu=${mode_gpus[$kind]}
    if [[ ! $gpu =~ ^[0-9]+$ ]]; then
      echo "Expected a physical GPU index for $kind, got: $gpu" >&2
      exit 2
    fi
    if [[ ! -v seen_gpus[$gpu] ]]; then
      gpus+=("$gpu")
      seen_gpus["$gpu"]=1
    fi
  done

  run_gpu() {
    local gpu=$1 kind failed=0 check_log=check.log
    if ((${#gpus[@]} > 1)); then check_log="check_gpu_${gpu}.log"; fi
    BRATS_GPU="$gpu" oracle check --protocol "$protocol" --device "$device" \
      2>&1 | tee "$output/logs/$check_log" || return 1
    for kind in "${kinds[@]}"; do
      [[ -v pending_modes[$kind] && ${mode_gpus[$kind]} == "$gpu" ]] || continue
      echo "Running $kind on physical GPU $gpu ($device)"
      BRATS_GPU="$gpu" oracle run --manifest "$prepared" --protocol "$protocol" \
        --kind "$kind" --device "$device" --resume --save-predictions budgets \
        --locked-protocol "$output/locks/$kind.json" --output "${run_folders[$kind]}" \
        2>&1 | tee -a "$output/logs/$kind.log" || failed=1
    done
    return "$failed"
  }

  if ((${#gpus[@]} == 1)); then
    run_gpu "${gpus[0]}"
  else
    pids=()
    for gpu in "${gpus[@]}"; do
      run_gpu "$gpu" &
      pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if ((failed)); then exit 1; fi
  fi
fi
oracle report "$output" "${ordered_folders[@]}"
echo "Report: $output/test100整体Dice结果.md"
