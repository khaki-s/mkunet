#!/usr/bin/env bash
# Read-only initial-mask reuse, followed by frozen-weight val80 correction.
# No installation, automatic prediction export/waiting, training, freeze, or test100.
set -Eeuo pipefail

DRY_RUN=0
PILOT_ONLY=0
WITH_POINT_BOX=0
for argument in "$@"; do
  case "$argument" in
    --dry-run) DRY_RUN=1 ;;
    --pilot-only) PILOT_ONLY=1 ;;
    --with-point-box) WITH_POINT_BOX=1 ;;
    --skip-initial-prediction|--wait-initial-prediction)
      printf 'Removed option: %s. Initial export/waiting was removed; complete best-val80 masks are now always reused.\n' "$argument" >&2
      printf 'Use: bash run_val80_all.sh --pilot-only [--with-point-box]\n' >&2
      exit 2 ;;
    -h|--help)
      cat <<'HELP'
Usage: bash run_val80_all.sh [--dry-run] [--pilot-only] [--with-point-box]

Default: check -> verify completed best-val80 mask15 -> prepare/recheck manifest
         -> pilot2 points -> val80 points -> val80 boxes -> summaries.
--dry-run: print exact commands/prerequisites; create/write nothing, run no model.
--pilot-only: correct only two cases with points and boxes (and optional point_box).
--with-point-box: add a SEPARATE paired experiment: one box + one point per round,
                  one prediction API call per round (possibly multiple internal forwards);
                  0/1/3/5 rounds, up to 10 annotations.
                  Five paired rounds are not an equal-information budget to five points.

The completed initial masks are ALWAYS reused from:
 /data02/chujingyi/data/SAM_unet/interactive_val80_protocol_20261105/legacy_best_val80_mask15
There is no automatic export or wait operation. Incomplete/invalid provenance stops.
--skip-initial-prediction and --wait-initial-prediction were removed and now fail explicitly.

Environment overrides:
 BRATS_GPU=3
 BRATS_OUTPUT_ROOT=/data02/chujingyi/data/SAM_unet/interactive_val80_protocol_20261105       # new results/prepared manifest only
 BRATS_PROTOCOL=/data02/chujingyi/data/SAM_unet/interactive_val80_protocol_20261105/protocol.json
 BRATS_RUN_TAG=                                  # e.g. local_v2_pointbox for a fresh candidate run
 BRATS_NNI_PYTHON=/database2/chujingyi_env/nninteractive/bin/python

No installation, training, Qwen, protocol freeze or test100 execution.
Stop a running script with kill -TERM <runner_pid>; its stage processes are stopped too.
SIGKILL cannot run cleanup. Never remove the lock file to bypass active writers.
HELP
      exit 0 ;;
    *) printf 'Unknown argument: %s\n' "$argument" >&2; exit 2 ;;
  esac
done

BRATS_DATA_ROOT=/data02/chujingyi/data/SAM_unet/interactive_val80_protocol_20261105
BRATS_OUTPUT_ROOT=${BRATS_OUTPUT_ROOT:-$BRATS_DATA_ROOT}
BRATS_OUTPUT_ROOT=$(/usr/bin/python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$BRATS_OUTPUT_ROOT")
BRATS_PROTOCOL=${BRATS_PROTOCOL:-$BRATS_DATA_ROOT/protocol.json}
BRATS_RUN_TAG=${BRATS_RUN_TAG:-}
BRATS_GPU=${BRATS_GPU:-3}
BRATS_NNI_PYTHON=${BRATS_NNI_PYTHON:-/database2/chujingyi_env/nninteractive/bin/python}
BRATS_REPO=/data02/chujingyi/nnUNet
BRATS_EVALUATOR=$BRATS_REPO/scripts/brats2021_audit_v2/interactive/evaluate_regions.py
BRATS_SOURCE=/data02/chujingyi/data/SAM_unet/interactive_et_experiment_20261021/manifests
BRATS_RAW=/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021
BRATS_SPLITS=/data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json
BRATS_MODEL=/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres
BRATS_INITIAL=/data02/chujingyi/data/SAM_unet/interactive_val80_protocol_20261105/legacy_best_val80_mask15
BRATS_PREPARED=$BRATS_OUTPUT_ROOT/manifests/val80.json
BRATS_LOG_ROOT=$BRATS_OUTPUT_ROOT/logs
BRATS_RUN_ROOT=$BRATS_OUTPUT_ROOT/runs
BRATS_STAGE=not_started
BRATS_STAGE_PID=
BRATS_LOCK_FILE=$BRATS_OUTPUT_ROOT/.run_val80_all.lock

if [[ -n "$BRATS_RUN_TAG" ]]; then
  [[ "$BRATS_RUN_TAG" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || { printf 'Invalid BRATS_RUN_TAG. Use letters/digits/_/- without path separators.\n' >&2; exit 2; }
  BRATS_LOG_ROOT=$BRATS_LOG_ROOT/$BRATS_RUN_TAG
  BRATS_RUN_ROOT=$BRATS_RUN_ROOT/$BRATS_RUN_TAG
fi
[[ "$BRATS_GPU" =~ ^[0-9]+$ ]] || { printf 'BRATS_GPU must be one physical GPU index.\n' >&2; exit 2; }
BRATS_NNI_LIB=$(dirname -- "$(dirname -- "$BRATS_NNI_PYTHON")")/lib
BRATS_NNI=(env PYTHONPATH= PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="$BRATS_GPU"
  LD_LIBRARY_PATH="$BRATS_NNI_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  "$BRATS_NNI_PYTHON" "$BRATS_EVALUATOR")

print_command() { printf 'COMMAND:'; printf ' %q' "$@"; printf '\n'; }
write_lock_owner() {
  printf 'pid=%s\ngpu=%s\nrun_tag=%s\nstage=%s\n' \
    "$$" "$BRATS_GPU" "${BRATS_RUN_TAG:-default}" "$BRATS_STAGE" > "$BRATS_LOCK_FILE"
}
run_stage() {
  BRATS_STAGE=$1
  shift
  printf '\n[%s] STAGE %s\n' "$(date -u +'%Y-%m-%d %H:%M:%S UTC')" "$BRATS_STAGE"
  print_command "$@"
  (( DRY_RUN )) && return
  write_lock_owner
  # Keep the entire stage in its own process group, including tee and model workers.
  # Waiting for a background job lets Bash handle TERM immediately. Descendants
  # retain fd 9 so that even SIGKILL cannot unlock an output with active writers.
  setsid bash -c 'set -o pipefail; log=$1; shift; "$@" 2>&1 | tee -a -- "$log"' \
    bash "$BRATS_LOG_ROOT/$BRATS_STAGE.log" "$@" &
  BRATS_STAGE_PID=$!
  local status=0
  wait "$BRATS_STAGE_PID" || status=$?
  (( status == 0 )) || return "$status"
  BRATS_STAGE_PID=
  printf '[DONE] %s\n' "$BRATS_STAGE"
}
fail() { printf '\n[STOP] %s\n' "$*" >&2; exit 2; }
on_failure() {
  local status=$?
  printf '\n[FAILED] stage=%s exit=%s; inspect %s/%s.log\n' "$BRATS_STAGE" "$status" "$BRATS_LOG_ROOT" "$BRATS_STAGE" >&2
  exit "$status"
}
on_exit() {
  local status=$? attempt
  trap - EXIT INT TERM HUP
  if [[ -n "$BRATS_STAGE_PID" ]]; then
    printf '\n[STOP] Stopping stage=%s process_group=%s\n' "$BRATS_STAGE" "$BRATS_STAGE_PID" >&2
    kill -TERM -- "-$BRATS_STAGE_PID" 2>/dev/null || kill -TERM "$BRATS_STAGE_PID" 2>/dev/null || true
    for (( attempt=0; attempt<50; attempt++ )); do
      kill -0 -- "-$BRATS_STAGE_PID" 2>/dev/null || break
      sleep 0.1
    done
    kill -KILL -- "-$BRATS_STAGE_PID" 2>/dev/null || true
    wait "$BRATS_STAGE_PID" 2>/dev/null || true
  fi
  exit "$status"
}
trap on_failure ERR
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
# Ensure setsid starts a new session without forking away from the tracked PID.
set +m

if (( DRY_RUN )); then
  printf '[DRY-RUN] Commands only: no output directories, locks, logs, models or predictions are written/run.\n'
else
  [[ -x "$BRATS_NNI_PYTHON" ]] || fail "Missing nnInteractive Python: $BRATS_NNI_PYTHON"
  command -v flock >/dev/null || fail 'flock is required to prevent duplicate writers.'
  command -v setsid >/dev/null || fail 'setsid is required to stop stage processes together.'
  mkdir -p -- "$BRATS_OUTPUT_ROOT"
  exec 9<>"$BRATS_LOCK_FILE"
  if ! flock -n 9; then
    printf '[LOCK] Last recorded runner (children can retain the lock after SIGKILL):\n' >&2
    cat -- "$BRATS_LOCK_FILE" >&2
    printf 'Inspect current holders with: fuser -v %q\nDo not delete this file to bypass the lock.\n' "$BRATS_LOCK_FILE" >&2
    fail "Another run_val80_all process holds this output root: $BRATS_OUTPUT_ROOT"
  fi
  write_lock_owner
  mkdir -p -- "$BRATS_LOG_ROOT"
  printf 'Runner PID: %s; stop with: kill -TERM %s\n' "$$" "$$"
fi
printf 'Initial masks (read-only reuse): %s\nRun root: %s\nGPU: %s -> cuda:0\nProtocol: %s\n' \
  "$BRATS_INITIAL" "$BRATS_RUN_ROOT" "$BRATS_GPU" "$BRATS_PROTOCOL"
if (( WITH_POINT_BOX )); then
  printf '[BUDGET] point_box: 1 box + 1 point per round, 1 prediction API call (may use multiple internal forwards); at 5 rounds, up to 10 annotations.\n'
fi
run_stage 01_check "${BRATS_NNI[@]}" check --protocol "$BRATS_PROTOCOL" --device cuda:0

BRATS_VERIFY_CODE=$(cat <<'PY'
import hashlib, json, pathlib, sys
root, source, checkpoint = map(pathlib.Path, sys.argv[1:])
manifest = json.loads((root / 'manifest.json').read_text())
if manifest.get('status') != 'complete':
    raise SystemExit('Initial provenance is not complete. No export/wait fallback: finish or repair the existing export summary first.')
contract = manifest.get('contract', {})
origin = contract.get('provenance', {})
if pathlib.Path(origin.get('checkpoint', '')).resolve() != checkpoint.resolve():
    raise SystemExit('Initial predictions do not declare the expected checkpoint_best.pth.')
sha = hashlib.sha256()
with checkpoint.open('rb') as handle:
    for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
        sha.update(chunk)
if origin.get('checkpoint_sha256') != sha.hexdigest():
    raise SystemExit('Initial checkpoint SHA does not match the current best weight.')
ids = [row['case_id'] for row in json.loads(source.read_text())['cases']]
if len(ids) != 80 or len(set(ids)) != 80 or set(contract.get('case_ids', [])) != set(ids):
    raise SystemExit('Initial predictions must match the fixed complete val80 source manifest.')
if 15 not in contract.get('mask_codes', []):
    raise SystemExit('Initial predictions do not contain full-modality mask_15.')
missing = [key for key in ids if not (root / 'predictions' / 'mask_15' / (key + '.nii.gz')).is_file()]
if missing:
    raise SystemExit('Missing initial masks: ' + ', '.join(missing))
print('Verified completed best-val80 mask_15:', len(ids), 'cases; SHA256=', sha.hexdigest())
PY
)
run_stage 02_verify_completed_initial /usr/bin/python3 -c "$BRATS_VERIFY_CODE" \
  "$BRATS_INITIAL" "$BRATS_SOURCE/val80_full.json" "$BRATS_MODEL/fold_0/checkpoint_best.pth"

if [[ ! -f "$BRATS_PREPARED" ]]; then
  run_stage 03_prepare_val80 "${BRATS_NNI[@]}" prepare --split validation --fold 0 \
    --source-manifest "$BRATS_SOURCE/val80_full.json" --splits-file "$BRATS_SPLITS" \
    --predictions "$BRATS_INITIAL/predictions/mask_15" --prediction-provenance "$BRATS_INITIAL/manifest.json" \
    --gt "$BRATS_RAW/labelsTr" --output "$BRATS_PREPARED"
else
  printf '[SKIP] Prepared val80 manifest already exists; verifying its binding next: %s\n' "$BRATS_PREPARED"
fi
BRATS_PREPARED_CODE=$(cat <<'PY'
import json, pathlib, sys
from nnunetv2.utilities.brats2021_audit_v2.interactive.evaluation_manifest import relocate_path
prepared_path, initial = map(pathlib.Path, sys.argv[1:])
prepared = json.loads(prepared_path.read_text())
contract = json.loads((initial / 'manifest.json').read_text())['contract']
expected = set(contract['case_ids'])
if prepared.get('split') != 'validation' or prepared.get('fold') != 0:
    raise SystemExit('Prepared manifest must describe the original fold0 validation cases.')
rows = prepared.get('cases', [])
if len(rows) != 80 or {row['case_id'] for row in rows} != expected:
    raise SystemExit('Prepared manifest does not contain the fixed 80 validation IDs.')
if relocate_path(prepared['prediction_provenance']['path']).resolve() != (initial / 'manifest.json').resolve():
    raise SystemExit('Prepared manifest belongs to another initial prediction source. Use a fresh output root; do not overwrite old runs.')
origin = prepared['initialization']
if not origin.get('verified') or origin.get('checkpoint_sha256') != contract['provenance']['checkpoint_sha256']:
    raise SystemExit('Prepared manifest has stale or unverified initial checkpoint identity.')
for row in rows:
    expected_file = initial / 'predictions' / 'mask_15' / (row['case_id'] + '.nii.gz')
    if relocate_path(row['prediction']['path']).resolve() != expected_file.resolve():
        raise SystemExit('Prepared case points to a different initial mask: ' + row['case_id'])
print('Prepared manifest is bound to the completed best-val80 initial masks; runtime will recheck file hashes.')
PY
)
run_stage 04_verify_prepared env PYTHONPATH="$BRATS_REPO" PYTHONNOUSERSITE=1 \
  "$BRATS_NNI_PYTHON" -B -c "$BRATS_PREPARED_CODE" "$BRATS_PREPARED" "$BRATS_INITIAL"

run_stage 05_pilot2_points "${BRATS_NNI[@]}" run --manifest "$BRATS_PREPARED" --protocol "$BRATS_PROTOCOL" \
  --kind point --limit 2 --device cuda:0 --resume --save-predictions budgets --output "$BRATS_RUN_ROOT/pilot2_points"

if (( PILOT_ONLY )); then
  run_stage 06_pilot2_boxes "${BRATS_NNI[@]}" run --manifest "$BRATS_PREPARED" --protocol "$BRATS_PROTOCOL" \
    --kind box --limit 2 --device cuda:0 --resume --save-predictions budgets --output "$BRATS_RUN_ROOT/pilot2_boxes"
  BRATS_POINT_RUN=$BRATS_RUN_ROOT/pilot2_points
  BRATS_BOX_RUN=$BRATS_RUN_ROOT/pilot2_boxes
  BRATS_PAIR_RUN=$BRATS_RUN_ROOT/pilot2_point_box
  if (( WITH_POINT_BOX )); then
    run_stage 07_pilot2_point_box "${BRATS_NNI[@]}" run --manifest "$BRATS_PREPARED" --protocol "$BRATS_PROTOCOL" \
      --kind point_box --limit 2 --device cuda:0 --resume --save-predictions budgets --output "$BRATS_PAIR_RUN"
  fi
else
  run_stage 06_val80_points "${BRATS_NNI[@]}" run --manifest "$BRATS_PREPARED" --protocol "$BRATS_PROTOCOL" \
    --kind point --device cuda:0 --resume --save-predictions budgets --output "$BRATS_RUN_ROOT/val80_points"
  run_stage 07_val80_boxes "${BRATS_NNI[@]}" run --manifest "$BRATS_PREPARED" --protocol "$BRATS_PROTOCOL" \
    --kind box --device cuda:0 --resume --save-predictions budgets --output "$BRATS_RUN_ROOT/val80_boxes"
  BRATS_POINT_RUN=$BRATS_RUN_ROOT/val80_points
  BRATS_BOX_RUN=$BRATS_RUN_ROOT/val80_boxes
  BRATS_PAIR_RUN=$BRATS_RUN_ROOT/val80_point_box
  if (( WITH_POINT_BOX )); then
    run_stage 08_val80_point_box "${BRATS_NNI[@]}" run --manifest "$BRATS_PREPARED" --protocol "$BRATS_PROTOCOL" \
      --kind point_box --device cuda:0 --resume --save-predictions budgets --output "$BRATS_PAIR_RUN"
  fi
fi

run_stage 09_summarize_points "${BRATS_NNI[@]}" summarize --run "$BRATS_POINT_RUN"
run_stage 10_summarize_boxes "${BRATS_NNI[@]}" summarize --run "$BRATS_BOX_RUN"
BRATS_SUMMARY_RUNS=("$BRATS_POINT_RUN" "$BRATS_BOX_RUN")
if (( WITH_POINT_BOX )); then
  run_stage 11_summarize_point_box "${BRATS_NNI[@]}" summarize --run "$BRATS_PAIR_RUN"
  BRATS_SUMMARY_RUNS+=("$BRATS_PAIR_RUN")
fi
BRATS_REPORT_CODE=$(cat <<'PY'
import json, pathlib, sys
for value in sys.argv[1:]:
    folder = pathlib.Path(value)
    result = json.loads((folder / 'summary.json').read_text())
    print('\nRESULT:', folder)
    kind = result.get('prompt_kind')
    unit = result.get('budget_unit') or ('paired_rounds_2_annotations_each' if kind == 'point_box' else 'single_annotation_rounds')
    print('prompt_kind=', kind, 'budget_unit=', unit)
    print('run_status=', result.get('run_status'), 'pilot=', result.get('pilot'),
          'valid_for_full_cohort_reporting=', result.get('valid_for_full_cohort_reporting'))
    coverage = result.get('coverage', {})
    print('coverage=', {key: coverage.get(key) for key in
          ('expected_cases', 'expected_case_target_pairs', 'complete_pairs', 'failed_pairs', 'missing_pairs')})
    print('joint: budget budget_unit region Dice mean_delta_pp improved_fraction degraded_fraction actual_annotation_counts')
    timing_lookup = {(row['target'], int(row['budget'])): row for row in result.get('timing_groups', [])}
    for row in result['groups']:
        if row['target'] == 'joint':
            timing = timing_lookup.get(('joint', int(row['budget'])), {})
            counts = {key: timing.get(key) for key in
                      ('actual_points_mean', 'actual_boxes_mean', 'actual_rounds_mean', 'actual_prompts_mean')}
            print(row['budget'], row.get('budget_unit') or unit, row['region'], row['dice_mean'], row['mean_delta_pp'],
                  row['improved_fraction'], row['degraded_fraction'], counts)
    if kind == 'point_box':
        print('BUDGET NOTE: each paired round contains one box and one point; 5 rounds can use 10 annotations.')
    for name in ('region_summary.csv', 'timing_summary.csv', 'per_case_metrics.csv'):
        print('CSV:', folder / name)
PY
)
run_stage 12_report /usr/bin/python3 -c "$BRATS_REPORT_CODE" "${BRATS_SUMMARY_RUNS[@]}"
printf '\n[FINISHED] val80 correction only; initial predictions reused. No training/freeze/test100.\n'
printf 'Results: %s\nStage logs: %s\n' "$BRATS_RUN_ROOT" "$BRATS_LOG_ROOT"
