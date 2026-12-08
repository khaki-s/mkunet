"""Score the v3 proposal and first-turn gates on the complete val80 split."""
from __future__ import annotations

import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean

from ...common import file_identity, read_json, write_json
from ..dataset import HEADS, PROJECT
from .auto_interactive import read_deployment, rollout_identity
from .check_support_none_replay import LEGACY_MARGIN, covers_anchor


ANCHOR_STAGE = "v3_stage1_anchors"
TURN1_STAGE = "v3_stage1_turn1"
VAL_CASES = 80
ALTERNATIVES = 6
ANCHOR_TARGET = 45
ET_ADD_TARGET = 5
TURN1_TARGET_PP = 0.40
HISTORICAL_TURN1_PP = 0.10114
HISTORICAL_COHORTS = {
    "anchor": "e2ed062ca27d851b7291462277c1b02116c60f14b9f105df74b56ad8ae1bec1f",
    "et_add": "7ce5ba90b212ba85cb1941a732f3c7295d3dc37bfc65f24438451288fbcf1133",
}


def patient_digest(patients):
    return sha256("".join(f"{patient}\n" for patient in sorted(patients)).encode()).hexdigest()


def full_cohort(paths, expected, description):
    if set(paths) != set(expected):
        missing = sorted(set(expected) - set(paths))
        extra = sorted(set(paths) - set(expected))
        raise ValueError(f"{description} must cover val80 exactly; missing {missing}, extra {extra}")


def read_run(directory, project, stage):
    source, manifest_identity = read_deployment(project, "validation")
    rows = {row["case_id"]: row for row in source["cases"]}
    if len(rows) != VAL_CASES or any(row["availability"] != [1, 1, 1, 1] for row in rows.values()):
        raise ValueError("Stage 1 requires all 80 original validation patients and all four modalities")
    contract = read_json(directory / "run.json")
    if (contract.get("stage") != stage or contract.get("split") != "validation"
            or contract.get("mask_code") != 15 or contract.get("budget") != 1
            or contract.get("alternatives") != ALTERNATIVES or contract.get("limit") != 0
            or contract.get("gt_used_for_proposals") is not False
            or contract.get("collection") is not (stage == TURN1_STAGE)
            or contract.get("corrector") != "nnInteractive"
            or contract.get("manifest") != manifest_identity
            or contract.get("checkpoint") != source["initial_checkpoint"]):
        raise ValueError(f"{directory}: expected the full val80 mask15 {stage} run contract")
    return rows, contract


def read_candidates(directory, rows, *, historical=False, anchor_only=False):
    paths = {path.parent.name: path for path in (directory / "cases").glob("*/trajectory.json")}
    full_cohort(paths, rows, str(directory))
    expected_snapshots = {"0"} if anchor_only else {"0", "1"}
    result = {}
    for patient, path in sorted(paths.items()):
        receipt = read_json(path)
        trace = receipt["trace"]
        snapshots = receipt["snapshots"]
        if (receipt["case_id"] != patient or snapshots.get("0") != rows[patient]["prediction"]
                or not trace or trace[0]["round"] != 1 or (not historical and len(trace) != 1)
                or (not historical and set(snapshots) != expected_snapshots)):
            raise ValueError(f"{path}: incompatible baseline or first-turn receipt")
        candidates = trace[0]["candidates"]
        if not isinstance(candidates, list) or len(candidates) > ALTERNATIVES:
            raise ValueError(f"{path}: invalid first-turn shortlist")
        if anchor_only and any(entry.get("delta_pp") is not None for entry in candidates):
            raise ValueError(f"{path}: the anchor shortlist must be label-free")
        result[patient] = candidates
    return result


def read_oracle(directory, rows, checkpoint):
    contract = read_json(directory / "run.json")
    science = contract["science"]
    paths = {path.stem: path for path in (directory / "records" / "joint").glob("*.json")}
    full_cohort(paths, rows, str(directory))
    if (contract.get("status") != "complete" or contract.get("split") != "validation"
            or contract.get("verified_initialization") is not True or contract.get("pilot") is not False
            or contract.get("full_case_count") != VAL_CASES or len(contract["case_ids"]) != VAL_CASES
            or science.get("prompt_kind") != "point_box"
            or science.get("initial_checkpoint_sha256") != checkpoint["sha256"]):
        raise ValueError("Expected the complete historical joint point-box oracle on the original checkpoint")
    full_cohort(contract["case_ids"], rows, "Historical point-box oracle contract")
    result = {}
    for patient, path in sorted(paths.items()):
        record = read_json(path)
        if (record["case_id"] != patient or record["split"] != "validation" or record["target"] != "joint"
                or record["prompt_kind"] != "point_box" or record["status"] != "complete" or not record["steps"]):
            raise ValueError(f"{path}: expected the historical first joint point-box action")
        prompt = record["steps"][0]["prompt"]
        point = prompt["anchor"]
        positive = prompt["positive"]
        if (not isinstance(point, list) or len(point) != 3
                or any(type(value) is not int or value < 0 for value in point)
                or point != prompt["voxel"] or type(positive) is not bool):
            raise ValueError(f"{path}: invalid historical first-turn anchor")
        result[patient] = HEADS.index(prompt["head"]), positive, point
    return result


def candidate_direction(entry, patient):
    head, positive = entry["prompt"]["head"], entry["prompt"]["positive"]
    if type(head) is not int or not 0 <= head < len(HEADS) or type(positive) is not bool:
        raise ValueError(f"{patient}: invalid candidate head or direction")
    return head, positive


def anchor_matches(candidates, head, positive, point, patient):
    signed = []
    for index, entry in enumerate(candidates):
        prompt = entry["prompt"]
        bounds = prompt["support_box"]
        if (not isinstance(bounds, list) or len(bounds) != 3
                or any(len(pair) != 2 or any(type(value) is not int for value in pair)
                       or not 0 <= pair[0] < pair[1] for pair in bounds)):
            raise ValueError(f"{patient}: invalid candidate native support box")
        if candidate_direction(entry, patient) == (head, positive):
            signed.append(index)
    return signed, [index for index in signed if covers_anchor(candidates[index]["prompt"], point)]


def score_anchors(args):
    rows, contract = read_run(args.output, args.project, ANCHOR_STAGE)
    legacy = read_json(args.legacy_collection / "run.json")
    if (legacy.get("split") != "validation" or legacy.get("mask_code") != 15
            or legacy.get("collection") is not True or legacy.get("gt_used_for_proposals") is not False
            or legacy.get("limit") != 0 or legacy.get("alternatives") != ALTERNATIVES
            or any(legacy[key] != contract[key] for key in ("manifest", "checkpoint"))
            or any(legacy[key]["sha256"] != contract[key]["sha256"] for key in ("r3d_checkpoint", "protocol"))):
        raise ValueError("The historical collection must share the original val80 baseline, R3D and protocol")
    old = read_candidates(args.legacy_collection, rows, historical=True)
    new = read_candidates(args.output, rows, anchor_only=True)
    oracle = read_oracle(args.gt_oracle, rows, contract["checkpoint"])
    patients = []
    for patient, (head, positive, point) in oracle.items():
        old_signed, old_hits = anchor_matches(old[patient], head, positive, point, patient)
        signed, hits = anchor_matches(new[patient], head, positive, point, patient)
        patients.append({
            "case_id": patient, "head": HEADS[head], "positive": positive, "anchor": point,
            "historical_same_sign": old_signed, "historical_hits": old_hits,
            "candidates": len(new[patient]), "same_sign": signed, "hits": hits,
            "historical_same_sign_count": len(old_signed), "same_sign_count": len(signed),
        })
    anchor_cohort = [row for row in patients if row["historical_same_sign"]]
    et_cohort = [row for row in patients if row["head"] == "ET" and row["positive"]]
    cohort_digests = {
        "anchor": patient_digest(row["case_id"] for row in anchor_cohort),
        "et_add": patient_digest(row["case_id"] for row in et_cohort),
    }
    old_hits = sum(bool(row["historical_hits"]) for row in anchor_cohort)
    old_et_hits = sum(bool(row["historical_hits"]) for row in et_cohort)
    if (len(anchor_cohort), old_hits, len(et_cohort), old_et_hits) != (65, 21, 11, 0) or (
            cohort_digests != HISTORICAL_COHORTS):
        raise ValueError("Historical cohort changed from the fixed 21/65 and ET+ 0/11 reference")
    anchor_hits = sum(bool(row["hits"]) for row in anchor_cohort)
    et_hits = sum(bool(row["hits"]) for row in et_cohort)
    et_shortlisted = sum(bool(row["same_sign"]) for row in et_cohort)
    report = {
        "stage": ANCHOR_STAGE, "cases": len(patients), "anchor_hits": anchor_hits, "et_add_hits": et_hits,
        "et_add_same_sign": et_shortlisted,
        "et_add_candidates": sum(row["same_sign_count"] for row in et_cohort),
        "passed": anchor_hits >= ANCHOR_TARGET and et_hits >= ET_ADD_TARGET,
        "rollout": rollout_identity(contract), "manifest": contract["manifest"],
        "historical_anchor_hits": old_hits, "historical_et_add_hits": old_et_hits,
        "historical_et_add_same_sign": sum(bool(row["historical_same_sign"]) for row in et_cohort),
        "anchor_denominator": len(anchor_cohort), "et_add_denominator": len(et_cohort),
        "anchor_target": ANCHOR_TARGET, "et_add_target": ET_ADD_TARGET,
        "all_val80_anchor_hits": sum(bool(row["hits"]) for row in patients),
        "all_val80_same_sign": sum(bool(row["same_sign"]) for row in patients),
        "support_box_margin_voxels": LEGACY_MARGIN, "cohort_sha256": cohort_digests,
        "legacy_collection": file_identity(args.legacy_collection / "run.json"),
        "gt_oracle": file_identity(args.gt_oracle / "run.json"),
        "patients": patients,
    }
    write_json(args.output / "summary.json", report)
    print(f"val80 anchor coverage {anchor_hits}/65 (historical 21/65), "
          f"ET+ {et_hits}/11 (historical 0/11), ET+ shortlisted {et_shortlisted}/11, "
          f"passed={report['passed']}")


def candidate_delta(entry, patient):
    delta = entry.get("delta_pp")
    if (not isinstance(delta, list) or len(delta) != len(HEADS)
            or any(type(value) not in (int, float) or not isfinite(value) or not -100 <= value <= 100
                   for value in delta)):
        raise ValueError(f"{patient}: expected finite WT, TC and ET paired Dice gains in pp")
    changed = entry.get("changed_voxels")
    if type(changed) is not int or changed < 0 or (changed == 0 and any(delta)):
        raise ValueError(f"{patient}: inconsistent changed_voxels and paired Dice gains")
    return delta, changed


def turn1_patient(patient, candidates, groups):
    """Find separate best head gains and the gains of the single best Macro action."""
    choice, gain = None, 0.0
    selected_delta = [0.0] * len(HEADS)
    independent = selected_delta.copy()
    for index, entry in enumerate(candidates):
        head, positive = candidate_direction(entry, patient)
        delta, changed = candidate_delta(entry, patient)
        macro = mean(delta)
        group = groups[head, positive]
        group["candidates"] += 1
        group["no_change"] += changed == 0
        group["macro_positive"] += macro > 0
        group["prompted_head_positive"] += delta[head] > 0
        independent = [max(current, value) for current, value in zip(independent, delta, strict=True)]
        if macro > gain:
            choice, gain, selected_delta = index, macro, delta
    return {"case_id": patient, "candidates": len(candidates),
            "oracle_candidate": choice, "oracle_macro_delta_pp": gain,
            "head_independent_oracle_pp": dict(zip(HEADS, independent, strict=True)),
            "head_at_macro_oracle_pp": dict(zip(HEADS, selected_delta, strict=True))}


def score_turn1(args):
    rows, contract = read_run(args.output, args.project, TURN1_STAGE)
    candidates = read_candidates(args.output, rows)
    groups = {(head, positive): {"candidates": 0, "no_change": 0, "macro_positive": 0,
                                 "prompted_head_positive": 0}
              for head in range(len(HEADS)) for positive in (True, False)}
    patients = [turn1_patient(patient, shortlist, groups) for patient, shortlist in candidates.items()]
    by_head_polarity = {}
    for (head, positive), group in groups.items():
        count = group["candidates"]
        by_head_polarity[f"{HEADS[head]}{'+' if positive else '-'}"] = {
            **group,
            "macro_positive_rate": group["macro_positive"] / count if count else None,
            "prompted_head_positive_rate": group["prompted_head_positive"] / count if count else None,
        }
    gain = mean(row["oracle_macro_delta_pp"] for row in patients)
    report = {
        "stage": TURN1_STAGE, "cases": len(patients), "best_first_turn_gain_pp": gain,
        "target_pp": TURN1_TARGET_PP, "passed": gain >= TURN1_TARGET_PP,
        "historical_first_turn_gain_pp": HISTORICAL_TURN1_PP,
        "net_above_historical_pp": gain - HISTORICAL_TURN1_PP,
        "rollout": rollout_identity(contract), "manifest": contract["manifest"],
        "oracle_stop_cases": sum(row["oracle_candidate"] is None for row in patients),
        "by_head_polarity": by_head_polarity,
        **{metric: {head: mean(row[metric][head] for row in patients) for head in HEADS}
           for metric in ("head_independent_oracle_pp", "head_at_macro_oracle_pp")},
        "patients": patients,
    }
    write_json(args.output / "summary.json", report)
    print(f"val80 Turn-1 oracle Macro {gain:+.5f} pp (target +{TURN1_TARGET_PP:.2f} pp), "
          f"vs historical {report['net_above_historical_pp']:+.5f} pp, passed={report['passed']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    anchors = commands.add_parser("anchor", help="score geometry against the fixed historical cohorts")
    anchors.add_argument("--legacy-collection", type=Path, required=True)
    anchors.add_argument("--gt-oracle", type=Path, required=True)
    turn1 = commands.add_parser("turn1", help="score the best real first-turn response and STOP")
    for command in (anchors, turn1):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--project", type=Path, default=PROJECT)
    args = parser.parse_args()
    (score_anchors if args.command == "anchor" else score_turn1)(args)


if __name__ == "__main__":
    main()
