"""Apply the frozen policy on the official test100 baseline, then score it paired.

Edits are computed on the exported baseline B_exp inside the window, then written
onto the official baseline B_off. Where B_off and B_exp disagree, the official
label is kept (section 4.7). Scoring recomputes baseline Dice and checks it row for
row against the official per_case_metrics.csv.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from statistics import fmean

import nibabel as nib
import numpy as np

from ...common import check_file, file_identity, read_json, relocate_path, same_grid, write_json
from ..dataset import HEADS, catalog, load_mask, split_manifest
from . import data3d as D
from .policy3d import Window
from .select3d import (MASK_GAIN_PP, bootstrap, bound_window_entries, crop, load_arms, load_edit_roi,
                       load_frozen, read_scores, sam_score_path, score_path, write_csv)

OFFICIAL = Path("/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/"
                "nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres/"
                "fold_0/test100_15_modalities")
LABELS = (*HEADS, "ED", "NCR")
MASK_CODES = tuple(range(1, 16))
SCORE_FILES = ("test100_summary.csv", "test100_per_case.csv", "test100_per_mask.csv")


def verified_official(official, rows, model):
    matrix = read_json(official / "manifest.json")
    contract = matrix["contract"]
    checkpoint = model["fold_0/checkpoint_best.pth"]
    provenance = contract["provenance"]
    if (matrix["status"] != "complete" or contract["protocol"] != "available_files"
            or set(contract["case_ids"]) != set(rows) or set(contract["mask_codes"]) != set(MASK_CODES)
            or not contract["mirroring"] or contract["empty_both_dice"] is not None
            or provenance["checkpoint_sha256"] != checkpoint["sha256"]):
        raise ValueError("Official nnU-Net test matrix is not paired to this deployment")
    return file_identity(official / "manifest.json")


def prediction_path(root, patient):
    return root / "test_predictions" / "receipts" / f"{patient}.json"


def mask_path(root, code, patient):
    return root / f"mask_{code:02d}" / f"{patient}.nii.gz"


def save_prediction(path, labels, reference):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.nii.gz")
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(labels, reference.affine, header), temporary)
    temporary.replace(path)
    return file_identity(path)


def refined_volume(official_baseline, exported_baseline, entry, sam_entry, policy, roi):
    """Compose edits on B_exp inside the window, write onto B_off keeping official labels where they differ."""
    box = entry["box"]
    base = crop(exported_baseline, box)
    prior, arms = load_arms(entry, sam_entry)
    window = Window.from_window(base, roi, prior, arms)
    edited = window.scatter(base, roi, window.apply(policy))
    final = official_baseline.copy()
    off_window = crop(official_baseline, box)
    change = roi & (edited != base) & (off_window == base)
    crop(final, box)[change] = edited[change]
    for head in set(range(3)) - set(policy.heads):
        if np.any((off_window[change] > head) != (edited[change] > head)):
            raise AssertionError("An inactive region was edited")
    return final, int(np.count_nonzero(change))


def predict_patient(task):
    root, official, patient, frozen, active, policy_identity, official_binding = task
    path = prediction_path(root, patient)
    binding = {"policy": policy_identity, "official": official_binding, "gt_used": False}
    if path.exists():
        previous = read_json(path)
        if previous["binding"] != binding or set(previous["pairs"]) != {str(c) for c in MASK_CODES}:
            raise ValueError("Found incompatible test prediction")
        for row in previous["pairs"].values():
            check_file(row["baseline"])
            if row["result"] != row["baseline"]:
                check_file(row["result"])
        return patient
    r3d = sam = windows = {}
    if active:
        geometry = {key: frozen[key] for key in ("patch", "step", "mirror")}
        r3d_path = score_path(root, "test", patient)
        r3d_binding, r3d = read_scores(r3d_path, {
            **geometry, "checkpoint": frozen["checkpoint"], "gt_used": False,
        }, set(active), allow_extra=True)
        windows = bound_window_entries(root, "test", patient, r3d_binding["window_packet"])
        sam_codes = {code for code in active if frozen["policies"][code].arms & {"RS", "RS0"}}
        if sam_codes:
            _, sam = read_scores(sam_score_path(root, "test", patient), {
                **geometry, "k": frozen["sam_k"], "sam_checkpoint": frozen["sam_checkpoint"],
                "r3d_checkpoint": frozen["checkpoint"], "r3d_scores": file_identity(r3d_path), "gt_used": False,
            }, sam_codes, allow_extra=True)
    pairs = {}
    for code, policy in sorted(frozen["policies"].items()):
        official_path = mask_path(official / "predictions", code, patient)
        baseline_identity = file_identity(official_path)
        result_identity = baseline_identity
        changes = 0
        if policy.rules:
            entry = r3d[code]
            input_pair = active[code]
            if (entry["baseline"] != input_pair.mask or entry["probability"] != input_pair.probability
                    or input_pair.baseline_model != frozen["baseline_model"]):
                raise ValueError(f"{patient} mask {code}: test score and frozen baseline differ")
            sam_entry = sam.get(code)
            if sam_entry and any(sam_entry[key] != entry[key] for key in ("baseline", "probability", "box")):
                raise ValueError(f"{patient} mask {code}: SAM source or window differs")
            official_baseline, reference = load_mask(baseline_identity)
            exported_baseline, exported_reference = load_mask(input_pair.mask)
            same_grid(reference, exported_reference)
            roi = load_edit_roi(windows[code], entry)
            final, changes = refined_volume(official_baseline, exported_baseline, entry, sam_entry, policy, roi)
            if changes:
                target = mask_path(root / "test_predictions", code, patient)
                result_identity = save_prediction(target, final, reference)
        pairs[str(code)] = {"baseline": baseline_identity, "result": result_identity, "changed_voxels": changes}
    write_json(path, {"binding": binding, "pairs": pairs})
    return patient


def predict(args, frozen):
    root = args.output
    rows = {r["case_id"]: r for r in split_manifest(args.project, "test")}
    if len(rows) != 100 or set(rows) & set(frozen["validation_ids"]):
        raise ValueError("Expected 100 held-out test patients")
    official_binding = verified_official(args.official, rows, frozen["baseline_model"])
    codes = tuple(c for c, policy in frozen["policies"].items() if policy.rules)
    active_catalog = catalog(args.project, "test", codes=codes) if codes else {}
    policy_identity = file_identity(root / "frozen3d.json")
    jobs = []
    for cid in sorted(rows):
        active = {p.code: p for p in active_catalog.get(cid, [])}
        if set(active) != set(codes):
            raise ValueError(f"{cid}: test exports do not cover all active combinations")
        jobs.append((root, args.official, cid, frozen, active, policy_identity, official_binding))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, cid in enumerate(pool.map(predict_patient, jobs, chunksize=1), 1):
            if i % 10 == 0:
                print(f"test deployment {i}/100 {cid}", flush=True)


def bin_region(labels, index):
    return labels > index if index < 3 else labels == index - 2


def dice(prediction, reference):
    den = int(prediction.sum()) + int(reference.sum())
    return 200.0 * np.count_nonzero(prediction & reference) / den if den else 100.0


def score_patient(task):
    root, official, patient, truth_identity, frozen, policy_identity, official_binding = task
    receipt = read_json(prediction_path(root, patient))
    if (receipt["binding"] != {"policy": policy_identity, "official": official_binding, "gt_used": False}
            or set(receipt["pairs"]) != {str(c) for c in MASK_CODES}):
        raise ValueError(f"{patient}: missing or incompatible deployment receipt")
    truth, ref = load_mask(truth_identity)
    truth_regions = [bin_region(truth, i) for i in range(5)]
    rows = []
    for code, files in receipt["pairs"].items():
        code = int(code)
        if relocate_path(files["baseline"]["path"]) != mask_path(official / "predictions", code, patient).resolve():
            raise ValueError(f"{patient} mask {code}: receipt does not reference the official baseline mask")
        base, base_ref = load_mask(files["baseline"])
        same_grid(base_ref, ref)
        if files["result"] == files["baseline"]:
            final = base
        else:
            final, final_ref = load_mask(files["result"])
            same_grid(final_ref, ref)
        if int(np.count_nonzero(base != final)) != files["changed_voxels"]:
            raise ValueError(f"{patient} mask {code}: edit count changed")
        for i, region in enumerate(LABELS):
            b, g = bin_region(base, i), truth_regions[i]
            a = b if final is base else bin_region(final, i)
            if i < 3 and i not in frozen["policies"][code].heads and not np.array_equal(a, b):
                raise ValueError(f"{patient} mask {code}: inactive region changed")
            d0, d1 = dice(b, g), dice(a, g)
            rows.append({"case_id": patient, "mask_code": code, "region": region, "baseline_pct": d0,
                         "final_pct": d1, "gain_pp": d1 - d0,
                         "both_empty_baseline": not bool(b.any() or g.any()),
                         "added_voxels": int(np.count_nonzero(a & ~b)),
                         "removed_voxels": int(np.count_nonzero(b & ~a)), "empty_gt": not bool(g.any()),
                         "fp_empty_gt_voxels": int(a.sum()) if not g.any() else 0})
    return rows


def official_metrics(official):
    result = {}
    with (official / "per_case_metrics.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            value = row["dice"]
            key = (row["case_id"], int(row["mask_code"]), row["region"])
            if key in result:
                raise ValueError(f"Duplicate official score for {key}")
            dice_fraction = float(value) if value else None
            if dice_fraction is not None and not 0.0 <= dice_fraction <= 1.0:
                raise ValueError(f"Invalid official Dice for {key}")
            result[key] = dice_fraction * 100.0 if dice_fraction is not None else None
    return result


def mask_acceptance(results, patients):
    gains = {(r["case_id"], r["mask_code"], r["region"]): r["gain_pp"] for r in results}
    rows = []
    for code in MASK_CODES:
        regional_gains = [[gains[patient, code, region] for region in HEADS] for patient in patients]
        case_gains = [fmean(row) for row in regional_gains]
        stats = bootstrap(case_gains)
        del stats["pass"]
        mean_gain = fmean(case_gains)
        rows.append({"mask_code": code, **stats, "mean_gain_pp": mean_gain, **{
            f"{region.lower()}_mean_gain_pp": fmean(column)
            for region, column in zip(HEADS, zip(*regional_gains))
        }, "passes_target": mean_gain >= MASK_GAIN_PP})
    passed = sum(row["passes_target"] for row in rows)
    return {"target_mean_gain_pp": MASK_GAIN_PP, "passed_count": passed,
            "all_passed": passed == len(MASK_CODES), "per_mask": rows}


def score(args, frozen):
    root = args.output
    complete = root / "test100_summary.json"
    deployment = {r["case_id"]: r for r in split_manifest(args.project, "test")}
    official_binding = verified_official(args.official, deployment, frozen["baseline_model"])
    metrics_identity = file_identity(args.official / "per_case_metrics.csv")
    policy_identity = file_identity(root / "frozen3d.json")
    if complete.exists():
        previous = read_json(complete)
        if previous["frozen_policy"] != policy_identity or previous["official_baseline"] != official_binding:
            raise ValueError("Existing test metrics belong to a different frozen policy or baseline")
        if "mask_acceptance" in previous:
            if previous["official_metrics"] != metrics_identity:
                raise ValueError("Existing test metrics refer to different official baseline records")
            for name in SCORE_FILES:
                check_file(previous["artifacts"][name])
            return previous["mask_acceptance"]
    truths = {r["case_id"]: r["gt"] for r in split_manifest(args.project, "test", truth=True)}
    if len(truths) != 100 or set(deployment) != set(truths):
        raise ValueError("Test score requires the complete 100-case whitelist")
    patients = sorted(truths)
    if missing := [cid for cid in patients if not prediction_path(root, cid).is_file()]:
        raise ValueError(f"Test score requires 100 completed prediction receipts; {len(missing)} missing")
    jobs = [(root, args.official, cid, truths[cid], frozen, policy_identity, official_binding) for cid in patients]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for scores in pool.map(score_patient, jobs, chunksize=1):
            results.extend(scores)
    recorded = official_metrics(args.official)
    expected = {(patient, code, region) for patient in patients for code in MASK_CODES for region in LABELS}
    measured = {(r["case_id"], r["mask_code"], r["region"]) for r in results}
    if len(results) != len(expected) or measured != expected or recorded.keys() != expected:
        raise ValueError("Incomplete test metric matrix")
    for row in results:
        reference = recorded[row["case_id"], row["mask_code"], row["region"]]
        if (reference is None) != row["both_empty_baseline"] or (
            reference is not None and abs(row["baseline_pct"] - reference) > 5e-5
        ):
            raise ValueError("Recomputed baseline Dice differs from the official paired records")
        row["official_baseline_pct"] = reference
    summary = []
    for code in MASK_CODES:
        for region in LABELS:
            group = [r for r in results if r["mask_code"] == code and r["region"] == region]
            stats = bootstrap([r["gain_pp"] for r in group])
            verified = [r["official_baseline_pct"] for r in group if r["official_baseline_pct"] is not None]
            summary.append({"mask_code": code, "region": region,
                            "enabled": region in [HEADS[h] for h in frozen["policies"][code].heads],
                            "baseline_pct": float(np.mean([r["baseline_pct"] for r in group])),
                            "final_pct": float(np.mean([r["final_pct"] for r in group])),
                            "official_baseline_pct": float(np.mean(verified)) if verified else None,
                            "added_voxels": sum(r["added_voxels"] for r in group),
                            "removed_voxels": sum(r["removed_voxels"] for r in group), **stats})
    acceptance = mask_acceptance(results, patients)
    write_csv(root / "test100_summary.csv", summary)
    write_csv(root / "test100_per_case.csv", results)
    write_csv(root / "test100_per_mask.csv", acceptance["per_mask"])
    changes = Counter(row["mask_code"] for row in results if row["region"] in HEADS and
                      (row["added_voxels"] or row["removed_voxels"]))
    enabled_units = [r for r in summary if r["region"] in HEADS and r["enabled"]]
    enabled_gain = fmean(r["mean_gain_pp"] for r in enabled_units) if enabled_units else 0.0
    write_json(complete, {"patients": 100, "combinations": 15, "case_combinations": 1500,
                          "region_rows": len(results), "frozen_policy": policy_identity,
                          "enabled_units": len(enabled_units),
                          "enabled_unit_mean_gain_pp": enabled_gain,
                          "all45_mean_gain_pp": fmean(r["mean_gain_pp"] for r in acceptance["per_mask"]),
                          "mask_acceptance": acceptance,
                          "official_baseline": official_binding,
                          "official_metrics": metrics_identity,
                          "number_of_changed_patient_region_units_by_mask": dict(changes),
                          "rows": summary, "artifacts": {name: file_identity(root / name)
                          for name in SCORE_FILES}})
    return acceptance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("codes", "predict", "score"))
    p.add_argument("--output", type=Path, default=D.DEFAULT_OUTPUT)
    p.add_argument("--project", type=Path, default=D.PROJECT)
    p.add_argument("--official", type=Path, default=OFFICIAL)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    args.output = args.output.resolve()
    frozen = load_frozen(args.output)
    if args.stage == "codes":
        print(" ".join(str(c) for c, policy in sorted(frozen["policies"].items()) if policy.rules))
    elif args.stage == "predict":
        predict(args, frozen)
    else:
        acceptance = score(args, frozen)
        print(f"Scored 100x15. {acceptance['passed_count']}/15 combinations reached "
              f"{acceptance['target_mean_gain_pp']:+.2f} pp.", flush=True)


if __name__ == "__main__":
    main()
