#!/usr/bin/env python3
"""Retrospective GT oracles; never train, infer, or modify source predictions.

CSV metrics preserve the project's case-equal Dice and both-empty=None policy.
Optional spatial analysis grants one *perfect error component* per operation;
it is not a prediction of achievable click performance.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

REGIONS = ("WT", "TC", "ET")
DEFAULT_SOURCE = Path("/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/"
    "nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres/"
    "fold_0/test100_15_modalities")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean(values):
    selected = [v for v in values if v is not None]
    return statistics.mean(selected) if selected else None


def dice(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else None


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(source):
    with (source / "per_case_metrics.csv").open() as stream:
        raw = list(csv.DictReader(stream))
    result = []
    for item in raw:
        if item["region"] not in REGIONS:
            continue
        row = {"case_id": item["case_id"], "mask_code": int(item["mask_code"]),
               "n_modalities": int(item["n_modalities"]), "region": item["region"],
               "dice": float(item["dice"]) if item["dice"] else None}
        for name in ("ref_mm3", "pred_mm3", "fp_mm3", "fn_mm3"):
            row[name] = float(item[name])
        row["tp_mm3"] = row["ref_mm3"] - row["fn_mm3"]
        if min(row[name] for name in ("tp_mm3", "fp_mm3", "fn_mm3")) < 0:
            raise ValueError("Negative confusion volume")
        if not math.isclose(row["tp_mm3"], row["pred_mm3"] - row["fp_mm3"], abs_tol=1e-5):
            raise ValueError("Confusion volumes disagree")
        reconstructed = dice(row["tp_mm3"], row["fp_mm3"], row["fn_mm3"])
        if (row["dice"] is None) != (reconstructed is None) or (
                reconstructed is not None and not math.isclose(row["dice"], reconstructed, abs_tol=1e-12)):
            raise ValueError("Dice reconstructed from confusion volumes disagrees")
        row["recall"] = row["tp_mm3"] / row["ref_mm3"] if row["ref_mm3"] else None
        row["precision"] = row["tp_mm3"] / row["pred_mm3"] if row["pred_mm3"] else None
        row["oracle_fix_all_fn"] = dice(row["tp_mm3"] + row["fn_mm3"], row["fp_mm3"], 0.)
        row["oracle_fix_all_fp"] = dice(row["tp_mm3"], 0., row["fn_mm3"])
        row["oracle_fix_both"] = 1. if row["ref_mm3"] > 0 else None
        result.append(row)
    keys = {(r["case_id"], r["mask_code"], r["region"]) for r in result}
    if len(keys) != len(result):
        raise ValueError("Duplicate case/mask/region row")
    return result


def summarize(rows):
    result = []
    for code in sorted({r["mask_code"] for r in rows}):
        for region in REGIONS:
            subset = [r for r in rows if r["mask_code"] == code and r["region"] == region]
            before = mean([r["dice"] for r in subset])
            result.append({
                "mask_code": code, "n_modalities": code.bit_count(), "region": region,
                "n_cases": len(subset), "n_valid_dice": sum(r["dice"] is not None for r in subset),
                "n_empty_gt": sum(r["ref_mm3"] == 0 for r in subset),
                "baseline_dice": before,
                "perfect_all_dice": mean([r["oracle_fix_both"] for r in subset]),
                "absolute_ceiling_gain_pp": 100 * (1 - before),
                "oracle_fix_all_fn": mean([r["oracle_fix_all_fn"] for r in subset]),
                "oracle_fix_all_fp": mean([r["oracle_fix_all_fp"] for r in subset]),
                "n_gt_present_pred_empty": sum(r["ref_mm3"] > 0 and r["pred_mm3"] == 0 for r in subset),
                "n_gt_present_zero_overlap": sum(r["ref_mm3"] > 0 and r["tp_mm3"] == 0 for r in subset),
                "n_dice_lt_0_5": sum(r["dice"] is not None and r["dice"] < .5 for r in subset),
                "n_dice_lt_0_8": sum(r["dice"] is not None and r["dice"] < .8 for r in subset),
                "n_recall_lt_0_1": sum(r["recall"] is not None and r["recall"] < .1 for r in subset),
                "total_fp_mm3": sum(r["fp_mm3"] for r in subset),
                "total_fn_mm3": sum(r["fn_mm3"] for r in subset),
            })
    return result


def topk_curves(full):
    result = []
    for region in REGIONS:
        subset = sorted((r for r in full if r["region"] == region and r["ref_mm3"] > 0),
                        key=lambda r: (r["dice"], r["case_id"]))
        before = mean([r["dice"] for r in subset])
        gain = 0.
        for k in range(len(subset) + 1):
            if k:
                gain += 1 - subset[k - 1]["dice"]
            result.append({"region": region, "perfect_cases_k": k,
                           "n_cases": len(subset), "baseline_dice": before,
                           "oracle_dice": before + gain / len(subset),
                           "gain_pp": 100 * gain / len(subset),
                           "deficit_recovered_fraction": gain / (len(subset) * (1 - before))})
    return result


def optimal_component_dice(tp, fp, fn, fn_sizes, fp_sizes, budget):
    """Exact optimum under <=budget *original* error-component corrections.

    For fixed counts of FN and FP components, larger components never reduce
    Dice. Sort within polarity, then enumerate all count allocations.
    """
    from itertools import accumulate
    pos = [0, *accumulate(sorted(fn_sizes, reverse=True))]
    neg = [0, *accumulate(sorted(fp_sizes, reverse=True))]
    best = (dice(tp, fp, fn), 0, 0, 0, 0)
    for nfn in range(min(budget, len(fn_sizes)) + 1):
        for nfp in range(min(budget - nfn, len(fp_sizes)) + 1):
            candidate = dice(tp + pos[nfn], fp - neg[nfp], fn - pos[nfn])
            if candidate is not None and candidate > best[0]:
                best = candidate, nfn, nfp, pos[nfn], neg[nfp]
    return best


def spatial_et(source, manifest, full, output):
    import nibabel as nib
    import numpy as np
    from scipy.ndimage import generate_binary_structure, label
    ground_truth = Path(manifest["contract"]["gt_folder"])
    structure = generate_binary_structure(3, 1)  # six face-connected neighbors
    metrics = sorted((r for r in full if r["region"] == "ET"), key=lambda r: r["case_id"])
    component_rows, gt_components, verified_sources, parent_preserving = [], [], [], []
    for index, row in enumerate(metrics):
        case = row["case_id"]
        gt_path = ground_truth / (case + ".nii.gz")
        pred_path = source / "predictions/mask_15" / (case + ".nii.gz")
        gi, pi = nib.load(gt_path), nib.load(pred_path)
        if gi.shape != pi.shape or not np.allclose(gi.affine, pi.affine, rtol=0, atol=1e-4):
            raise ValueError(f"Grid mismatch: {case}")
        gt, pred = np.asanyarray(gi.dataobj), np.asanyarray(pi.dataobj)
        if not np.isin(gt, (0, 1, 2, 3)).all() or not np.isin(pred, (0, 1, 2, 3)).all():
            raise ValueError(f"Unexpected labels: {case}")
        voxel = float(abs(np.linalg.det(gi.affine[:3, :3])))
        reference, prediction = gt == 3, pred == 3
        tp = int(np.count_nonzero(reference & prediction))
        gt_et_volume = int(reference.sum())
        et_inside_tc = int(np.count_nonzero(reference & (pred >= 2)))
        et_inside_wt = int(np.count_nonzero(reference & (pred > 0)))
        parent_preserving.append({
            "case_id": case, "baseline_et_dice": row["dice"],
            "oracle_et_keep_original_wt_tc": 2 * et_inside_tc / (gt_et_volume + et_inside_tc),
            "oracle_et_keep_original_wt_only": 2 * et_inside_wt / (gt_et_volume + et_inside_wt),
            "gt_et_outside_pred_tc_mm3": (gt_et_volume - et_inside_tc) * voxel,
            "gt_et_outside_pred_wt_mm3": (gt_et_volume - et_inside_wt) * voxel,
            "scope": "Perfect ET relabeling restricted to unchanged parent mask(s)",
        })
        fp_mask, fn_mask = prediction & ~reference, reference & ~prediction
        fp, fn = int(fp_mask.sum()), int(fn_mask.sum())
        for name, value in (("tp_mm3", tp), ("fp_mm3", fp), ("fn_mm3", fn)):
            if not math.isclose(row[name], value * voxel, abs_tol=1e-5):
                raise ValueError(f"Volume changed since evaluation: {case} {name}")
        if not math.isclose(row["dice"], dice(tp, fp, fn), abs_tol=1e-12):
            raise ValueError(f"Spatial Dice mismatch: {case}")
        fp_labels, nfp = label(fp_mask, structure=structure)
        fp_sizes = np.bincount(fp_labels.ravel())[1:].astype(int).tolist()
        del fp_labels
        fn_labels, nfn = label(fn_mask, structure=structure)
        fn_sizes = np.bincount(fn_labels.ravel())[1:].astype(int).tolist()
        del fn_labels
        gt_labels, ngt = label(reference, structure=structure)
        gt_sizes = np.bincount(gt_labels.ravel())
        overlap = np.bincount(gt_labels[prediction], minlength=ngt + 1)
        for component in range(1, ngt + 1):
            gt_components.append({"case_id": case, "gt_component_id": component,
                "gt_component_mm3": float(gt_sizes[component] * voxel),
                "overlap_mm3": float(overlap[component] * voxel),
                "completely_missed": int(overlap[component] == 0),
                "component_recall": float(overlap[component] / gt_sizes[component]),
                "connectivity": 6})
        del gt_labels
        for budget in (0, 1, 3, 5):
            best, use_fn, use_fp, add, remove = optimal_component_dice(tp, fp, fn, fn_sizes, fp_sizes, budget)
            component_rows.append({"case_id": case, "region": "ET", "mask_code": 15,
                "component_budget": budget, "baseline_dice": row["dice"],
                "oracle_dice": best, "gain_pp": 100 * (best - row["dice"]),
                "n_fn_components": nfn, "n_fp_components": nfp,
                "corrected_fn_components": use_fn, "corrected_fp_components": use_fp,
                "corrected_fn_mm3": add * voxel, "corrected_fp_mm3": remove * voxel,
                "connectivity": 6, "scope": "GT-perfect original error components, not clicks"})
        gt_hash = sha256(gt_path)
        recorded_hash = manifest["contract"].get("gt_sha256", {}).get(case)
        if recorded_hash is not None and recorded_hash != gt_hash:
            raise ValueError(f"GT file hash changed: {case}")
        verified_sources.append({"case_id": case, "gt_sha256": gt_hash, "prediction_sha256": sha256(pred_path)})
        if (index + 1) % 10 == 0:
            print(f"Spatial oracle: {index + 1}/{len(metrics)} checked", flush=True)
    write_csv(output / "fullmodality_et_component_oracle.csv", component_rows)
    write_csv(output / "fullmodality_et_gt_components.csv", gt_components)
    write_csv(output / "spatial_oracle_input_hashes.csv", verified_sources)
    write_csv(output / "fullmodality_et_parent_preserving_oracle.csv", parent_preserving)
    summary = [{"component_budget": budget, "n_cases": len(metrics),
                "mean_dice": mean([r["oracle_dice"] for r in component_rows if r["component_budget"] == budget]),
                "mean_gain_pp": mean([r["gain_pp"] for r in component_rows if r["component_budget"] == budget])}
               for budget in (0, 1, 3, 5)]
    write_csv(output / "component_oracle_summary.csv", summary)
    missed = [r for r in gt_components if r["completely_missed"]]
    return {"connectivity": 6, "n_cases": len(metrics), "curve": summary,
            "parent_preserving": {
                "baseline_et_dice": mean([r["baseline_et_dice"] for r in parent_preserving]),
                "oracle_et_keep_original_wt_tc": mean([r["oracle_et_keep_original_wt_tc"] for r in parent_preserving]),
                "oracle_et_keep_original_wt_only": mean([r["oracle_et_keep_original_wt_only"] for r in parent_preserving]),
                "cases_gt_et_outside_pred_tc": sum(r["gt_et_outside_pred_tc_mm3"] > 0 for r in parent_preserving),
                "cases_gt_et_outside_pred_wt": sum(r["gt_et_outside_pred_wt_mm3"] > 0 for r in parent_preserving),
            },
            "total_gt_components": len(gt_components), "completely_missed_gt_components": len(missed),
            "cases_with_missed_gt_component": len({r["case_id"] for r in missed}),
            "missed_gt_total_mm3": sum(r["gt_component_mm3"] for r in missed),
            "missed_gt_components_ge_10mm3": sum(r["gt_component_mm3"] >= 10 for r in missed),
            "missed_gt_components_ge_100mm3": sum(r["gt_component_mm3"] >= 100 for r in missed),
            "largest_missed_components": sorted(missed, key=lambda r: r["gt_component_mm3"], reverse=True)[:20]}


def self_check():
    # Compare the allocation formula with exhaustive component-subset search.
    from itertools import combinations
    fn_sizes, fp_sizes = [1, 4, 2], [3, 7]
    candidates = [(True, x) for x in fn_sizes] + [(False, x) for x in fp_sizes]
    for budget in range(6):
        values = [dice(5, sum(fp_sizes), sum(fn_sizes))]
        for k in range(budget + 1):
            for chosen in combinations(candidates, k):
                add = sum(v for positive, v in chosen if positive)
                remove = sum(v for positive, v in chosen if not positive)
                values.append(dice(5 + add, sum(fp_sizes) - remove, sum(fn_sizes) - add))
        assert math.isclose(optimal_component_dice(5, 10, 7, fn_sizes, fp_sizes, budget)[0], max(values), abs_tol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--spatial", action="store_true", help="Read code15 NIfTI and compute exact error-component oracles")
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve() or args.source.resolve() in args.output.resolve().parents:
        raise ValueError("Analysis outputs must not be written into source results")
    self_check()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.source / "manifest.json").read_text())
    if manifest["status"] != "complete" or manifest["contract"]["provenance"]["split"] != "test":
        raise ValueError("Expected completed held-out test evaluation")
    rows = read_rows(args.source)
    cases = {r["case_id"] for r in rows}
    masks = {r["mask_code"] for r in rows}
    if cases != set(manifest["contract"]["case_ids"]) or masks != set(manifest["contract"]["mask_codes"]):
        raise ValueError("CSV case/mask membership disagrees with manifest")
    if len(rows) != len(cases) * len(masks) * len(REGIONS):
        raise ValueError("Incomplete case/mask/region grid")
    split_path = Path('/data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/splits_final.json')
    fold = json.loads(split_path.read_text())[0]
    if cases & (set(fold['train']) | set(fold['val'])):
        raise ValueError("Test overlaps original train/validation split")
    # Current actual WT/TC/ET GT is nonempty in every case, so all denominators
    # stay at 100 under perfect correction. Refuse misleading top-k otherwise.
    if any(r["ref_mm3"] == 0 for r in rows):
        raise ValueError("This analysis requires explicit empty-GT extension before use on another cohort")
    by_mask = summarize(rows)
    write_csv(args.output / "ceiling_by_mask_region.csv", by_mask)
    cardinality = []
    for group in (1, 2, 3, 4, "all_15", "missing_14"):
        for region in REGIONS:
            selected = [r for r in by_mask if r["region"] == region and
                        (group == "all_15" or group == "missing_14" and r["mask_code"] != 15 or r["n_modalities"] == group)]
            cardinality.append({"group": group, "region": region, "n_masks": len(selected),
                **{name: mean([r[name] for r in selected]) for name in
                   ("baseline_dice", "absolute_ceiling_gain_pp", "oracle_fix_all_fn", "oracle_fix_all_fp")}})
    write_csv(args.output / "ceiling_by_cardinality.csv", cardinality)
    full = [r for r in rows if r["mask_code"] == 15]
    write_csv(args.output / "fullmodality_case_ceiling.csv", full)
    worst = sorted((r for r in full if r["region"] == "ET"), key=lambda r: (r["dice"], r["case_id"]))
    write_csv(args.output / "worst20_et_cases.csv", worst[:20])
    curves = topk_curves(full)
    write_csv(args.output / "fullmodality_worstk_oracle.csv", curves)
    # Whole-case correction ranked by mean WT/TC/ET deficit is jointly realizable
    # by replacing that case's full atomic segmentation with GT (ideal only).
    case_rows = {case: {r["region"]: r for r in full if r["case_id"] == case} for case in cases}
    ordered_cases = sorted(cases, key=lambda case: mean([case_rows[case][region]["dice"] for region in REGIONS]))
    joint = []
    for k in (0, 1, 3, 5, 10, 20, 100):
        selected = set(ordered_cases[:k])
        result = {"perfect_whole_cases_k": k}
        for region in REGIONS:
            result[region] = mean([1. if case in selected else case_rows[case][region]["dice"] for case in cases])
        result["macro_three_regions"] = mean([result[region] for region in REGIONS])
        result["case_ids"] = "|".join(ordered_cases[:k])
        joint.append(result)
    write_csv(args.output / "fullmodality_wholecase_oracle.csv", joint)
    source = {"source_directory": str(args.source.resolve()), "metrics_sha256": sha256(args.source / "per_case_metrics.csv"),
              "manifest_sha256": sha256(args.source / "manifest.json"), "checkpoint": manifest["contract"]["provenance"]["checkpoint"],
              "checkpoint_sha256": manifest["contract"]["provenance"]["checkpoint_sha256"],
              "split_sha256": sha256(split_path), "n_cases": len(cases), "n_masks": len(masks),
              "test_disjoint_from_train_validation": True, "source_predictions_modified": False,
              "empty_policy": "both-empty=None, excluded; current cohort has no empty GT WT/TC/ET", "case_equal_mean": True}
    report = {"source": source, "fullmodality": [r for r in by_mask if r["mask_code"] == 15],
              "cardinality": cardinality, "worstk_selected": [r for r in curves if r["perfect_cases_k"] in (0, 1, 3, 5, 10, 20, 100)],
              "worst20_et_cases": worst[:20], "spatial": spatial_et(args.source, manifest, full, args.output) if args.spatial else None,
              "oracle_allocation_exhaustive_self_check": "pass", "scope": "Retrospective GT oracle ceilings, not learned performance or a tuning objective"}
    (args.output / "interaction_ceiling_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"fullmodality": report["fullmodality"], "component_oracle": report["spatial"]["curve"] if report["spatial"] else None}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
