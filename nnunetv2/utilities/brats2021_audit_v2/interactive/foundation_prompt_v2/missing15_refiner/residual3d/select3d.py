"""Select and freeze per-region policies with nested patient folds on val80."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import nibabel as nib
import numpy as np
from sklearn.model_selection import KFold

from ...common import check_file, file_identity, read_json, read_labels, relocate_path, same_grid, write_json
from ..dataset import HEADS, catalog, heads_for, load_mask, split_manifest
from . import data3d as D
from .policy3d import ARMS, Policy, Window, head_candidates

SCHEMA = "brats_missing15_residual3d_frozen_v1"
ARM_SETS = {"P": ("P",), "PR": ("P", "R"), "PRS": ("P", "R", "RS0", "RS")}
OFFICIAL = Path("/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021/"
                "nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300__nnUNetPlans__3d_fullres/"
                "fold_0/validation_15m")
UNIT_GAIN_PP = 0.01
MASK_GAIN_PP = 0.05
CHANGE_EPS = 1e-8


def policy_source():
    root = Path(__file__).parent
    return {n: file_identity(root / n)["sha256"] for n in ("policy3d.py", "select3d.py", "infer3d.py")}


def dice_counts(tp, denominator):
    return np.divide(200.0 * tp, denominator, out=np.full(3, 100.0), where=denominator != 0)


def counts(prediction, truth):
    tp, denom = [], []
    for h in range(3):
        pred, ref = prediction > h, truth > h
        tp.append(int(np.count_nonzero(pred & ref)))
        denom.append(int(np.count_nonzero(pred)) + int(np.count_nonzero(ref)))
    return np.asarray(tp), np.asarray(denom)


def crop(volume, box):
    return volume[tuple(slice(a, b) for a, b in box)]


def load_arms(entry, sam_entry, *, verify=True):
    if verify:
        check_file(entry["scores"])
        if sam_entry is not None:
            check_file(sam_entry["scores"])
    with np.load(relocate_path(entry["scores"]["path"]), allow_pickle=False) as f:
        region, prior_region = f["region"], f["prior_region"]
    arms = {"R": region.astype(np.float32)}
    if sam_entry is not None:
        with np.load(relocate_path(sam_entry["scores"]["path"]), allow_pickle=False) as f:
            arms["RS"] = f["rs"].astype(np.float32)
            arms["RS0"] = f["rs0"].astype(np.float32)
    return prior_region.astype(np.float32), arms


class ValidationWindow:
    """Evaluate ROI labels against the chosen full-volume validation baseline."""

    def __init__(self, window, official_baseline, exported_baseline, truth, box, roi):
        self.window = window
        self.target = crop(truth, box)[roi]
        self.baseline = crop(official_baseline, box)[roi]
        self.valid_edits = self.baseline == window.base
        full_tp, full_den = counts(official_baseline, truth)
        roi_tp, roi_den = counts(self.baseline, self.target)
        self.outside_tp, self.outside_den = full_tp - roi_tp, full_den - roi_den
        self.dice = dice_counts(full_tp, full_den)
        self.disagreement = int(np.count_nonzero(official_baseline != exported_baseline))

    def gain(self, edited):
        prediction = np.where(self.valid_edits, edited, self.baseline)
        tp, den = counts(prediction, self.target)
        return dice_counts(self.outside_tp + tp, self.outside_den + den) - self.dice

    def delete_oracle(self):
        edited = self.window.base.copy()
        for h in range(3):
            edited[(self.window.base == h + 1) & (self.target <= h)] = h
        return self.gain(edited)

    def policy_gain(self, policy):
        if not policy.rules:
            return np.zeros(3)
        return self.gain(self.window.apply(policy))


def score_path(output, split, case_id):
    return Path(output) / "r3d_scores" / split / f"{case_id}.json"


def sam_score_path(output, split, case_id):
    return Path(output) / "sam_scores" / split / f"{case_id}.json"


def bound_window_entries(root, split, case_id, window_packet):
    path = D.packet_path(root, split, case_id)
    if file_identity(path) != window_packet:
        raise ValueError(f"{path}: window packet differs from the score binding")
    packet = read_json(path)
    if packet["binding"]["split"] != split or packet["binding"]["gt_used"]:
        raise ValueError(f"{path}: unexpected window cache split or GT")
    return {e["code"]: e for e in packet["pairs"]}


def load_edit_roi(entry, score_entry, *, verify=True):
    for key in ("box", "baseline", "probability"):
        if entry[key] != score_entry[key]:
            raise ValueError(f"Window cache and score disagree on {key}")
    if verify:
        check_file(entry["arrays"]["roi"])
    return D.load_window(entry, "roi")


def read_scores(path, expected_binding, codes, *, allow_extra=False):
    receipt = read_json(path)
    if any(receipt["binding"].get(k) != v for k, v in expected_binding.items()):
        raise ValueError(f"{path}: score binding differs from validation settings")
    pairs = {e["code"]: e for e in receipt["pairs"]}
    if (not codes <= pairs.keys() or (not allow_extra and pairs.keys() != codes)
            or len(pairs) != len(receipt["pairs"])):
        raise ValueError(f"{path}: incomplete or duplicate modality scores")
    return receipt["binding"], {code: pairs[code] for code in sorted(codes)}


def evaluate_patient(task):
    root, patient, pairs, truth_identity, official, binding, sam_binding, options, policies = task
    codes = {p.code for p in pairs}
    r3d_path = score_path(root, "validation", patient)
    r3d_binding, r3d = read_scores(r3d_path, binding, codes)
    cached = bound_window_entries(root, "validation", patient, r3d_binding["window_packet"])
    sam = {}
    if sam_binding:
        expected = {**sam_binding, "r3d_scores": file_identity(r3d_path), "codes": sorted(codes)}
        _, sam = read_scores(sam_score_path(root, "validation", patient), expected, codes)
    truth, reference = load_mask(truth_identity)
    results = {}
    for pair in pairs:
        entry = r3d[pair.code]
        sam_entry = sam.get(pair.code)
        if entry["baseline"] != pair.mask or entry["probability"] != pair.probability:
            raise ValueError(f"{patient}/{pair.code}: score baseline or probability differs")
        if sam_entry and any(sam_entry[key] != entry[key] for key in ("baseline", "probability", "box")):
            raise ValueError(f"{patient}/{pair.code}: SAM source or window differs")
        exported, image = load_mask(pair.mask)
        same_grid(image, reference)
        if official is None:
            baseline = exported
        else:
            official_image = nib.load(official / "predictions" / f"mask_{pair.code:02d}" / f"{patient}.nii.gz")
            same_grid(official_image, reference)
            baseline = read_labels(official_image)
        box = entry["box"]
        base = crop(exported, box)
        requested = None if policies is None else policies[pair.code]
        needs_sam = requested is None or any(p.arms & {"RS0", "RS"} for p in requested)
        prior, arms = load_arms(entry, sam_entry if needs_sam else None, verify=policies is None)
        roi = load_edit_roi(cached[pair.code], entry, verify=policies is None)
        window = Window.from_window(base, roi, prior, arms)
        measured = ValidationWindow(window, baseline, exported, truth, box, roi)
        if requested is not None:
            results[pair.code] = {policy: measured.policy_gain(policy) for policy in requested}
            continue
        gains = {h: np.asarray([measured.policy_gain(Policy.compose([rule]))[h] for rule in rules])
                 for h, rules in options[pair.code].items()}
        results[pair.code] = (measured.dice, gains, measured.delete_oracle(), measured.disagreement)
    return patient, results


def passes(deltas):
    return bool(deltas.mean() > UNIT_GAIN_PP
                and np.count_nonzero(deltas > CHANGE_EPS) > np.count_nonzero(deltas < -CHANGE_EPS))


def bootstrap(deltas, seed=0):
    rng = np.random.default_rng(seed)
    deltas = np.asarray(deltas)
    n = len(deltas)
    mean = deltas[rng.integers(0, n, (10000, n))].mean(1)
    low, high = np.percentile(mean, (2.5, 97.5))
    positive = int((deltas > CHANGE_EPS).sum())
    negative = int((deltas < -CHANGE_EPS).sum())
    return {"mean_gain_pp": float(deltas.mean()), "ci95_pp": [float(low), float(high)],
            "improved": positive, "worsened": negative, "unchanged": n - positive - negative,
            "patients": n, "pass": passes(deltas)}


def fit_rule(values, options, allowed_arms, seed):
    """Select a family by inner held-out results and refit its threshold."""
    groups = defaultdict(list)
    for i, rule in enumerate(options):
        if rule is not None and rule.arm in allowed_arms:
            groups[rule.family].append(i)
    if not groups:
        return None

    def best(indices, samples):
        means = samples[:, indices].mean(axis=0)
        return indices[int(np.argmax(means))]

    families = list(groups.values())
    heldout = np.zeros((len(families), len(values)))
    for train, test in KFold(5, shuffle=True, random_state=seed).split(values):
        for i, family in enumerate(families):
            selected = best(family, values[train])
            if passes(values[train, selected]):
                heldout[i, test] = values[test, selected]
    eligible = [i for i, deltas in enumerate(heldout) if passes(deltas)]
    if not eligible:
        return None
    winning = max(eligible, key=lambda i: heldout[i].mean())
    selected = best(families[winning], values)
    return options[selected] if passes(values[:, selected]) else None


def freeze_heads(table, options, arms, samples, seed, eligible):
    return Policy.compose(fit_rule(table[h][samples], options[h], arms, seed)
                          for h in options if h in eligible)


def outer_plans(table, options, arms, size):
    return [(train, heldout, freeze_heads(table, options, arms, train, 10 + fold, options))
            for fold, (train, heldout) in enumerate(
                KFold(5, shuffle=True, random_state=20261125).split(np.arange(size)))]


def variants(policy):
    et = next((r for r in policy.rules if r.head == 2), None)
    if et is None or et.delete is None or 1 not in policy.heads:
        return (policy,)
    joint = Policy.compose(replace(r, joint=True) if r.head == 2 else r for r in policy.rules)
    return (policy, joint) if joint != policy else (policy,)


def choose_variant(policy, train, evaluate):
    candidates = variants(policy)
    if len(candidates) == 1:
        return policy
    joint = candidates[1]
    baseline_gains = np.asarray([evaluate(i, policy)[1] for i in train])
    joint_gains = np.asarray([evaluate(i, joint)[1] for i in train])
    return joint if passes(joint_gains) and passes(joint_gains - baseline_gains) else policy


def score_outer(plans, evaluate, size):
    gains = np.zeros((size, 3))
    choices = []
    for fold, (train, heldout, policy) in enumerate(plans):
        policy = choose_variant(policy, train, evaluate)
        gains[heldout] = np.asarray([evaluate(i, policy) for i in heldout])
        choices.append({"fold": fold, "policy": policy.to_json(),
                        "heldout_indices": heldout.tolist()})
    return [bootstrap(gains[:, h]) for h in range(3)], gains, choices


def final_policy(table, options, arms, stats, size):
    eligible = {h for h, stat in enumerate(stats) if stat["pass"]}
    return freeze_heads(table, options, arms, np.arange(size), 99, eligible)


def final_candidates(policy):
    return tuple(candidate
                 for size in range(len(policy.rules) + 1)
                 for rules in combinations(policy.rules, size)
                 for candidate in variants(Policy.compose(rules)))


def confirm_composed(policy, size, evaluate):
    """Retain a fitted subset whose enabled heads also pass when applied together."""
    winner, best_score = Policy(), 0.0
    for candidate in final_candidates(policy)[1:]:
        gains = np.asarray([evaluate(i, candidate) for i in range(size)])
        if all(passes(gains[:, h]) for h in candidate.heads):
            score = float(gains.mean())
            if score > best_score:
                winner, best_score = candidate, score
    return winner


def nested(table, options, allowed_arms, evaluate):
    """Fit per-head candidate tables and score actual composed policies via evaluate(index, policy)."""
    size = len(next(iter(table.values())))
    plans = outer_plans(table, options, allowed_arms, size)
    stats, gains, choices = score_outer(plans, evaluate, size)
    final = final_policy(table, options, allowed_arms, stats, size)
    return stats, confirm_composed(final, size, evaluate), gains, choices


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def freeze_arm_sets(measured, ids, options, arm_sets, evaluate_all):
    """Fit the same patient folds for each arm set and batch native-grid policy evaluation."""
    tables = {code: {h: np.stack([measured[p][code][1][h] for p in ids]) for h in options[code]}
              for code in options}
    plans = {name: {code: outer_plans(tables[code], options[code], arms, len(ids)) for code in options}
             for name, arms in arm_sets.items()}
    requested = {patient: {code: set() for code in options} for patient in ids}
    for by_code in plans.values():
        for code, folds in by_code.items():
            for train, heldout, policy in folds:
                choices = variants(policy)
                indices = heldout if len(choices) == 1 else np.concatenate((train, heldout))
                for i in indices:
                    requested[ids[i]][code].update(choices)
    scored = evaluate_all(requested)
    outcomes = {}
    for name, arms in arm_sets.items():
        policies = {}
        means = []
        for code in options:
            def evaluate(index, policy):
                return scored[ids[index]][code][policy]

            stats, gains, folds = score_outer(plans[name][code], evaluate, len(ids))
            final = final_policy(tables[code], options[code], arms, stats, len(ids))
            policies[code] = (final, stats, gains, folds)
            means.append(gains.mean())
        outcomes[name] = {"policies": policies, "oof_mean_pp": float(np.mean(means))}
    return outcomes


def choose_frozen(outcomes):
    full, pr = outcomes.get("PRS"), outcomes.get("PR")
    if full and pr and full["oof_mean_pp"] > pr["oof_mean_pp"]:
        return "PRS"
    return "PR" if pr else next(iter(outcomes))


def official_contract(official, ids, baseline_model):
    path = official / "manifest.json"
    matrix = read_json(path)
    contract = matrix["contract"]
    provenance = contract["provenance"]
    checkpoint = provenance.get("checkpoint_sha256")
    if (matrix["status"] != "complete"
            or contract["protocol"] not in ("controlled_preprocessed", "available_files")
            or set(contract["case_ids"]) != set(ids) or set(contract["mask_codes"]) != set(range(1, 16))
            or not contract["mirroring"] or contract["empty_both_dice"] is not None
            or (checkpoint is not None and checkpoint != baseline_model["fold_0/checkpoint_best.pth"]["sha256"])):
        raise ValueError("Official validation baseline differs from the requested cohort or baseline model")
    return {"manifest": file_identity(path), "metrics": file_identity(official / "per_case_metrics.csv"),
            "protocol": contract["protocol"],
            "stage_epoch": provenance.get("stage_epoch"), "checkpoint_sha256": checkpoint,
            "network_sha256": contract.get("network_sha256")}


def verify_official_metrics(official, measured):
    recorded = {}
    with (official / "per_case_metrics.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if row["region"] not in HEADS:
                continue
            key = row["case_id"], int(row["mask_code"]), row["region"]
            if key in recorded:
                raise ValueError(f"Duplicate official validation metric: {key}")
            recorded[key] = float(row["dice"]) * 100 if row["dice"] else 100.0
    expected = {(p, code, r) for p, pairs in measured.items() for code in pairs for r in HEADS}
    if recorded.keys() != expected:
        raise ValueError("Incomplete official validation Dice matrix")
    for patient, pairs in measured.items():
        for code, (dice, _, _, _) in pairs.items():
            if any(abs(dice[h] - recorded[patient, code, r]) > 5e-5 for h, r in enumerate(HEADS)):
                raise ValueError(f"{patient}/{code}: recomputed validation baseline Dice differs")


def validation_summary(ids, measured, outcomes, scored, chosen):
    summary, per_case, per_mask, policy_json = [], [], [], {}
    selected = outcomes[chosen]["policies"]
    for code, (policy, stats, gains, _) in selected.items():
        policy_json[str(code)] = policy.to_json()
        rules = {r.head: r for r in policy.rules}
        baseline = np.stack([measured[p][code][0] for p in ids])
        oracle = np.stack([measured[p][code][2] for p in ids])
        differences = [measured[p][code][3] for p in ids]
        descriptive = np.stack([scored[p][code][policy] for p in ids])
        compared_gains = {name.lower(): result["policies"][code][2] for name, result in outcomes.items()}
        mean_gain = float(gains.mean())
        mask_stats = bootstrap(gains.mean(axis=1))
        del mask_stats["pass"]
        per_mask.append({"mask_code": code, **mask_stats, "oof_mean_gain_pp": mean_gain,
                         "passes_target": mean_gain >= MASK_GAIN_PP,
                         **{f"{r.lower()}_mean_gain_pp": float(gains[:, h].mean())
                            for h, r in enumerate(HEADS)},
                         **{f"{name}_oof_mean_gain_pp": float(values.mean())
                            for name, values in compared_gains.items()},
                         "enabled_units": len(policy.rules),
                         "baseline_disagreement_voxels": sum(differences),
                         "baseline_disagreement_max_case": max(differences)})
        for h, region in enumerate(HEADS):
            rule = rules.get(h)
            summary.append({"mask_code": code, "region": region, "arm_set": chosen,
                            "enabled": rule is not None, "selected_arm": rule.arm if rule else "",
                            "alpha": rule.alpha if rule else None, "form": rule.form if rule else "",
                            "threshold": rule.threshold if rule else None, "joint": bool(rule and rule.joint),
                            "baseline_pct": float(baseline[:, h].mean()), **stats[h],
                            "roi_delete_oracle_pp": float(oracle[:, h].mean()),
                            "frozen_val80_gain_pp_descriptive": float(descriptive[:, h].mean())})
            for j, case_id in enumerate(ids):
                per_case.append({"case_id": case_id, "mask_code": code, "region": region,
                                 "baseline_pct": float(baseline[j, h]),
                                 "oof_gain_pp": float(gains[j, h]),
                                 **{f"{name}_oof_gain_pp": float(values[j, h])
                                    for name, values in compared_gains.items()},
                                 "baseline_disagreement_voxels": differences[j],
                                 "roi_delete_oracle_pp": float(oracle[j, h]),
                                 "frozen_gain_pp_descriptive": float(descriptive[j, h])})
    return summary, per_case, per_mask, policy_json


def validate(args):
    root = args.output.resolve()
    frozen_path = root / "frozen3d.json"
    if frozen_path.exists():
        previous = load_frozen(root)
        baseline_path = None if args.export_baseline else str((args.official / "manifest.json").resolve())
        if (previous["scope"], previous["patch"], previous["step"], previous["mirror"],
            previous["sam_requested"], previous["sam_k"],
            (previous["official_validation"] or {}).get("manifest", {}).get("path")) != (
                args.scope, args.patch, args.step, not args.no_mirror, not args.no_sam, args.sam_k, baseline_path):
            raise ValueError("Existing frozen policy belongs to a different validation configuration")
        if previous["official_validation"]:
            for name in ("manifest", "metrics"):
                check_file(previous["official_validation"][name])
        return
    completed = read_json(root / "training3d" / "completed.json")
    checkpoint = completed["checkpoint"]
    check_file(checkpoint)
    train_ids = {r["case_id"] for r in split_manifest(args.project, "train")}
    trained_ids = completed["training"]["cases"]
    if len(trained_ids) != 320 or set(trained_ids) != train_ids:
        raise ValueError("Policy freezing requires an R3D checkpoint trained on train320")
    pairs = catalog(args.project, "validation")
    truth_rows = {r["case_id"]: r["gt"] for r in split_manifest(args.project, "validation", truth=True)}
    ids = sorted(pairs)
    if len(ids) != 80 or set(ids) != set(truth_rows):
        raise ValueError("Selection requires the full val80 cohort")
    baseline_model = completed["baseline_model"]
    if any(pair.baseline_model != baseline_model for entries in pairs.values() for pair in entries):
        raise ValueError("Validation export and R3D training baseline checkpoints differ")
    official = None if args.export_baseline else args.official.resolve()
    official_binding = official_contract(official, ids, baseline_model) if official is not None else None
    settings = {"patch": args.patch, "step": args.step, "mirror": not args.no_mirror, "gt_used": False}
    binding = {"checkpoint": checkpoint, **settings}
    sam_checkpoint = None
    sam_binding = None
    if not args.no_sam and (root / "sam_scores" / "validation").is_dir():
        sam_completed = read_json(root / "sam_training" / "completed.json")
        if sam_completed["r3d_checkpoint"] != checkpoint:
            raise ValueError("SAM training used another R3D checkpoint")
        sam_checkpoint = sam_completed["checkpoint"]
        check_file(sam_checkpoint)
        sam_binding = {"sam_checkpoint": sam_checkpoint, "r3d_checkpoint": checkpoint,
                       "k": args.sam_k, "implementation": file_identity(Path(__file__).with_name("sam_branch.py"))["sha256"],
                       **settings}
    arm_sets = {k: v for k, v in ARM_SETS.items() if sam_binding or k != "PRS"}
    arms = ARMS if sam_binding else ("P", "R")
    options = {code: {h: [r for r in head_candidates(h, arms) if r is None or not r.joint]
                      for h in heads_for(code, args.scope)} for code in range(1, 16)}

    def evaluate_all(requested):
        tasks = [(root, p, pairs[p], truth_rows[p], official, binding, sam_binding,
                  options, None if requested is None else requested[p]) for p in ids]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            return dict(pool.map(evaluate_patient, tasks, chunksize=1))

    measured = evaluate_all(None)
    if official is not None:
        verify_official_metrics(official, measured)
    outcomes = freeze_arm_sets(measured, ids, options, arm_sets, evaluate_all)
    chosen = choose_frozen(outcomes)
    policies = outcomes[chosen]["policies"]
    candidates = {code: final_candidates(result[0]) for code, result in policies.items()}
    final_requested = dict.fromkeys(ids, candidates)
    scored = evaluate_all(final_requested)
    for code, (policy, stats, gains, folds) in policies.items():
        chosen_policy = confirm_composed(policy, len(ids), lambda i, p: scored[ids[i]][code][p])
        policies[code] = (chosen_policy, stats, gains, folds)

    summary, per_case, per_mask, policy_json = validation_summary(ids, measured, outcomes, scored, chosen)
    use_sam = any(policy.arms & {"RS0", "RS"} for policy, *_ in policies.values())
    write_csv(root / "val80_summary.csv", summary)
    write_csv(root / "val80_per_case.csv", per_case)
    write_csv(root / "val80_per_mask.csv", per_mask)
    artifact_names = ("val80_summary.csv", "val80_per_case.csv", "val80_per_mask.csv")
    write_json(root / "val80_summary.json", {
        "rows": summary, "patient_order": ids, "scope": args.scope, "use_sam": use_sam,
        "sam_evaluated": sam_binding is not None, "official_validation": official_binding,
        "artifacts": {n: file_identity(root / n) for n in artifact_names},
        "arm_set_oof_mean_pp": {k: v["oof_mean_pp"] for k, v in outcomes.items()},
        "fold_choices": {name: {str(code): result[3] for code, result in outcome["policies"].items()}
                         for name, outcome in outcomes.items()},
        "mask_acceptance": {"target_mean_gain_pp": MASK_GAIN_PP,
                            "passed_count": sum(r["passes_target"] for r in per_mask),
                            "all_passed": all(r["passes_target"] for r in per_mask), "per_mask": per_mask},
        "frozen_arm_set": chosen,
        "selection": "5 outer patient folds scored on composed labels; 5 inner folds for each region rule family",
        "unit_activation": {"mean_gain_gt_pp": UNIT_GAIN_PP, "improved_gt_worsened": True,
                            "applied_to": ["inner rule gains", "composed outer gains", "full val fit"]},
        "ci": "paired 95% percentile bootstrap, per region; unadjusted"})
    write_json(frozen_path, {"schema": SCHEMA, "checkpoint": checkpoint, "training_patients": 320,
                             "validation_patients": 80, "validation_ids": ids, "scope": args.scope,
                             "patch": args.patch, "step": args.step, "mirror": not args.no_mirror,
                             "use_sam": use_sam, "sam_requested": not args.no_sam,
                             "sam_evaluated": sam_binding is not None, "sam_k": args.sam_k,
                             "sam_checkpoint": sam_checkpoint, "official_validation": official_binding,
                             "frozen_arm_set": chosen, "baseline_model": baseline_model,
                             "policy_source": policy_source(), "policies": policy_json,
                             "validation": file_identity(root / "val80_summary.json")})
    print(f"Frozen {sum(r['enabled'] for r in summary)}/45 units under arm-set {chosen}", flush=True)


def load_frozen(output):
    frozen = read_json(Path(output) / "frozen3d.json")
    if (frozen["schema"] != SCHEMA or frozen["policy_source"] != policy_source()
            or frozen["validation_patients"] != 80 or frozen["training_patients"] != 320):
        raise ValueError("Frozen policy is from different code or an incomplete cohort")
    check_file(frozen["checkpoint"])
    check_file(frozen["validation"])
    if frozen["use_sam"]:
        check_file(frozen["sam_checkpoint"])
    policies = {int(code): Policy.from_json(policy) for code, policy in frozen["policies"].items()}
    if set(policies) != set(range(1, 16)):
        raise ValueError("Frozen policy must cover all 15 combinations")
    return {**frozen, "policies": policies}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=D.PROJECT)
    p.add_argument("--output", type=Path, default=D.DEFAULT_OUTPUT)
    p.add_argument("--official", type=Path, default=OFFICIAL)
    p.add_argument("--export-baseline", action="store_true", help="Diagnostic: pair against the exported baseline")
    p.add_argument("--scope", choices=("all", "priority"), default="all")
    p.add_argument("--patch", type=int, default=128)
    p.add_argument("--step", type=int, default=64)
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--no-sam", action="store_true")
    p.add_argument("--sam-k", type=int, default=10)
    p.add_argument("--workers", type=int, default=8)
    validate(p.parse_args())


if __name__ == "__main__":
    main()
