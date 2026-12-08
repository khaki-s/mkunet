"""Audit closed-loop R3D/SAM3 prompts executed by nnInteractive."""
from __future__ import annotations

import argparse
import csv
from functools import partial
from itertools import zip_longest
import random
from pathlib import Path

import numpy as np
import torch

from ...common import check_file, file_identity, manifest, read_json, same_grid, save_mask, write_json
from ....schemas import SpatialROI
from ..dataset import HEADS, MANIFESTS, PROJECT, catalog, load_mask, split_manifest
from . import data3d as D
from .interactive_case import InteractiveCase
from .interactive_evidence import ARCHIVED_R3D, SamVotes, case_inputs, residual_probability
from .interactive_proposals import BOUNDARY_SOURCE, CONTEXT_SOURCE, propose_interactions, propose_v3
from .sam_branch import exclusive

DEFAULT_PROTOCOL = PROJECT.parent / "interactive_val80_protocol_20261105/protocol_local_correction_v2.json"
SCHEDULES = ("validation", "test")
BUDGETS = (0, 1, 3, 5)
SEED = 20261204
V3_ANCHORS = "v3_stage1_anchors"
V3_TURN1 = "v3_stage1_turn1"


def read_deployment(project, split):
    path = project / "manifests" / f"{MANIFESTS[split]}.deployment.json"
    source = manifest(path, deployment=True, allowed=(split,))
    check_file(source["initial_checkpoint"])
    if Path(source["initial_checkpoint"]["path"]).name != "checkpoint_best.pth":
        raise ValueError("The original checkpoint_best is required")
    return source, file_identity(path)


def legacy_candidates(proposals, limit, kinds):
    if not proposals:
        return []
    occupied, primary, remainder = set(), [], []
    for proposal in proposals:
        slot = proposal["head"], proposal["positive"], proposal.get("source")
        queue = primary if slot not in occupied else remainder
        queue.append(proposal)
        occupied.add(slot)
    slots = primary + remainder
    expanded = [proposal for proposal in slots if proposal.get("source") == BOUNDARY_SOURCE]
    context = [proposal for proposal in slots if proposal.get("source") == CONTEXT_SOURCE]
    if expanded or context:
        base = [proposal for proposal in slots if proposal.get("source") not in (BOUNDARY_SOURCE, CONTEXT_SOURCE)]
        first_for_head = {}
        for proposal in context:
            first_for_head.setdefault(proposal["head"], proposal)
        context = list(first_for_head.values()) + [p for p in context if p is not first_for_head[p["head"]]]
        slots = [proposal for lane in zip_longest(base, context, expanded) for proposal in lane if proposal is not None]
    ordered = sorted((rank + 2 * mode, rank, mode)
                     for rank in range(len(slots)) for mode in range(len(kinds)))
    return [{**slots[rank], "kind": kinds[mode]} for _, rank, mode in ordered[:limit]]


def diverse_candidates(proposals, limit=6, *, min_distance_vox=12.):
    """Allocate candidates across head/direction and deduplicate within each pair."""
    occupied, primary, remainder = set(), [], []
    for proposal in proposals:
        slot = proposal["head"], proposal["positive"]
        (remainder if slot in occupied else primary).append(proposal)
        occupied.add(slot)
    chosen, points = [], {}
    for proposal in primary + remainder:
        slot = proposal["head"], proposal["positive"]
        point = np.asarray(proposal["point"])
        previous = points.setdefault(slot, [])
        if any(np.square(point - existing).sum() < min_distance_vox ** 2 for existing in previous):
            continue
        kind = "point" if proposal["head"] == 2 else "point_box"
        chosen.append({**proposal, "kind": kind})
        previous.append(point)
        if len(chosen) == limit:
            break
    return chosen


def annotation(prompt):
    keys = ("head", "kind", "positive", "point", "box", "support_box", "source")
    return {key: prompt[key] for key in keys if key in prompt}


def support_roi(prompt, shape, *, mode="native", anchor_radius=28):
    if mode == "native":
        return None
    anchor = np.asarray(prompt["point"])
    start = np.maximum(anchor - anchor_radius, 0)
    stop = np.minimum(anchor + anchor_radius + 1, shape)
    return SpatialROI(tuple(start.tolist()), tuple(stop.tolist()))


def measure(labels, target):
    values = []
    for index in range(len(HEADS)):
        prediction, reference = labels > index, target > index
        denominator = np.count_nonzero(prediction) + np.count_nonzero(reference)
        values.append(200. * np.count_nonzero(prediction & reference) / denominator if denominator else None)
    return values


def supported_edit(evidence, size):
    if not len(evidence):
        return [0., .5, .5]
    return [len(evidence) / size, float(evidence.mean()), float(np.quantile(evidence, .25))]


def sam_response_features(current, candidate, planes, head):
    changed = (current > head) != (candidate > head)
    size = np.count_nonzero(changed)
    supports = []
    for (region, z), probability in planes.items():
        if region == head:
            where = changed[:, :, z]
            if where.any():
                desired = (candidate[:, :, z] > head)[where]
                values = probability[where]
                supports.append(np.where(desired, values, 1. - values))
    return supported_edit(np.concatenate(supports) if supports else [], size)


def independent_response_features(current, candidate, prior, local_probability, head):
    additions = (current <= head) & (candidate > head)
    updated = local_probability[head][additions]
    original = prior[head][additions]
    evidence = updated[np.abs(updated - original) > 1e-7]
    return supported_edit(evidence, len(updated))


def context_response_features(current, candidate, context_evidence, head):
    context, scope = context_evidence
    desired = candidate > head
    changed = (current > head) != desired
    where = changed & scope[head]
    values = context[head][where]
    return supported_edit(np.where(desired[where], values, 1. - values), int(np.count_nonzero(changed)))


def candidate_location(prompt):
    return prompt["head"], tuple(prompt["point"]), prompt["positive"], tuple(map(tuple, prompt["box"]))


def interactive_rollout(args, apply, baseline, prior, residual, sam_query, policy, target,
                        local_probability=None, context_evidence=None, propose_turn=None):
    from .interactive_policy import paired_delta_dice, response_features

    history, trace = [], []
    current = baseline
    snapshots = {0: current}
    for round_index in range(args.budget):
        planes = {}
        targeted_planes = {}
        queried = set()

        def query(head, z, coarse):
            key = (head, z)
            if key not in queried:
                queried.add(key)
                probability = sam_query(head, z, coarse)
                if probability is not None:
                    planes[key] = probability
            return planes.get(key)

        options = {"expand_boundary": True} if args.expand_boundary else {}
        if local_probability is not None:
            options["proposal_probability"] = local_probability
        if context_evidence is not None:
            options["context_evidence"] = context_evidence
        vote = query if args.response_sam and sam_query is not None else sam_query
        proposal_queries = max(0, args.sam_queries - 2) if args.response_sam else args.sam_queries
        if context_evidence is not None and not args.targeted_sam:
            proposal_queries = max(proposal_queries, min(args.sam_queries, len(HEADS)))
        if propose_turn is None:
            proposals = propose_interactions(current, prior, residual, history=history, sam_query=vote,
                                             max_sam_queries=proposal_queries, **options)
            prompts = legacy_candidates(proposals, args.alternatives, args.kinds)
        else:
            prompts = propose_turn(current, history)
        if args.response_sam and sam_query is not None:
            priority = {CONTEXT_SOURCE: 0, BOUNDARY_SOURCE: 1}
            for prompt in sorted(prompts, key=lambda row: priority.get(row.get("source"), 2)):
                if len(queried) + len(targeted_planes) >= args.sam_queries:
                    break
                head, z = prompt["head"], prompt["point"][2]
                coarse = current[:, :, z] > head
                if args.targeted_sam:
                    key = candidate_location(prompt)
                    if key not in targeted_planes:
                        targeted_planes[key] = sam_query(head, z, coarse, hypothesis=prompt)
                else:
                    query(head, z, coarse)
        observed, outcomes, valid = [], [], []
        for prompt in prompts:
            result, info = apply(current, prompt, history, support=support_roi(prompt, current.shape))
            flags = [prompt["kind"] == "point", prompt["kind"] == "box"]
            if args.expand_boundary:
                flags.append(prompt.get("source") == BOUNDARY_SOURCE)
            if args.response_sam:
                flags.extend(sam_response_features(current, result, planes, prompt["head"]))
            if args.targeted_sam:
                head, z = prompt["head"], prompt["point"][2]
                response = targeted_planes.get(candidate_location(prompt))
                local_planes = {(head, z): response} if response is not None else {}
                flags.extend(sam_response_features(current, result, local_planes, head))
            if local_probability is not None:
                flags.extend(independent_response_features(current, result, prior, local_probability,
                                                            prompt["head"]))
            if context_evidence is not None:
                flags.append(prompt.get("source") == CONTEXT_SOURCE)
                flags.extend(context_response_features(current, result, context_evidence, prompt["head"]))
            features = np.concatenate((prompt["features"], flags,
                                       response_features(current, result, prior, residual)))
            delta = paired_delta_dice(current, result, target).tolist() if target is not None else None
            changed = info["changed_voxels"]
            row = {"prompt": annotation(prompt), "features": features.tolist(), "changed_voxels": changed,
                   "delta_pp": delta, "cached_response": info.get("response_cache_hit", False)}
            if changed:
                valid.append(len(observed))
            observed.append(row)
            outcomes.append(result)
        chosen, gain = None, None
        if valid and policy is not None:
            offset, gain = policy.choose([observed[index]["features"] for index in valid])
            if offset is not None:
                chosen = valid[offset]
        trace.append({"round": round_index + 1, "selected": chosen, "predicted_gain_pp": gain,
                      "candidates": observed})
        if chosen is None:
            break
        history.append(prompts[chosen])
        current = outcomes[chosen]
        snapshots[round_index + 1] = current
    return snapshots, trace, len(history)


def bind_run(output, contract):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "run.json"
    with exclusive(output / "run.lock"):
        if path.exists():
            if read_json(path) != contract:
                raise ValueError(f"Run configuration differs from {path}")
        else:
            write_json(path, contract)


def rollout_identity(contract):
    fields = ("mask_code", "budget", "alternatives", "kinds", "sam_queries", "corrector")
    return {**{field: contract[field] for field in fields},
            "expand_boundary": contract.get("expand_boundary", False),
            "response_sam": contract.get("response_sam", False),
            "localizer": contract.get("localizer", {}).get("sha256"),
            "context": contract.get("context", {}).get("sha256"),
            **{field: contract[field] for field in ("proposal_version", "writeback") if field in contract},
            **{field: contract[field]["sha256"] for field in ("error_model", "proposal_source", "rollout_source")
               if field in contract},
            **({"targeted_sam": True} if contract.get("targeted_sam") else {}),
            **{field: contract[field]["sha256"] for field in ("checkpoint", "r3d_checkpoint", "protocol")}}


def heldout_assignments(specification, policy_identity):
    """Describe how each collected patient is excluded from its validation model."""
    attestation = specification.get("patient_attestation") if specification else None
    if attestation is None:
        return {}
    collected = set(attestation["collected"])
    trained = set(attestation["trained"])
    folds = specification["heldout_policies"]
    n_folds = len(specification["fold_policies"])
    if (n_folds < 2 or trained != set(folds) or not trained <= collected
            or any(type(fold) is not int for fold in folds.values())
            or set(folds.values()) != set(range(n_folds))):
        raise ValueError("Validation policy has inconsistent patient fold assignments")
    # A collected patient with zero eligible responses never entered the full fit.
    return {patient: {"policy_sha256": policy_identity["sha256"], "fold": folds.get(patient)}
            for patient in collected}


def snapshot_budgets(budget):
    return sorted({value for value in (*BUDGETS, budget) if value <= budget})


def init_response_cache(path, config, protocol, device):
    from ...sam_protocol.candidates import model_files
    from .interactive_response_cache import ResponseCache

    source = Path(__file__)
    files = (source.with_name("interactive_case.py"), source.parents[2] / "executor.py",
             source.parents[3] / "local_backend.py", source.parents[3] / "session.py")
    device = torch.device(device)
    hardware = (list(torch.cuda.get_device_capability(device))
                if device.type == "cuda" else device.type)
    return ResponseCache(path, {"protocol": protocol, "model": model_files(config["model_folder"]),
                                "executor": [file_identity(file) for file in files],
                                "torch": str(torch.__version__), "cudnn": torch.backends.cudnn.enabled,
                                "device": hardware})


def run(args):
    from .interactive_policy import UtilityPolicy

    if args.split == "test":
        raise ValueError("test100 is locked until the complete v3 five-round val80 gate passes")
    stage = None
    if args.error_model:
        stage = V3_ANCHORS if args.command == "audit-anchors" else V3_TURN1
    torch.set_num_threads(args.threads)
    source, identity = read_deployment(args.project, args.split)
    rows = source["cases"]
    by_id = {row["case_id"]: row for row in rows}
    selected = sorted(by_id)
    random.Random(SEED).shuffle(selected)
    selected = selected[args.shard::args.shards]
    pairs = {case: group[0] for case, group in catalog(args.project, args.split, codes=(15,)).items()}
    if len(by_id) != 80 or by_id.keys() != pairs.keys():
        raise ValueError("Validation requires the complete official val80 checkpoint_best / mask15 roster")
    error_model = None
    if stage:
        from .interactive_error_model import load_error_model
        error_model = load_error_model(args.error_model, source["initial_checkpoint"], args.device)
        if set(error_model.metadata["training_patients"]).intersection(by_id):
            raise ValueError("ErrorNet training and val80 overlap")
    policy_path = file_identity(args.policy) if args.policy else None
    localizer = None
    if args.localizer:
        from .interactive_localizer import load_localizer
        localizer = load_localizer(args.localizer, source["initial_checkpoint"])
        if set(localizer.metadata["training_patients"]).intersection(by_id):
            raise ValueError("Localizer training patients overlap the requested deployment split")
    context = None
    if args.context_localizer:
        from .interactive_context import load_context
        context = load_context(args.context_localizer, source["initial_checkpoint"])
        if set(context.metadata["training_patients"]).intersection(by_id):
            raise ValueError("Appearance-context training patients overlap the deployment split")
    specification = read_json(args.policy) if args.policy else None
    fallback_policy = UtilityPolicy.from_json(specification["policy"]) if specification else None
    heldout = heldout_assignments(specification, policy_path) if args.split == "validation" else {}
    contract = {"split": args.split, "manifest": identity, "checkpoint": source["initial_checkpoint"],
                "mask_code": 15, "r3d_checkpoint": read_json(args.r3d / "training3d/completed.json")["checkpoint"],
                "protocol": file_identity(args.protocol), "policy": policy_path, "budget": args.budget,
                "limit": args.limit, "alternatives": args.alternatives, "kinds": args.kinds,
                "sam_queries": args.sam_queries, "corrector": "nnInteractive",
                "writeback": "native", "gt_used_for_proposals": False, "collection": args.command == "collect"}
    if stage:
        contract.update(stage=stage, proposal_version="v3",
                        error_model=file_identity(args.error_model), rollout_source=file_identity(__file__),
                        proposal_source=file_identity(Path(__file__).with_name("interactive_proposals.py")))
    if stage == V3_TURN1:
        gate = read_json(args.anchor_result)
        metadata = error_model.metadata
        targeted = (metadata.get("augmentation", {}).get("et_target_probability") == .5
                    and metadata.get("steps", 0) >= 6144 and len(metadata["training_patients"]) == 320)
        if (gate.get("stage") != V3_ANCHORS or gate.get("cases") != 80 or gate.get("anchor_hits", 0) < 45
                or not (gate.get("et_add_hits", 0) >= 3 or targeted)
                or gate.get("manifest") != contract["manifest"] or gate.get("rollout") != rollout_identity(contract)):
            raise ValueError("Turn-1 needs the matching full val80 anchor audit, 45 total hits, and "
                             "either 3 ET+ hits or a completed ET-targeted retrain")
        contract["anchor_result"] = file_identity(args.anchor_result)
        contract["et_targeted_retrain"] = targeted
    truth = None
    if args.command == "collect":
        truth = {row["case_id"]: row["gt"] for row in split_manifest(args.project, "validation", truth=True)}
    if args.expand_boundary:
        contract["expand_boundary"] = True
    if args.response_sam:
        contract["response_sam"] = True
    if args.targeted_sam:
        contract["targeted_sam"] = True
    if args.localizer:
        contract["localizer"] = file_identity(args.localizer)
    if args.context_localizer:
        contract["context"] = file_identity(args.context_localizer)
    if specification and specification.get("patient_attestation"):
        collection_identity = specification["collection"]
        check_file(collection_identity)
        collection = read_json(collection_identity["path"])
        if rollout_identity({**collection, "budget": args.budget}) != rollout_identity(contract):
            raise ValueError("Rollout and utility fitting must use the same proposal settings")
    bind_run(args.output, contract)
    config = read_json(args.protocol)
    receiver_device = args.nninteractive_device or args.device
    response_cache = (init_response_cache(args.response_cache, config, contract["protocol"], receiver_device)
                      if args.response_cache else None)
    sam = SamVotes(args.project, args.features or args.output, ARCHIVED_R3D, args.device,
                   args.split) if args.sam_queries else None
    engine = None
    for index, patient in enumerate(selected, 1):
        folder = args.output / "cases" / patient
        receipt_path = folder / "trajectory.json"
        if receipt_path.exists():
            print(f"{args.split} {index}/{len(selected)} {patient} cached", flush=True)
            continue
        print(f"{args.split} {index}/{len(selected)} {patient} preparing evidence", flush=True)
        pair = pairs[patient]
        mri, baseline, reference, prior = case_inputs(by_id[patient], pair, source["initial_checkpoint"])
        residual = residual_probability(args.r3d, args.split, pair, prior)
        propose_turn = None
        if stage == V3_ANCHORS:
            fields = error_model.predict(baseline, prior, mri, reference.affine)
            prompts = diverse_candidates(propose_v3(baseline, prior, residual, fields))
            receipt = {"case_id": patient, "prompts_accepted": 0,
                       "trace": [{"round": 1, "selected": None,
                                  "candidates": [{"prompt": annotation(prompt), "features": prompt["features"]}
                                                 for prompt in prompts]}],
                       "snapshots": {"0": by_id[patient]["prediction"]}}
            write_json(receipt_path, receipt)
            print(f"{args.split} {index}/{len(selected)} {patient} proposed={len(prompts)}", flush=True)
            continue
        if stage == V3_TURN1:
            anchors = args.anchor_result.parent / "cases" / patient / "trajectory.json"
            audited = read_json(anchors)
            if audited["case_id"] != patient or audited["snapshots"]["0"] != by_id[patient]["prediction"]:
                raise ValueError(f"{patient}: anchor candidate baseline differs")
            shortlist = [{**entry["prompt"], "features": entry["features"]}
                         for entry in audited["trace"][0]["candidates"]]

            def propose_turn(current, history):
                return shortlist
        local_probability = localizer.predict(baseline, prior, mri, reference.affine) if localizer else None
        context_evidence = (context.predict_with_scope(baseline, prior, mri, reference.affine)
                            if context is not None else None)
        sam_query = sam.for_patient(pair, mri, prior, residual, context_evidence) if sam is not None else None
        case = InteractiveCase(mri, D.availability(pair.code), reference.affine, config,
                               device=receiver_device, engine=engine)
        engine = case.engine
        target = None
        if truth is not None:
            target, target_grid = load_mask(truth[patient])
            same_grid(reference, target_grid)
        policy = fallback_policy
        if specification and args.split == "validation":
            fold = specification["heldout_policies"].get(patient)
            if fold is not None:
                policy = UtilityPolicy.from_json(specification["fold_policies"][fold])
        apply = (partial(response_cache.apply, patient, pair.modalities, case)
                 if response_cache else case.apply)
        snapshots, trace, rounds = interactive_rollout(args, apply, baseline, prior, residual, sam_query,
                                                      policy, target, local_probability, context_evidence,
                                                      propose_turn=propose_turn)
        receipt = {"case_id": patient, "prompts_accepted": rounds, "trace": trace, "snapshots": {}}
        if args.command == "predict" and patient in heldout:
            receipt["heldout_policy"] = heldout[patient]
        for budget in snapshot_budgets(args.budget):
            budget_index = min(rounds, budget)
            receipt["snapshots"][str(budget)] = (save_mask(folder / f"budget_{budget}.nii.gz",
                                                          snapshots[budget_index], reference)
                                                 if budget_index else by_id[patient]["prediction"])
        write_json(receipt_path, receipt)
        observed = [row for step in trace for row in step["candidates"]]
        print(f"{args.split} {index}/{len(selected)} {patient} accepted={rounds} attempted="
              f"{len(observed)} cached={sum(row['cached_response'] for row in observed)}", flush=True)


def fit(args):
    from .interactive_policy import fit_policy

    contract = read_json(args.collection / "run.json")
    if not contract["collection"] or contract["split"] != "validation":
        raise ValueError("Fit requires labeled validation responses")
    if contract.get("stage") == V3_TURN1:
        raise ValueError("v3 Turn-1 responses are gated by check_v3_stage1 before Stage 2 policy fitting")
    check_file(contract["manifest"])
    deployment = manifest(contract["manifest"]["path"], deployment=True, allowed=("validation",))
    eligible = {row["case_id"] for row in deployment["cases"]}
    records, collected = [], []
    for path in sorted((args.collection / "cases").glob("*/trajectory.json")):
        receipt = read_json(path)
        if receipt["case_id"] != path.parent.name or receipt["case_id"] not in eligible:
            raise ValueError(f"Invalid collection receipt {path}")
        collected.append(receipt["case_id"])
        for step in receipt["trace"]:
            records.extend({"case_id": receipt["case_id"], "state_id": step["round"],
                            "features": entry["features"], "delta_pp": entry["delta_pp"]}
                           for entry in step["candidates"] if entry["changed_voxels"])
    if len(eligible) != 80 or set(collected) != eligible:
        raise ValueError("Policy fitting requires the complete val80 collection")
    policy, report = fit_policy(records, folds=args.folds, seed=SEED)
    write_json(args.output, {"policy": policy.to_json(),
                             "heldout_policies": report["heldout_policies"],
                             "fold_policies": report["fold_policies"], "report": report,
                             "patient_attestation": {"collected": collected,
                                                     "trained": sorted({row["case_id"] for row in records})},
                             "collection": file_identity(args.collection / "run.json")})


def score(args):
    contract = read_json(args.output / "run.json")
    split = contract["split"]
    if split != "validation":
        raise ValueError("test100 is locked until the complete v3 five-round val80 gate passes")
    if contract.get("stage") in (V3_ANCHORS, V3_TURN1):
        raise ValueError("Use check_v3_stage1 to score the v3 anchor or Turn-1 oracle gates")
    source, source_identity = read_deployment(args.project, split)
    if source_identity != contract["manifest"]:
        raise ValueError("Current manifest differs from the evaluated rollout")
    receipts = {}
    expected_budgets = {str(budget) for budget in snapshot_budgets(contract["budget"])}
    for row in source["cases"]:
        key = row["case_id"]
        path = args.output / "cases" / key / "trajectory.json"
        if not path.exists():
            continue
        result = read_json(path)
        if result["case_id"] != key or set(result["snapshots"]) != expected_budgets:
            raise ValueError(f"{key}: incomplete or incompatible trajectory receipt")
        if result["snapshots"]["0"] != row["prediction"]:
            raise ValueError(f"{key}: baseline differs from the established mask15")
        receipts[key] = result
    if len(source["cases"]) != 80 or len(receipts) != len(source["cases"]):
        raise ValueError("Validation scoring requires all 80 patient trajectories")
    heldout = {}
    if split == "validation" and not contract["collection"] and contract["policy"] is not None:
        check_file(contract["policy"])
        heldout = heldout_assignments(read_json(contract["policy"]["path"]), contract["policy"])
    heldout_cases = sum(receipts[patient].get("heldout_policy") == heldout[patient]
                        for patient in receipts.keys() & heldout.keys())
    labels = {row["case_id"]: row["gt"] for row in split_manifest(args.project, split, truth=True)}
    patients = []
    for row in source["cases"]:
        key = row["case_id"]
        if key not in receipts:
            continue
        result = receipts[key]
        target, target_grid = load_mask(labels[key])
        initial, initial_grid = load_mask(row["prediction"])
        same_grid(initial_grid, target_grid)
        baseline = measure(initial, target)
        for budget, identity in result["snapshots"].items():
            dice = baseline
            if identity != row["prediction"]:
                prediction, prediction_grid = load_mask(identity)
                same_grid(prediction_grid, target_grid)
                dice = measure(prediction, target)
            delta = [after - before if after is not None and before is not None else None
                     for before, after in zip(baseline, dice)]
            patients.append({"case_id": key, "budget": int(budget),
                             **{head: val for head, val in zip(HEADS, dice)},
                             **{f"{head}_delta_pp": val for head, val in zip(HEADS, delta)},
                             "macro_dice_pct": float(np.mean(dice)) if None not in dice else None,
                             "macro_delta_pp": float(np.mean(delta)) if None not in delta else None})
    with (args.output / "per_case.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(patients[0]))
        writer.writeheader()
        writer.writerows(patients)
    report = {}
    for budget in sorted({r["budget"] for r in patients}):
        rows = [row for row in patients if row["budget"] == budget]
        keys = (*HEADS, *(f"{head}_delta_pp" for head in HEADS), "macro_dice_pct", "macro_delta_pp")
        report[str(budget)] = {"cases": len(rows),
                               "paired_cases": {head: sum(r[f"{head}_delta_pp"] is not None for r in rows)
                                                for head in (*HEADS, "macro")},
                               **{key: float(np.mean(values)) if (values := [r[key] for r in rows
                                                                             if r[key] is not None]) else None
                                  for key in keys}}
    final = report[str(contract["budget"])]
    complete = final["cases"] == len(source["cases"])
    positive = all((final[f"{head}_delta_pp"] or 0.) > 0. for head in HEADS)
    write_json(args.output / "summary.json", {"split": split, "cases": final["cases"], "budgets": report,
                                             "heldout_cases": heldout_cases,
                                             "baseline_checkpoint": source["initial_checkpoint"],
                                             "policy": contract["policy"],
                                             "rollout": rollout_identity(contract),
                                             "test_ready": split == "validation" and complete
                                             and heldout_cases == final["cases"] and positive,
                                             "target_achieved": split == "test" and complete and positive
                                             and final["macro_delta_pp"] >= 0.5})
    print(args.output / "summary.json", final, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit-anchors", "collect", "predict"):
        command = commands.add_parser(name)
        command.add_argument("--project", type=Path, default=PROJECT)
        command.add_argument("--split", choices=SCHEDULES, default="validation")
        command.add_argument("--r3d", type=Path, default=ARCHIVED_R3D)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
        command.add_argument("--policy", type=Path, required=name == "predict")
        command.add_argument("--error-model", type=Path, required=name == "audit-anchors")
        command.add_argument("--anchor-result", type=Path)
        command.add_argument("--device", default="cuda:0")
        command.add_argument("--nninteractive-device")
        command.add_argument("--features", type=Path)
        command.add_argument("--response-cache", type=Path)
        command.add_argument("--budget", type=int, choices=(1, 2, 3, 4, 5), default=5 if name == "predict" else 1)
        command.add_argument("--alternatives", type=int, default=6)
        command.add_argument("--sam-queries", type=int, default=4 if name == "predict" else 0)
        command.add_argument("--expand-boundary", action="store_true")
        command.add_argument("--response-sam", action="store_true")
        command.add_argument("--targeted-sam", action="store_true",
                             help="Use part of the SAM query budget for the proposed point and polarity")
        command.add_argument("--localizer", type=Path,
                             help="Train320-only regional probability estimate for boundary ranking")
        command.add_argument("--context-localizer", type=Path,
                             help="Train320-only MRI context for direct nested-region corrections")
        command.add_argument("--threads", type=int, default=2)
        command.add_argument("--kinds", nargs="+", choices=("point_box", "point", "box"), default=["point_box"])
        command.add_argument("--limit", type=int, default=0)
        command.add_argument("--shards", type=int, default=1)
        command.add_argument("--shard", type=int, default=0)
    train = commands.add_parser("fit")
    train.add_argument("--collection", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--folds", type=int, default=5)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("--project", type=Path, default=PROJECT)
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command in ("audit-anchors", "collect", "predict"):
        if not 0 <= args.shard < args.shards or args.alternatives < 1 or args.sam_queries < 0:
            parser.error("Invalid shard or candidate budget")
        if args.localizer and not args.expand_boundary:
            parser.error("The fitted localizer ranks expanded boundary candidates")
        if args.targeted_sam and (not args.response_sam or not args.sam_queries):
            parser.error("Targeted SAM requires --response-sam and a nonzero query budget")
        if args.split == "test":
            parser.error("test100 is locked until the complete v3 five-round val80 gate passes")
        if args.limit:
            parser.error("Validation must use the complete val80 cohort")
        if args.command == "collect" and args.budget != 1:
            parser.error("Multi-round on-policy collection requires the later v3 Stage 2 gate")
        if args.error_model:
            if (args.command == "predict" or args.budget != 1 or args.alternatives != 6 or args.sam_queries
                    or args.policy or args.expand_boundary or args.response_sam or args.localizer or args.context_localizer):
                parser.error("Stage 1 uses ErrorNet and R3D, one turn, six positions, and no SAM or utility policy")
            if args.command == "collect" and args.anchor_result is None:
                parser.error("Stage 1 collection requires --anchor-result from check_v3_stage1")
            args.kinds = ["point_box", "point"]
    {"audit-anchors": run, "collect": run, "predict": run, "fit": fit, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
