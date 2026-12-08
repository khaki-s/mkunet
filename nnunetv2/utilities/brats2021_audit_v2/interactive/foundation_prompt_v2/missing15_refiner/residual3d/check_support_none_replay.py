"""Replay the archived val80 anchor matches with old and native writeback."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ...common import file_identity, load_case, read_json, same_grid
from ....schemas import SpatialROI
from ..dataset import HEADS, PROJECT, load_mask, split_manifest
from .auto_interactive import DEFAULT_PROTOCOL, read_deployment
from .interactive_case import InteractiveCase
from .interactive_policy import paired_delta_dice


LEGACY_MARGIN = 4


def legacy_writeback(prompt, shape):
    lo, hi = np.asarray(prompt["support_box"], dtype=int).T
    return SpatialROI(tuple(np.maximum(lo - LEGACY_MARGIN, 0).tolist()),
                      tuple(np.minimum(hi + LEGACY_MARGIN, shape).tolist()))


def covers_anchor(prompt, point):
    # The historical 21/65 used committed support, including the legacy margin.
    return all(lo - LEGACY_MARGIN <= value < hi + LEGACY_MARGIN
               for (lo, hi), value in zip(prompt["support_box"], point, strict=True))


def match_archives(collection, oracle, source):
    rows = source["cases"]
    collected = {path.parent.name: path for path in (collection / "cases").glob("*/trajectory.json")}
    anchored = {path.stem: path for path in (oracle / "records" / "joint").glob("*.json")}
    expected = {row["case_id"] for row in rows}
    if len(expected) != 80 or collected.keys() != expected or anchored.keys() != expected:
        raise ValueError("The collection and historical joint point-box archive must each cover val80")
    matched, signed_slots = [], 0
    for row in sorted(rows, key=lambda entry: entry["case_id"]):
        patient = row["case_id"]
        gt_record, trajectory = read_json(anchored[patient]), read_json(collected[patient])
        first = trajectory["trace"][0]
        if (gt_record["case_id"] != patient or gt_record["split"] != "validation"
                or gt_record["target"] != "joint" or gt_record["prompt_kind"] != "point_box"
                or trajectory["case_id"] != patient or trajectory["snapshots"]["0"] != row["prediction"]
                or first["round"] != 1):
            raise ValueError(f"{patient}: incompatible first-round archive")
        anchor = gt_record["steps"][0]["prompt"]
        head, positive = HEADS.index(anchor["head"]), anchor["positive"]
        signed = [entry for entry in first["candidates"]
                  if (entry["prompt"]["head"], entry["prompt"]["positive"]) == (head, positive)]
        signed_slots += bool(signed)
        hits = [entry for entry in signed if covers_anchor(entry["prompt"], anchor["anchor"])]
        if hits:
            matched.append((row, max(hits, key=lambda entry: np.mean(entry["delta_pp"]))))
    if (len(matched), signed_slots) != (21, 65):
        raise ValueError(f"Expected the archived match count 21/65, found {len(matched)}/{signed_slots}")
    return matched


def replay(args):
    source, manifest_identity = read_deployment(args.project, "validation")
    contract = read_json(args.collection / "run.json")
    protocol = file_identity(args.protocol)
    if (contract["split"] != "validation" or not contract["collection"] or contract["mask_code"] != 15
            or contract["manifest"] != manifest_identity or contract["checkpoint"] != source["initial_checkpoint"]
            or contract["protocol"]["sha256"] != protocol["sha256"]):
        raise ValueError("Expected the original mask15 collection, deployment manifest and correction protocol")
    matched = match_archives(args.collection, args.gt_oracle, source)
    print("Matched 21/65 signed first-round slots across val80", flush=True)
    if args.list_only:
        for row, candidate in matched:
            print(row["case_id"], candidate["prompt"], flush=True)
        return

    torch.set_num_threads(args.threads)
    truth = {row["case_id"]: row["gt"] for row in split_manifest(args.project, "validation", truth=True)}
    config = read_json(args.protocol)
    engine, results = None, []
    for index, (row, candidate) in enumerate(matched, 1):
        patient, prompt = row["case_id"], candidate["prompt"]
        availability = row["availability"]
        if len(availability) != 4 or not all(availability):
            raise ValueError(f"{patient}: mask15 needs all four MRI modalities")
        mri, baseline, reference = load_case(row)
        target, target_grid = load_mask(truth[patient])
        same_grid(reference, target_grid)
        case = InteractiveCase(mri, availability, reference.affine, config, device=args.device, engine=engine)
        engine = case.engine
        old, info_old = case.apply(baseline, prompt, (), support=legacy_writeback(prompt, baseline.shape))
        native, info_native = case.apply(baseline, prompt, (), support=None)
        before = paired_delta_dice(baseline, old, target)
        after = paired_delta_dice(baseline, native, target)
        archived_delta = np.asarray(candidate["delta_pp"])
        result = {
            "case_id": patient, "head": HEADS[prompt["head"]], "positive": int(prompt["positive"]),
            "kind": prompt["kind"], "vox_old": info_old["changed_voxels"],
            "vox_new": info_native["changed_voxels"], "macro_old_pp": float(before.mean()),
            "macro_new_pp": float(after.mean()), "gain_from_unclip_pp": float((after - before).mean()),
            "archived_macro_old_pp": float(archived_delta.mean()),
            "archived_old_matches": (info_old["changed_voxels"] == candidate["changed_voxels"]
                                     and bool(np.allclose(before, archived_delta, atol=1e-8, rtol=0.0))),
            **{f"{head.lower()}_{version}": float(deltas[h])
               for version, deltas in (("old", before), ("new", after)) for h, head in enumerate(HEADS)},
        }
        results.append(result)
        sign = "+" if result["positive"] else "-"
        print(f"[{index:02d}/21] {patient} {result['head']}{sign} "
              f"voxels {result['vox_old']} -> {result['vox_new']} | "
              f"Macro {result['macro_old_pp']:+.4f} -> {result['macro_new_pp']:+.4f} pp", flush=True)

    mean = lambda key: np.mean([result[key] for result in results])
    print(f"n=21 | legacy {mean('macro_old_pp'):+.5f} pp | native {mean('macro_new_pp'):+.5f} pp | "
          f"paired difference {mean('gain_from_unclip_pp'):+.5f} pp | "
          f"legacy reproduces archive {sum(row['archived_old_matches'] for row in results)}/21", flush=True)
    for head in HEADS:
        key = head.lower()
        print(f"{head} {mean(key + '_old'):+.5f} -> {mean(key + '_new'):+.5f} pp", flush=True)
    if args.csv_out:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_out.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--gt-oracle", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--csv-out", type=Path)
    parser.add_argument("--list-only", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    replay(args)


if __name__ == "__main__":
    main()
