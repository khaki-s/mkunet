"""Compare pretrained and adapted SAM3 on the same archived val80 queries."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
from sklearn.metrics import average_precision_score

from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2 import common
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.missing15_refiner import dataset
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.missing15_refiner.residual3d import (
    data3d,
    sam_branch,
)


DEFAULT_CASES = ("00626:4:WT", "00134:5:TC", "00539:9:ET", "00628:9:ET")
DEFAULT_RUN = "residual3d_v2_3gpu_20261128"
MODELS = ("legacy", "r3d", "sam3_pretrained", "sam3_adapted", "rs", "rs0")
DIAGNOSTIC_THRESHOLDS = (-12, -8, -6, -4, -2, -1, -0.5, 0)


def read_pair_cache(run, stage, case_id, code):
    receipt = common.read_json(run / stage / "validation" / f"{case_id}.json")
    entry = next(pair for pair in receipt["pairs"] if pair["code"] == code)
    original = common.relocate_identity(entry["scores"])
    common.check_file(original)
    with np.load(original["path"], allow_pickle=False) as arrays:
        return entry, {name: arrays[name] for name in arrays.files}


def dice_stats(pred, target):
    return int(np.count_nonzero(pred & target)), int(pred.sum()), int(target.sum())


def dice_percent(stats):
    true_pos, predicted, target = stats
    return 200.0 * true_pos / (predicted + target) if predicted + target else 100.0


def plot_case(path, case_id, code, region, modality, views):
    titles = ("MRI and prompts", "GT", "R3D prompt mask", "Pretrained SAM3", "Adapted SAM3", "RS adapter")
    figure, axes = plt.subplots(len(views), len(titles), squeeze=False,
                                figsize=(15, 2.85 * len(views)), layout="constrained")
    for line, (z, mri, prompt, masks, values) in enumerate(views):
        interest = masks["gt"] | masks["r3d"]
        coords = np.argwhere(interest)
        lower = np.maximum(coords.min(0) - 14, 0) if coords.size else (0, 0)
        upper = np.minimum(coords.max(0) + 15, mri.shape) if coords.size else mri.shape
        for axis, title in zip(axes[line], titles):
            axis.imshow(mri, cmap="gray", vmin=0, vmax=255)
            axis.set_xlim(lower[1] - .5, upper[1] - .5)
            axis.set_ylim(upper[0] - .5, lower[0] - .5)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(title, fontsize=10)
        prompt_axis = axes[line, 0]
        prompt_axis.set_ylabel(f"z = {z}")
        x1, y1, x2, y2 = prompt["box"][0].cpu().numpy()
        prompt_axis.add_patch(Rectangle((x1, y1), x2 - x1 + 1, y2 - y1 + 1,
                                        linewidth=1.3, edgecolor="yellow", facecolor="none"))
        for (x, y), label in zip(prompt["points"][0].cpu().numpy(),
                                 prompt["point_labels"][0].cpu().numpy()):
            if label >= 0:
                prompt_axis.scatter(x, y, c="lime" if label == 1 else "red", marker="+", s=44)
        for axis, name, title in zip(axes[line, 1:], ("gt", "r3d", "sam3_pretrained", "sam3_adapted", "rs"), titles[1:]):
            if masks["gt"].any():
                axis.contour(masks["gt"], levels=[0.5], colors=["cyan"], linewidths=1)
            if name != "gt":
                if masks[name].any():
                    axis.contour(masks[name], levels=[0.5], colors=["orange"], linewidths=1)
                axis.set_title(f"{title}  {values[name]:.1f}%", fontsize=10)
    figure.suptitle(f"{case_id}  mask {code:02d}  {region}  {modality}\n"
                    "Cyan: GT   Orange: prediction   Yellow: prompt box   +: prompt points", fontsize=13)
    figure.savefig(path, dpi=145)
    plt.close(figure)


def compare_case(run, output, pair, gt, head, pretrained, adapted, store):
    case_id, code = pair.case_id, pair.code
    entry, r3d = read_pair_cache(run, "r3d_scores", case_id, code)
    _, sam = read_pair_cache(run, "sam_scores", case_id, code)
    baseline, reference = dataset.load_mask(pair.mask)
    target, gt_image = dataset.load_mask(gt)
    common.same_grid(reference, gt_image)
    probability = dataset.load_probability(pair, baseline.shape)
    prior = data3d.nested_projection_region(probability)
    full_region = sam_branch.native_region(entry["box"], r3d["region"], prior)
    axial_offset = entry["box"][2][0]
    queried = np.flatnonzero(sam["covered"][head].any(axis=(0, 1))) + axial_offset
    if not queried.size:
        raise ValueError(f"{case_id}/{code}: no queried planes")
    modality = sam_branch.region_channel(head, code)
    name = sam_branch.MODALITIES[modality]
    availability = data3d.availability(code)
    mri = sam_branch.read_mri(pair.modalities, availability, reference)
    ranges = sam_branch.modality_ranges(mri)
    prepared = {"full_region": full_region, "prior_region": prior, "probability": probability,
                "labels": baseline, "mri": data3d.zscore_mri(mri, availability), "availability": availability}
    positive = [z for z in queried if np.any(full_region[head, :, :, z] >= 0.5)]
    visual_planes = positive or queried.tolist()
    draw = set(np.asarray(visual_planes)[np.linspace(0, len(visual_planes) - 1, min(3, len(visual_planes)), dtype=int)])
    views, rows, manual_diagnostics = [], [], []
    totals = {model: np.zeros(3, dtype=np.int64) for model in MODELS}
    xy = tuple(slice(a, b) for a, b in entry["box"][:2])
    for z in queried:
        gt_plane = target[:, :, z] > head
        regional_score = full_region[head, :, :, z]
        prompt = sam_branch.build_prompt(regional_score, adapted.decoder)
        feature_id = store.get(case_id, modality, int(z), pair.modalities[name], mri[modality], ranges[modality])
        features = sam_branch.read_features(feature_id, verify=False)
        with torch.inference_mode():
            pre_logit = pretrained.sam_logit(features, prompt, baseline.shape[:2]).cpu().numpy()
            rs_logit, _, post_logit = sam_branch.plane_logits(adapted, features, prepared, head, int(z),
                                                            adapted.decoder.device)
            before = pre_logit > 0
            after = post_logit.cpu().numpy() > 0
            archived = sam["rs"][head, :, :, z - axial_offset]
            agreement = (rs_logit[xy].sigmoid().cpu().numpy() >= 0.5) == (archived >= 0.5)
        masks = {"gt": gt_plane, "legacy": baseline[:, :, z] > head, "r3d": regional_score >= 0.5,
                 "sam3_pretrained": before, "sam3_adapted": after}
        manual_diagnostics.append((gt_plane, pre_logit, post_logit.cpu().numpy()))
        for arm in ("rs", "rs0"):
            mask = masks["r3d"].copy()
            mask[xy] = sam[arm][head, :, :, z - axial_offset] >= 0.5
            masks[arm] = mask
        values = {}
        for model in MODELS:
            stats = dice_stats(masks[model], gt_plane)
            totals[model] += stats
            values[model] = dice_percent(stats)
        rows.append({"case_id": case_id, "mask_code": code, "region": sam_branch.REGIONS[head],
                     "slice": z, "modality": name, "gt_voxels": int(gt_plane.sum()),
                     "sam3_pretrained_output_voxels": int(before.sum()),
                     "sam3_adapted_output_voxels": int(after.sum()),
                     "sam3_adapted_logit_max": float(post_logit.max().item()),
                     "rs_archive_agreement_pct": float(100.0 * agreement.mean()),
                     **{f"{model}_dice_pct": values[model] for model in MODELS}})
        if z in draw:
            gray = sam_branch.slice_rgb(mri, modality, int(z), ranges)[..., 0]
            views.append((z, gray, prompt, masks, values))
    plot_case(output / f"{case_id}_mask{code:02d}_{sam_branch.REGIONS[head]}.png",
              case_id, code, sam_branch.REGIONS[head], name, views)
    truth, pretrained_logits, adapted_logits = (np.stack(items) for items in zip(*manual_diagnostics))
    summary = {"case_id": case_id, "mask_code": code, "region": sam_branch.REGIONS[head],
               "modality": name, "queried_slices": len(queried),
               "gt_positive_slices": sum(row["gt_voxels"] > 0 for row in rows),
               "gt_voxels": int(totals["legacy"][2]),
               "mean_rs_archive_agreement_pct": float(np.mean([row["rs_archive_agreement_pct"] for row in rows])),
               **{f"{model}_dice_pct": dice_percent(totals[model]) for model in MODELS},
               **{f"{model}_output_voxels": int(totals[model][1]) for model in MODELS}}
    thresholds = []
    for model, logits in (("sam3_pretrained", pretrained_logits), ("sam3_adapted", adapted_logits)):
        summary[f"{model}_logit_max"] = float(logits.max())
        summary[f"{model}_average_precision"] = (
            float(average_precision_score(truth.ravel(), logits.ravel())) if truth.any() else ""
        )
        for threshold in DIAGNOSTIC_THRESHOLDS:
            stats = dice_stats(logits > threshold, truth)
            thresholds.append({"case_id": case_id, "mask_code": code, "region": sam_branch.REGIONS[head],
                               "model": model, "logit_threshold": threshold, "dice_pct": dice_percent(stats),
                               "output_voxels": stats[1]})
    print(case_id, code, sam_branch.REGIONS[head],
          f"{len(queried)} slices, SAM3 {summary['sam3_pretrained_dice_pct']:.2f}%"
          f" → {summary['sam3_adapted_dice_pct']:.2f}%", flush=True)
    return rows, summary, thresholds


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=dataset.PROJECT)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cases", nargs="+", default=DEFAULT_CASES, metavar="CASE:MASK:REGION")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    project = args.project
    run = args.run or project / "sam_protocol/refiner" / DEFAULT_RUN
    output = args.output or project / "sam_protocol/refiner/val80_sam3_lora_visual_20261201"
    output.mkdir(parents=True, exist_ok=True)
    selected = [(case if case.startswith("BraTS2021_") else f"BraTS2021_{case}", int(code),
                 sam_branch.REGIONS.index(region))
                for case, code, region in (value.split(":") for value in args.cases)]
    pairs = dataset.catalog(project, "validation", codes=sorted({code for _, code, _ in selected}))
    truth = {row["case_id"]: row["gt"] for row in dataset.split_manifest(project, "validation", truth=True)}
    complete = common.read_json(run / "sam_training/completed.json")
    encoder = complete["binding"]["encoder"]
    checkpoint = run / "sam_training" / Path(complete["checkpoint"]["path"]).name
    common.check_file({**complete["checkpoint"], "path": str(checkpoint)})
    rank = complete["binding"]["lora_rank"]
    device = torch.device(args.device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    before = sam_branch.make_arm(encoder, rank, device).eval()
    after = sam_branch.make_arm(encoder, rank, device, state).eval()
    store = sam_branch.FeatureStore(run, "validation", encoder, device, project / sam_branch.V1_FEATURES)
    slices, summaries, thresholds = [], [], []
    for case_id, code, head in selected:
        pair = next(pair for pair in pairs[case_id] if pair.code == code)
        rows, summary, comparisons = compare_case(run, output, pair, truth[case_id], head, before, after, store)
        slices.extend(rows)
        summaries.append(summary)
        thresholds.extend(comparisons)
    write_csv(output / "slice_metrics.csv", slices)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "diagnostic_thresholds.csv", thresholds)


if __name__ == "__main__":
    main()
