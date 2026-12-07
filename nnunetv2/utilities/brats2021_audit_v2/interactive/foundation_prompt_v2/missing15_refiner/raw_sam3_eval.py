"""Paired raw SAM3 decoder evaluation on fixed validation slices."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import average_precision_score
import torch
from torch.nn import functional as F

from ..common import file_identity, read_json, write_json
from .dataset import HEADS, MODALITIES, PROJECT, split_manifest
from .prompts import slice_prompt


ORIGINAL = "original"
GT_BOX = "gt_jitter_box"
AUTO_BOX = "r3d_box"
AUTO_SOFT = "r3d_point_box_soft"
LOCAL_MASK = "r3d_mask_local"
UNCERTAIN_EDIT = "r3d_uncertain_edit"
PROMPTS = (GT_BOX, AUTO_BOX, AUTO_SOFT)
PROMPT_LABELS = {GT_BOX: "GT jittered box", AUTO_BOX: "R3D box", AUTO_SOFT: "R3D points + box + mask",
                 LOCAL_MASK: "R3D points + box + mask, local write-back",
                 UNCERTAIN_EDIT: "R3D points + box + mask, uncertainty-limited write-back"}
METRIC_TITLES = {
    "dice_pct": "Dice on GT-positive planes (%)",
    "recall_pct": "Recall on GT-positive planes (%)",
    "average_precision_pct": "Foreground AP on GT-positive planes (%)",
    "nonempty_pct": "Nonempty on GT-positive planes (%)",
    "empty_fp_pct": "False-positive GT-empty planes (%)",
    "empty_fp_pixels": "Predicted pixels per GT-empty plane",
}
INSIDE_TITLES = {
    "inside_box_dice_pct": "Dice inside the padded box (%)",
    "inside_box_recall_pct": "Recall inside the padded box (%)",
    "inside_box_average_precision_pct": "Foreground AP inside the padded box (%)",
    "inside_box_empty_fp_pct": "False-positive boxes with empty GT (%)",
    "inside_box_empty_fp_pixels": "Predicted pixels per GT-empty box",
    "inside_box_gt_coverage_pct": "Whole-plane GT covered by the box (%)",
}
LOCAL_METRICS = (*INSIDE_TITLES, "r3d_baseline_dice_pct", "dice_vs_r3d_pp")
LOCAL_GEOMETRY = ("edit_box_xyxy", "inside_box_gt_pixels", "inside_box_predicted_pixels")
EDIT_COUNTS = ("editable_pixels", "changed_pixels")


def plane_metrics(logits, target, prediction=None):
    """Score one native plane with the same zero-logit threshold for all models."""
    logits = np.asarray(logits, dtype=np.float32)
    target = np.asarray(target, dtype=bool)
    if logits.shape != target.shape or not np.isfinite(logits).all():
        raise ValueError("Expected finite logits on the native GT plane")
    prediction = logits > 0 if prediction is None else np.asarray(prediction, dtype=bool)
    if prediction.shape != target.shape:
        raise ValueError("Expected the decoded mask on the native GT plane")
    gt_pixels = int(target.sum())
    pred_pixels = int(prediction.sum())
    overlap = int(np.count_nonzero(prediction & target))
    return prediction, {
        "gt_pixels": gt_pixels,
        "predicted_pixels": pred_pixels,
        "tp_pixels": overlap,
        "dice_pct": 200.0 * overlap / (gt_pixels + pred_pixels) if gt_pixels else None,
        "recall_pct": 100.0 * overlap / gt_pixels if gt_pixels else None,
        "average_precision_pct": 100.0 * float(average_precision_score(target.ravel(), logits.ravel()))
        if gt_pixels else None,
        "nonempty_pct": 100.0 * bool(pred_pixels) if gt_pixels else None,
        "empty_fp_pct": 100.0 * bool(pred_pixels) if not gt_pixels else None,
        "empty_fp_pixels": pred_pixels if not gt_pixels else None,
    }


def local_writeback(sam_logits, r3d_probability, r3d_mask, support):
    """Use the SAM result only inside the shared edit box and preserve R3D elsewhere."""
    if not (sam_logits.shape == r3d_probability.shape == r3d_mask.shape == support.shape):
        raise ValueError("Mismatched local write-back shapes")
    probability = np.clip(np.asarray(r3d_probability, np.float32), 1e-4, 1 - 1e-4)
    r3d_logits = np.log(probability / (1 - probability))
    return np.where(support, sam_logits, r3d_logits), np.where(support, sam_logits > 0, r3d_mask)


def uncertain_support(r3d_probability, support, half_width):
    """Select the R3D probabilities in the inclusive band around 0.5."""
    probability = np.asarray(r3d_probability, np.float32)
    return support & (probability >= 0.5 - half_width) & (probability <= 0.5 + half_width)


def local_measures(logits, target, support, measures, baseline_dice):
    details = dict.fromkeys((*LOCAL_METRICS, *LOCAL_GEOMETRY))
    details["r3d_baseline_dice_pct"] = baseline_dice
    if baseline_dice is not None:
        details["dice_vs_r3d_pp"] = measures["dice_pct"] - baseline_dice
    target_pixels = measures["gt_pixels"]
    if target_pixels:
        details["inside_box_gt_coverage_pct"] = 100.0 * np.count_nonzero(target & support) / target_pixels
    if support.any():
        _, inside = plane_metrics(logits[support], target[support])
        for key in ("dice_pct", "recall_pct", "average_precision_pct", "empty_fp_pct", "empty_fp_pixels",
                    "gt_pixels", "predicted_pixels"):
            details[f"inside_box_{key}"] = inside[key]
    return details


def patient_means(rows, key):
    """Average slices within a patient before comparing patients."""
    per_patient = defaultdict(list)
    for row in rows:
        if row[key] is not None:
            per_patient[row["case_id"]].append(row[key])
    return {patient: mean(values) for patient, values in per_patient.items()}


def summarize(rows):
    """Aggregate matched slice rows by prompt, region and model."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["prompt_type"], row["region"], row["model"]].append(row)
    present = {prompt for prompt, _, _ in groups}
    local = LOCAL_MASK in present
    prompts = (*PROMPTS, *(prompt for prompt in (LOCAL_MASK, UNCERTAIN_EDIT) if prompt in present))
    keys_for_metrics = (*METRIC_TITLES, *LOCAL_METRICS) if local else METRIC_TITLES
    if UNCERTAIN_EDIT in present:
        keys_for_metrics = (*keys_for_metrics, *EDIT_COUNTS)
    report = []
    for prompt_type in prompts:
        for region in HEADS:
            reference = groups.get((prompt_type, region, ORIGINAL), [])
            reference_keys = {(r["case_id"], r["mask_code"], r["z"]) for r in reference}
            baselines = {key: patient_means(reference, key) for key in keys_for_metrics}
            models = sorted(model for prompt, head, model in groups if (prompt, head) == (prompt_type, region))
            for model in sorted(models, key=lambda name: (name != ORIGINAL, name)):
                group = groups[prompt_type, region, model]
                keys = {(r["case_id"], r["mask_code"], r["z"]) for r in group}
                if keys != reference_keys or len(keys) != len(group):
                    raise ValueError(f"Unpaired or duplicate queries for {prompt_type}/{region}/{model}")
                positive = [r for r in group if r["gt_pixels"] > 0]
                negative = [r for r in group if r["gt_pixels"] == 0]
                aggregate = {"prompt_type": prompt_type, "region": region, "model": model,
                             "planes": len(group), "patients": len({r["case_id"] for r in group}),
                             "positive_planes": len(positive), "empty_planes": len(negative),
                             "positive_patients": len({r["case_id"] for r in positive}),
                             "empty_patients": len({r["case_id"] for r in negative})}
                if local:
                    scored_boxes = [r for r in group if r["inside_box_gt_pixels"] is not None]
                    aggregate["inside_box_positive_planes"] = sum(r["inside_box_gt_pixels"] > 0 for r in scored_boxes)
                    aggregate["inside_box_empty_planes"] = len(scored_boxes) - aggregate["inside_box_positive_planes"]
                for key in keys_for_metrics:
                    values = patient_means(group, key)
                    baseline = baselines[key]
                    if values.keys() != baseline.keys():
                        raise ValueError(f"Unpaired support for {prompt_type}/{region}/{model}/{key}")
                    aggregate[key] = mean(values.values()) if values else None
                    aggregate[f"delta_{key}"] = (mean(value - baseline[patient] for patient, value in values.items())
                                                   if values else None)
                report.append(aggregate)
    return report


def gate_recommendation(rows, minimum_patients=2):
    """Identify decoder candidates for a larger held-out automatic-prompt check."""
    models = sorted({row["model"] for row in rows} - {ORIGINAL})
    gates = {}
    for model in models:
        auto = {r["region"]: r for r in rows if r["model"] == model and r["prompt_type"] == AUTO_BOX}
        checks = {}
        for head in HEADS:
            row = auto.get(head)
            if row is None or min(row["positive_patients"], row["empty_patients"]) < minimum_patients:
                checks[head] = "insufficient_support"
            elif any(row[f"delta_{k}"] < -1e-8 for k in ("dice_pct", "recall_pct", "average_precision_pct")):
                checks[head] = "foreground_regression"
            elif row["delta_empty_fp_pct"] > 1e-8 or row["delta_empty_fp_pixels"] > 1e-8:
                checks[head] = "empty_false_positive_increase"
            else:
                checks[head] = "no_detected_regression"
        gates[model] = {"regions": checks, "advance_to_wider_validation":
                        all(check == "no_detected_regression" for check in checks.values())}
    return {"minimum_positive_and_empty_patients_per_region": minimum_patients,
            "prompt_type": AUTO_BOX, "models": gates}


def _write_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def make_plots(output, summary, examples, model_names):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    palette = plt.get_cmap("tab10")
    lookup = {(r["prompt_type"], r["region"], r["model"]): r for r in summary}
    width = 0.82 / len(model_names)

    def bars(path, titles, prompts):
        keys = [(prompt, head) for prompt in prompts for head in HEADS]
        positions = np.arange(len(keys))
        figure, axes = plt.subplots(2, 3, figsize=(16, 8), layout="constrained")
        for axis, (metric, title) in zip(axes.flat, titles.items()):
            for index, model in enumerate(model_names):
                values = [lookup.get((prompt, head, model), {}).get(metric) for prompt, head in keys]
                axis.bar(positions + (index - (len(model_names) - 1) / 2) * width,
                         [np.nan if value is None else value for value in values], width=width,
                         label=model, color=palette(index % 10))
            axis.set_title(title)
            axis.set_xticks(positions, [f"{head}\n{PROMPT_LABELS[prompt]}" for prompt, head in keys],
                            rotation=35, ha="right", fontsize=7)
            axis.grid(axis="y", alpha=0.24)
        axes[0, 0].legend(loc="best", fontsize=8)
        figure.savefig(path, dpi=150)
        plt.close(figure)

    present = {prompt for prompt, _, _ in lookup}
    restricted = tuple(prompt for prompt in (LOCAL_MASK, UNCERTAIN_EDIT) if prompt in present)
    bars(output / "metrics.png", METRIC_TITLES, (*PROMPTS, *restricted))
    if restricted:
        bars(output / "inside_box_metrics.png", INSIDE_TITLES, (AUTO_BOX, AUTO_SOFT, *restricted))
    if not examples:
        return
    figure, axes = plt.subplots(len(examples), 1 + len(model_names), squeeze=False,
                                figsize=(3.4 * (1 + len(model_names)), 2.7 * len(examples)), layout="constrained")
    for panel, (label, rgb, target, prompt, masks) in zip(axes, examples):
        for axis in panel:
            axis.imshow(rgb)
            if target.any():
                axis.contour(target, levels=[0.5], colors=["cyan"], linewidths=1)
            axis.set_xticks([])
            axis.set_yticks([])
        panel[0].set_title(label, fontsize=9)
        x0, y0, x1, y1 = np.asarray(prompt["box"]).reshape(4)
        panel[0].add_patch(Rectangle((x0, y0), x1 - x0 + 1, y1 - y0 + 1,
                                     edgecolor="yellow", facecolor="none", linewidth=1.1))
        if prompt.get("edit_box") is not None:
            x0, y0, x1, y1 = prompt["edit_box"]
            panel[0].add_patch(Rectangle((x0, y0), x1 - x0 + 1, y1 - y0 + 1, linestyle="--",
                                         edgecolor="white", facecolor="none", linewidth=1.1))
        if "points" in prompt:
            for (x, y), polarity in zip(prompt["points"][0], prompt["point_labels"][0]):
                if polarity in (0, 1):
                    panel[0].scatter(x, y, c="lime" if polarity else "red", marker="+", s=30)
        for axis, model in zip(panel[1:], model_names):
            prediction, row = masks[model]
            if prediction.any():
                axis.contour(prediction, levels=[0.5], colors=["orange"], linewidths=1)
            detail = (f"Dice {row['dice_pct']:.1f}%" if row["dice_pct"] is not None
                      else f"FP {row['predicted_pixels']} px")
            axis.set_title(f"{model} · {detail}", fontsize=9)
    title = "Reference (cyan) · SAM3 prediction (orange) · Prompt box (yellow)"
    if restricted:
        title += " · Padded edit box (white)"
    figure.suptitle(title, fontsize=12)
    figure.savefig(output / "examples.png", dpi=145)
    plt.close(figure)


def automatic_prompts(sample, mask_input_size):
    auto = slice_prompt(sample["automatic"], sample["automatic_probability"])
    # Both automatic protocols use the same R3D-derived native box. Only the
    # full prompt also receives points and the spatial dense prior.
    box = np.asarray(sample["box"], dtype=np.float32).reshape(1, 4)
    dense = torch.from_numpy(auto["dense"])[None, None]
    soft = {"box": box, "points": auto["points"][None], "point_labels": auto["point_labels"][None],
            "mask_input": F.interpolate(dense, size=mask_input_size, mode="bilinear", align_corners=False)}
    return {AUTO_BOX: {"box": box, "mask_input": None}, AUTO_SOFT: soft}


def predict_logits(models, encoded, prompt, size, device):
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        return {name: model.forward_cached(encoded, prompt, size)[0, 0].float().cpu().numpy()
                for name, model in models.items()}


def _validation_rows(schedule, project):
    data = read_json(schedule)
    rows = data["rows"] if isinstance(data, dict) else data
    if isinstance(data, dict) and data.get("split", "validation") != "validation":
        raise ValueError("Expected a validation schedule")
    if not rows or any(row.get("kind") != "automatic" or "gt" in row for row in rows):
        raise ValueError("Expected GT-free R3D automatic rows in the validation schedule")
    validation = {row["case_id"] for row in split_manifest(project, "validation")}
    tuples = {(row["case_id"], row["code"], row["head"], row["z"]) for row in rows}
    if len(tuples) != len(rows) or any(row["case_id"] not in validation for row in rows):
        raise ValueError("Duplicate query or patient outside val80")
    return rows


def _checked_snapshots(checkpoints, validation_ids):
    from .raw_sam3_train import SCHEMA

    snapshots = {}
    for name, path in checkpoints.items():
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if state.get("schema") != SCHEMA or not state.get("patients"):
            raise ValueError(f"{path}: expected an independent LoRA checkpoint with training patient IDs")
        if validation_ids.intersection(state["patients"]):
            raise ValueError(f"{path}: training patient overlaps the evaluation schedule")
        snapshots[name] = {"checkpoint": file_identity(path), "step": int(state["step"]),
                           "loss": state["setup"]["loss"], "training_patients": len(set(state["patients"]))}
    return snapshots


def evaluate(schedule, output, project, old_output, checkpoints, *, features=None, device="cuda:0",
             seed=20261125, plots=6, minimum_patients=2, local_pad=None, uncertainty_band=None):
    """Run all decoder snapshots on the same validated query list and return a JSON-ready report."""
    from .raw_sam3_data import jitter_box, load_sample, load_target, prompt_support, tight_box
    from .raw_sam3_train import CachedSliceFeatures, load_trained_decoder

    if ORIGINAL in checkpoints or plots < 0 or minimum_patients < 1 or seed < 0:
        raise ValueError("Invalid snapshot name, plot budget, seed or gate support")
    if local_pad is not None and (type(local_pad) is not int or local_pad < 0):
        raise ValueError("The local box padding must be a nonnegative pixel count")
    if uncertainty_band is not None and (local_pad is None or not 0 < uncertainty_band <= 0.5):
        raise ValueError("Uncertainty half width must be in (0, 0.5] and requires local box padding")
    output = Path(output).resolve()
    project = Path(project).resolve()
    device = torch.device(device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --device cpu with archived features.")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        torch.cuda.set_device(device)
    rows = _validation_rows(schedule, project)
    validation_ids = {row["case_id"] for row in rows}
    snapshots = _checked_snapshots(checkpoints, validation_ids)
    model_names = (ORIGINAL, *checkpoints)
    truth = {r["case_id"]: r["gt"] for r in split_manifest(project, "validation", truth=True)}
    models = {ORIGINAL: load_trained_decoder(None, device)}
    models.update({name: load_trained_decoder(path, device) for name, path in checkpoints.items()})
    mask_size = models[ORIGINAL].mask_input_size
    if any(model.mask_input_size != mask_size for model in models.values()):
        raise ValueError("Compared SAM decoders disagree on dense prompt resolution")
    store = CachedSliceFeatures(features or output, old_output, project, device)
    output.mkdir(parents=True, exist_ok=True)
    examples = {}
    metrics = []
    last_feature = None
    encoded = None
    # The sequence in the frozen schedule defines the oracle jitter seed and
    # the first example, independent of model results or checkpoint order.
    for index, row in enumerate(rows):
        sample = load_sample(row)
        feature_key = (row["case_id"], row["modality"], row["z"], row["mri"]["sha256"])
        if last_feature != feature_key:
            encoded = {name: torch.as_tensor(value, device=device, dtype=torch.float32)
                       for name, value in store.get(row, sample["rgb"]).items()}
            last_feature = feature_key
        prompts = automatic_prompts(sample, mask_size)
        logits = {kind: predict_logits(models, encoded, prompt, sample["original_size"], device)
                  for kind, prompt in prompts.items()}
        scoped_predictions = {}
        scopes = {}
        if local_pad is not None:
            support = prompt_support(sample["automatic"], pad=local_pad)
            edit_box = tight_box(support)
            scopes[LOCAL_MASK] = support
            if uncertainty_band is not None:
                scopes[UNCERTAIN_EDIT] = uncertain_support(sample["automatic_probability"], support, uncertainty_band)
            for kind, permitted in scopes.items():
                prompts[kind] = {**prompts[AUTO_SOFT], "edit_box": edit_box}
                scoped_predictions[kind] = {
                    name: local_writeback(raw, sample["automatic_probability"], sample["automatic"], permitted)
                    for name, raw in logits[AUTO_SOFT].items()}
        # Run automatic variants before loading GT. Only the separately named
        # oracle branch uses GT to construct a prompt.
        target = load_target(project, row, truth_rows=truth)
        baseline_dice = None
        if local_pad is not None and target.any():
            total_pixels = int(target.sum()) + int(sample["automatic"].sum())
            baseline_dice = 200.0 * np.count_nonzero(sample["automatic"] & target) / total_pixels
        gt_box = tight_box(target)
        if gt_box is not None:
            rng = np.random.default_rng([seed, index])
            box = np.asarray(jitter_box(gt_box, target.shape, rng), dtype=np.float32).reshape(1, 4)
            prompts[GT_BOX] = {"box": box, "mask_input": None}
            logits[GT_BOX] = predict_logits(models, encoded, prompts[GT_BOX], sample["original_size"], device)
        head = HEADS[row["head"]]
        metadata = {"case_id": row["case_id"], "mask_code": row["code"], "region": head, "z": row["z"],
                    "modality": MODALITIES[row["modality"]], "r3d_predicted_pixels": int(sample["automatic"].sum())}
        for prompt_type, prompt in prompts.items():
            key = (prompt_type, head, bool(target.any()))
            masks = {}
            for name in model_names:
                if prompt_type in scoped_predictions:
                    scores, decoded = scoped_predictions[prompt_type][name]
                else:
                    scores, decoded = logits[prompt_type][name], None
                prediction, measures = plane_metrics(scores, target, prediction=decoded)
                if local_pad is not None:
                    details = dict.fromkeys((*LOCAL_METRICS, *LOCAL_GEOMETRY))
                    if prompt_type != GT_BOX:
                        details = local_measures(scores, target, support, measures, baseline_dice)
                        details["edit_box_xyxy"] = edit_box
                    measures.update(details)
                if uncertainty_band is not None:
                    measures.update(dict.fromkeys(EDIT_COUNTS))
                    if prompt_type in scopes:
                        measures["editable_pixels"] = int(np.count_nonzero(scopes[prompt_type]))
                        measures["changed_pixels"] = int(np.count_nonzero(prediction != sample["automatic"]))
                metrics.append({**metadata, "prompt_type": prompt_type, "model": name,
                                "prompt_box_xyxy": prompt["box"].ravel().tolist(), **measures})
                if plots and key not in examples:
                    masks[name] = (prediction, measures)
            if masks:
                label = f"{row['case_id']} · {head} · z={row['z']}\n{PROMPT_LABELS[prompt_type]}"
                examples[key] = (label, sample["rgb"], target, prompt, masks)
        if (index + 1) % 10 == 0 or index + 1 == len(rows):
            print(f"Validation queries {index + 1}/{len(rows)}. Cache reused={store.hits}, encoded={store.created}",
                  flush=True)

    aggregates = summarize(metrics)
    _write_csv(output / "slice_metrics.csv", metrics)
    _write_csv(output / "summary.csv", aggregates)
    artifacts = ["slice_metrics.csv", "summary.csv"]
    if plots:
        priority = (AUTO_BOX, GT_BOX, AUTO_SOFT) if local_pad is None else (AUTO_SOFT, LOCAL_MASK, AUTO_BOX, GT_BOX)
        if uncertainty_band is not None:
            priority = (LOCAL_MASK, UNCERTAIN_EDIT, AUTO_SOFT, AUTO_BOX, GT_BOX)
        preferred = [(prompt, head, present) for present in (True, False)
                     for prompt in priority for head in HEADS]
        selected = [examples[key] for key in preferred if key in examples][:plots]
        make_plots(output, aggregates, selected, model_names)
        artifacts.extend(("metrics.png", "examples.png") if selected else ("metrics.png",))
        if local_pad is not None:
            artifacts.append("inside_box_metrics.png")
    report = {"schema": "brats_raw_sam3_val_comparison_v1", "schedule": file_identity(schedule),
              "patients": len(validation_ids), "queries": len(rows), "model_names": list(model_names),
              "snapshots": snapshots, "binary_threshold": {"logit_gt": 0.0}, "gt_box_seed": seed,
              "gt_box_scope": "Oracle prompt on GT-positive slices only",
              "averaging": "mean across patients after averaging eligible slices within each patient",
              "device": str(device), "feature_cache": {"reused": store.hits, "encoded": store.created},
              "rows": aggregates, "gate_recommendation": gate_recommendation(aggregates, minimum_patients),
              "artifacts": {name: file_identity(output / name) for name in artifacts}}
    if local_pad is not None:
        report["local_writeback"] = {"prompt_type": LOCAL_MASK, "pad_pixels": local_pad,
                                     "mask": "SAM3 logit > 0 inside the padded R3D box, R3D mask elsewhere",
                                     "ap_scores": "SAM3 logits inside the padded box, R3D probability logits elsewhere"}
    if uncertainty_band is not None:
        report["uncertainty_writeback"] = {"prompt_type": UNCERTAIN_EDIT, "pad_pixels": local_pad,
                                           "band_half_width": uncertainty_band,
                                           "probability_bounds_inclusive": [0.5 - uncertainty_band, 0.5 + uncertainty_band],
                                           "mask": "SAM3 logit > 0 inside the padded box and band, R3D mask elsewhere"}
    write_json(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--old-output", type=Path, default=PROJECT / "sam_protocol/refiner/residual3d_v2_3gpu_20261128")
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features", type=Path, help="Share a feature cache across eval panels and training runs")
    parser.add_argument("--checkpoint", metavar="NAME=PATH", action="append", nargs="+", default=[])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--plots", type=int, default=6, help="Deterministic example rows (zero disables plots)")
    parser.add_argument("--local-pad", type=int, nargs="?", const=4,
                        help="Add local R3D box write-back and inside-box metrics (default 4 px when supplied)")
    parser.add_argument("--uncertainty-band", type=float,
                        help="Also limit edits to this half width around R3D probability 0.5 (requires --local-pad)")
    parser.add_argument("--minimum-patients", type=int, default=2, help="Positive and empty support for the report-only gate")
    args = parser.parse_args()
    checkpoints = {}
    for entries in args.checkpoint:
        for entry in entries:
            name, separator, path = entry.partition("=")
            if not separator or not name or not path or name == ORIGINAL or name in checkpoints:
                parser.error("Give each LoRA snapshot a unique NAME=PATH alias, other than 'original'")
            checkpoints[name] = Path(path)
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    evaluate(args.schedule, args.output, args.project, args.old_output, checkpoints, features=args.features,
             device=args.device, seed=args.seed, plots=args.plots, minimum_patients=args.minimum_patients,
             local_pad=args.local_pad, uncertainty_band=args.uncertainty_band)
    print(args.output / "summary.json", flush=True)


if __name__ == "__main__":
    main()
