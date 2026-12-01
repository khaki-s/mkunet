"""Optional SAM3 evidence arm (RS) and its no-SAM control (RS0).

SAM only speaks where R3D is most ambiguous. For each (case, combination, region)
the ambiguity a(z) = sum r_h(1-r_h) + sum |r_h - q_h| over the ROI picks the top-K
axial planes. A frozen SAM3 image encoder (Q/V LoRA on the decoder) gives a slice
logit; a 25-channel 2D adapter turns it, together with R3D and baseline context,
into a residual delta on logit(r_h). RS0 uses an independent adapter with the
same architecture and a zero SAM channel. Only RS updates the SAM decoder.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ...common import check_file, file_identity, object_digest, read_json, relocate_path, same_grid, write_json
from ...sam_domain_data import modality_ranges, read_features, save_features, slice_rgb
from ...sam_domain_model import (FrozenSamDomainEncoder, SAM_CHECKPOINT, SAM_SOURCE,
                                 build_domain_decoder, sam_supervised_loss)
from ..cache_features import encoder_contract
from ..dataset import MODALITIES, catalog, channel as region_channel, load_mask, load_probability, split_manifest
from ..prompts import slice_prompt
from . import data3d as D
from .infer3d import sliding_window
from .model3d import atomic_save, restore as restore_r3d
from .prepare3d import read_mri

REGIONS = ("WT", "TC", "ET")
ADAPTER_CHANNELS = 25
SCHEMA = "brats_missing15_sam_arm_v2"
V1_FEATURES = Path("sam_protocol/refiner/sam3_qv_priority_v1")


class DilatedResidualBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation)
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        y = self.act(self.conv1(x))
        y = self.conv2(y)
        return self.act(x + y)


class Adapter2D(nn.Module):
    """25->48 stem, six dilated residual blocks (d=1,2,4,4,2,1), zero-init 1x1 output."""

    def __init__(self, in_channels=ADAPTER_CHANNELS, width=48):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, width, 3, padding=1)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.blocks = nn.ModuleList(DilatedResidualBlock(width, d) for d in (1, 2, 4, 4, 2, 1))
        self.out = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, context):
        x = self.act(self.stem(context))
        for block in self.blocks:
            x = block(x)
        return self.out(x)


def ambiguity(region, prior_region, roi):
    """Per-plane ambiguity a(z) over the ROI from R3D region and baseline prior volumes."""
    uncertainty = (region * (1 - region)).sum(0) + np.abs(region - prior_region).sum(0)
    masked = np.where(roi, uncertainty, 0.0)
    return masked.sum(axis=(0, 1))


def select_planes(region, prior_region, roi, k, min_gap=2):
    """Top-K axial planes by ambiguity with a minimum spacing, spread by descending score."""
    scores = ambiguity(region, prior_region, roi)
    order = np.argsort(-scores, kind="stable")
    chosen = []
    for z in order:
        if scores[z] <= 0:
            break
        if all(abs(z - c) >= min_gap for c in chosen):
            chosen.append(int(z))
        if len(chosen) >= k:
            break
    return sorted(chosen)


def logit(values, eps=1e-4):
    v = np.clip(np.asarray(values, np.float32), eps, 1 - eps)
    return np.log(v / (1 - v)).astype(np.float32)


def assemble_context(sam_logit, head, z, region_full, prior_full, prob_full,
                     base_full, mri_full, availability, enable_sam):
    """Build the 25-channel adapter input for region ``head`` on native plane ``z``.

    All *_full arrays are native (C, X, Y, Z) or (X, Y, Z); the SAM logit is (X, Y).
    Channels: SAM logit 1, r 3, p 3, p_h at z-1/z+1 2, |r_h-q_h| 1, baseline one-hot 4,
    available MRI 4, availability 4, region one-hot 3 = 25.
    """
    nz = region_full.shape[-1]
    zm, zp = max(z - 1, 0), min(z + 1, nz - 1)
    r = region_full[:, :, :, z]
    q = prior_full[:, :, :, z]
    p = prob_full[:, :, :, z]
    sam_plane = sam_logit if enable_sam else np.zeros_like(sam_logit)
    region_onehot = np.zeros((3, *sam_logit.shape), np.float32)
    region_onehot[head] = 1.0
    avail_planes = np.broadcast_to(np.asarray(availability, np.float32)[:, None, None], (4, *sam_logit.shape))
    channels = [
        sam_plane[None],
        r,
        p,
        prob_full[head, :, :, zm][None], prob_full[head, :, :, zp][None],
        np.abs(r[head] - q[head])[None],
        D.one_hot(base_full[:, :, z]),
        mri_full[:, :, :, z],
        avail_planes,
        region_onehot,
    ]
    return np.concatenate(channels, axis=0).astype(np.float32)


def native_region(box, region_window, native_prior):
    """Scatter the window R3D region volume onto a native prior canvas (outside the window = prior)."""
    full_region = native_prior.copy()
    region_view = (slice(None),) + tuple(slice(a, b) for a, b in box)
    full_region[region_view] = region_window
    return full_region


class SAMArm(nn.Module):
    """SAM3 Q/V LoRA decoder plus two independent adapters: RS (with SAM) and RS0 (control)."""

    def __init__(self, source, checkpoint, lora_rank=8, device="cpu", *, configuration=None):
        super().__init__()
        self.decoder = build_domain_decoder(source=source, checkpoint=checkpoint,
                                             mode="qv_lora", lora_rank=lora_rank, device=device,
                                             configuration=configuration)
        self.adapter_rs = Adapter2D().to(device)
        self.adapter_rs0 = Adapter2D().to(device)
        self.source = self.decoder.source

    @property
    def mask_input_size(self):
        return self.decoder.mask_input_size

    def sam_logit(self, features, prompt, native_size):
        return self.decoder.forward_cached(features, prompt, native_size)[0, 0]

    def configuration(self):
        return {"schema": SCHEMA, "source": self.source,
                "decoder": self.decoder.configuration(), "adapter_channels": ADAPTER_CHANNELS}


def build_prompt(region_head_plane, decoder):
    """GT-free SAM prompt for one region plane from the R3D region map (binary + dense prior)."""
    values = slice_prompt(region_head_plane >= 0.5, region_head_plane)
    prompts = {k: torch.from_numpy(values[k][None]) for k in ("points", "point_labels", "box")}
    dense = torch.from_numpy(values["dense"])[None, None]
    prompts["mask_input"] = F.interpolate(dense, size=decoder.mask_input_size, mode="bilinear",
                                           align_corners=False)
    return prompts


def plane_logits(model, features, prepared, head, z, device):
    region = prepared["full_region"]
    r_head = region[head, :, :, z]
    prompt = build_prompt(r_head, model.decoder)
    zero = np.zeros_like(r_head)
    context = assemble_context(zero, head, z, region, prepared["prior_region"],
                               prepared["probability"], prepared["labels"], prepared["mri"],
                               prepared["availability"], enable_sam=False)
    rs0_context = torch.from_numpy(context[None]).to(device)
    base_logit = torch.from_numpy(logit(r_head)).to(device)
    with torch.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
        sam_logit_plane = model.sam_logit(features, prompt, r_head.shape)
        # Keep the SAM logit in the graph for RS. RS0 has no path to the decoder.
        rs_context = torch.cat((sam_logit_plane[None, None], rs0_context[:, 1:]), dim=1)
        rs = base_logit + model.adapter_rs(rs_context)[0, 0]
        rs0 = base_logit + model.adapter_rs0(rs0_context)[0, 0]
    return rs.float(), rs0.float(), sam_logit_plane.float()


def region_volume(entry, r3d_model, device, patch, step, mirror):
    """Run the R3D model over one cached window to get its region score volume."""
    image = np.asarray(D.load_window(entry, "image"), np.float32)
    prob = np.asarray(D.load_window(entry, "prob"), np.float32)
    base = np.asarray(D.load_window(entry, "base"), np.int64)
    features = D.assemble_input(image, prob, base, entry["availability"])
    prior = D.prior_logits(prob)
    with torch.inference_mode():
        return sliding_window(r3d_model, features, prior, patch, step, device, mirror=mirror)


def prepare_pair(pair, entry, region_win, store, k):
    """Native arrays, selected planes, and cached SAM features for one (case, combination)."""
    labels, reference = load_mask(pair.mask)
    probability = load_probability(pair, labels.shape)
    prior_region = D.nested_projection_region(probability)
    availability = D.availability(pair.code)
    volume = read_mri(pair.modalities, availability, reference)
    mri = D.zscore_mri(volume, availability)
    box = entry["box"]
    full_region = native_region(box, region_win, prior_region)
    roi_full = D.region_of_interest(labels, probability[0])
    roi_win = roi_full[tuple(slice(a, b) for a, b in box)]
    planes = select_planes(region_win.astype(np.float32),
                           D.nested_projection_region(D.load_window(entry, "prob")), roi_win, k)
    ranges = modality_ranges(volume)
    offset = box[2][0]
    samples = [(head, zw + offset, region_channel(head, pair.code))
               for zw in planes for head in range(len(REGIONS))]
    features = {(modality, z): store.get(pair.case_id, modality, z, pair.modalities[MODALITIES[modality]],
                                       volume[modality], ranges[modality])
                for modality, z in sorted({(modality, z) for _, z, modality in samples})}
    return {"probability": probability, "prior_region": prior_region, "labels": labels,
            "mri": mri, "full_region": full_region, "roi_full": roi_full,
            "availability": availability, "reference": reference, "region_window": region_win,
            "samples": samples, "features": features}


def plane_loss(s_logit, target, roi, base):
    """ROI-weighted BCE and spatial SoftDice for either adapter."""
    error = roi & (target.bool() != base)
    weight = torch.zeros_like(target)
    weight[roi] = 1.0
    weight[error] = 3.0
    bce = F.binary_cross_entropy_with_logits(s_logit, target, reduction="none")
    bce = (bce * weight).sum() / weight.sum().clamp_min(1.0)
    prob = torch.sigmoid(s_logit)
    inter = (prob * target * roi).sum()
    dice = 1.0 - (2 * inter + 1e-5) / ((prob * roi).sum() + (target * roi).sum() + 1e-5)
    return bce + 0.5 * dice


def sampled_features(prepared):
    """Decode each archived (modality, plane) once across the region heads."""
    previous_z = None
    current = {}
    for head, z, modality in prepared["samples"]:
        if z != previous_z:
            current.clear()
            previous_z = z
        if modality not in current:
            current[modality] = read_features(prepared["features"][modality, z], verify=False)
        yield head, z, current[modality]


def stage_device(args):
    device = torch.device("cpu" if args.cpu else args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
        free, total = torch.cuda.mem_get_info(device)
        print(f"{device}: {torch.cuda.get_device_name(device)}, "
              f"free {free / 2**30:.2f}/{total / 2**30:.2f} GiB", flush=True)
        torch.cuda.reset_peak_memory_stats(device)
    return device


def resources(device):
    gpu = device.type == "cuda"
    return {"device": str(device),
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if gpu else 0.,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30 if gpu else 0.}


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def packet_entries(packet, pairs):
    entries = {entry["code"]: entry for entry in packet["pairs"]}
    for pair in pairs:
        entry = entries.get(pair.code)
        if entry is None or entry["baseline"] != pair.mask or entry["probability"] != pair.probability:
            raise ValueError(f"{pair.case_id}: window cache disagrees with mask {pair.code:02d} export")
    return entries


def train(args):
    root = args.output.resolve()
    with exclusive(root / "sam_training" / "train.lock"):
        run_training(args, root)


def run_training(args, root):
    device = stage_device(args)
    completed = read_json(root / "training3d" / "completed.json")
    prepare = read_json(root / "prepare.json")
    window_binding = D.packet_binding("train", prepare["prepare_sha256"])
    codes = tuple(args.codes or range(1, 16))
    cases = catalog(args.project, "train", per_case=args.per_case, codes=codes, limit_cases=args.limit_cases)
    if next(iter(cases.values()))[0].baseline_model != completed["baseline_model"]:
        raise ValueError("SAM arm training and R3D use different baseline checkpoints")
    truth = {r["case_id"]: r["gt"] for r in split_manifest(args.project, "train", truth=True)}
    encoder = encoder_contract(args.source or SAM_SOURCE, args.checkpoint or SAM_CHECKPOINT)
    rng = np.random.default_rng(args.seed)
    schedule = [str(case_id) for _ in range(args.epochs) for case_id in rng.permutation(sorted(cases))]
    binding = {"schema": SCHEMA, "implementation": file_identity(Path(__file__))["sha256"],
               "r3d_checkpoint": completed["checkpoint"], "encoder": encoder, "window": window_binding,
               "cases": {case_id: file_identity(D.packet_path(root, "train", case_id)) for case_id in cases},
               "truth": {case_id: truth[case_id] for case_id in cases}, "codes": list(codes),
               "epochs": args.epochs, "k": args.k, "patch": args.patch, "step": args.step,
               "mirror": not args.no_mirror, "seed": args.seed, "cuda_amp": device.type == "cuda",
               "lora_rank": args.lora_rank, "lora_lr": args.lora_lr, "adapter_lr": args.adapter_lr}
    output = root / "sam_training"
    done = output / "completed.json"
    if done.exists():
        previous = read_json(done)
        if previous.get("binding") != binding:
            raise ValueError(f"{done}: SAM arm was trained with another configuration")
        check_file(previous["checkpoint"])
        print(f"SAM arm already completed: {previous['steps']} plane-steps", flush=True)
        return

    torch.manual_seed(args.seed)
    r3d_model, _ = restore_r3d(completed["checkpoint"], device)
    store = FeatureStore(root, "train", encoder, device, reuse=feature_reuse(args))
    last = output / "checkpoint_last.pth"
    state = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
    if state is not None and state.get("binding") != binding:
        raise ValueError(f"{last}: SAM arm checkpoint uses another configuration")
    model = make_arm(encoder, args.lora_rank, device, state)
    decoder_params = [p for p in model.decoder.parameters() if p.requires_grad]
    params = [{"params": decoder_params, "lr": args.lora_lr},
              {"params": list(model.adapter_rs.parameters()) + list(model.adapter_rs0.parameters()),
               "lr": args.adapter_lr}]
    optimizer = torch.optim.AdamW(params, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    cursor = step = 0
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        cursor, step = state["cursor"], state["steps"]
        del state
    model.train()
    for index, case_id in enumerate(schedule[cursor:], cursor + 1):
        packet = D.read_packet(D.packet_path(root, "train", case_id), window_binding)
        entries = packet_entries(packet, cases[case_id])
        gt, gt_ref = load_mask(truth[case_id])
        for pair in cases[case_id]:
            entry = entries[pair.code]
            region = region_volume(entry, r3d_model, device, args.patch, args.step, not args.no_mirror)
            prepared = prepare_pair(pair, entry, region, store, args.k)
            same_grid(prepared["reference"], gt_ref)
            step = train_pair(model, optimizer, scaler, prepared, gt, device, step, args.log_every)
            del prepared
        atomic_save({**arm_state(model, binding), "cursor": index, "steps": step,
                     "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict()}, last)
        print(f"SAM train {index}/{len(schedule)} {case_id}: {step} plane-steps; {store.counts}", flush=True)
    if not step:
        raise ValueError("No trainable SAM planes were selected")
    target = output / "sam_arm.pth"
    atomic_save(arm_state(model, binding), target)
    peak = resources(device)
    write_json(done, {"checkpoint": file_identity(target), "r3d_checkpoint": completed["checkpoint"],
                      "binding": binding, "k": args.k, "steps": step, "resources": peak})
    print(f"SAM arm trained {step} plane-steps; features {store.counts}; {peak}; {target}", flush=True)


def arm_state(model, binding):
    return {"schema": SCHEMA, "configuration": model.configuration(), "binding": binding,
            "state_dict": {key: value.cpu() for key, value in model.state_dict().items()}}


def train_pair(model, optimizer, scaler, prepared, gt, device, step, log_every):
    base, roi = prepared["labels"], prepared["roi_full"]
    for head, z, features in sampled_features(prepared):
        optimizer.zero_grad(set_to_none=True)
        s_rs, s_rs0, sam_logit = plane_logits(model, features, prepared, head, z, device)
        target = torch.as_tensor(gt[:, :, z] > head, device=device, dtype=torch.float32)
        base_region = torch.as_tensor(base[:, :, z] > head, device=device)
        roi_plane = torch.as_tensor(roi[:, :, z], device=device)
        sam, _ = sam_supervised_loss(sam_logit[None, None], target[None, None], source=model.source)
        loss = plane_loss(s_rs, target, roi_plane, base_region) + 0.2 * sam
        loss = loss + plane_loss(s_rs0, target, roi_plane, base_region)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"SAM arm loss is not finite at plane-step {step + 1}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        if step % log_every == 0:
            print(f"sam step {step} loss={loss.item():.4f}", flush=True)
    return step


def make_arm(encoder, lora_rank, device, state=None):
    source = encoder["sam_source"]
    if state is None:
        return SAMArm(source, encoder["sam_checkpoint"]["path"], lora_rank, device)
    config = state["configuration"]
    if (state["schema"] != SCHEMA or config["source"] != source
            or config["decoder"]["mode"] != "qv_lora" or config["decoder"]["lora_rank"] != lora_rank):
        raise ValueError("SAM arm checkpoint configuration mismatch")
    model = SAMArm(source, None, lora_rank, device, configuration=config["decoder"])
    model.load_state_dict(state["state_dict"], strict=True)
    return model


def score(args):
    device = stage_device(args)
    root = args.output.resolve()
    sam_completed = read_json(root / "sam_training" / "completed.json")
    r3d_completed = read_json(root / "training3d" / "completed.json")
    sam_checkpoint = sam_completed["checkpoint"]
    r3d_checkpoint = r3d_completed["checkpoint"]
    training = sam_completed["binding"]
    if sam_completed["r3d_checkpoint"] != r3d_checkpoint:
        raise ValueError("SAM arm trained against a different R3D checkpoint")
    trained_encoder = training["encoder"]
    encoder = encoder_contract(args.source or trained_encoder["sam_source"],
                               args.checkpoint or trained_encoder["sam_checkpoint"]["path"])
    if encoder != trained_encoder:
        raise ValueError("SAM encoder provenance differs from SAM arm training")
    check_file(sam_checkpoint)
    store = FeatureStore(root, args.split, encoder, device, reuse=feature_reuse(args))
    prepare = read_json(root / "prepare.json")
    window_binding = D.packet_binding(args.split, prepare["prepare_sha256"])
    geometry = {"patch": args.patch, "step": args.step, "mirror": not args.no_mirror, "gt_used": False}
    if any(training[key] != geometry[key] for key in ("patch", "step", "mirror")):
        raise ValueError("SAM scoring requires the R3D window settings used for training the arm")
    codes = tuple(args.codes or range(1, 16))
    cases = catalog(args.project, args.split, codes=codes, limit_cases=args.limit_cases)
    if next(iter(cases.values()))[0].baseline_model != r3d_completed["baseline_model"]:
        raise ValueError("SAM scoring and R3D training use different baseline checkpoints")
    method = {"sam_checkpoint": sam_checkpoint, "r3d_checkpoint": r3d_checkpoint, "k": args.k,
              "implementation": file_identity(Path(__file__))["sha256"], **geometry}
    model = None
    ids = sorted(cases)[args.shard::args.shards]
    for index, case_id in enumerate(ids, 1):
        packet_path = D.packet_path(root, args.split, case_id)
        packet = D.read_packet(packet_path, window_binding)
        entries = packet_entries(packet, cases[case_id])
        r3d_path = root / "r3d_scores" / args.split / f"{case_id}.json"
        r3d_receipt = read_json(r3d_path)
        expected = {"checkpoint": r3d_checkpoint, "window_packet": file_identity(packet_path), **geometry}
        if any(r3d_receipt["binding"].get(key) != value for key, value in expected.items()):
            raise ValueError(f"{r3d_path}: R3D scores belong to a different method")
        r3d_entries = packet_entries(r3d_receipt, cases[case_id])
        output = root / "sam_scores" / args.split / f"{case_id}.json"
        binding = {**method, "r3d_scores": file_identity(r3d_path),
                   "codes": sorted(pair.code for pair in cases[case_id])}
        with exclusive(output.with_suffix(".lock")):
            if output.exists():
                previous = read_json(output)
                if previous["binding"] != binding or sorted(e["code"] for e in previous["pairs"]) != binding["codes"]:
                    raise ValueError(f"{output}: SAM scores belong to a different method")
                for entry in previous["pairs"]:
                    check_file(entry["scores"])
                continue
            if model is None:
                state = torch.load(relocate_path(sam_checkpoint["path"]), map_location="cpu", weights_only=True)
                if state["binding"] != training:
                    raise ValueError("SAM completion receipt and checkpoint disagree")
                model = make_arm(encoder, training["lora_rank"], device, state).eval().requires_grad_(False)
                del state
            pairs = [score_output(pair, entries[pair.code], r3d_entries[pair.code],
                                  model, store, args.k, device, output)
                     for pair in cases[case_id]]
            write_json(output, {"binding": binding, "pairs": pairs})
        print(f"{args.split} sam score {index}/{len(ids)} {case_id} features {store.counts}", flush=True)
    print(f"{args.split} SAM score shard {args.shard}: {resources(device)}", flush=True)


def score_output(pair, entry, r3d, model, store, k, device, output):
    if entry["box"] != r3d["box"] or entry["shape"] != r3d["shape"]:
        raise ValueError(f"{pair.case_id}: R3D score and window geometry differ")
    check_file(r3d["scores"])
    with np.load(relocate_path(r3d["scores"]["path"]), allow_pickle=False) as archive:
        region = archive["region"]
    if region.shape != (3, *entry["shape"]) or not np.isfinite(region).all():
        raise ValueError(f"{pair.case_id}: invalid cached R3D scores")
    prepared = prepare_pair(pair, entry, region, store, k)
    rs, rs0, covered = score_pair(model, prepared, entry, device)
    path = output.parent / pair.case_id / f"mask_{pair.code:02d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez(handle, rs=rs, rs0=rs0, covered=covered)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"code": pair.code, "baseline": pair.mask, "probability": pair.probability,
            "box": entry["box"], "scores": file_identity(path)}


def score_pair(model, prepared, entry, device):
    region_win = prepared["region_window"]
    rs, rs0 = region_win.copy(), region_win.copy()
    covered = np.zeros_like(region_win, np.uint8)
    box = entry["box"]
    offset = box[2][0]
    sel = (slice(*box[0]), slice(*box[1]))
    with torch.inference_mode():
        for head, z, features in sampled_features(prepared):
            rs_logit, rs0_logit, _ = plane_logits(model, features, prepared, head, z, device)
            zw = z - offset
            rs[head, :, :, zw] = rs_logit[sel].sigmoid().cpu().numpy()
            rs0[head, :, :, zw] = rs0_logit[sel].sigmoid().cpu().numpy()
            covered[head, :, :, zw] = 1
    return rs, rs0, covered


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "score"))
    p.add_argument("--project", type=Path, default=D.PROJECT)
    p.add_argument("--output", type=Path, default=D.DEFAULT_OUTPUT)
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--codes", type=int, nargs="+", default=[])
    p.add_argument("--source", help="SAM3 checkout; score defaults to the trained encoder")
    p.add_argument("--checkpoint", help="Base SAM3 weights; score defaults to the trained encoder")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-lr", type=float, default=1e-4)
    p.add_argument("--adapter-lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--k", type=int, help="Number of axial planes per combination (train: 6, score: 10)")
    p.add_argument("--patch", type=int, default=128)
    p.add_argument("--step", type=int, default=64)
    p.add_argument("--per-case", type=int, default=6)
    p.add_argument("--limit-cases", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261125)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--v1-features", type=Path, help="V1 cache root, defaults to the cache under --project")
    p.add_argument("--no-v1-reuse", action="store_true")
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.k is None:
        args.k = 6 if args.stage == "train" else 10
    if (args.k < 1 or args.patch < 32 or args.patch % 16 or not 1 <= args.step <= args.patch
            or args.epochs < 1 or args.lora_rank < 1 or args.log_every < 1):
        p.error("Invalid slice budget, patch geometry, epochs, LoRA rank, or log interval")
    if not 0 <= args.shard < args.shards or (args.stage == "train" and args.shards != 1):
        p.error("SAM training uses one process; score may use valid patient shards")
    if args.stage == "train":
        train(args)
    else:
        score(args)


def feature_cache_path(output, case_id, modality, z, sha):
    name = f"m{modality}_z{z:03d}_{sha[:16]}"
    return (Path(output) / "sam_features" / case_id / f"{name}.npz",
            Path(output) / "sam_features" / case_id / f"{name}.json")


def feature_reuse(args):
    return None if args.no_v1_reuse else args.v1_features or args.project / V1_FEATURES


class FeatureStore:
    """SAM3 image features keyed by (case, modality, z, source sha).

    Lookup order: v2 cache, then the v1 cache (same encoder contract required),
    then a lazy encode. Only the remainder not found in v1 is ever encoded.
    """

    def __init__(self, output, split, encoder, device, reuse=None):
        self.output, self.split, self.device = output, split, device
        self.source, self.checkpoint = encoder["sam_source"], encoder["sam_checkpoint"]["path"]
        self.encoder_sha = object_digest(encoder)
        self.encoder = None
        self.counts = {"v2": 0, "v1": 0, "encoded": 0}
        self.reuse = None
        if reuse:
            contract = Path(reuse) / "encoder.json"
            if contract.exists():
                if read_json(contract) == encoder:
                    self.reuse = Path(reuse) / "features" / split
                else:
                    print(f"v1 feature cache {reuse} uses another encoder; not reused", flush=True)

    def _v1(self, case_id, modality, z, identity):
        if self.reuse is None:
            return None
        name = f"m{modality}_z{z:03d}_{identity['sha256'][:16]}.json"
        receipt = self.reuse / case_id / name
        if not receipt.exists():
            return None
        value = read_json(receipt)
        if value["input"]["sha256"] != identity["sha256"]:
            raise ValueError(f"{receipt}: input MRI hash differs")
        return self.checked_feature(value["file"], receipt.with_suffix(".npz"))

    @staticmethod
    def checked_feature(identity, path):
        # Receipts can outlive a directory move. Check the sibling under the
        # selected cache and preserve the original expected content hash.
        if Path(identity["path"]).name != path.name:
            raise ValueError(f"{path}: cache receipt refers to another feature")
        local = {**identity, "path": str(path.resolve())}
        check_file(local)
        return local

    def get(self, case_id, modality, z, identity, volume, ranges):
        npz, receipt = feature_cache_path(self.output, case_id, modality, z, identity["sha256"])
        if receipt.exists():
            value = read_json(receipt)
            if value.get("encoder_sha256") != self.encoder_sha or value["input"]["sha256"] != identity["sha256"]:
                raise ValueError(f"{receipt}: feature cache encoder or input differs")
            local = self.checked_feature(value["file"], npz)
            self.counts["v2"] += 1
            return local
        reused = self._v1(case_id, modality, z, identity)
        if reused is not None:
            self.counts["v1"] += 1
            return reused
        if self.encoder is None:
            if self.device.type != "cuda":
                raise RuntimeError("A CUDA device is required to encode uncached SAM3 features")
            self.encoder = FrozenSamDomainEncoder(self.source, self.checkpoint, str(self.device))
        features = self.encoder.encode(slice_rgb(volume[None], 0, z, [ranges]))
        npz.parent.mkdir(parents=True, exist_ok=True)
        file = save_features(npz, features)
        write_json(receipt, {"encoder_sha256": self.encoder_sha, "input": identity, "file": file})
        self.counts["encoded"] += 1
        return file


if __name__ == "__main__":
    main()
