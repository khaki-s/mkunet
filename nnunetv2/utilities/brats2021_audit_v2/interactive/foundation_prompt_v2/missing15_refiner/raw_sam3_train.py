"""Train SAM3 mask-decoder Q/V LoRA without the R3D fusion objective."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from ..common import file_identity, read_json, write_json
from ..sam_domain_data import read_features, save_features
from ..sam_domain_model import (FrozenSamDomainEncoder, SAM_CHECKPOINT, SAM_SOURCE,
                                build_domain_decoder, sam_supervised_loss)
from .cache_features import encoder_contract
from .dataset import PROJECT
from .raw_sam3_data import load_rgb, load_sample
from .residual3d.model3d import atomic_save
from .residual3d.sam_branch import FeatureStore, V1_FEATURES, exclusive, feature_cache_path

SCHEMA = "brats_raw_sam3_lora_v1"
OLD_OUTPUT = PROJECT / "sam_protocol/refiner/residual3d_v2_3gpu_20261128"


class CachedSliceFeatures:
    """Reuse the exact frozen encoder and cache misses under the new run root."""

    def __init__(self, output, old_output, project, device, split="validation", *, encoder=None):
        self.output, self.old_output = Path(output), Path(old_output)
        self.device = torch.device(device)
        if encoder is None:
            encoder = encoder_contract(SAM_SOURCE, SAM_CHECKPOINT)
        self.old = FeatureStore(old_output, split, encoder, device, reuse=Path(project) / V1_FEATURES)
        self.encoder = None
        self.hits = self.created = 0

    def get(self, row, rgb=None):
        key = (row["case_id"], row["modality"], row["z"])
        mri = row["mri"]
        archive, receipt = feature_cache_path(self.old_output, *key, mri["sha256"])
        if receipt.exists():
            value = read_json(receipt)
            if value["encoder_sha256"] == self.old.encoder_sha and value["input"]["sha256"] == mri["sha256"]:
                self.hits += 1
                return read_features(FeatureStore.checked_feature(value["file"], archive), verify=False)
        prior = self.old._v1(*key, mri)
        if prior is not None:
            self.hits += 1
            return read_features(prior, verify=False)
        archive, receipt = feature_cache_path(self.output, *key, mri["sha256"])
        # Share features across A/B, ranks, and prompt types. The lock guards
        # only a missing key, so independent encodes can run in parallel.
        with exclusive(receipt.with_suffix(".lock")):
            if receipt.exists():
                value = read_json(receipt)
                if value["encoder_sha256"] != self.old.encoder_sha or value["input"]["sha256"] != mri["sha256"]:
                    raise ValueError(f"Feature provenance differs: {receipt}")
                self.hits += 1
                return read_features(FeatureStore.checked_feature(value["file"], archive), verify=False)
            if self.encoder is None:
                if self.device.type != "cuda":
                    raise RuntimeError(f"Feature {key} is uncached. Use CUDA to encode it.")
                self.encoder = FrozenSamDomainEncoder(SAM_SOURCE, SAM_CHECKPOINT, str(self.device))
            features = self.encoder.encode(load_rgb(row) if rgb is None else rgb)
            write_json(receipt, {"encoder_sha256": self.old.encoder_sha, "input": mri,
                                 "file": save_features(archive, features)})
            self.created += 1
            return features


def load_trained_decoder(checkpoint_path_or_None, device):
    if checkpoint_path_or_None is None:
        decoder = build_domain_decoder(source=SAM_SOURCE, checkpoint=SAM_CHECKPOINT,
                                       mode="decoder", device=device)
    else:
        state = torch.load(checkpoint_path_or_None, weights_only=True, map_location="cpu")
        if state["schema"] != SCHEMA:
            raise ValueError("Expected an independent SAM3 LoRA checkpoint")
        decoder = build_domain_decoder(configuration=state["configuration"], device=device)
        decoder.load_state_dict(state["state_dict"], strict=True)
    return decoder.eval().requires_grad_(False)


def balanced_bce_dice(logits, target):
    fg = target.bool()
    per_pixel = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    # Each present class gets equal weight. Empty hard negatives still give
    # background supervision; an empty foreground contributes no Dice term.
    counts = torch.stack((fg.sum(), (~fg).sum()))
    terms = torch.stack(((per_pixel * fg).sum(), (per_pixel * ~fg).sum()))
    bce = (terms / counts.clamp_min(1)).sum() / (counts > 0).sum()
    prob = logits.float().sigmoid()
    dice = (1 - (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)) * fg.any()
    return bce + dice, {"dice": dice.detach(), "bce": bce.detach()}


def local_refine_loss(logits, target, coarse_mask, support):
    """Supervise both corrections and preservation inside the prompt support."""
    fg = target.bool()
    errors = coarse_mask != fg
    weights = support.float() * (1 + 2 * errors.float())
    per_pixel = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    bce = (per_pixel * weights).sum() / weights.sum().clamp_min(1)
    local_target = target * support
    probability = logits.float().sigmoid() * support
    dice = (1 - (2 * (probability * local_target).sum() + 1)
            / (probability.sum() + local_target.sum() + 1)) * local_target.any()
    return bce + dice, {"dice": dice.detach(), "bce": bce.detach()}


def schedule_epoch(size, seed, epoch, world, rank):
    order = np.random.default_rng(seed + epoch).permutation(size)
    padded = math.ceil(size / world) * world
    return np.resize(order, padded)[rank::world]


def train(args):
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    local = int(os.getenv("LOCAL_RANK", "0"))
    device = torch.device(args.device if world == 1 else f"cuda:{local}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    if world > 1:
        dist.init_process_group("nccl")
    try:
        run(args, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


def run(args, device, rank, world):
    data = read_json(args.schedule)
    rows = data["rows"] if isinstance(data, dict) else data
    if not rows or any("gt" not in row for row in rows):
        raise ValueError("Training requires the labeled train320 schedule")
    patients = sorted({row["case_id"] for row in rows})
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    encoder = encoder_contract(SAM_SOURCE, SAM_CHECKPOINT)
    setup = {"schedule": file_identity(args.schedule), "model": encoder["sam_checkpoint"], "loss": args.loss,
             "lr": args.lr, "seed": args.seed, "world": world, "epochs": args.epochs,
             "steps": args.steps, "device_type": device.type}
    decoder = build_domain_decoder(source=SAM_SOURCE, checkpoint=SAM_CHECKPOINT, mode="qv_lora",
                                   lora_rank=8, freeze_dense=True, device=device)
    trainable = [parameter for parameter in decoder.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda",
                                  init_scale=1024 if world > 1 else 65536)
    last = args.output / "checkpoint_last.pth"
    start = 0
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["setup"] != setup:
            raise ValueError(f"Training settings changed for {last}; choose another run directory")
        decoder.load_state_dict(state["state_dict"], strict=True)
        start = state["step"]
        if start:
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
        del state
    # DDP calls forward(), so wrap the existing cached-tensor forward method.
    class Model(torch.nn.Module):
        def __init__(self, raw):
            super().__init__()
            self.raw = raw

        def forward(self, features, prompts, shape):
            return self.raw.forward_cached(features, prompts, shape)

    model = Model(decoder).train()
    if world > 1:
        model = DistributedDataParallel(model, device_ids=[device.index])
    print(f"rank={rank}/{world} device={device} patients={len(patients)} samples={len(rows)} "
          f"LoRA parameters={sum(p.numel() for p in trainable)} resume_step={start}", flush=True)
    store = CachedSliceFeatures(args.features, args.old_output, args.project, device, split="train", encoder=encoder)
    steps_per_epoch = math.ceil(len(rows) / world)
    total = min(args.steps or args.epochs * steps_per_epoch, args.epochs * steps_per_epoch)
    snapshots = set(args.snapshots)

    def save(step):
        if rank != 0:
            return
        state = {"schema": SCHEMA, "configuration": decoder.configuration(), "setup": setup,
                 "state_dict": decoder.state_dict(), "step": step, "patients": patients,
                 "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict()}
        atomic_save(state, last)
        if step in snapshots or step == total:
            atomic_save({k: v for k, v in state.items() if k not in ("optimizer", "scaler")},
                        args.output / f"step_{step:05d}.pth")

    if not start and 0 in snapshots:
        save(0)
    for step in range(start + 1, total + 1):
        epoch, index = divmod(step - 1, steps_per_epoch)
        if index == 0 or step == start + 1:
            order = schedule_epoch(len(rows), args.seed, epoch, world, rank)
        row = rows[order[index]]
        local_refine = args.loss == "local_refine"
        sample = load_sample(row, include_rgb=False,
                             noisy_prompt_seed=args.seed + epoch if local_refine else None)
        features = store.get(row)
        prompts = {"box": sample["box"], "mask_input": None}
        if local_refine:
            coarse = sample["noisy_prompt"]
            dense = torch.as_tensor(coarse["dense"], device=device)[None, None]
            prompts = {key: coarse[key] for key in ("box", "points", "point_labels")}
            prompts["mask_input"] = F.interpolate(dense, size=decoder.mask_input_size,
                                                   mode="bilinear", align_corners=False)
            support = torch.as_tensor(coarse["support_roi"], device=device)[None, None]
            coarse_mask = torch.as_tensor(coarse["mask"], device=device)[None, None]
        target = torch.as_tensor(sample["target"], dtype=torch.float32, device=device)[None, None]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(features, prompts, sample["original_size"])
        if local_refine:
            loss, parts = local_refine_loss(logits, target, coarse_mask, support)
        elif args.loss == "balanced":
            loss, parts = balanced_bce_dice(logits, target)
        else:
            loss, parts = sam_supervised_loss(logits, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite SAM3 loss at step {step}, rank {rank}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if step == start + 1 or step % args.log_every == 0 or step == total:
            details = " ".join(f"{k}={v.item():.5f}" for k, v in parts.items())
            if local_refine:
                details += (f" prompt={coarse['corruption']}"
                            f" coarse_fp={((coarse_mask & ~target.bool()) & support).sum().item()}"
                            f" coarse_fn={((~coarse_mask & target.bool()) & support).sum().item()}"
                            f" gt_outside={((~support) & target.bool()).sum().item()}")
            print(f"rank={rank} step={step}/{total} case={row['case_id']} head={row['head']} "
                  f"z={row['z']} loss={loss.item():.5f} {details} fg={target.mean().item():.5f} "
                  f"pred={float((logits > 0).float().mean()):.5f} grad={norm.item():.5f} "
                  f"amp_skipped={scaler.get_scale() < scale_before} "
                  f"peak_gib={torch.cuda.max_memory_allocated(device) / 2**30 if device.type == 'cuda' else 0:.2f} "
                  f"features_reused={store.hits} features_encoded={store.created}", flush=True)
        if step in snapshots or step % args.save_every == 0 or step == total:
            save(step)
    if world > 1:
        dist.barrier()
    print(f"rank={rank} completed {total}/{total} updates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--old-output", type=Path, default=OLD_OUTPUT)
    for name in ("schedule", "output", "features"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--loss", choices=("focal", "balanced", "local_refine"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--snapshots", type=int, nargs="*", default=(0, 100, 250, 500, 1000))
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=10)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
