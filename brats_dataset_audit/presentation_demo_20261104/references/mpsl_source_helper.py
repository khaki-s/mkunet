#!/usr/bin/env python3
"""Audit a cloned MPSL repository and apply explicitly requested compatibility changes.

Default is read-only. Patches preserve .before_demo_20261104 backups and a manifest.
No model inference, training, or network download is performed here.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()

def audit(repo):
    paths = {
        "train": repo / "train.py",
        "text": repo / "models/sam/modeling/text_encoder.py",
        "backbone": repo / "function.py",
        "psm": repo / "function_psm.py",
        "settings": repo / "conf/global_settings.py",
    }
    src = {k: p.read_text() for k, p in paths.items()}
    return {
        "repo": str(repo),
        "source_sha256": {str(paths[k].relative_to(repo)): sha(v) for k, v in src.items()},
        "epoch_uses_settings_not_cli": "range(settings.EPOCH)" in src["train"],
        "clip_random_constructor": "CLIPTextModel(config)" in src["text"],
        "clip_pretrained_constructor": "CLIPTextModel.from_pretrained(" in src["text"],
        "image_encoder_frozen_in_stage1": "value.requires_grad = False" in src["backbone"],
        "eval_random_clicks": "random_click=True" in src["psm"],
        "boxes_none": "boxes=None" in src["psm"],
        "scheduler_stepped": "scheduler.step()" in src["train"],
        "note": "Static audit only; no weight loading or performance verification.",
    }

def replacements(repo, fix_epochs, pretrained_clip):
    updates = {}
    if fix_epochs:
        p = repo / "train.py"
        s = p.read_text()
        if "range(settings.EPOCH)" not in s:
            raise ValueError("Expected upstream epoch loop absent; refusing an unreviewed patch.")
        # Both main loop and final-epoch validation must use the same epoch count.
        updates[p] = s.replace("range(settings.EPOCH)", "range(args.epoch)").replace(
            "epoch == settings.EPOCH - 1", "epoch == args.epoch - 1")
    if pretrained_clip:
        p = repo / "models/sam/modeling/text_encoder.py"
        s = p.read_text()
        old = "self.clip_text_model = CLIPTextModel(config)"
        if old not in s:
            raise ValueError("Expected upstream CLIP constructor absent; refusing an unreviewed patch.")
        updates[p] = s.replace(
            old,
            "self.clip_text_model = CLIPTextModel.from_pretrained(clip_ckpt, local_files_only=True)",
        )
    # Verify all edits before writing any file.
    for path, src in updates.items():
        ast.parse(src, filename=str(path))
        backup = path.with_name(path.name + ".before_demo_20261104")
        if backup.exists():
            raise FileExistsError(f"Backup exists; do not overwrite prior adaptation: {backup}")
    changes = []
    for path, src in updates.items():
        old = path.read_text()
        backup = path.with_name(path.name + ".before_demo_20261104")
        backup.write_text(old)
        path.write_text(src)
        changes.append({"path": str(path), "before_sha256": sha(old), "after_sha256": sha(src),
                        "backup": str(backup)})
    if changes:
        manifest = repo / "demo_adaptation_20261104.json"
        if manifest.exists():
            history = json.loads(manifest.read_text())
            if not isinstance(history, list):
                raise ValueError("Unexpected existing manifest")
        else:
            history = []
        history.append({"changes": changes, "meaning": "Explicit adaptation, not unchanged reproduction",
                        "cli_epoch_fixed": fix_epochs, "pretrained_clip_loaded": pretrained_clip})
        manifest.write_text(json.dumps(history, indent=2))
    return changes

def extract_decoder(checkpoint, output):
    import torch
    if output.exists():
        raise FileExistsError(output)
    sd = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    decoder = {k.removeprefix("mask_decoder."): v for k, v in sd.items()
               if k.startswith("mask_decoder.")}
    if not decoder or not all(torch.is_tensor(v) for v in decoder.values()):
        raise ValueError("No official SAM mask_decoder tensor keys found.")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(decoder, output)
    return {"source": str(checkpoint), "output": str(output), "tensors": len(decoder),
            "meaning": "Original SAM decoder initialization, not a trained MPSL/HQ/TPP checkpoint"}

def preflight_weights(repo, sam, clip):
    import torch
    from transformers import AutoTokenizer, CLIPTextModel
    sam = sam.resolve()
    clip = clip.resolve()
    if not sam.is_file():
        raise FileNotFoundError(sam)
    model = CLIPTextModel.from_pretrained(str(clip), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(clip), local_files_only=True)
    model.eval()
    with torch.inference_mode():
        tokens = tokenizer(["Extend.", "Remove."], padding=True, return_tensors="pt")
        embedding = model(**tokens).pooler_output
    if tuple(embedding.shape) != (2, 512):
        raise ValueError(f"MPSL projection needs 512-d CLIP; got {tuple(embedding.shape)}")
    return {"sam_path": str(sam), "sam_bytes": sam.stat().st_size,
            "clip_pooler_shape": list(embedding.shape), "clip_finite": bool(torch.isfinite(embedding).all()),
            "cuda_available": torch.cuda.is_available(),
            "trained_mpsl_verified": False,
            "note": "SAM file existence only; decoder extraction checks checkpoint keys separately."}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--fix-cli-epochs", action="store_true")
    p.add_argument("--use-pretrained-clip", action="store_true",
                   help="Change from random frozen CLIP to locally downloaded pretrained CLIP; method adaptation.")
    p.add_argument("--sam-checkpoint", type=Path)
    p.add_argument("--decoder-output", type=Path)
    p.add_argument("--clip-dir", type=Path)
    p.add_argument("--preflight-weights", action="store_true")
    args = p.parse_args()
    repo = args.repo.resolve()
    result = {"before": audit(repo)}
    if args.fix_cli_epochs or args.use_pretrained_clip:
        result["patches"] = replacements(repo, args.fix_cli_epochs, args.use_pretrained_clip)
        result["after"] = audit(repo)
    if args.decoder_output:
        if not args.sam_checkpoint:
            p.error("--decoder-output needs --sam-checkpoint")
        result["decoder"] = extract_decoder(args.sam_checkpoint, args.decoder_output)
    if args.preflight_weights:
        if not args.sam_checkpoint or not args.clip_dir:
            p.error("--preflight-weights needs --sam-checkpoint and --clip-dir")
        result["weights"] = preflight_weights(repo, args.sam_checkpoint, args.clip_dir)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()

