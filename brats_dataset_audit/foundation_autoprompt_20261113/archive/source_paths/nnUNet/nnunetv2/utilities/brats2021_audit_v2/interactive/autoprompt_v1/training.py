"""Supervised training updates the prompt policy only, never the corrector."""
from __future__ import annotations

from pathlib import Path
import math
import random
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..evaluation_manifest import file_identity, object_digest, read_json, write_json
from .data import TeacherDataset
from .policy import PromptPolicy3D


def balanced_bce(logits, target):
    raw = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    foreground = target > .05
    # Separate means retain supervision for sparse lesion errors without
    # letting millions of correct background voxels dominate the objective.
    positive = raw[foreground].mean() if foreground.any() else raw.sum() * 0
    negative = raw[~foreground].mean() if (~foreground).any() else raw.sum() * 0
    return positive + negative


def supervised_loss(output, batch):
    err = balanced_bce(output['error'], batch['errors'])
    p = torch.sigmoid(output['error'])
    axes = (2, 3, 4)
    dice = 1 - ((2 * (p * batch['errors']).sum(axes) + 1) /
                (p.sum(axes) + batch['errors'].sum(axes) + 1)).mean()
    point = balanced_bce(output['point'], batch['point'])
    box = output['box'].sum() * 0
    indices = torch.nonzero(batch['has_box']).flatten()
    if len(indices):
        predicted = []
        for index in indices:
            action = int(batch['action'][index])
            coord = tuple(int(v) for v in batch['anchor'][index])
            predicted.append(output['box'][index, action * 4:(action + 1) * 4, *coord])
        box = F.smooth_l1_loss(torch.stack(predicted), batch['distances'][indices])
    stop = F.binary_cross_entropy_with_logits(output['stop'], batch['stop'])
    total = err + dice + point + box + .2 * stop
    return total, {'error_bce': err, 'error_dice': dice, 'point': point, 'box': box, 'stop': stop}


def train(args):
    if (args.epochs < 1 or args.width < 1 or args.batch_size < 1 or args.workers < 0
            or args.threads < 1 or not math.isfinite(args.lr) or args.lr <= 0):
        raise ValueError('epochs/width/batch-size/threads/lr must be positive; workers nonnegative')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    dataset = TeacherDataset(args.dataset, 'train')
    validation = TeacherDataset(args.validation_dataset, 'validation') if args.validation_dataset else None
    if validation is not None:
        if dataset.grid != validation.grid:
            raise ValueError('Train and validation grids must match')
        for key in ('kind', 'box_max_extent', 'protocol', 'initial_only', 'rounds'):
            if dataset.manifest[key] != validation.manifest[key]:
                raise ValueError(f'Train/validation teacher {key} differs')
        train_ids = {row['case_id'] for row in dataset.records}
        if train_ids & {row['case_id'] for row in validation.records}:
            raise ValueError('Patient leakage between train and validation')
    destination = Path(args.output)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Training output must be new/empty; no checkpoints overwritten')
    destination.mkdir(parents=True, exist_ok=True)
    if dataset.manifest['stop_positive_states'] == 0:
        print('WARNING: teacher dataset has no positive STOP examples. STOP is not validated; '
              'use fixed action budgets and validate score thresholds on val80.', flush=True)
    model = PromptPolicy3D(args.width).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=str(args.device).startswith('cuda'))
    val_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers) if validation is not None else None
    metadata = {'architecture': 'dynamic_network_architectures.PlainConvUNet', 'width': args.width,
                'grid': list(dataset.grid), 'input_channels': 17, 'seed': args.seed,
                'teacher_dataset': file_identity(args.dataset),
                'validation_dataset': file_identity(args.validation_dataset) if validation else None,
                'train_patients': len({row['case_id'] for row in dataset.records}),
                'train_states': len(dataset), 'epochs': args.epochs,
                'stop_positive_states': dataset.manifest['stop_positive_states'],
                'teacher_protocol': dataset.manifest['protocol'],
                'box_max_extent': dataset.manifest['box_max_extent'],
                'kind': dataset.manifest['kind'],
                'checkpoint_selection': 'validation_supervised_loss' if validation else 'last_epoch',
                'loss_weights': {'error_bce': 1, 'error_dice': 1, 'point': 1, 'box': 1, 'stop': .2},
                'warning': 'Supervised prompt imitation; no trained value or Dice-gain guarantee'}
    write_json(destination / 'training_config.json', metadata)
    best = math.inf
    log = []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch in loader:
            batch = {key: value.to(args.device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss, _ = supervised_loss(model(batch['state']), batch)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite policy loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.)
            optimizer.step()
            losses.append(float(loss.detach()))
        row = {'epoch': epoch + 1, 'train_loss': float(np.mean(losses)), 'validation_loss': None}
        if val_loader is not None:
            model.eval()
            values = []
            with torch.inference_mode():
                for batch in val_loader:
                    batch = {key: value.to(args.device) for key, value in batch.items()}
                    values.append(float(supervised_loss(model(batch['state']), batch)[0]))
            row['validation_loss'] = float(np.mean(values))
        log.append(row)
        print(row, flush=True)
        checkpoint = {'schema': 'autoprompt_policy_v1', 'metadata': metadata,
                      'epoch': epoch + 1, 'state_dict': model.state_dict()}
        temporary = destination / 'checkpoint_last.tmp'
        torch.save(checkpoint, temporary)
        temporary.replace(destination / 'checkpoint_last.pth')
        if row['validation_loss'] is not None and row['validation_loss'] < best:
            best = row['validation_loss']
            torch.save(checkpoint, destination / 'checkpoint_best.pth')
        write_json(destination / 'training_history.json', log)
    return metadata


def load_policy(path, device):
    # Load only local checkpoints produced by this module. weights_only avoids
    # arbitrary object deserialization from downloaded pickle payloads.
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('schema') != 'autoprompt_policy_v1':
        raise ValueError('Not an automatic prompt policy checkpoint')
    model = PromptPolicy3D(checkpoint['metadata']['width'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.to(device).eval().requires_grad_(False)
    return model, checkpoint['metadata']
