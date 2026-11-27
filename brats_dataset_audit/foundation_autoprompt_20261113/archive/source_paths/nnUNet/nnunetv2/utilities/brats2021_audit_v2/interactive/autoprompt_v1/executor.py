"""Finite automatic prompts -> frozen official nnInteractive through our adapter."""
from __future__ import annotations

import torch
from ..evaluation import make_backend, register_prompt, labels_to_logits, labels_from_logits
from ..session import CorrectionSession
from ..schemas import BoxPrompt


class FrozenExecutor:
    def __init__(self, mri, availability, affine, config, *, device='cuda:0', engine=None, backend=None):
        self.mri, self.availability, self.affine, self.config = mri, availability, affine, config
        self.backend = backend or make_backend(config, mri[config['modality_index']:config['modality_index'] + 1],
                                               affine, device=device, inference_session=engine)
        network = getattr(getattr(self.backend, 'engine', None), 'network', None)
        if isinstance(network, torch.nn.Module):
            network.eval().requires_grad_(False)

    def __call__(self, current, prompt, history):
        # New transaction on the CURRENT prediction every round. An automatic
        # prediction is not an eternally confirmed human annotation. History is
        # replayed as soft model input only; no hard point projection is used.
        session = CorrectionSession(self.mri, self.availability, labels_to_logits(current),
                                    self.affine, self.backend, enforce_clicks=False)
        head = ('WT', 'TC', 'ET').index(prompt['head'])
        for number, previous in enumerate(history):
            if previous['head'] != prompt['head']:
                continue
            if previous['kind'] in ('point', 'point_box'):
                position = tuple(previous['voxel'])
                session.confirmed_mask[(head, *position)] = True
                session.confirmed_labels[(head, *position)] = float(previous['positive'])
            if previous['kind'] in ('box', 'point_box'):
                identifier = f'auto_history_box_{number}'
                session.register_box(BoxPrompt(identifier, tuple(previous['box_start']),
                                               tuple(previous['box_stop']), previous['head'], previous['positive']))
                session.history.append({'action': {'box_id': identifier}})
        action = register_prompt(session, prompt, len(history) + 1, self.config['roi_size'])
        record = session.apply_action(action)
        record.update(prompt_source='automatic_not_human_confirmed', hard_click_constraints=False)
        return labels_from_logits(session.logits), record
