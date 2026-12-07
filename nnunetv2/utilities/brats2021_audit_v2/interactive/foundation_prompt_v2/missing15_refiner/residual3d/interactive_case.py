"""Execute native nnInteractive corrections using finite automatic prompts."""

from numbers import Integral

import numpy as np

from ....schemas import REGIONS, SpatialROI
from ...executor import FrozenCorrector


def _voxel(value):
    values = tuple(value)
    if len(values) != 3 or any(isinstance(v, bool) or not isinstance(v, Integral) for v in values):
        raise ValueError('Expected three integer native voxel coordinates')
    return tuple(int(v) for v in values)


def _native_prompt(prompt, shape):
    kind = prompt['kind']
    if kind not in ('point', 'box', 'point_box'):
        raise ValueError(f'Unsupported automatic prompt kind: {kind}')
    head = prompt['head']
    if isinstance(head, Integral) and not isinstance(head, bool) and 0 <= head < len(REGIONS):
        head = REGIONS[head]
    if head not in REGIONS:
        raise ValueError('Prompt head must be WT, TC or ET, or its zero-based index')
    positive = prompt['positive']
    if not isinstance(positive, (bool, np.bool_)):
        raise ValueError('Prompt polarity must be boolean')
    positive = bool(positive)
    operation = 'include' if positive else 'exclude'
    if prompt.get('operation', operation) != operation:
        raise ValueError('Prompt operation conflicts with its polarity')
    native = dict(kind=kind, head=head, positive=positive, operation=operation)

    if kind in ('point', 'point_box'):
        voxel = _voxel(prompt['point'] if 'point' in prompt else prompt['voxel'])
        if any(not 0 <= v < size for v, size in zip(voxel, shape)):
            raise ValueError('Prompt point lies outside the MRI grid')
        native['voxel'] = voxel

    if kind in ('box', 'point_box'):
        if 'box' in prompt:
            start, stop = zip(*prompt['box'], strict=True)
        else:
            start, stop = prompt['box_start'], prompt['box_stop']
        bounds = SpatialROI(_voxel(start), _voxel(stop)).validate(shape)
        if 1 not in bounds.shape:
            raise ValueError('nnInteractive expects a single native slice box')
        if kind == 'point_box' and not bounds.contains(voxel):
            raise ValueError('The paired point must lie inside its slice box')
        native.update(box_start=bounds.start, box_stop=bounds.stop)

    return native


class InteractiveCase:
    """An image grid and a reusable frozen nnInteractive execution session.

    Prompts use native voxel coordinates in array order. A box is three
    half-open axis intervals, ``[[x0,x1], [y0,y1], [z0,z1]]``. A point and box
    in one prompt share the same nested region and polarity, and consume a
    single nnInteractive prediction. Caller-owned history controls which
    previous prompts are replayed for the next candidate.
    """

    def __init__(self, mri, availability, affine, config, *, device='cuda:0',
                 engine=None, conv3d_depth_tile=None):
        if mri.ndim != 4 or mri.shape[0] != 4 or min(mri.shape[1:]) < 1:
            raise ValueError('MRI must have four channels on a nonempty native grid')
        self.shape = tuple(mri.shape[1:])
        config = dict(config)
        config.setdefault('conv3d_depth_tile', 16)
        if conv3d_depth_tile is not None:
            config['conv3d_depth_tile'] = conv3d_depth_tile
        self.corrector = FrozenCorrector(mri, availability, affine, config,
                                         device=device, engine=engine)

    @property
    def engine(self):
        return self.corrector.backend.engine

    def apply(self, current, prompt, history=(), *, support=None):
        """Run one candidate without modifying the current labels or its history.

        An optional native-grid boolean mask or SpatialROI limits committed
        atomic-label edits after the regular local correction and nesting.
        """
        current = np.asarray(current)
        if (current.shape != self.shape or current.dtype.kind not in 'iu'
                or current.min() < 0 or current.max() > 3):
            raise ValueError('Expected native-grid integer labels in 0..3')
        if isinstance(support, SpatialROI):
            support.validate(self.shape)
        elif support is not None:
            support = np.asarray(support)
            if support.shape != self.shape or support.dtype.kind != 'b':
                raise ValueError('Edit support must be boolean and on the native MRI grid')

        native = _native_prompt(prompt, self.shape)
        previous = [_native_prompt(entry, self.shape) for entry in history]
        proposed, detail = self.corrector(current, native, previous)
        native_changed = int(np.count_nonzero(proposed != current))
        if isinstance(support, SpatialROI):
            output = current.copy()
            output[support.slices] = proposed[support.slices]
        elif support is not None:
            output = np.where(support, proposed, current)
        else:
            output = proposed

        detail.update(round=len(previous) + 1, prompt=native,
                      prompt_source=prompt.get('source', 'automatic'),
                      nninteractive_calls=1, nninteractive_changed_voxels=native_changed,
                      changed_voxels=(native_changed if support is None
                                      else int(np.count_nonzero(output != current))))
        return output, detail


def run_case(case, baseline, propose, *, budget=5):
    """Apply up to ``budget`` proposed rounds, returning labels, history and trace.

    ``propose(current, history)`` receives the current native labels and the
    prior prompts and returns the next prompt or ``None`` to stop.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError('Round budget must be a nonnegative integer')
    current = np.asarray(baseline).copy()
    history, trace = [], []
    for _ in range(budget):
        prompt = propose(current, tuple(history))
        if prompt is None:
            break
        current, record = case.apply(current, prompt, history)
        history.append(dict(prompt))
        trace.append(record)
    return current, history, trace
