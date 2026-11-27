"""Measure the learned input gate on selected preprocessed validation images.

No network prediction or parameter update. Label masks are for post-hoc
diagnostics only; no validation data are fed back to training.
"""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.utilities.brats2021_audit.blocks import BoundedModalityGate3D


def main():
    torch.set_num_threads(4)
    root = Path('/root/autodl-tmp/data/nnUNet_preprocessed/Dataset137_BraTS2021')
    val = json.loads((root / 'splits_final.json').read_text())[0]['val']
    ids = ['BraTS2021_00043', 'BraTS2021_00134', 'BraTS2021_00340',
           'BraTS2021_00373', 'BraTS2021_00432', 'BraTS2021_00668']
    assert set(ids) <= set(val)
    folder = root / 'nnUNetPlans_3d_fullres'
    dataset = infer_dataset_class(str(folder))(str(folder), ids)
    path = Path('/root/autodl-tmp/data/nnUNet_results/Dataset137_BraTS2021/nnUNetTrainer_BraTSModGateLoss200__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth')
    checkpoint = torch.load(path, map_location='cpu')
    gate = BoundedModalityGate3D().eval()
    prefix = 'modality_gate.'
    gate.load_state_dict({k[len(prefix):]: v for k, v in checkpoint['network_weights'].items() if k.startswith(prefix)}, strict=True)
    del checkpoint
    report = {'checkpoint': str(path), 'modality_order': ['T1', 'T1ce', 'T2', 'FLAIR'],
              'case_selection': 'six diagnostic validation cases; not representative random sampling',
              'input_scope': 'whole preprocessed volumes without augmentation; does not reproduce each sliding-window context',
              'cases': {}}
    for key in ids:
        data, seg, _, _ = dataset.load_case(key)
        x = torch.from_numpy(np.asarray(data).copy()).unsqueeze(0).float()
        y = np.asarray(seg)[0]
        brain = y >= 0
        with torch.no_grad():
            a = gate.router(F.avg_pool3d(x, 2, ceil_mode=True))
            a = F.interpolate(a, size=x.shape[2:], mode='trilinear', align_corners=False)
            gains = (1 + .5 * a.tanh())[0].numpy()
        stats = {}
        for label, mask in [('brain', brain), ('ED', y == 1), ('NCR', y == 2), ('ET', y == 3)]:
            if not mask.any():
                continue
            values = gains[:, mask]
            stats[label] = {'mean': values.mean(1).tolist(),
                            'p01_p50_p99': np.quantile(values, [.01, .5, .99], axis=1).T.tolist(),
                            'fraction_below_055': (values < .55).mean(1).tolist(),
                            'fraction_above_145': (values > 1.45).mean(1).tolist(),
                            'mean_abs_gain_minus_one': np.abs(values - 1).mean(1).tolist()}
        report['cases'][key] = stats
        print(key, {k: {'mean': [round(v, 3) for v in s['mean']], 'low_sat': [round(v, 3) for v in s['fraction_below_055']]} for k, s in stats.items()}, flush=True)
    (Path(__file__).parent / 'gate_diagnostics.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
