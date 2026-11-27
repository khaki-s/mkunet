# -*- coding: utf-8 -*-
"""诊断：固定 val25 上，比较给 nnInteractive 的三种交互输入状态。

状态① 仅初始分割（原 mask）
状态② 初始分割 + 负框
状态③ 初始分割 + 负框 + 负点（= 冻结方案的 margin 规则，THRESHOLD=2）

三种状态共用同一判定：候选分量 spot 内，前景−背景 logit 差 margin ≤ 2 的体素删除，
只删不增，最后 merge_heads 恢复嵌套。状态③必须复现冻结方案 val25 的
WT/TC/ET +0.30513/+0.01222/+0.01727 pp（作为校验）。

运行：
  PYTHONPATH=/data02/chujingyi/nnUNet PYTHONNOUSERSITE=1 \
  /data02/chujingyi/.venvs/brats_foundation_prompt/bin/python -u \
  sam_protocol/interaction_steps_20261120/three_interaction_diagnostic.py
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

ROOT = Path('/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113')
REPO = Path('/data02/chujingyi/nnUNet')
sys.path.insert(0, str(REPO))

from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_protocol import (  # noqa: E402
    candidates, dense)
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.common import (  # noqa: E402
    read_labels, read_json)
from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.sam_protocol.residual import merge_heads  # noqa: E402
from nnunetv2.utilities.brats2021_audit_v2.interactive.inference_runtime import (  # noqa: E402
    NATIVE_PATCH_SIZE, prediction_context)

THRESHOLD = 2.
DEVICE = 'cuda:2'
OUT = ROOT / 'sam_protocol' / 'interaction_steps_20261120'
PILOT = ROOT / 'sam_protocol' / 'expanded_expert_support_v9' / 'train100_val25'
V9 = PILOT / 'dense_expanded'

REGIONS = {'WT': 1, 'TC': 2, 'ET': 3}


def native_margins_steps(backend, base, indices, prompt, steps):
    """steps=1/2/3：依次多加入一种交互后，读 192³ 补丁的前景−背景 logit 差。"""
    engine = backend.engine
    destination = base.astype(np.uint8)
    engine.set_target_buffer(destination)
    with prediction_context(engine):
        engine.add_initial_seg_interaction(destination.copy(), run_prediction=False)
        if steps >= 2:
            engine.add_bbox_interaction(prompt['box'], include_interaction=prompt['positive'],
                                        run_prediction=False)
        if steps >= 3:
            engine.add_point_interaction(prompt['point'], include_interaction=prompt['positive'],
                                         run_prediction=False)
        x, patch, window, previous = engine._build_network_input(prompt['point'], 1.)
        del previous
        engine.new_interaction_centers.clear()
        engine.new_interaction_zoom_out_factors.clear()
        if tuple(patch) != NATIVE_PATCH_SIZE or tuple(x.shape[1:]) != NATIVE_PATCH_SIZE:
            raise ValueError('Native candidate margins must use the original 192³ checkpoint patch')
        start, stop = np.asarray(window).T
        keep = np.all((indices >= start) & (indices < stop), axis=1)
        local = torch.as_tensor(indices[keep] - start, device=backend.device)
        local_index = tuple(local.T)
        with torch.autocast('cuda', dtype=torch.float16):
            logits = engine.network(x[None].contiguous())[0]
        margin = logits[(1, *local_index)] - logits[(0, *local_index)]
    return keep, margin.float().cpu().numpy()


def apply_actions(backend, mri, availability, heads, components, actions, steps):
    """对每个头应用所有被接受的负动作（margin 判定），返回新的 3 头 bool。

    每个头用自己偏好的模态通道加载图像（WT 用 FLAIR/T2，TC/ET 用 T1ce），
    与冻结方案 respond() 的逐头 set_image 行为一致。
    """
    result_heads = [h.copy() for h in heads]
    for h, base_h in enumerate(result_heads):
        moves = [a for a in actions if a['head'] == h and not a['positive'] and a['variants'][0]['accept']]
        if not moves:
            continue
        channel = next(i for i in dense.PREFERRED_MODALITIES[h] if availability[i])
        backend.engine.set_image(np.ascontiguousarray(mri[channel][None], dtype=np.float32))
        original = base_h.copy()
        for action in moves:
            spot = components[h] == action['id']
            indices = np.argwhere(spot)
            keep, margin = native_margins_steps(backend, original, indices,
                                                action['variants'][0]['prompt'], steps)
            output = original.copy()
            output[tuple(indices[keep].T)] = margin > THRESHOLD
            base_h[spot] = output[spot]
    return result_heads


def dice(pred, gt):
    denom = int(pred.sum()) + int(gt.sum())
    if denom == 0:
        return None
    return 2.0 * int((pred & gt).sum()) / denom


def resolve(args):
    if args.split == 'val25':
        cohort = read_json(ROOT / 'sam_protocol' / 'balanced_errors_v6' / 'cohort.json')
        case_ids = cohort['validation']
        truth_rows = {r['case_id']: r for r in read_json(ROOT / 'manifests' / 'val80.json')['cases']}
        cue_root = V9
        out = OUT
    else:  # test100
        case_ids = [r['case_id'] for r in read_json(ROOT / 'manifests' / 'test100.json')['cases']]
        truth_rows = {r['case_id']: r for r in read_json(ROOT / 'manifests' / 'test100.json')['cases']}
        cue_root = (ROOT / 'sam_protocol' / 'fixed_sdf_train320_val80_test100'
                    / 'test100_15_modalities' / 'work' / 'mask_15' / 'expanded')
        out = OUT / 'test100'
    return case_ids, truth_rows, cue_root, out


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=('val25', 'test100'), default='val25')
    parser.add_argument('--device', default=DEVICE)
    args = parser.parse_args()

    case_ids, truth_rows, cue_root, out = resolve(args)

    torch.set_num_threads(3)
    backends = {s: candidates.NativeExecutor(args.device) for s in (1, 2, 3)}
    per_case = {}
    for idx, case_id in enumerate(case_ids):
        row = truth_rows[case_id]
        reference = nib.load(row['prediction']['path'])
        labels = read_labels(reference)
        gt = read_labels(nib.load(row['gt']['path']))

        cue = read_json(cue_root / case_id / 'sam.json')
        with np.load(cue['arrays']['path'], allow_pickle=False) as array:
            components = np.asarray(array['components'], dtype=np.uint8)
        heads = np.stack([labels > h for h in range(3)])
        mri, _, _ = dense.load_native(row)
        actions = cue['actions']

        record = {'case_id': case_id, 'states': {}}
        for steps, backend in backends.items():
            state_heads = apply_actions(backend, mri, row['availability'], heads,
                                        components, actions, steps)
            merged = merge_heads(state_heads)
            rec = {}
            for name, thresh in REGIONS.items():
                g = gt >= thresh
                p = merged >= thresh
                d = dice(p, g)
                rec[name] = None if d is None else round(d * 100, 4)
            record['states'][f'step{steps}'] = rec
        # 原始 mask（0 交互）对照
        rec = {}
        for name, thresh in REGIONS.items():
            d = dice(labels >= thresh, gt >= thresh)
            rec[name] = None if d is None else round(d * 100, 4)
        record['states']['step0'] = rec
        per_case[case_id] = record
        print(f'[{idx+1:2d}/25] {case_id} done', flush=True)

    # 汇总
    summary = {'n_cases': len(case_ids), 'regions': {}}
    for name in REGIONS:
        for s in ('step0', 'step1', 'step2', 'step3'):
            vals = [c['states'][s][name] for c in per_case.values()
                    if c['states'][s][name] is not None]
            key = f'{s}_{name}'
            if key == f'step0_{name}':
                summary['regions'][key] = {'n': len(vals),
                                           'dice_mean': round(float(np.mean(vals)), 4)}
            else:
                summary['regions'][key] = {
                    'n': len(vals),
                    'dice_mean': round(float(np.mean(vals)), 4),
                    'gain_pp_vs_step0': round(float(np.mean(vals))
                                              - summary['regions'][f'step0_{name}']['dice_mean'], 4),
                }

    out.mkdir(parents=True, exist_ok=True)
    (out / 'per_case.json').write_text(json.dumps(per_case, ensure_ascii=False, indent=1))
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))

    print(f'\n========== 汇总（{"固定 val25" if args.split == "val25" else "正式 test100"}，配对 Dice %） ==========')
    header = f"{'状态':28s} {'WT':>8s} {'TC':>8s} {'ET':>8s}  |  {'ΔWT pp':>8s} {'ΔTC pp':>8s} {'ΔET pp':>8s}"
    print(header)
    names = {'step0': '0 · 原始 mask', 'step1': '① 仅初始分割', 'step2': '② +负框',
             'step3': '③ +负点（冻结方案）'}
    for s in ('step0', 'step1', 'step2', 'step3'):
        row = summary['regions']
        def v(k):
            return row[f'{s}_{k}']['dice_mean'] if f'{s}_{k}' in row else float('nan')
        gains = ('' if s == 'step0' else
                 f"{row[f'{s}_WT']['gain_pp_vs_step0']:+8.4f} {row[f'{s}_TC']['gain_pp_vs_step0']:+8.4f} {row[f'{s}_ET']['gain_pp_vs_step0']:+8.4f}")
        print(f"{names[s]:28s} {v('WT'):8.4f} {v('TC'):8.4f} {v('ET'):8.4f}  |  {gains}")
    if args.split == 'val25':
        print('\n校验：状态③应复现冻结方案 val25 的 WT/TC/ET +0.30513/+0.01222/+0.01727 pp')
    else:
        print('\n校验：状态③应复现冻结方案 test100 的 WT/TC/ET 92.2936/93.2958/89.3733（变化 −0.0337/−0.0284/+0.2631 pp）')
    print('结果文件：', out / 'summary.json', ' 与 ', out / 'per_case.json')


if __name__ == '__main__':
    main()
