"""Train-only per-head two-source oracle bound; not deployable performance."""
from pathlib import Path
import csv
import hashlib
import json
import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_load(identity):
    path = identity['path']
    if sha(path) != identity['sha256']:
        raise ValueError(f'Changed input {path}')
    image = nib.load(path)
    values = np.asanyarray(image.dataobj)
    if not np.isin(values, (0, 1, 2, 3)).all():
        raise ValueError('Expected internal BraTS labels 0..3')
    return image, values


def region(mask, head):
    return mask > 0 if head == 'WT' else (mask >= 2 if head == 'TC' else mask == 3)


def dice(pred, gt):
    denom = int(pred.sum() + gt.sum())
    return 2 * int((pred & gt).sum()) / denom if denom else 1.0


def main():
    report = json.loads((HERE / 'report.json').read_text())
    source_path = ROOT / 'manifests/train320.json'
    source = json.loads(source_path.read_text())
    if source['split'] != 'train':
        raise ValueError('Only train data allowed for this diagnostic')
    split = json.loads(Path(source['splits_file']['path']).read_text())[source['fold']]
    train_ids = set(split['train'])
    fixed = ['BraTS2021_00002', 'BraTS2021_00005', 'BraTS2021_00006', 'BraTS2021_00008']
    if report['fixed_cases'] != fixed or not set(fixed) <= train_ids:
        raise ValueError('Expected the four already-probed training patients')
    lookup = {r['case_id']: r for r in source['cases']}
    records, identities = [], []
    for case in report['cases']:
        row = lookup[case['case_id']]
        ref, baseline_labels = checked_load(row['prediction'])
        truth_ref, truth = checked_load(row['gt'])
        if ref.shape != truth_ref.shape or not np.allclose(ref.affine, truth_ref.affine, atol=1e-5, rtol=0):
            raise ValueError('GT/prediction grid mismatch')
        identities.extend([row['prediction'], row['gt']])
        for head in case['heads']:
            if 'dense_candidate_path' not in head:
                continue
            candidate_ref = nib.load(head['dense_candidate_path'])
            if candidate_ref.shape != ref.shape or not np.allclose(candidate_ref.affine, ref.affine, atol=1e-5, rtol=0):
                raise ValueError('Candidate grid mismatch')
            candidate = np.asanyarray(candidate_ref.dataobj) > 0
            baseline = region(baseline_labels, head['head'])
            gt = region(truth, head['head'])
            # One source is correct exactly on disagreement voxels; choose it
            # with GT. If both sources agree, their shared error is immutable.
            oracle = np.where(baseline == gt, baseline, candidate)
            if np.any(oracle[baseline == candidate] != baseline[baseline == candidate]):
                raise AssertionError('Oracle changed an agreement voxel')
            b, f, o = dice(baseline, gt), dice(candidate, gt), dice(oracle, gt)
            if o + 1e-12 < max(b, f):
                raise AssertionError('Oracle Dice below a selectable source')
            records.append({'case_id':case['case_id'], 'head':head['head'],
                            'baseline_dice_pct':100*b, 'dense_nninteractive_dice_pct':100*f,
                            'oracle_two_source_dice_pct':100*o, 'oracle_gain_over_baseline_pp':100*(o-b),
                            'dense_gain_over_baseline_pp':100*(f-b),
                            'disagreement_voxels':int((baseline != candidate).sum()),
                            'correctable_baseline_FN':int((~baseline & candidate & gt).sum()),
                            'correctable_baseline_FP':int((baseline & ~candidate & ~gt).sum()),
                            'shared_FN_unfixable':int((~baseline & ~candidate & gt).sum()),
                            'shared_FP_unfixable':int((baseline & candidate & ~gt).sum()),
                            'baseline_correct_candidate_wrong':int(((baseline == gt) & (candidate != gt)).sum())})
            identities.append({'path':head['dense_candidate_path'], 'sha256':sha(head['dense_candidate_path'])})
    summary = {}
    for head in ('WT','TC','ET'):
        rows = [r for r in records if r['head'] == head]
        summary[head] = {k:float(np.mean([r[k] for r in rows])) for k in
                        ('baseline_dice_pct','dense_nninteractive_dice_pct','oracle_two_source_dice_pct',
                         'oracle_gain_over_baseline_pp','dense_gain_over_baseline_pp')}
    payload = {'diagnostic':'per-head binary two-source GT oracle, not deployable',
               'split':'train', 'test100_used':False, 'gpu_used':False,
               'new_segmentation_inference':False, 'training_performed':False,
               'gt_used_for_selection':True,
               'warning':'Independent region upper bounds may not be simultaneously attainable under ET subset TC subset WT; not a test upper bound.',
               'source_manifest':{'path':str(source_path),'sha256':sha(source_path)},
               'input_identities':identities,'summary':summary,'cases':records}
    (HERE / 'oracle_fusion_bound.json').write_text(json.dumps(payload,indent=2))
    with (HERE / 'oracle_fusion_bound.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    lines=['# 固定 train4：两源逐体素选择的 GT oracle 上限','',
           '**这是诊断上限，不是可部署模型成绩，不是 test100 上限。** 此处故意用 train GT 在每个体素选择原mask与已保存nnInteractive dense候选中正确的一份；没有再运行GPU、没有重新生成候选、没有训练adapter。','',
           '## 数学定义','',
           '`A` 为原mask，`F` 为nnInteractive候选，`Y` 为GT。每个头单独定义：','',
           '```text\nO(v) = A(v), if A(v) == Y(v)\n       F(v), otherwise\n```','',
           '当两源有分歧时，其中一份必与二值GT一致，oracle可选择它；两源同错时没有可选的正确值，因此共同FN/FP保留。这个选择同时最小化可选两源下的FP和FN，并给出该二值头Dice最大值。Atlas的sigmoid gate可以用接近0/1的值近似此选择，但需要从图像学会选择，推理不能查看GT。','',
           '下面三个头分别独立选择；若候选违反ET⊂TC⊂WT，三个独立上限未必能在一张满足层级约束的多类图中同时实现。','',
           '## 各病例结果（Dice为百分比，差值为百分点）','',
           '| 病例 | 区域 | 原Dice(%) | dense候选(%) | 两源oracle(%) | oracle增量(pp) | 可修FN | 可修FP | 共错FN | 共错FP |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append(f"| {r['case_id']} | {r['head']} | {r['baseline_dice_pct']:.3f} | {r['dense_nninteractive_dice_pct']:.3f} | {r['oracle_two_source_dice_pct']:.3f} | {r['oracle_gain_over_baseline_pp']:+.3f} | {r['correctable_baseline_FN']} | {r['correctable_baseline_FP']} | {r['shared_FN_unfixable']} | {r['shared_FP_unfixable']} |")
    lines += ['', '## 四病例平均','', '| 区域 | 原Dice(%) | dense候选(%) | 两源oracle(%) | oracle增量(pp) |', '|---|---:|---:|---:|---:|']
    for h,r in summary.items():
        lines.append(f"| {h} | {r['baseline_dice_pct']:.3f} | {r['dense_nninteractive_dice_pct']:.3f} | {r['oracle_two_source_dice_pct']:.3f} | {r['oracle_gain_over_baseline_pp']:+.3f} |")
    lines += ['', '## 如何解释','',
              '候选整体Dice下降，并不必然意味着没有补充信息：如果它局部修对一些区域，同时另一些区域改坏，逐体素门控存在理论利用空间。反过来，oracle大幅上升也不证明真实adapter能学会这些选择，更不证明在未见病例泛化。这个表只能判断这批固定训练候选是否值得做Atlas融合消融，不能拿oracle提升替代模型提升。', '',
              '与前面点实验不同，这里比较的是直接dense候选：最大连通域中心点可能没有选中候选真正修对的局部，局部点执行器也可能输出不同的变化，因此“点候选无正收益”与“dense双源oracle有提升空间”可以同时成立。', '',
              '下一步如进行adapter实验，GT只用于train320监督gate，val80用于检查实际泛化；test100在方案固定后独立评估。当前表没有承担验证或选型作用。', '',
              '[CSV](oracle_fusion_bound.csv) · [JSON与输入哈希](oracle_fusion_bound.json) · [计算脚本](analyze_oracle_fusion.py)']
    (HERE / '两源融合Oracle诊断_仅train4.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
