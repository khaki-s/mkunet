"""Audit saved results and report a baseline-selected WT/TC/ET patient union.

No training or model inference. Run using the nninteractive Python (nibabel).
"""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import html
import json
import math
from statistics import mean

import nibabel as nib
import numpy as np

BASE = Path('/data02/chujingyi/brats_dataset_audit/interactive_val80_protocol_20261105')
OUT = Path(__file__).resolve().parent
KINDS = {'point': 'val80_points', 'box': 'val80_boxes', 'point_box': 'val80_point_box'}
NAMES = {'point': '点', 'box': '框', 'point_box': '点＋框'}
REGIONS = ('WT', 'TC', 'ET')
TARGETS = ('ED', 'ET', 'NCR', 'joint')
BUDGETS = (0, 1, 3, 5)
EPS = 1e-6
SOURCES = {}


def raw(path):
    blob = path.read_bytes()
    SOURCES[str(path)] = hashlib.sha256(blob).hexdigest()
    return blob


def load_json(path):
    return json.loads(raw(path))


def load_csv(path):
    return list(csv.DictReader(raw(path).decode('utf-8-sig').splitlines()))


def csv_write(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def number(value):
    return float('nan') if value is None or value == '' else float(value)


def close(a, b):
    a, b = number(a), number(b)
    assert (math.isnan(a) and math.isnan(b)) or abs(a - b) < 1e-11, (a, b)


def status(delta):
    return '改善' if delta > EPS else ('退步' if delta < -EPS else '不变')


def md_table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def dice_by_region(array, gt):
    scores = {}
    for region, threshold in [('WT', 0), ('TC', 1), ('ET', 2)]:
        p, g = array > threshold, gt > threshold
        denom = int(p.sum()) + int(g.sum())
        scores[region] = 2 * int((p & g).sum()) / denom if denom else float('nan')
    return scores


def main():
    manifest = load_json(BASE / 'manifests/val80.json')
    cases = {r['case_id']: r for r in manifest['cases']}
    splits = load_json(Path(manifest['splits_file']['path']))
    assert len(cases) == 80 and set(cases) == set(splits[0]['val'])
    assert not set(cases) & set(splits[0]['train'])
    init_rows = load_csv(BASE / 'legacy_best_val80_mask15/per_case_metrics.csv')
    initial = {(r['case_id'], r['region']): number(r['dice']) for r in init_rows}
    assert len(initial) == 400
    idx, coverage = {}, {}
    for kind, directory in KINDS.items():
        folder = BASE / 'runs/local_v2_pointbox' / directory
        run, summary = load_json(folder / 'run.json'), load_json(folder / 'summary.json')
        assert run['status'] == 'complete' and summary['valid_for_full_cohort_reporting']
        assert set(run['case_ids']) == set(cases) and len(run['case_ids']) == 80
        assert run['science']['initial_checkpoint_sha256'] == manifest['initialization']['checkpoint_sha256']
        assert run['science']['prompt_kind'] == kind
        assert run['science']['protocol']['budgets'] == list(BUDGETS)
        assert run['science']['protocol']['targets'] == list(TARGETS)
        rows = load_csv(folder / 'per_case_metrics.csv')
        assert len(rows) == 80 * 4 * 4 * 5
        for row in rows:
            key = kind, row['target'], row['case_id'], row['region'], int(row['budget'])
            assert key not in idx
            idx[key] = row
            close(row['baseline_dice'], initial[row['case_id'], row['region']])
            if row['budget'] == '0':
                close(row['dice'], row['baseline_dice'])
            if math.isfinite(number(row['dice'])):
                close(row['delta_pp'], 100 * (float(row['dice']) - float(row['baseline_dice'])))
        records_n = 0
        for target in TARGETS:
            files = list((folder / 'records' / target).glob('*.json'))
            assert {p.stem for p in files} == set(cases)
            for path in files:
                record = load_json(path)
                assert record['status'] == 'complete' and record['split'] == 'validation'
                assert record['case_id'] == path.stem and record['target'] == target and record['prompt_kind'] == kind
                for budget in BUDGETS:
                    for region in REGIONS:
                        close(record['budgets'][str(budget)]['metrics'][region]['dice'],
                              idx[kind, target, path.stem, region, budget]['dice'])
                records_n += 1
        coverage[kind] = dict(n_cases=80, complete_records=records_n, metric_rows=len(rows),
                              run_identity=run['identity'], budget_unit=summary['budget_unit'])

    selected = sorted(c for c in cases if any(.7 <= initial[c, r] <= .8 for r in REGIONS))
    low_pairs = [(c, r) for c in selected for r in REGIONS if .7 <= initial[c, r] <= .8]
    selected_rows = [dict(case_id=c, selection_regions=','.join(r for r in REGIONS if (c, r) in low_pairs),
                          **{r + '_baseline_percent': f'{100 * initial[c, r]:.3f}' for r in REGIONS}) for c in selected]
    csv_write('selected_cases.csv', selected_rows)

    # Recalculate the selected patients' 60 joint snapshots from saved NIfTI.
    nifti_checks = []
    for c in selected:
        row = cases[c]
        reference, gt_im = nib.load(row['prediction']['path']), nib.load(row['gt']['path'])
        assert reference.shape == gt_im.shape and np.allclose(reference.affine, gt_im.affine, rtol=0, atol=1e-5)
        gt = np.asanyarray(gt_im.dataobj)
        assert np.isin(gt, (0, 1, 2, 3)).all()
        baseline = np.asanyarray(reference.dataobj)
        for r, value in dice_by_region(baseline, gt).items():
            close(value, initial[c, r])
        for kind, directory in KINDS.items():
            for budget in BUDGETS:
                path = BASE / 'runs/local_v2_pointbox' / directory / 'predictions/joint' / f'budget_{budget}' / f'{c}.nii.gz'
                raw(path)
                image = nib.load(path)
                assert image.shape == gt_im.shape and np.allclose(image.affine, gt_im.affine, rtol=0, atol=1e-5)
                pred = np.asanyarray(image.dataobj)
                assert np.isin(pred, (0, 1, 2, 3)).all()
                if budget == 0:
                    assert np.array_equal(pred, baseline)
                metrics = dice_by_region(pred, gt)
                for r, value in metrics.items():
                    close(value, idx[kind, 'joint', c, r, budget]['dice'])
                nifti_checks.append(dict(case_id=c, kind=kind, budget=budget, metrics=metrics))

    long_rows, wide_rows, summary_rows, patient_rows = [], [], [], []
    for kind in KINDS:
        for c in selected:
            patient_deltas = [float(idx[kind, 'joint', c, region, 5]['dice']) - initial[c, region]
                              for region in REGIONS]
            patient_rows.append(dict(prompt_kind=kind, case_id=c,
                mean_delta_pp=f'{100 * mean(patient_deltas):+.3f}',
                mean_status=status(mean(patient_deltas)), any_region_degraded=any(v < -EPS for v in patient_deltas)))
            for region in REGIONS:
                row = dict(case_id=c, region=region, baseline_in_range=(c, region) in low_pairs)
                for b in BUDGETS:
                    row[f'dice_{b}_percent'] = f'{100 * float(idx[kind, "joint", c, region, b]["dice"]):.3f}'
                row['delta_5_minus_0_pp'] = f'{float(idx[kind, "joint", c, region, 5]["delta_pp"]):+.3f}'
                wide_rows.append(dict(prompt_kind=kind, **row))
                for target in TARGETS:
                    for b in BUDGETS:
                        raw_row = idx[kind, target, c, region, b]
                        long_rows.append(dict(prompt_kind=kind, target=target, case_id=c, region=region, budget=b,
                            baseline_in_range=(c, region) in low_pairs,
                            dice_percent=f'{100 * float(raw_row["dice"]):.3f}',
                            delta_pp=f'{float(raw_row["delta_pp"]):+.3f}', dice_raw=raw_row['dice'],
                            actual_points=raw_row['actual_points'], actual_boxes=raw_row['actual_boxes'],
                            actual_rounds=raw_row['actual_rounds'], actual_tool_calls=raw_row['actual_tool_calls']))
        for subset, pairs in [('selected_5_patients_all_3_regions', [(c, r) for c in selected for r in REGIONS]),
                              ('only_6_in_range_case_region_pairs', low_pairs)]:
            ds = [float(idx[kind, 'joint', c, r, 5]['dice']) - initial[c, r] for c, r in pairs]
            counts = Counter(map(status, ds))
            summary_rows.append(dict(prompt_kind=kind, subset=subset, n_case_region_pairs=len(pairs),
                baseline_percent=f'{100 * mean(initial[c, r] for c, r in pairs):.3f}',
                after_5_percent=f'{100 * mean(float(idx[kind, "joint", c, r, 5]["dice"]) for c, r in pairs):.3f}',
                delta_pp=f'{100 * mean(ds):+.3f}', improved=counts['改善'], degraded=counts['退步'], unchanged=counts['不变']))
        for region in REGIONS:
            ds = [float(idx[kind, 'joint', c, region, 5]['dice']) - initial[c, region] for c in selected]
            counts = Counter(map(status, ds))
            summary_rows.append(dict(prompt_kind=kind, subset=region, n_case_region_pairs=len(selected),
                baseline_percent=f'{100 * mean(initial[c, region] for c in selected):.3f}',
                after_5_percent=f'{100 * mean(float(idx[kind, "joint", c, region, 5]["dice"]) for c in selected):.3f}',
                delta_pp=f'{100 * mean(ds):+.3f}', improved=counts['改善'], degraded=counts['退步'], unchanged=counts['不变']))

    csv_write('joint_WT_TC_ET_percent.csv', wide_rows)
    csv_write('all_targets_WT_TC_ET_percent_and_raw.csv', long_rows)
    csv_write('joint5_summary.csv', summary_rows)
    csv_write('joint5_patient_changes.csv', patient_rows)
    md = ['# val80：初始 WT／TC／ET 任一 Dice 在 70%–80% 的病例', '',
          '筛选依据是未加提示的原始 Dice，闭区间 **[0.7, 0.8]**；先筛患者，再把该患者的 WT、TC、ET 三项全部列出。没有用 ED 或 NCR 的分数选病例。符合条件共 **5 例、6 个病例—区域组合**；不是此前按五类分别筛选的更多病例。', '',
          '只读审计确认：三个完整 val80 条件均覆盖相同的 80 例，每个条件有 320 条完整轨迹（80 例×ED/ET/NCR/joint）。19,200 行指标、960 个原始记录、初始导出指标相互一致；另外重新读取入选 5 例的 60 个 joint 预测 NIfTI，重算 WT/TC/ET，与表格完全一致。没有运行训练或重新分割。', '',
          '主表使用 **joint**：每轮从 ED／NCR／ET 当前错误中选一个提示，三类共享总预算；不是每类分别得到 5 次。点、框、点＋框是三个独立实验，均从同一个初始 mask 开始。点和框的 5 表示 5 个标注；点＋框的 5 表示 5 轮，每轮一个点及一个框，共 10 个标注。这里的位置、方向和框仍由 GT 教师提供，是模拟人工提示的结果，不是自动提示网络结果。', '',
          '所有 Dice 数字单位为 **%**，保留小数点后三位；Δ 的单位为百分点（pp）。初始低分区域标为“＊”，其余两项一起报告以检查退步。', '',
          md_table(['病例 ID', '入选区域', '初始 WT (%)', '初始 TC (%)', '初始 ET (%)'],
                   [[r['case_id'], r['selection_regions'], r['WT_baseline_percent'], r['TC_baseline_percent'], r['ET_baseline_percent']] for r in selected_rows]), '']
    tables = []
    for kind in KINDS:
        headers = ['病例 ID', '区域', '0', '1', '3', '5', 'Δ5−0 (pp)']
        rows = [[r['case_id'], r['region'] + ('＊' if r['baseline_in_range'] else ''), *[r[f'dice_{b}_percent'] for b in BUDGETS], r['delta_5_minus_0_pp']] for r in wide_rows if r['prompt_kind'] == kind]
        md += [f'## {NAMES[kind]}独立实验', '', md_table(headers, rows), '']
        tables.append((NAMES[kind], headers, rows))
    md += ['## 五次／五轮后的变化', '',
           '先汇总真正落入 70%–80% 的 6 个病例—区域组合；再单独报告全部 5 例的 15 项结果，防止低分项改善掩盖其他区域的损伤。改善／退步按未四舍五入 Dice 差与 1e-6 比较。', '',
           md_table(['提示', '汇总范围', '初始均值 (%)', '5 次/轮均值 (%)', 'Δ (pp)', '改善/退步/不变'],
                    [[NAMES[r['prompt_kind']], '入选的6项' if r['subset'].startswith('only_6') else '5例×3区域共15项', r['baseline_percent'], r['after_5_percent'], r['delta_pp'], f'{r["improved"]}/{r["degraded"]}/{r["unchanged"]}'] for r in summary_rows if r['subset'].startswith(('only_', 'selected_'))]), '',
           '按区域统计的病例改善／退步数量（每行 5 例）：', '',
           md_table(['提示', '区域', '初始均值 (%)', '5 次/轮均值 (%)', 'Δ (pp)', '改善/退步/不变'],
                    [[NAMES[r['prompt_kind']], r['subset'], r['baseline_percent'], r['after_5_percent'], r['delta_pp'], f'{r["improved"]}/{r["degraded"]}/{r["unchanged"]}'] for r in summary_rows if r['subset'] in REGIONS]), '',
           '这些是预先按初始分数挑出的 5 例，不能代表整个 val80 的总体收益；也不能据此保证每轮或每例都改善。框和点＋框携带更多范围信息，却也可能改变本来正确的组织，不能只按提示数量比较有效性。', '',
           '## 具体判断', '',
           '- **点方案在这 5 例的第 5 次结果中更稳妥**：15 个病例—区域指标有 8 项改善、7 项不变、0 项退步；按每例 WT/TC/ET 三项均值计，5 例均改善。这个结论只对应已筛选的 5 例和第 5 次，不代表整个 val80 或每一步都不退步。',
           '- **00054 是明确的负例**：ET 为 79.688%，五点后 81.129%；五框后 78.870%，五轮点＋框后 78.711%。有正确 GT 提示仍可能退步，因此自动提示模型也不能只学“点在哪里”，还需处理动作是否值得执行及停止。',
           '- **00061 的 WT 改善较大**：70.371% → 76.877%（点）、82.299%（框）、83.166%（点＋框）。这说明框对该例有用，但无法推广为所有病例都更有效。',
           '- **00432 的 ET 始终为 76.209%**：逐轮记录显示三种 joint 轨迹的 5 轮都选了 ED 错误、操作 WT 头，预算没有分配给 ET。不能将 ET 不变解释成“已经提示 ET 仍完全无效”；若要专门考察 ET，应查看单独 target=ET 的轨迹。00061 的 joint 5 轮也均操作 ED→BG 的 WT 负提示。',
           '- **00043 的 ET 原本只有 47.339%**，因 TC=75.703% 而入选。五点后 ET 达 68.132%，但仍未修好；五点 TC 达 84.563%。按患者并集报告，才不会把这种相关区域信息漏掉。',
           '- 五框的 5 例中，2 例至少一项 WT/TC/ET 退步；五轮点＋框中为 1 例。两者按每例三项均值计均为 4 例改善、1 例退步，不能只展示子组平均上升。', '',
           '## 文件与复现', '',
           '- `joint_WT_TC_ET_percent.csv`：本页主表的 45 行。',
           '- `all_targets_WT_TC_ET_percent_and_raw.csv`：同样 5 例、仅 WT/TC/ET，保留 ED/ET/NCR/joint 各自轨迹、精确原值与提示计数，不能把不同 target 拼接成一条轨迹。',
           '- `joint5_summary.csv`：均值变化和改善／退步计数。',
           '- `joint5_patient_changes.csv`：按病例三项均值及“任一区域退步”统计。',
           '- `readable_tables.html`：可在浏览器中阅读、打印的表格。',
           '- `verification.json`：完整性、来源 SHA256 及 NIfTI 重算记录。', '',
           '```bash', '/database2/chujingyi_env/nninteractive/bin/python /data02/chujingyi/brats_dataset_audit/autoprompt_review_20261111/val_results/analyze_val80.py', '```', '',
           '旧 `analysis_20261109` 同时按 WT/TC/ET/ED/NCR 筛选各自低分项，且区间写作 [0.7,0.8)；本次改成用户指定的 WT/TC/ET 患者并集及闭区间。没有恰等于 0.8 的边界病例，因此边界开闭没有改变本次入选患者。']
    (OUT / '01_低Dice病例结果.md').write_text('\n'.join(md) + '\n')
    html_parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>val80低Dice病例</title>',
        '<style>body{font:16px system-ui;margin:32px;color:#233044}table{border-collapse:collapse;margin:24px 0;width:100%;max-width:1100px}th,td{padding:9px 14px;border-bottom:1px solid #d5dce5;text-align:right}th{background:#eaf0f8}td:first-child{text-align:left}tr:nth-child(even){background:#f8fafc}h2{margin-top:40px}.note{max-width:1100px;line-height:1.7}</style>',
        '<h1>val80：初始 WT／TC／ET 任一 Dice 在 70%–80% 的 5 例</h1>',
        '<p class="note">数字单位为百分比，小数点后三位。＊为初始符合区间的区域。joint 三类共享总预算；点＋框的 5 为 5 轮、10 个标注。三种提示分别从同一初始预测开始。GT 仅用于教师提示和评价，属于模拟人工纠错。</p>']
    for title, headers, rows in tables:
        html_parts += [f'<h2>{html.escape(title)}</h2><table><thead><tr>', ''.join(f'<th>{html.escape(x)}</th>' for x in headers), '</tr></thead><tbody>']
        for row in rows:
            html_parts += ['<tr>' + ''.join(f'<td>{html.escape(str(x))}</td>' for x in row) + '</tr>']
        html_parts += ['</tbody></table>']
    html_parts += ['</html>']
    (OUT / 'readable_tables.html').write_text('\n'.join(html_parts))
    report = dict(date='2026-11-11', selection='Any baseline WT/TC/ET in closed interval [0.7,0.8]; report patient union',
        selected_cases=selected, selected_low_pairs=low_pairs, coverage=coverage, source_sha256=SOURCES,
        checks_passed=['exact fold0 val80 cohort', 'same initialization checkpoint', 'complete records and CSV',
                       'initial baselines identical across targets and conditions', 'CSV vs raw-record Dice identical',
                       'selected initial source NIfTI independently recomputed', '60 saved joint NIfTI independently recomputed'],
        selected_nifti_metrics=nifti_checks, no_training_or_inference=True,
        old_analysis_difference='previous report included ED/NCR in selection; current patient union only WT/TC/ET')
    (OUT / 'verification.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'selected': selected, 'low_pairs': low_pairs, 'summary': summary_rows}, indent=2))


if __name__ == '__main__':
    main()
