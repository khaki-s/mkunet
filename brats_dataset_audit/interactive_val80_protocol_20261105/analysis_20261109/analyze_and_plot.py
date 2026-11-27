"""Read saved routing and completed val80 metrics; export auditable tables/figures."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
RESULTS = Path('/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021')
MODELS = {'Independent G': 'nnUNetTrainer_BraTSAgentGeneralistLegacyV2Loss300',
          'SharedJoint': 'nnUNetTrainer_BraTSAgentSharedJointLegacyV2Loss300'}
CODES = [8, 1, 2, 4, 9, 10, 12, 3, 5, 6, 11, 13, 14, 7, 15]
REGIONS = ['WT', 'TC', 'ET', 'ED', 'NCR']
HEADS = ['ET', 'TC', 'WT']
EXPERTS = ['FLAIR', 'T1', 'T1ce', 'T2']
KINDS = {'point': 'val80_points', 'box': 'val80_boxes', 'point_box': 'val80_point_box'}
EPS = 1e-6
sources = {}


def read(p):
    blob = p.read_bytes()
    sources[str(p)] = hashlib.sha256(blob).hexdigest()
    return list(csv.DictReader(blob.decode().splitlines()))


def write(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def finite(s):
    try:
        return math.isfinite(float(s))
    except (ValueError, TypeError):
        return False


def avg(xs):
    return float(np.mean(list(xs)))


def save(fig, name):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def mask_label(code):
    return ''.join('●' if code & (1 << i) else '○' for i in [3, 0, 1, 2])


def main():
    weights, full, beta_rows = [], [], []
    all_routing = {}
    for model, trainer in MODELS.items():
        folder = RESULTS / (trainer + '__nnUNetPlans__3d_fullres') / 'fold_0' / 'test100_15_modalities'
        rows = read(folder / 'routing_per_case.csv')
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert manifest['status'] == 'complete'
        all_routing[model] = manifest['contract']['provenance']['checkpoint_sha256']
        grouped = defaultdict(list)
        for r in rows:
            grouped[int(r['mask_code']), r['region'], r['modality']].append(r)
        fifth = 'Generalist' if model == 'Independent G' else 'Joint'
        for code in CODES:
            for head in HEADS:
                b = None
                route_sum = 0.
                effective_sum = 0.
                for expert in [*EXPERTS, fifth]:
                    rs = grouped[code, head, expert]
                    assert len(rs) == 100 and len({r['case_id'] for r in rs}) == 100
                    w = avg(float(r['weight']) for r in rs)
                    eff = avg(float(r['effective_weight']) for r in rs)
                    b = avg(float(r['beta']) for r in rs)
                    assert max(float(r['beta']) for r in rs) - min(float(r['beta']) for r in rs) < 1e-6
                    route_sum += w
                    effective_sum += eff
                    weights.append(dict(model=model, mask_code=code, region=head, expert=expert,
                                        n_cases=len(rs), weight=w, beta=b, effective_weight=eff,
                                        joint_bypass=1-b))
                    if code == 15:
                        full.append(dict(model=model, region=head, path=expert, conditional_weight=w,
                                         effective_weight=eff, beta=b))
                assert abs(route_sum - 1) < 1e-6 and abs(effective_sum - b) < 1e-6
                if code == 15:
                    beta_rows.append(dict(model=model, region=head, beta=b, joint_bypass=1-b))
                    full.append(dict(model=model, region=head, path='J bypass', conditional_weight='',
                                     effective_weight=1-b, beta=b))
    write('weights_by_mask.csv', weights)
    write('fullmodality_path_coefficients.csv', full)
    write('beta.csv', beta_rows)
    lookup = {(r['model'], r['mask_code'], r['region'], r['expert']): r for r in weights}

    plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
    for effective in [False, True]:
        fig, axes = plt.subplots(2, 3, figsize=(15.8 if effective else 14.2, 12.0))
        for row, model in enumerate(MODELS):
            fifth = 'Generalist' if model == 'Independent G' else 'Joint'
            nodes = [*EXPERTS, fifth]
            for col, head in enumerate(HEADS):
                ax = axes[row, col]
                matrix = np.array([[lookup[model, code, head, e]['effective_weight' if effective else 'weight'] for e in nodes] for code in CODES])
                labels = [*EXPERTS, 'G' if row == 0 else 'J node']
                if effective:
                    bypass = np.array([1-lookup[model, code, head, fifth]['beta'] for code in CODES])
                    matrix = np.column_stack((bypass, matrix))
                    labels = ['J bypass', *labels]
                im = ax.imshow(matrix, vmin=0, vmax=1, cmap='YlGn', aspect='auto')
                for y in range(15):
                    for x in range(matrix.shape[1]):
                        v = matrix[y, x]
                        ax.text(x, y, f'{v:.2f}', ha='center', va='center', fontsize=10,
                                color='white' if v > .64 else '#173832')
                ax.set_xticks(range(len(labels)), labels, rotation=30, ha='left')
                ax.xaxis.tick_top()
                ys = [f'{i+1:>2}  {mask_label(code)}' for i, code in enumerate(CODES)]
                ax.set_yticks(range(15), ys if col == 0 else [str(i+1) for i in range(15)])
                if col == 0:
                    ax.set_ylabel(model, fontsize=12, fontweight='bold')
                ax.text(.5, 1.21, f'{head}   beta={lookup[model, 15, head, fifth]["beta"]:.3f}',
                        transform=ax.transAxes, ha='center', va='bottom', fontsize=12, fontweight='bold')
                ax.set_xticks(np.arange(-.5, matrix.shape[1], 1), minor=True)
                ax.set_yticks(np.arange(-.5, 15, 1), minor=True)
                ax.grid(which='minor', color='white', lw=1)
                ax.tick_params(which='minor', bottom=False, left=False)
                for spine in ax.spines.values():
                    spine.set_visible(False)
        fig.subplots_adjust(left=.115, right=.93, top=.82, bottom=.075, wspace=.20, hspace=.42)
        cax = fig.add_axes([.95, .17, .012, .64])
        fig.colorbar(im, cax=cax)
        what = 'Actual fusion path coefficients: [1-beta, beta*w]' if effective else 'Conditional expert routing weights w (backbone bypass excluded)'
        fig.suptitle(what, fontsize=16, fontweight='bold', y=.98)
        fig.text(.5, .94, 'Row availability bits: FLAIR / T1 / T1ce / T2. Filled = present. Same row order as supplied example.', ha='center', fontsize=10)
        fig.text(.5, .027, 'test100, best checkpoints; equal mean of 100 case-level window/TTA summaries per mask. Rounded cells may not sum to 1.', ha='center', fontsize=9)
        if effective:
            fig.text(.5, .009, 'SharedJoint: J bypass and J node share the same backbone parameters; coefficients describe paths, not causal attribution.', ha='center', fontsize=9)
        save(fig, 'routing_effective_paths' if effective else 'routing_conditional')

    # A compact full-modality comparison keeps the two SharedJoint paths visible.
    fig, axes = plt.subplots(1, 3, figsize=(14.3, 4.6))
    path_order = ['J bypass', *EXPERTS, 'fifth']
    colors = ['#3c566e', '#4fa872', '#d9b767', '#ce7257', '#8d9bcb', '#9ccf83']
    for ax, head in zip(axes, HEADS):
        for y, model in enumerate(MODELS):
            fifth = 'Generalist' if model == 'Independent G' else 'Joint'
            vals = [1-lookup[model,15,head,fifth]['beta']] + [lookup[model,15,head,e]['effective_weight'] for e in [*EXPERTS,fifth]]
            left = 0.
            for path_index, (val, color) in enumerate(zip(vals, colors)):
                ax.barh(y, val, left=left, color=color, edgecolor='white', height=.5)
                if val > .12:
                    ax.text(left+val/2, y, f'{val:.3f}', ha='center', va='center', fontsize=8,
                            color='white' if path_index == 0 else '#173832')
                left += val
        ax.set_yticks([0,1], list(MODELS))
        ax.invert_yaxis()
        ax.set_xlim(0,1)
        ax.set_title(head)
        ax.set_xlabel('Fusion coefficient')
    handles = [plt.Rectangle((0,0),1,1,color=c) for c in colors]
    fig.legend(handles, ['J bypass','FLAIR','T1','T1ce','T2','G / J node'], loc='lower center', ncol=6, frameon=False)
    fig.suptitle('Full modalities: independent G vs SharedJoint', fontweight='bold')
    fig.tight_layout(rect=[0,.12,1,.94])
    save(fig, 'fullmodality_coefficients')

    # Validate complete, matching cohorts before selecting a baseline-defined subgroup.
    index, run_info, overall = {}, {}, []
    reference_baselines = {}
    for kind, directory in KINDS.items():
        folder = BASE / 'runs' / 'local_v2_pointbox' / directory
        run = json.loads((folder/'run.json').read_text())
        summary = json.loads((folder/'summary.json').read_text())
        assert run['status'] == 'complete' and summary['valid_for_full_cohort_reporting']
        rs = read(folder/'per_case_metrics.csv')
        assert len(rs) == 80*4*4*5
        for r in rs:
            key = kind, r['target'], r['case_id'], r['region'], int(r['budget'])
            assert key not in index
            index[key] = r
            if int(r['budget']) == 0 and finite(r['dice']):
                bkey = r['case_id'], r['region']
                value = float(r['dice'])
                if bkey in reference_baselines:
                    assert abs(value-reference_baselines[bkey]) < 1e-12
                reference_baselines[bkey] = value
            if finite(r['dice']) and finite(r['baseline_dice']):
                assert abs(float(r['delta_pp']) - 100*(float(r['dice'])-float(r['baseline_dice']))) < 1e-9
        groups = read(folder/'region_summary.csv')
        for r in groups:
            selected = [v for (k,t,c,re,b),v in index.items() if k==kind and t==r['target'] and re==r['region'] and b==int(r['budget']) and finite(v['dice'])]
            assert len(selected) == int(r['dice_valid_n'])
            if selected:
                assert abs(avg(float(x['dice']) for x in selected)-float(r['dice_mean'])) < 1e-10
            overall.append(r)
        run_info[kind] = dict(status=run['status'], n_cases=len(run['case_ids']),
                              identity=run['identity'], gt_usage=summary['gt_usage'],
                              budget_unit=summary['budget_unit'], annotations_per_round=summary['annotations_per_round'])
    write('val80_all_region_summary.csv', overall)

    low = sorted([(case, region, base) for (case,region),base in reference_baselines.items() if .7<=base<.8], key=lambda v:(REGIONS.index(v[1]),v[0]))
    wide, long = [], []
    for case, region, base in low:
        row = dict(case_id=case, region=region, baseline=base)
        for kind in KINDS:
            for budget in [1,3,5]:
                r = index[kind,'joint',case,region,budget]
                row[f'{kind}_{budget}'] = r['dice']
                row[f'{kind}_{budget}_delta_pp'] = r['delta_pp']
            row[kind+'_5_actual_points'] = index[kind,'joint',case,region,5]['actual_points']
            row[kind+'_5_actual_boxes'] = index[kind,'joint',case,region,5]['actual_boxes']
        wide.append(row)
        for kind in KINDS:
            for target in ['ED','ET','NCR','joint']:
                for budget in [0,1,3,5]:
                    long.append(index[kind,target,case,region,budget])
    write('baseline_070_080_joint_wide.csv', wide)
    write('baseline_070_080_all_targets_long.csv', long)
    grouped = []
    for target in ['ED','ET','NCR','joint']:
        for region in REGIONS:
            cohort = [(case,base) for case,re,base in low if re==region]
            for kind in KINDS:
                for budget in [1,3,5]:
                    rs = [index[kind,target,case,region,budget] for case,_ in cohort]
                    ds = np.array([float(r['dice'])-base for r,(_,base) in zip(rs,cohort)])
                    grouped.append(dict(target=target,region=region,prompt_kind=kind,budget=budget,n=len(rs),
                                        baseline_mean=avg(base for _,base in cohort),dice_mean=avg(float(r['dice']) for r in rs),
                                        delta_pp=avg(ds)*100,improved=int((ds>EPS).sum()),degraded=int((ds<-EPS).sum()),unchanged=int((abs(ds)<=EPS).sum())))
    write('baseline_070_080_summary.csv', grouped)
    bins = [(0,.7,'below_0.7'),(.7,.8,'0.7_to_0.8'),(.8,.9,'0.8_to_0.9'),(.9,1.00000001,'0.9_to_1.0')]
    bin_rows=[]
    for region in REGIONS:
        for lo,hi,label in bins:
            cohort=[(case,b) for (case,re),b in reference_baselines.items() if re==region and lo<=b<hi]
            for kind in KINDS:
                rs=[index[kind,'joint',case,region,5] for case,_ in cohort]
                paired=[(r,b) for r,(_,b) in zip(rs,cohort) if finite(r['dice'])]
                if paired:
                    ds=np.array([float(r['dice'])-b for r,b in paired])
                    bin_rows.append(dict(region=region,baseline_bin=label,prompt_kind=kind,n=len(paired),baseline_mean=avg(b for _,b in paired),dice_mean=avg(float(r['dice']) for r,_ in paired),delta_pp=avg(ds)*100,improved=int((ds>EPS).sum()),degraded=int((ds<-EPS).sum())))
    write('baseline_bins_joint5.csv',bin_rows)

    fig, ax = plt.subplots(figsize=(9.6,7.6))
    vals=np.array([[float(r[k+'_5_delta_pp']) for k in KINDS] for r in wide])
    lim=max(1,float(abs(vals).max()))
    im=ax.imshow(vals,cmap='RdYlGn',norm=TwoSlopeNorm(0,vmin=-lim,vmax=lim),aspect='auto')
    for y in range(len(wide)):
        for x in range(3):
            ax.text(x,y,f'{vals[y,x]:+.2f}',ha='center',va='center',fontsize=10)
    ax.set_xticks(range(3),['5 points','5 boxes','5 rounds: point + box'])
    ax.set_yticks(range(len(wide)),[f'{r["case_id"].replace("BraTS2021_","")} {r["region"]}  ({r["baseline"]:.3f})' for r in wide])
    ax.set_title('Baseline Dice in [0.70, 0.80): joint budget 5\nDice change in percentage points; GT-oracle prompts',fontweight='bold')
    fig.colorbar(im,ax=ax,label='Dice change (pp)')
    fig.tight_layout()
    save(fig,'low_dice_joint5_changes')

    provenance=dict(created_utc=datetime.now(timezone.utc).isoformat(),routing_checkpoint_sha256=all_routing,
                    source_sha256=sources,run_info=run_info,low_dice_interval='0.70 <= baseline Dice < 0.80',
                    low_dice_case_region_pairs=len(low),low_dice_unique_patients=len({c for c,_,_ in low}),
                    validation_rows=19200,region_summary_rows_verified=len(overall),
                    checks='passed: complete 80-case cohorts, equal baselines, unique keys, deltas, summary means, routing normalization',
                    no_training_or_inference=True)
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2,ensure_ascii=False)+'\n')
    print('LOW_COHORT',len(low),'pairs',len({c for c,_,_ in low}),'patients')
    print('Checks passed; exported routing, coefficients, val80 subgroup tables and four figure sets.')


if __name__ == '__main__':
    main()
