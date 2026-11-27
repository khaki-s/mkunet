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
        verify_routes(rows, model)
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert manifest['status'] == 'complete'
        all_routing[model] = manifest['contract']['provenance']['checkpoint_sha256']
        record_json(folder / 'manifest.json')
        record_json(folder.parent / 'agent_experiment.json')
        record_json(folder.parent / 'debug.json')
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


    same_cases = {}
    training_source_checks = {}
    current_src=Path('/data02/chujingyi/nnUNet/nnunetv2/utilities/brats2021_audit_v2')
    for model, trainer in MODELS.items():
        folder = RESULTS / (trainer + '__nnUNetPlans__3d_fullres') / 'fold_0'
        contract = json.loads((folder / 'agent_experiment.json').read_text())
        saved_sources=record_json(folder/'agent_v2_source_hashes.json')
        relevant=[k for k in saved_sources if ('generalist/' in k or 'shared_joint/' in k or k in ['agent_v1/trainer.py','baseline/trainer.py','baseline/blocks.py','agent_v2/trainer.py'])]
        training_source_checks[model]={k:hashlib.sha256((current_src/k).read_bytes()).hexdigest()==saved_sources[k] for k in relevant}
        assert all(training_source_checks[model].values())
        same_cases[model] = sorted({r['case_id'] for r in read(folder / 'test100_15_modalities/routing_per_case.csv')})
        assert contract['options']['conditional_beta'] is False
        assert contract['options']['include_self'] is False
        assert contract['options']['output_gate'] is False
    assert same_cases['Independent G'] == same_cases['SharedJoint']
    expansion=[]
    for code in CODES:
        for head in HEADS:
            j = lookup['SharedJoint',code,head,'Joint']
            g = lookup['Independent G',code,head,'Generalist']
            expansion.append(dict(mask_code=code,region=head,
                independent_raw_J=1-g['beta'],
                shared_raw_J_expanded=1-j['beta']+j['effective_weight'],
                shared_delta_J_multiplier=0.1*j['effective_weight']))
    write('shared_raw_joint_expansion.csv', expansion)
    src=Path('/data02/chujingyi/nnUNet/nnunetv2')
    for rel in ['utilities/brats2021_audit_v2/agent_v2/generalist/blocks.py',
                'utilities/brats2021_audit_v2/agent_v2/generalist/network.py',
                'utilities/brats2021_audit_v2/agent_v2/generalist/trainer.py',
                'utilities/brats2021_audit_v2/agent_v2/shared_joint/network.py',
                'utilities/brats2021_audit_v2/agent_v2/shared_joint/trainer.py',
                'utilities/brats2021_audit_v2/agent_v1/trainer.py',
                'utilities/brats2021_audit_v2/baseline/trainer.py',
                'utilities/brats2021_audit_v2/baseline/blocks.py',
                'training/nnUNetTrainer/variants/brats2021_audit/nnUNetTrainer_BraTSAgentGeneralistV2Loss300.py']:
        path=src/rel
        sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    payload=dict(created_utc=datetime.now(timezone.utc).isoformat(),
        routing_checkpoint_sha256=all_routing,source_sha256=sources,training_source_sha_matches=training_source_checks,
        n_cases_each=100,n_masks_each=15,rows_each=22500,
        checks=['unique case-mask-region-expert keys','same test cohort',
                'same beta across all cases and masks per model/head',
                'missing physical expert weights exactly zero',
                'per-case routing sum=1','effective=beta*weight',
                'effective sum plus joint bypass=1',
                'manifest complete','actual legacy options verified'],
        interpretation='Case-averaged output-path coefficients, not causal contribution or attention alpha',
        no_training_or_inference=True)
    (OUT/'provenance.json').write_text(json.dumps(payload,indent=2)+'\n')
    artifacts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.suffix in ('.csv','.png','.pdf','.svg')}
    (OUT/'artifact_checksums.json').write_text(json.dumps(artifacts,indent=2)+'\n')
    print(json.dumps({'checks':'passed','models':list(MODELS),'files':len(artifacts),'output':str(OUT)}))


def record_json(path):
    blob=path.read_bytes()
    sources[str(path)]=hashlib.sha256(blob).hexdigest()
    return json.loads(blob)


def verify_routes(rows, model):
    assert len(rows)==100*15*3*5
    keys=set()
    grouped=defaultdict(list)
    betas=defaultdict(set)
    fifth='Generalist' if model=='Independent G' else 'Joint'
    for r in rows:
        code=int(r['mask_code']); head=r['region']; expert=r['modality']
        key=(r['case_id'],code,head,expert)
        assert key not in keys
        keys.add(key)
        grouped[key[:3]].append(r)
        w=float(r['weight']); b=float(r['beta']); eff=float(r['effective_weight'])
        assert all(math.isfinite(v) for v in (w,b,eff))
        assert 0<=w<=1 and 0<b<1
        assert abs(eff-b*w)<1e-7
        assert abs(float(r['joint_weight'])-(1-b))<1e-7
        if expert!=fifth:
            present=bool(code & (1<<['T1','T1ce','T2','FLAIR'].index(expert)))
            assert bool(int(r['present']))==present
            if not present: assert w==0 and eff==0
        else: assert int(r['present'])==1
        betas[head].add(b)
    for rs in grouped.values():
        assert len(rs)==5
        assert abs(sum(float(r['weight']) for r in rs)-1)<1e-6
        assert abs(sum(float(r['effective_weight']) for r in rs)+float(rs[0]['joint_weight'])-1)<1e-6
    assert all(len(v)==1 for v in betas.values())


if __name__=='__main__':
    main()
