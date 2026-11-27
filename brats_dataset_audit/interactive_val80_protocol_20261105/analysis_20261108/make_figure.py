"""Export scientific comparison figures from audited CSVs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

P = Path(__file__).resolve().parent
rows = list(csv.DictReader((P / 'all_models_metrics.csv').open()))
stats = list(csv.DictReader((P / 'paired_patient_bootstrap.csv').open()))
names = ['AgentCommV2Loss300', 'AgentGeneralistLegacyLocalV2Loss300',
         'AgentSharedJointLegacyV2Loss300', 'AgentGeneralistLegacyV2Loss300',
         'AgentGeneralistFullSizeLegacyV2Loss300']
labels = ['4 specialists', 'Independent G, local control', 'SharedJoint',
          'Independent small G', 'Independent full-size G']
colors = ['#3f647e', '#8c9299', '#d2854e', '#157f77', '#8d64a7']
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={'width_ratios': [1, 1, 1.1]})
for ax, scope, title in zip(axes[:2], ['full', 'all15'], ['Full modalities: test100', 'All 15 modality subsets: test100']):
    for i, (name, label, color) in enumerate(zip(names, labels, colors)):
        row = next(r for r in rows if r['model'] == name and r['split'] == 'test100_15_modalities' and r['scope'] == scope)
        y = np.arange(3) + (i - 2) * .115
        ax.scatter([100 * float(row[k]) for k in ['WT', 'TC', 'ET']], y, color=color, s=35, label=label)
    ax.set_yticks(range(3), ['WT', 'TC', 'ET'])
    ax.invert_yaxis()
    ax.set_xlabel('Mean Dice (%)')
    ax.set_title(title, fontsize=12)
    ax.grid(axis='x', alpha=.2)
ax = axes[2]
for i, (scope, color) in enumerate([('full', '#157f77'), ('all15', '#d2854e')]):
    rs = [next(r for r in stats if 'SharedJoint' in r['comparison'] and r['split'] == 'test100_15_modalities' and r['scope'] == scope and r['region'] == k) for k in ['WT', 'TC', 'ET', 'ED', 'NCR']]
    x = np.array([float(r['delta_pp']) for r in rs])
    lo, hi = np.array([float(r['ci_low_pp']) for r in rs]), np.array([float(r['ci_high_pp']) for r in rs])
    ax.errorbar(x, np.arange(5) + (i - .5) * .17, xerr=np.stack((x-lo, hi-x)), fmt='o', capsize=3, color=color, label=scope)
ax.axvline(0, color='#555555', lw=.8)
ax.set_yticks(range(5), ['WT', 'TC', 'ET', 'ED', 'NCR'])
ax.invert_yaxis()
ax.set_title('Independent small G minus SharedJoint', fontsize=12)
ax.set_xlabel('Dice difference (percentage points)')
ax.grid(axis='x', alpha=.2)
ax.legend(frameon=False)
handles, lab = axes[0].get_legend_handles_labels()
fig.legend(handles, lab, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.45, -.005))
fig.text(.5, .005, 'Existing best checkpoints, one training seed. 95% percentile bootstrap: 20,000 patient resamples; exploratory, unadjusted.', ha='center', fontsize=8, color='#555555')
fig.tight_layout(rect=(0, .11, 1, 1))
for ext in ['png', 'pdf', 'svg']:
    fig.savefig(P / ('model_comparison.' + ext), dpi=180, bbox_inches='tight')
plt.close(fig)
