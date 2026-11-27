"""Read only saved history/resources; write an honest pilot report, never read GT."""
import json
from pathlib import Path

ROOT=Path('/data02/chujingyi/brats_dataset_audit/foundation_autoprompt_20261113/sam_domain_20261117')
RUN=ROOT/'pilot_train16_val8_decoder_v1'
VERIFY=ROOT/'verification'


def main():
    history=json.loads((RUN/'history.json').read_text())
    resources=json.loads((RUN/'resources_rank0.json').read_text())
    if len(history)!=8 or history[-1]['epoch']!=8:
        raise ValueError('Expected the full fixed 8-epoch pilot before summarizing')
    rows=[]
    for entry in history:
        selected=entry['validation']['selected']
        nonzero=max((r for r in entry['validation']['candidates']if r['alpha']>0),
                    key=lambda r:r['regions']['WT']['mean_gain_pp'])
        rows.append({'epoch':entry['epoch'],'train_loss':entry['train_loss'],
                     'selected_alpha':selected['alpha'],
                     'WT_gain_pp':selected['regions']['WT']['mean_gain_pp'],
                     'TC_gain_pp':selected['regions']['TC']['mean_gain_pp'],
                     'ET_gain_pp':selected['regions']['ET']['mean_gain_pp'],
                     'best_nonzero_alpha':nonzero['alpha'],
                     'best_nonzero_WT_gain_pp':nonzero['regions']['WT']['mean_gain_pp'],
                     'optimizer_steps':entry['optimizer_steps_across_ranks'],
                     'amp_skips':entry['overflow_skips_across_ranks'],
                     'peak_allocated_gib':entry['peak_cuda_allocated_gib']})
    # Python max keeps the first tie, matching gain>best checkpoint updates.
    best=max(history,key=lambda e:e['validation']['selected']['regions']['WT']['mean_gain_pp'])
    selected=best['validation']['selected'];positive=selected['regions']['WT']['mean_gain_pp']>0
    report={'schema':'sam_domain_pilot16_training_summary_v1',
            'experiment':'fixed first16 train / first8 validation, 8 epochs, pretrained SAM3 decoder adaptation',
            'full_train320':False,'full_val80':False,'test100_used':False,
            'gt_read_by_this_report':False,'positive_validation_pilot':positive,
            'selected_epoch':best['epoch'],'selected_alpha':selected['alpha'],
            'regions':selected['regions'],'epochs':rows,'resources':resources,
            'history_path':str(RUN/'history.json'),
            'qualification':'These eight validation patients selected the checkpoint/global alpha. This is not full-val80 confirmation or unseen-test improvement.',
            'tc_et_interpretation':'WT-only composition preserves original TC and ET exactly; unchanged TC/ET are not improvements.'}
    (VERIFY/'pilot16_training_summary.json').write_text(json.dumps(report,indent=2))
    status=('观察到val8的WT均值提升；仍需完整val80复核。'if positive else
            '未观察到可部署的WT提升；α=0仅保留原mask，不能将零变化称作提升。')
    lines=['# SAM3域适配 train16/val8 实测记录','',status,'',
           '这是固定前16个训练病例、前8个验证病例的诊断试验。训练集用于反向传播；val8用于选择同一个checkpoint和全局融合α。没有运行test100。',
           '',f'选择epoch {best["epoch"]}，全局α={selected["alpha"]}。SAM使用完整原生切片和官方1008输入；本次单卡effective batch=8。多卡正确性由独立train4/val4试验验证。','',
           '| 区域 | 原mask Dice (%) | 选定结果 Dice (%) | 变化 (pp) | 改善病例比例 | 退步病例比例 |',
           '|---|---:|---:|---:|---:|---:|']
    for head in ('WT','TC','ET','ED','NCR'):
        r=selected['regions'][head]
        lines.append(f'| {head} | {r["baseline_pct"]:.3f} | {r["final_pct"]:.3f} | {r["mean_gain_pp"]:+.3f} | {100*r["improved_fraction"]:.1f}% | {100*r["worsened_fraction"]:.1f}% |')
    lines+=['','TC、ET原区域被WT-only融合规则严格保留。其不退步是该受限实验的结构性质，不能作为SAM改善TC/ET的证据。','',
            '| Epoch | 训练损失 | 选择α | WT变化pp | 最佳非零α | 对应WT变化pp | AMP跳步 | 峰值显存GiB |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["epoch"]} | {r["train_loss"]:.6f} | {r["selected_alpha"]:.2f} | {r["WT_gain_pp"]:+.6f} | {r["best_nonzero_alpha"]:.2f} | {r["best_nonzero_WT_gain_pp"]:+.6f} | {r["amp_skips"]} | {r["peak_allocated_gib"]:.3f} |')
    lines+=['','原始证据：`pilot_train16_val8_decoder_v1/history.json`、`resources_rank0.json`。后续GT-free predict与独立score由单独命令执行。',
            '', '官方接口对齐核验位于`sam_decoder_official_parity_cpu.json`：真实缓存特征、相同提示下二值结果100%一致。GPU3请求被资源审批拒绝，实际采用CPU完成该核验，没有将CPU结果称为GPU数值核验。','']
    (VERIFY/'pilot16_training_summary.md').write_text('\n'.join(lines))
    print(json.dumps({'positive_validation_pilot':positive,'epoch':best['epoch'],
                      'alpha':selected['alpha'],'WT_gain_pp':selected['regions']['WT']['mean_gain_pp']},indent=2))


if __name__=='__main__':main()
