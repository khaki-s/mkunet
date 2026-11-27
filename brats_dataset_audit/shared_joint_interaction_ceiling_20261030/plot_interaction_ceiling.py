#!/usr/bin/env python3
"""Export a deterministic scientific figure from already computed GT oracles."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    folder = Path(__file__).resolve().parent
    report = json.loads((folder / "interaction_ceiling_summary.json").read_text())
    with (folder / "fullmodality_worstk_oracle.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    colors = {"WT": "#2864a0", "TC": "#20875e", "ET": "#ba4d38"}
    for region, color in colors.items():
        curve = [row for row in rows if row["region"] == region and int(row["perfect_cases_k"]) <= 20]
        axes[0, 0].plot([int(r["perfect_cases_k"]) for r in curve],
                        [100 * float(r["oracle_dice"]) for r in curve], label=region, color=color, lw=2)
    axes[0, 0].set(title="A. Perfectly correct the worst k cases (per region)",
                   xlabel="Number of cases replaced with perfect regional masks",
                   ylabel="Mean Dice (%)", xlim=(0, 20), ylim=(88, 100))
    axes[0, 0].legend(frameon=False)
    axes[0, 0].grid(alpha=.2)
    et = next(r for r in report["fullmodality"] if r["region"] == "ET")
    parent = report["spatial"]["parent_preserving"]
    values = [et["baseline_dice"], et["oracle_fix_all_fn"], et["oracle_fix_all_fp"],
              parent["oracle_et_keep_original_wt_tc"], parent["oracle_et_keep_original_wt_only"], 1.]
    labels = ["Baseline", "All FN\nfixed", "All FP\nfixed", "Keep WT+TC\nmasks fixed", "Keep WT\nmask fixed", "All errors\nfixed"]
    bars = axes[0, 1].bar(range(len(values)), [100*v for v in values], color=["#777777"] + ["#3e7ca7"] * 4 + ["#20875e"])
    axes[0, 1].set(title="B. Different ideal ET repair constraints", ylabel="Mean ET Dice (%)",
                   xticks=range(len(labels)), xticklabels=labels, ylim=(85, 102))
    axes[0, 1].bar_label(bars, labels=[f"{100*v:.2f}" for v in values], fontsize=9, padding=3)
    axes[0, 1].tick_params(axis="x", labelsize=9)
    component = report["spatial"]["curve"]
    axes[1, 0].plot([r["component_budget"] for r in component],
                    [100*r["mean_dice"] for r in component], color=colors["ET"], marker="o", lw=2)
    for row in component:
        axes[1, 0].annotate(f"{100*row['mean_dice']:.2f}", (row["component_budget"],100*row["mean_dice"]),
                           textcoords="offset points", xytext=(0, 7), ha="center", fontsize=10)
    axes[1, 0].set(title="C. Ideal original error-component repair (6-connected)",
                   xlabel="Maximum perfectly corrected components per case (NOT clicks)",
                   ylabel="Mean ET Dice (%)", ylim=(87, 101), xticks=[0,1,3,5])
    axes[1, 0].grid(alpha=.2)
    worst = report["worst20_et_cases"][:10]
    labels = [r["case_id"].replace("BraTS2021_", "") for r in worst]
    axes[1, 1].barh(labels[::-1], [100*r["dice"] for r in worst][::-1], color=colors["ET"])
    axes[1, 1].set(title="D. Ten lowest ET Dice cases before correction", xlabel="ET Dice (%)", xlim=(0, 100))
    fig.suptitle("LegacyV2 | test100 | four modalities | retrospective GT oracles\n"
                 "Ideal repairs use ground truth; these are not trained-model or real-click results", fontsize=14)
    fig.savefig(folder / "interaction_ceiling.png", dpi=180)
    fig.savefig(folder / "interaction_ceiling.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
