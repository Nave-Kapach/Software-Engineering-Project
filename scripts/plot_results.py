"""Generate comparison charts from results/summary_metrics.csv."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def generate_plots(
    summary_csv: str | Path = "results/summary_metrics.csv",
    plots_dir: str | Path = "results/plots",
) -> None:
    out_dir = Path(plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with Path(summary_csv).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    groups = [
        ("1_system_load", "System Load (Demand-to-Capacity Ratio)"),
        ("2_skill_overlap", "Operator Skill Overlap Fraction"),
        ("3_speed_heterogeneity", "Operator Speed Heterogeneity Ratio"),
    ]
    policies = ["SIM-F(PS)", "GTW", "GWU"]
    colors = {"SIM-F(PS)": "#1f77b4", "GTW": "#ff7f0e", "GWU": "#2ca02c"}

    metrics_to_plot = [
        ("fair_s", "FAIR-S: Max Operator Utilization (fraction)", "fair_s"),
        ("fair_t", "FAIR-T: Max Relative Task Waiting Time (ratio)", "fair_t"),
        ("mean_wait_hours", "Mean Task Waiting Time (hours)", "mean_wait"),
        ("runtime_ms", "Simulation + Policy Runtime (ms)", "runtime"),
    ]

    for group_key, x_title in groups:
        group_rows = [r for r in rows if r["experiment_group"] == group_key]
        levels = list(dict.fromkeys(r["level_label"] for r in group_rows))
        x = np.arange(len(levels))
        width = 0.25

        fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)
        fig.suptitle(f"FairTask Policy Comparison — {x_title}", fontsize=13, fontweight="bold")

        for ax, (metric_prefix, y_label, _) in zip(axes.flat, metrics_to_plot):
            for idx, policy in enumerate(policies):
                means = []
                stds = []
                for lvl in levels:
                    match = next(
                        r for r in group_rows
                        if r["level_label"] == lvl and r["policy"] == policy
                    )
                    means.append(float(match[f"{metric_prefix}_mean"]))
                    stds.append(float(match[f"{metric_prefix}_std"]))

                offset = (idx - 1) * width
                ax.bar(
                    x + offset,
                    means,
                    width,
                    yerr=stds,
                    capsize=4,
                    label=policy,
                    color=colors[policy],
                    alpha=0.9,
                )

            ax.set_xticks(x)
            ax.set_xticklabels(levels)
            ax.set_xlabel(x_title)
            ax.set_ylabel(y_label)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.legend()

        plt.tight_layout(rect=[0, 0.02, 1, 0.96])
        fig.savefig(out_dir / f"{group_key}.png")
        plt.close(fig)


if __name__ == "__main__":
    generate_plots()
    print("Saved comparison plots to results/plots/.")