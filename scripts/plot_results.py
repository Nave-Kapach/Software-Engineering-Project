"""Generate policy comparison charts from final experiment summaries."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_RESULTS_DIR = Path("results/final_integration_2026-11-13")
DEFAULT_SUMMARY_CSV = DEFAULT_RESULTS_DIR / "summary_metrics.csv"
DEFAULT_PLOTS_DIR = DEFAULT_RESULTS_DIR / "plots"


def generate_plots(
    summary_csv: str | Path = DEFAULT_SUMMARY_CSV,
    plots_dir: str | Path = DEFAULT_PLOTS_DIR,
) -> None:
    out_dir = Path(plots_dir)

    with Path(summary_csv).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    groups = [
        ("1_system_load", "Global Load (Demand / Total Capacity)"),
        ("2_skill_overlap", "Requested Skill Overlap (fraction)"),
        ("3_speed_heterogeneity", "Operator Speed Ratio (Fastest / Slowest)"),
    ]
    # Check every destination before writing any chart, including custom outputs.
    for group_key, _ in groups:
        destination = out_dir / f"{group_key}.png"
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite existing plot: {destination}")
    out_dir.mkdir(parents=True, exist_ok=True)
    policies = ["SIM-F(PS)", "GTW", "GWU"]
    colors = {"SIM-F(PS)": "#1f77b4", "GTW": "#ff7f0e", "GWU": "#2ca02c"}

    metrics_to_plot = [
        ("fair_s", "FAIR-S: Max Operator Utilization (fraction)"),
        ("fair_t", "FAIR-T: Max Mean Relative Wait\nby Task Type (ratio)"),
        ("mean_wait_hours", "Mean Task Waiting Time (hours)"),
        ("runtime_ms", "Policy Construction + Simulation\nRuntime (ms)"),
    ]

    for group_key, x_title in groups:
        group_rows = [r for r in rows if r["experiment_group"] == group_key]
        # Only describe a shared [0, H] window if the CSV records it.
        windows = {(r.get("measurement_start"), r.get("measurement_end"),
                    r.get("measurement_duration"), r.get("time_unit")) for r in group_rows}
        horizon = None
        if len(windows) == 1:
            start, end, duration, unit = windows.pop()
            if start and end and duration and unit == "hour" and float(start) == 0 and float(end) == float(duration):
                horizon = float(duration)
        levels = list(dict.fromkeys(r["level_label"] for r in group_rows))
        x = np.arange(len(levels))
        width = 0.25

        fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)
        fig.suptitle(f"FairTask Policy Comparison — {x_title}", fontsize=13, fontweight="bold")

        for ax, (metric_prefix, y_label) in zip(axes.flat, metrics_to_plot):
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
            if metric_prefix == "fair_s" and horizon is not None:
                y_label = "FAIR-S: Max Operator Utilization\nin [0, H] (fraction)"
            ax.set_ylabel(y_label)
            ax.grid(axis="y", linestyle="--", alpha=0.4)

        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3)

        seed_counts = ", ".join(dict.fromkeys(r["num_seeds"] for r in group_rows))
        caption = f"Bars: means; error bars: sample standard deviations (seeds per bar: {seed_counts})."
        if horizon is not None:
            caption += f"\nFAIR-S window: [0, H], H={horizon:.6f} hours; waiting times include queue drain."
        fig.text(
            0.5, 0.025, caption,
            ha="center", fontsize=9,
        )
        plt.tight_layout(rect=[0, 0.075, 1, 0.90])
        fig.savefig(out_dir / f"{group_key}.png")
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", "--summary-csv", dest="summary_csv", type=Path,
        default=DEFAULT_SUMMARY_CSV, help="Input summary CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir", "--plots-dir", dest="plots_dir", type=Path,
        default=DEFAULT_PLOTS_DIR, help="PNG output directory (default: %(default)s); existing plots are never overwritten",
    )
    args = parser.parse_args(argv)
    generate_plots(args.summary_csv, args.plots_dir)
    print(f"Saved three comparison plots to {args.plots_dir} from {args.summary_csv}.")


if __name__ == "__main__":
    main()
