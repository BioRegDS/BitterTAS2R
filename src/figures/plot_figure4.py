#!/usr/bin/env python3
"""Generate Figure 4: receptor panel size and selection strategy."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "results/methods_2_5_reproduction/all_panel_metrics.csv"
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)

THRESHOLDS = ["0p6", "0p7"]
PANEL_SIZES = [1, 3, 5, 10, 25]

COLORS = {
    "Importance": "#D98B42",
    "Random": "#4F8BC9",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_figure(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def validate(df):
    required = {
        "threshold", "seed", "repeat",
        "method", "n_receptors", "auc",
    }
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")

    if len(df) != 300:
        raise ValueError(f"Expected 300 rows, got {len(df)}")

    keys = [
        "threshold", "seed", "repeat",
        "method", "n_receptors",
    ]
    if df.duplicated(keys).any():
        raise ValueError("Duplicate evaluation rows")

    if set(df.threshold) != set(THRESHOLDS):
        raise ValueError("Unexpected Butina thresholds")

    if set(df.method) != {"Importance", "Random"}:
        raise ValueError("Unexpected selection methods")

    if set(df.n_receptors) != set(PANEL_SIZES):
        raise ValueError("Unexpected receptor panel sizes")


def main():
    df = pd.read_csv(INPUT)
    validate(df)

    # Average Random repeats within each outer split first.
    per_split = (
        df.groupby(
            ["threshold", "seed", "method", "n_receptors"],
            as_index=False,
        )["auc"]
        .mean()
    )

    # Five seeds per threshold, rather than treating Random
    # repetitions as independent data splits.
    summary = (
        per_split.groupby(
            ["threshold", "method", "n_receptors"]
        )["auc"]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.to_csv(
        OUT / "figure4_panel_performance.csv",
        index=False,
    )

    # Paired Importance - Random comparison.
    wide = per_split.pivot(
        index=["threshold", "seed", "n_receptors"],
        columns="method",
        values="auc",
    ).reset_index()

    wide["difference"] = (
        wide["Importance"] - wide["Random"]
    )

    wide.to_csv(
        OUT / "figure4_importance_vs_random.csv",
        index=False,
    )

    # ---------------------------------------------------
    # Figure 4A: Performance by panel size.
    # ---------------------------------------------------
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4.2), sharey=True
    )

    x = np.arange(len(PANEL_SIZES))

    for ax, threshold in zip(axes, THRESHOLDS):
        for method in ["Importance", "Random"]:
            sub = (
                summary[
                    (summary.threshold == threshold)
                    & (summary.method == method)
                ]
                .set_index("n_receptors")
                .reindex(PANEL_SIZES)
            )

            ax.errorbar(
                x,
                sub["mean"].to_numpy(),
                yerr=sub["std"].to_numpy(),
                fmt="o-",
                color=COLORS[method],
                linewidth=1.8,
                markersize=5,
                capsize=3,
                label=method,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(PANEL_SIZES)
        ax.set_xlabel("Number of TAS2R receptors")
        ax.set_ylabel("ROC-AUC")
        ax.set_title(
            f"Butina {threshold.replace('p', '.')}",
            fontweight="bold",
        )
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.03),
    )

    fig.tight_layout(rect=[0, 0.10, 1, 1])
    save_figure(fig, "Figure4A")

    # ---------------------------------------------------
    # Figure 4B: Paired Importance - Random difference.
    # ---------------------------------------------------
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4.2), sharey=True
    )

    for ax, threshold in zip(axes, THRESHOLDS):
        sub = wide[wide.threshold == threshold]

        for i, n_receptors in enumerate(PANEL_SIZES):
            values = (
                sub[sub.n_receptors == n_receptors]
                .sort_values("seed")["difference"]
                .to_numpy()
            )

            if len(values) != 5:
                raise ValueError(
                    f"Expected 5 seeds: {threshold}, {n_receptors}"
                )

            mean = values.mean()
            sd = values.std(ddof=1)

            jitter = np.linspace(-0.12, 0.12, len(values))

            ax.scatter(
                np.full(len(values), i) + jitter,
                values,
                s=22,
                color="#79A9CC",
                alpha=0.85,
                zorder=3,
            )

            ax.errorbar(
                i, mean, yerr=sd,
                fmt="o",
                color="#17365D",
                markersize=7,
                linewidth=1.5,
                capsize=4,
                zorder=4,
            )

        ax.axhline(
            0,
            linestyle="--",
            color="#777777",
            linewidth=1,
        )

        ax.set_xticks(x)
        ax.set_xticklabels(PANEL_SIZES)
        ax.set_xlabel("Number of TAS2R receptors")
        ax.set_ylabel(
            "ROC-AUC difference\n(Importance - Random)"
        )
        ax.set_title(
            f"Butina {threshold.replace('p', '.')}",
            fontweight="bold",
        )
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    fig.tight_layout()
    save_figure(fig, "Figure4B")

    print("\n=== Mean ROC-AUC by panel size ===")
    print(summary.round(4).to_string(index=False))

    print("\n=== Importance - Random paired difference ===")
    difference_summary = (
        wide.groupby(["threshold", "n_receptors"])
        ["difference"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    print(difference_summary.round(4).to_string(index=False))

    print("\n=== Verification ===")
    print("Input rows:", len(df))
    print("Per-split rows:", len(per_split))
    print("Paired rows:", len(wide))
    print("PASS: Figure 4 generated")
    print("Saved to:", OUT)


if __name__ == "__main__":
    main()
