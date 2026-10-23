#!/usr/bin/env python3
"""Generate Figure 3: TAS2R importance and selection stability."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "results/methods_2_5_reproduction"
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)

THRESHOLDS = ["0p6", "0p7"]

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


def main():
    importance = pd.read_csv(
        INPUT_DIR / "all_panel_receptor_importance.csv"
    )

    frequency = pd.read_csv(
        INPUT_DIR / "step47_analysis/receptor_selection_frequency.csv"
    )

    required_imp = {
        "threshold", "seed", "receptor", "importance_mean"
    }
    required_freq = {
        "threshold", "n_receptors", "receptor",
        "selection_count"
    }

    assert required_imp.issubset(importance.columns)
    assert required_freq.issubset(frequency.columns)

    assert len(importance) == 250

    # -------------------------------------------------------
    # Figure 3A: Receptor importance
    # -------------------------------------------------------
    summary = (
        importance.groupby(["threshold", "receptor"])
        ["importance_mean"]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.to_csv(
        OUT / "figure3_importance_summary.csv",
        index=False
    )

    # Common receptor ordering across both thresholds.
    overall = (
        summary.groupby("receptor")["mean"]
        .mean()
        .sort_values(ascending=False)
    )

    top_receptors = overall.head(15).index.tolist()

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 6), sharey=True
    )

    for ax, threshold in zip(axes, THRESHOLDS):
        sub = (
            summary[summary.threshold == threshold]
            .set_index("receptor")
            .reindex(top_receptors)
        )

        y = np.arange(len(top_receptors))

        ax.barh(
            y,
            sub["mean"],
            xerr=sub["std"],
            color="#4F8BC9",
            edgecolor="white",
            capsize=2,
        )

        ax.set_yticks(y)
        ax.set_yticklabels(top_receptors)
        ax.invert_yaxis()

        ax.set_xlabel("Permutation importance (ROC-AUC decrease)")
        ax.set_title(
            f"Butina {threshold.replace('p', '.')}",
            fontweight="bold"
        )
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)

    fig.tight_layout()
    save_figure(fig, "Figure3A")

    # -------------------------------------------------------
    # Figure 3B: Selection frequency for five-receptor panels
    # -------------------------------------------------------
    freq5 = frequency[
        frequency.n_receptors == 5
    ].copy()

    matrix = freq5.pivot(
        index="receptor",
        columns="threshold",
        values="selection_count"
    ).fillna(0)

    matrix = matrix.reindex(columns=THRESHOLDS)

    matrix["total"] = matrix.sum(axis=1)
    matrix = matrix.sort_values(
        "total", ascending=False
    )

    matrix = matrix.drop(columns="total")

    fig, ax = plt.subplots(
        figsize=(5.5, max(4, 0.38 * len(matrix)))
    )

    im = ax.imshow(
        matrix.to_numpy(),
        cmap="Blues",
        vmin=0,
        vmax=5,
        aspect="auto"
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Butina 0.6", "Butina 0.7"])

    ax.set_yticks(np.arange(len(matrix)))
    ax.set_yticklabels(matrix.index)

    for i in range(len(matrix)):
        for j in range(2):
            value = int(matrix.iloc[i, j])

            ax.text(
                j, i, str(value),
                ha="center",
                va="center",
                color="white" if value >= 4 else "black",
                fontsize=9,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label("Selection count (out of 5 splits)")

    ax.set_title(
        "Selection frequency in five-receptor panels",
        fontweight="bold"
    )

    fig.tight_layout()
    save_figure(fig, "Figure3B")

    matrix.to_csv(
        OUT / "figure3_selection_frequency.csv"
    )

    print("\n=== Top 15 receptors by mean importance ===")
    print(overall.head(15).round(5).to_string())

    print("\n=== Five-receptor selection frequency ===")
    print(matrix.to_string())

    print("\n=== Verification ===")
    print("Importance rows:", len(importance))
    print("Receptors:", importance.receptor.nunique())
    print("Thresholds:", sorted(importance.threshold.unique()))
    print("PASS: Figure 3 generated")
    print("Saved to:", OUT)


if __name__ == "__main__":
    main()
