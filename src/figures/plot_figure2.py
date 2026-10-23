#!/usr/bin/env python3
"""Generate publication-ready Figure 2 from Methods 2.4 results."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "results/methods_2_4_reproduction/all_classifiers_fixed.csv"
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)

CLASSIFIERS = ["RF", "LightGBM", "XGBoost"]
FEATURES = ["Physchem", "RawDocking", "LinearResidual"]
THRESHOLDS = ["0p6", "0p7"]

COLORS = {
    "Physchem": "#9CA3AF",
    "RawDocking": "#4F8BC9",
    "LinearResidual": "#E39A52",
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


def validate(df):
    required = {
        "threshold", "seed", "classifier",
        "features", "auc",
    }
    assert required.issubset(df.columns)
    assert len(df) == 90

    keys = ["threshold", "seed", "classifier", "features"]
    assert not df.duplicated(keys).any()

    assert set(df["threshold"]) == set(THRESHOLDS)
    assert set(df["classifier"]) == set(CLASSIFIERS)
    assert set(df["features"]) == set(FEATURES)

    assert df.groupby(keys).size().eq(1).all()

    for threshold in THRESHOLDS:
        for classifier in CLASSIFIERS:
            for feature in FEATURES:
                sub = df[
                    (df.threshold == threshold)
                    & (df.classifier == classifier)
                    & (df.features == feature)
                ]
                assert len(sub) == 5


def paired_difference(df, feature_a, feature_b):
    wide = df.pivot(
        index=["threshold", "seed", "classifier"],
        columns="features",
        values="auc",
    ).reset_index()

    wide["difference"] = (
        wide[feature_a] - wide[feature_b]
    )

    return wide


def panel_a(ax, df, threshold):
    sub = df[df.threshold == threshold]

    x = np.arange(len(CLASSIFIERS))
    width = 0.23

    offsets = [-width, 0, width]

    for feature, offset in zip(FEATURES, offsets):
        means = []
        sds = []

        for classifier in CLASSIFIERS:
            values = sub[
                (sub.classifier == classifier)
                & (sub.features == feature)
            ]["auc"].to_numpy()

            means.append(values.mean())
            sds.append(values.std(ddof=1))

        ax.bar(
            x + offset,
            means,
            width=width,
            yerr=sds,
            capsize=3,
            label=feature,
            color=COLORS[feature],
            edgecolor="white",
            linewidth=0.5,
            error_kw={"elinewidth": 1},
        )

    ax.set_xticks(x)
    ax.set_xticklabels(CLASSIFIERS)
    ax.set_ylim(0.70, 1.01)
    ax.set_ylabel("ROC-AUC")
    ax.set_title(
        f"Butina {threshold.replace('p', '.')}",
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)


def panel_difference(ax, paired, threshold, title):
    sub = paired[paired.threshold == threshold]

    positions = np.arange(len(CLASSIFIERS))

    for i, classifier in enumerate(CLASSIFIERS):
        values = sub[
            sub.classifier == classifier
        ].sort_values("seed")["difference"].to_numpy()

        mean = values.mean()
        sd = values.std(ddof=1)

        ax.errorbar(
            i,
            mean,
            yerr=sd,
            fmt="o",
            color="#17365D",
            markersize=7,
            capsize=4,
            linewidth=1.5,
            zorder=3,
        )

        jitter = np.linspace(-0.12, 0.12, len(values))

        ax.scatter(
            np.full(len(values), i) + jitter,
            values,
            s=23,
            color="#6BA6C9",
            alpha=0.85,
            edgecolor="white",
            linewidth=0.4,
            zorder=4,
        )

    ax.axhline(
        0,
        color="#666666",
        linestyle="--",
        linewidth=1,
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(CLASSIFIERS)
    ax.set_ylabel("Paired difference in ROC-AUC")
    ax.set_title(
        f"{title}\nButina {threshold.replace('p', '.')}",
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)


def save_figure(fig, stem):
    fig.savefig(
        OUT / f"{stem}.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        OUT / f"{stem}.png",
        dpi=600,
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    df = pd.read_csv(INPUT)
    validate(df)

    raw_vs_residual = paired_difference(
        df, "LinearResidual", "RawDocking"
    )

    residual_vs_physchem = paired_difference(
        df, "LinearResidual", "Physchem"
    )

    raw_vs_residual.to_csv(
        OUT / "figure2_residual_vs_raw.csv",
        index=False,
    )

    residual_vs_physchem.to_csv(
        OUT / "figure2_residual_vs_physchem.csv",
        index=False,
    )

    summary = (
        df.groupby(
            ["threshold", "classifier", "features"]
        )["auc"]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.to_csv(
        OUT / "figure2_auc_summary.csv",
        index=False,
    )

    # Figure 2A: Model comparison.
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4.2), sharey=True
    )

    for ax, threshold in zip(axes, THRESHOLDS):
        panel_a(ax, df, threshold)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )

    fig.tight_layout(rect=[0, 0.09, 1, 1])
    save_figure(fig, "Figure2A")

    # Figure 2B: Residualized vs raw docking.
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4.2), sharey=True
    )

    for ax, threshold in zip(axes, THRESHOLDS):
        panel_difference(
            ax,
            raw_vs_residual,
            threshold,
            "LinearResidual - RawDocking",
        )

    fig.tight_layout()
    save_figure(fig, "FigureS1")

    # Figure 2C: Residualized vs physicochemical.
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4.2), sharey=True
    )

    for ax, threshold in zip(axes, THRESHOLDS):
        panel_difference(
            ax,
            residual_vs_physchem,
            threshold,
            "LinearResidual - Physchem",
        )

    fig.tight_layout()
    save_figure(fig, "Figure2B")

    print("\n=== Mean ROC-AUC ===")
    print(summary.round(4).to_string(index=False))

    for name, data in [
        ("LinearResidual - RawDocking", raw_vs_residual),
        ("LinearResidual - Physchem", residual_vs_physchem),
    ]:
        print(f"\n=== {name} ===")

        result = (
            data.groupby(["threshold", "classifier"])
            ["difference"]
            .agg(["mean", "std", "min", "max"])
            .reset_index()
        )

        print(result.round(4).to_string(index=False))

    print("\n=== Verification ===")
    print("Input rows:", len(df))
    print("Paired comparisons:", len(raw_vs_residual))
    print("PASS: Figure 2 generated")
    print("Saved to:", OUT)


if __name__ == "__main__":
    main()
