#!/usr/bin/env python3
"""Analyze receptor-panel performance and selection stability."""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

PANEL_DIR = ROOT / "results/methods_2_5_reproduction"
ML_DIR = ROOT / "results/methods_2_4_reproduction"

OUT = PANEL_DIR / "step47_analysis"
OUT.mkdir(parents=True, exist_ok=True)

PANEL_FILE = PANEL_DIR / "all_panel_metrics.csv"
SELECTED_FILE = PANEL_DIR / "all_panel_selected_receptors.csv"
ML_FILE = ML_DIR / "all_classifiers_fixed.csv"

METRICS = ["auc", "pr_auc", "f1"]
SIZES = [1, 3, 5, 10, 25]


def summarize_differences(df, group_cols, difference_col="difference"):
    rows = []

    for keys, group in df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)

        values = group[difference_col].to_numpy(dtype=float)

        record = dict(zip(group_cols, keys))
        record.update({
            "n_splits": len(values),
            "mean_difference": values.mean(),
            "sd_difference": values.std(ddof=1) if len(values) > 1 else np.nan,
            "median_difference": np.median(values),
            "min_difference": values.min(),
            "max_difference": values.max(),
            "n_positive": int((values > 1e-12).sum()),
            "n_negative": int((values < -1e-12).sum()),
            "n_tie": int((np.abs(values) <= 1e-12).sum()),
        })
        rows.append(record)

    return pd.DataFrame(rows)


def main():
    panels = pd.read_csv(PANEL_FILE)
    selected = pd.read_csv(SELECTED_FILE)
    ml = pd.read_csv(ML_FILE)

    required_panel = {
        "threshold", "seed", "repeat", "method",
        "n_receptors", *METRICS
    }

    if not required_panel.issubset(panels.columns):
        raise ValueError(
            f"Missing panel columns: {required_panel - set(panels.columns)}"
        )

    if len(panels) != 300:
        raise ValueError(f"Expected 300 panel rows, got {len(panels)}")

    if panels.duplicated(
        ["threshold", "seed", "repeat", "method", "n_receptors"]
    ).any():
        raise ValueError("Duplicate panel metric keys")

    # -------------------------------------------------------
    # A. Collapse random repeats within each outer split.
    # -------------------------------------------------------
    per_split = (
        panels.groupby(
            ["threshold", "seed", "method", "n_receptors"],
            as_index=False
        )[METRICS]
        .mean()
    )

    # -------------------------------------------------------
    # B. Importance minus Random, paired by outer split.
    # -------------------------------------------------------
    imp = per_split[
        per_split["method"] == "Importance"
    ].copy()

    rnd = per_split[
        per_split["method"] == "Random"
    ].copy()

    paired = imp.merge(
        rnd,
        on=["threshold", "seed", "n_receptors"],
        suffixes=("_importance", "_random"),
        validate="one_to_one",
    )

    comparison_rows = []

    for metric in METRICS:
        temp = paired[
            [
                "threshold", "seed", "n_receptors",
                f"{metric}_importance",
                f"{metric}_random",
            ]
        ].copy()

        temp["metric"] = metric
        temp["difference"] = (
            temp[f"{metric}_importance"]
            - temp[f"{metric}_random"]
        )

        comparison_rows.append(
            temp[
                [
                    "threshold", "seed", "n_receptors",
                    "metric", "difference",
                ]
            ]
        )

    imp_vs_random = pd.concat(
        comparison_rows, ignore_index=True
    )

    imp_vs_random.to_csv(
        OUT / "importance_vs_random_per_split.csv",
        index=False,
    )

    imp_vs_random_summary = summarize_differences(
        imp_vs_random,
        ["threshold", "n_receptors", "metric"],
    )

    imp_vs_random_summary.to_csv(
        OUT / "importance_vs_random_summary.csv",
        index=False,
    )

    # -------------------------------------------------------
    # C. Importance panels versus all 25 receptors.
    # -------------------------------------------------------
    full = imp[
        imp["n_receptors"] == 25
    ][["threshold", "seed", *METRICS]].copy()

    reduced = imp[
        imp["n_receptors"] < 25
    ].merge(
        full,
        on=["threshold", "seed"],
        suffixes=("_panel", "_full"),
        validate="many_to_one",
    )

    reduced_rows = []

    for metric in METRICS:
        temp = reduced[
            ["threshold", "seed", "n_receptors"]
        ].copy()

        temp["metric"] = metric
        temp["difference"] = (
            reduced[f"{metric}_panel"]
            - reduced[f"{metric}_full"]
        )

        reduced_rows.append(temp)

    reduced_vs_full = pd.concat(
        reduced_rows, ignore_index=True
    )

    reduced_vs_full.to_csv(
        OUT / "reduced_vs_25_per_split.csv",
        index=False,
    )

    summarize_differences(
        reduced_vs_full,
        ["threshold", "n_receptors", "metric"],
    ).to_csv(
        OUT / "reduced_vs_25_summary.csv",
        index=False,
    )

    # -------------------------------------------------------
    # D. Receptor selection frequency.
    # -------------------------------------------------------
    importance_selected = selected[
        selected["method"] == "Importance"
    ].copy()

    if importance_selected.duplicated(
        ["threshold", "seed", "n_receptors", "receptor"]
    ).any():
        raise ValueError("Duplicate importance selections")

    frequency = (
        importance_selected.groupby(
            ["threshold", "n_receptors", "receptor"]
        )["seed"]
        .nunique()
        .reset_index(name="selection_count")
    )

    frequency["selection_frequency"] = (
        frequency["selection_count"] / 5
    )

    frequency = frequency.sort_values(
        [
            "threshold", "n_receptors",
            "selection_count", "receptor"
        ],
        ascending=[True, True, False, True],
    )

    frequency.to_csv(
        OUT / "receptor_selection_frequency.csv",
        index=False,
    )

    # -------------------------------------------------------
    # E. Jaccard similarity across five outer splits.
    # -------------------------------------------------------
    jaccard_rows = []

    for (threshold, n), group in importance_selected.groupby(
        ["threshold", "n_receptors"]
    ):
        receptor_sets = {
            seed: set(g["receptor"])
            for seed, g in group.groupby("seed")
        }

        if len(receptor_sets) != 5:
            raise ValueError("Expected five seed-specific panels")

        for (seed_a, set_a), (seed_b, set_b) in combinations(
            sorted(receptor_sets.items()), 2
        ):
            intersection = len(set_a & set_b)
            union = len(set_a | set_b)

            jaccard_rows.append({
                "threshold": threshold,
                "n_receptors": n,
                "seed_a": seed_a,
                "seed_b": seed_b,
                "intersection": intersection,
                "union": union,
                "jaccard": intersection / union,
            })

    jaccard = pd.DataFrame(jaccard_rows)

    jaccard.to_csv(
        OUT / "panel_jaccard_pairs.csv",
        index=False,
    )

    jaccard_summary = (
        jaccard.groupby(
            ["threshold", "n_receptors"]
        )["jaccard"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    jaccard_summary.to_csv(
        OUT / "panel_jaccard_summary.csv",
        index=False,
    )

    # -------------------------------------------------------
    # F. Compare against Methods 2.4 Physchem RF.
    # -------------------------------------------------------
    print("\n=== Methods 2.4 columns ===")
    print(ml.columns.tolist())

    # Support known naming alternatives explicitly.
    classifier_col = next(
        (
            c for c in ["classifier", "model"]
            if c in ml.columns
        ),
        None,
    )

    feature_col = next(
        (
            c for c in ["feature_set", "features", "variant"]
            if c in ml.columns
        ),
        None,
    )

    if classifier_col is None or feature_col is None:
        raise ValueError(
            "Cannot identify classifier/feature columns "
            "in Methods 2.4 results. Inspect printed columns."
        )

    physchem = ml[
        (ml[classifier_col] == "RF")
        & (ml[feature_col] == "Physchem")
    ].copy()

    if len(physchem) != 10:
        raise ValueError(
            f"Expected 10 Physchem RF rows, got {len(physchem)}"
        )

    baseline = physchem[
        ["threshold", "seed", *METRICS]
    ].copy()

    panel_vs_physchem = imp.merge(
        baseline,
        on=["threshold", "seed"],
        suffixes=("_panel", "_physchem"),
        validate="many_to_one",
    )

    physchem_rows = []

    for metric in METRICS:
        temp = panel_vs_physchem[
            ["threshold", "seed", "n_receptors"]
        ].copy()

        temp["metric"] = metric
        temp["difference"] = (
            panel_vs_physchem[f"{metric}_panel"]
            - panel_vs_physchem[f"{metric}_physchem"]
        )

        physchem_rows.append(temp)

    physchem_differences = pd.concat(
        physchem_rows, ignore_index=True
    )

    physchem_differences.to_csv(
        OUT / "panel_vs_physchem_per_split.csv",
        index=False,
    )

    summarize_differences(
        physchem_differences,
        ["threshold", "n_receptors", "metric"],
    ).to_csv(
        OUT / "panel_vs_physchem_summary.csv",
        index=False,
    )

    # -------------------------------------------------------
    # G. Print key results.
    # -------------------------------------------------------
    print("\n=== Importance vs Random: ROC-AUC ===")
    print(
        imp_vs_random_summary[
            imp_vs_random_summary["metric"] == "auc"
        ][
            [
                "threshold", "n_receptors",
                "mean_difference", "sd_difference",
                "n_positive", "n_negative", "n_tie"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n=== Reduced panels vs 25 receptors: ROC-AUC ===")
    reduced_summary = pd.read_csv(
        OUT / "reduced_vs_25_summary.csv"
    )

    print(
        reduced_summary[
            reduced_summary["metric"] == "auc"
        ][
            [
                "threshold", "n_receptors",
                "mean_difference", "sd_difference",
                "n_positive", "n_negative"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n=== Panel vs Physchem RF: ROC-AUC ===")
    physchem_summary = pd.read_csv(
        OUT / "panel_vs_physchem_summary.csv"
    )

    print(
        physchem_summary[
            physchem_summary["metric"] == "auc"
        ][
            [
                "threshold", "n_receptors",
                "mean_difference", "sd_difference",
                "n_positive", "n_negative"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n=== Jaccard similarity ===")
    print(
        jaccard_summary[
            ["threshold", "n_receptors", "mean", "std"]
        ].round(4).to_string(index=False)
    )

    print("\n=== Most frequently selected receptors (top 5 panel) ===")
    top5 = frequency[
        frequency["n_receptors"] == 5
    ]

    for threshold in sorted(top5["threshold"].unique()):
        print(f"\n{threshold}")
        print(
            top5[top5["threshold"] == threshold]
            .head(10)
            .to_string(index=False)
        )

    print("\n=== Verification ===")
    print("Panel metric rows:", len(panels))
    print("Importance/Random paired rows:", len(paired))
    print("Jaccard pair rows:", len(jaccard))
    print("PASS: Step 47 analysis completed")
    print("Saved to:", OUT)


if __name__ == "__main__":
    main()
