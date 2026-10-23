#!/usr/bin/env python3
"""Evaluate receptor panels on 10 frozen Butina splits."""

from pathlib import Path
import importlib.util
import json

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = ROOT / "data/processed/tas2r_ml_features.csv"
SPLIT_DIR = ROOT / "data/processed/frozen_splits"

OUT_DIR = ROOT / "results/methods_2_5_reproduction"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PHYS = [
    "MW", "LogP", "TPSA", "HBD", "HBA",
    "RotB", "HeavyAtoms", "RingCount", "FractionCSP3",
]

THRESHOLDS = ["0p6", "0p7"]
SEEDS = [42, 123, 456, 789, 2026]
PANEL_SIZES = [1, 3, 5, 10, 25]

N_FOLDS = 3
N_PERMUTATIONS = 5
N_RANDOM_REPEATS = 5

residual_path = (
    ROOT / "src/2.3_physicochemical_descriptors/"
    "02_residualize_docking.py"
)

spec = importlib.util.spec_from_file_location(
    "residualize_docking", residual_path
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

DockingResidualizer = module.DockingResidualizer


def make_rf():
    return RandomForestClassifier(
        n_estimators=500,
        random_state=42,
        n_jobs=-1,
    )


def rank_receptors(P, D, y, receptors, seed):
    """Rank receptors using training-only 3-fold CV."""
    cv = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=seed,
    )

    records = []
    fold_metrics = []

    for fold, (fit_idx, eval_idx) in enumerate(
        cv.split(P, y), start=1
    ):
        residualizer = DockingResidualizer(alpha=10.0)

        R_fit = residualizer.fit_transform(
            P[fit_idx], D[fit_idx]
        )
        R_eval = residualizer.transform(
            P[eval_idx], D[eval_idx]
        )

        X_fit = np.column_stack([
            P[fit_idx], R_fit
        ])
        X_eval = np.column_stack([
            P[eval_idx], R_eval
        ])

        model = make_rf()
        model.fit(X_fit, y[fit_idx])

        baseline_auc = roc_auc_score(
            y[eval_idx],
            model.predict_proba(X_eval)[:, 1],
        )

        importance = permutation_importance(
            model,
            X_eval,
            y[eval_idx],
            scoring="roc_auc",
            n_repeats=N_PERMUTATIONS,
            random_state=seed + fold,
            n_jobs=1,
        )

        for j, receptor in enumerate(receptors):
            records.append({
                "fold": fold,
                "receptor": receptor,
                "importance": float(
                    importance.importances_mean[
                        len(PHYS) + j
                    ]
                ),
            })

        fold_metrics.append({
            "fold": fold,
            "n_fit": len(fit_idx),
            "n_eval": len(eval_idx),
            "baseline_auc": baseline_auc,
        })

    details = pd.DataFrame(records)

    summary = (
        details.groupby("receptor")["importance"]
        .agg(
            importance_mean="mean",
            importance_std="std",
        )
        .reset_index()
        .sort_values(
            ["importance_mean", "receptor"],
            ascending=[False, True],
        )
    )

    summary["rank"] = np.arange(
        1, len(summary) + 1
    )

    return summary, details, pd.DataFrame(fold_metrics)


def evaluate_panel(
    P_train, R_train, y_train,
    P_test, R_test, y_test,
    receptors, selected,
):
    """Fit and evaluate a panel with canonical feature order."""

    selected_set = set(selected)

    selected_idx = [
        i for i, receptor in enumerate(receptors)
        if receptor in selected_set
    ]

    assert len(selected_idx) == len(selected_set)

    X_train = np.column_stack([
        P_train,
        R_train[:, selected_idx],
    ])
    X_test = np.column_stack([
        P_test,
        R_test[:, selected_idx],
    ])

    model = make_rf()
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(
            y_test, probabilities
        ),
        "f1": f1_score(y_test, predictions),
    }


def main():
    features = pd.read_csv(FEATURE_PATH)

    receptors = [
        c for c in features.columns
        if c.startswith("TAS2R")
    ]

    assert len(receptors) == 25
    assert len(features) == 2339
    assert features["compound_id"].is_unique

    metrics_records = []
    selected_records = []
    importance_records = []
    fold_records = []

    for threshold in THRESHOLDS:
        for seed in SEEDS:

            split_path = (
                SPLIT_DIR /
                f"frozen_split_{threshold}_seed{seed}.csv"
            )

            splits = pd.read_csv(split_path)

            df = features.merge(
                splits[
                    ["compound_id", "bitter", "split_normalized"]
                ],
                on="compound_id",
                how="left",
                validate="one_to_one",
                suffixes=("", "_split"),
            )

            assert len(df) == 2339
            assert df["split_normalized"].notna().all()
            assert (
                df["bitter"] == df["bitter_split"]
            ).all()

            train = df[
                df["split_normalized"] == "train"
            ]
            test = df[
                df["split_normalized"] == "test"
            ]

            P_train = train[PHYS].to_numpy(dtype=float)
            D_train = train[receptors].to_numpy(dtype=float)
            y_train = train["bitter"].to_numpy(dtype=int)

            P_test = test[PHYS].to_numpy(dtype=float)
            D_test = test[receptors].to_numpy(dtype=float)
            y_test = test["bitter"].to_numpy(dtype=int)

            if not all(
                np.isfinite(a).all()
                for a in [
                    P_train, D_train, P_test, D_test
                ]
            ):
                raise ValueError("Non-finite features")

            # Training-only CV receptor ranking.
            ranking, fold_details, fold_metrics = (
                rank_receptors(
                    P_train, D_train, y_train,
                    receptors, seed,
                )
            )

            for _, row in ranking.iterrows():
                importance_records.append({
                    "threshold": threshold,
                    "seed": seed,
                    **row.to_dict(),
                })

            for _, row in fold_details.iterrows():
                fold_records.append({
                    "threshold": threshold,
                    "seed": seed,
                    **row.to_dict(),
                })

            importance_order = ranking[
                "receptor"
            ].tolist()

            # Fit residualization on the entire outer train set.
            residualizer = DockingResidualizer(alpha=10.0)

            R_train = residualizer.fit_transform(
                P_train, D_train
            )
            R_test = residualizer.transform(
                P_test, D_test
            )

            # Importance panel: one ranking per split.
            for n in PANEL_SIZES:
                chosen = importance_order[:n]

                result = evaluate_panel(
                    P_train, R_train, y_train,
                    P_test, R_test, y_test,
                    receptors, chosen,
                )

                metrics_records.append({
                    "threshold": threshold,
                    "seed": seed,
                    "repeat": 0,
                    "method": "Importance",
                    "n_receptors": n,
                    **result,
                })

                for receptor in chosen:
                    selected_records.append({
                        "threshold": threshold,
                        "seed": seed,
                        "repeat": 0,
                        "method": "Importance",
                        "n_receptors": n,
                        "receptor": receptor,
                    })

            # Random panels: five independently sampled orders.
            for repeat in range(N_RANDOM_REPEATS):
                rng = np.random.default_rng(
                    seed * 100 + repeat
                )
                random_order = rng.permutation(
                    receptors
                ).tolist()

                for n in PANEL_SIZES:
                    chosen = random_order[:n]

                    result = evaluate_panel(
                        P_train, R_train, y_train,
                        P_test, R_test, y_test,
                        receptors, chosen,
                    )

                    metrics_records.append({
                        "threshold": threshold,
                        "seed": seed,
                        "repeat": repeat,
                        "method": "Random",
                        "n_receptors": n,
                        **result,
                    })

                    for receptor in chosen:
                        selected_records.append({
                            "threshold": threshold,
                            "seed": seed,
                            "repeat": repeat,
                            "method": "Random",
                            "n_receptors": n,
                            "receptor": receptor,
                        })

            print(
                f"Completed: {threshold}, seed={seed}",
                flush=True,
            )

            # Checkpoint after each outer split.
            pd.DataFrame(metrics_records).to_csv(
                OUT_DIR / "all_panel_metrics.csv",
                index=False,
            )
            pd.DataFrame(selected_records).to_csv(
                OUT_DIR / "all_panel_selected_receptors.csv",
                index=False,
            )
            pd.DataFrame(importance_records).to_csv(
                OUT_DIR / "all_panel_receptor_importance.csv",
                index=False,
            )
            pd.DataFrame(fold_records).to_csv(
                OUT_DIR / "all_panel_cv_fold_importance.csv",
                index=False,
            )

    metrics = pd.DataFrame(metrics_records)

    assert len(metrics) == 300

    # Verify identical full-panel results across methods/repeats.
    for (threshold, seed), group in metrics.groupby(
        ["threshold", "seed"]
    ):
        full = group[
            group["n_receptors"] == 25
        ]

        for metric in ["auc", "pr_auc", "f1"]:
            assert np.allclose(
                full[metric].to_numpy(),
                full[metric].iloc[0],
                atol=1e-12,
                rtol=0,
            ), (
                f"25-receptor mismatch: "
                f"{threshold}, {seed}, {metric}"
            )

    metadata = {
        "thresholds": THRESHOLDS,
        "seeds": SEEDS,
        "panel_sizes": PANEL_SIZES,
        "n_cv_folds": N_FOLDS,
        "n_permutations": N_PERMUTATIONS,
        "n_random_repeats": N_RANDOM_REPEATS,
        "rf_n_estimators": 500,
        "rf_random_state": 42,
        "ridge_alpha": 10.0,
        "importance_metric": "roc_auc",
        "selection_data": "outer training only",
        "evaluation_data": "frozen outer test only",
        "feature_order": "canonical receptor order",
    }

    (
        OUT_DIR / "all_panel_metadata.json"
    ).write_text(
        json.dumps(metadata, indent=2)
    )

    # Summarize Random repeats within each split first.
    per_split = (
        metrics.groupby(
            [
                "threshold", "seed",
                "method", "n_receptors"
            ],
            as_index=False,
        )[["auc", "pr_auc", "f1"]]
        .mean()
    )

    summary = (
        per_split.groupby(
            ["threshold", "method", "n_receptors"]
        )[["auc", "pr_auc", "f1"]]
        .agg(["mean", "std"])
        .round(4)
    )

    per_split.to_csv(
        OUT_DIR / "all_panel_per_split.csv",
        index=False,
    )

    print("\n=== Overall panel performance ===")
    print(summary.to_string())

    print("\n=== Verification ===")
    print("Evaluations:", len(metrics))
    print("Outer splits:", len(THRESHOLDS) * len(SEEDS))
    print("PASS: all 25-receptor results identical")
    print("PASS: all panel evaluations completed")
    print("Saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
