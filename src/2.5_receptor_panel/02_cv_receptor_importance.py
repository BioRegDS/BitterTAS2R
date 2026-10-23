#!/usr/bin/env python3
"""Training-only 3-fold CV permutation importance for 25 TAS2Rs."""

from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = ROOT / "data/processed/tas2r_ml_features.csv"
SPLIT_PATH = (
    ROOT / "data/processed/frozen_splits/"
    "frozen_split_0p6_seed42.csv"
)

OUT_DIR = ROOT / "results/methods_2_5_reproduction"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PHYS = [
    "MW", "LogP", "TPSA", "HBD", "HBA",
    "RotB", "HeavyAtoms", "RingCount", "FractionCSP3",
]

SEED = 42
N_FOLDS = 3
N_PERMUTATIONS = 5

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


def main():
    features = pd.read_csv(FEATURE_PATH)
    splits = pd.read_csv(SPLIT_PATH)

    docking_cols = [
        c for c in features.columns
        if c.startswith("TAS2R")
    ]

    if len(docking_cols) != 25:
        raise ValueError("Expected 25 receptors")

    df = features.merge(
        splits[
            ["compound_id", "bitter", "split_normalized"]
        ],
        on="compound_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_split"),
    )

    if len(df) != 2339:
        raise ValueError("Unexpected compound count")

    if df["split_normalized"].isna().any():
        raise ValueError("Missing split assignments")

    if not (df["bitter"] == df["bitter_split"]).all():
        raise ValueError("Label mismatch")

    # Never use validation or test compounds for ranking.
    train = df[
        df["split_normalized"] == "train"
    ].copy()

    y = train["bitter"].to_numpy(dtype=int)
    P = train[PHYS].to_numpy(dtype=float)
    D = train[docking_cols].to_numpy(dtype=float)

    if not (
        np.isfinite(P).all()
        and np.isfinite(D).all()
    ):
        raise ValueError("Non-finite features")

    cv = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED,
    )

    records = []
    fold_metrics = []

    for fold, (fit_idx, eval_idx) in enumerate(
        cv.split(P, y), start=1
    ):
        # Fit residualization on the inner training fold only.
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

        model = RandomForestClassifier(
            n_estimators=500,
            random_state=42,
            n_jobs=-1,
        )

        model.fit(X_fit, y[fit_idx])

        probabilities = model.predict_proba(
            X_eval
        )[:, 1]

        baseline_auc = roc_auc_score(
            y[eval_idx], probabilities
        )

        importance = permutation_importance(
            model,
            X_eval,
            y[eval_idx],
            scoring="roc_auc",
            n_repeats=N_PERMUTATIONS,
            random_state=SEED + fold,
            n_jobs=1,
        )

        for j, receptor in enumerate(docking_cols):
            for repeat in range(N_PERMUTATIONS):
                records.append({
                    "fold": fold,
                    "repeat": repeat,
                    "receptor": receptor,
                    "importance": float(
                        importance.importances[
                            len(PHYS) + j, repeat
                        ]
                    ),
                })

        fold_metrics.append({
            "fold": fold,
            "n_fit": len(fit_idx),
            "n_eval": len(eval_idx),
            "baseline_auc": baseline_auc,
        })

        print(
            f"Fold {fold}: "
            f"fit={len(fit_idx)}, "
            f"eval={len(eval_idx)}, "
            f"AUC={baseline_auc:.4f}",
            flush=True,
        )

    details = pd.DataFrame(records)

    # Average permutations within each fold first.
    per_fold = (
        details.groupby(["fold", "receptor"])["importance"]
        .mean()
        .reset_index()
    )

    summary = (
        per_fold.groupby("receptor")["importance"]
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

    details.to_csv(
        OUT_DIR / "cv_importance_permutations.csv",
        index=False,
    )

    per_fold.to_csv(
        OUT_DIR / "cv_importance_by_fold.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "cv_importance_summary.csv",
        index=False,
    )

    pd.DataFrame(fold_metrics).to_csv(
        OUT_DIR / "cv_importance_fold_metrics.csv",
        index=False,
    )

    print("\n=== CV receptor importance ===")
    print(
        summary.head(15)
        .round(5)
        .to_string(index=False)
    )

    print("\n=== Top 10 receptors by fold ===")
    for fold in range(1, N_FOLDS + 1):
        top = (
            per_fold[per_fold["fold"] == fold]
            .sort_values(
                ["importance", "receptor"],
                ascending=[False, True],
            )
            .head(10)
        )

        print(
            f"Fold {fold}: "
            + ", ".join(top["receptor"].tolist())
        )

    print("\n=== Verification ===")
    print("Training compounds:", len(train))
    print("CV folds:", N_FOLDS)
    print("Receptors:", len(docking_cols))
    print("Permutation repeats:", N_PERMUTATIONS)

    if len(details) != N_FOLDS * 25 * N_PERMUTATIONS:
        raise RuntimeError("Unexpected result count")

    print("PASS: training-only CV importance completed")
    print("Saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
