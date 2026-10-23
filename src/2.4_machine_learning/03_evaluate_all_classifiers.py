#!/usr/bin/env python3
"""Evaluate three classifiers on frozen Butina splits.

No hyperparameter tuning or test-set-based model selection.
Residualization is fitted on training data only.
"""

from pathlib import Path
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import sklearn
import lightgbm
import xgboost

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
)
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = ROOT / "data/processed/tas2r_ml_features.csv"
SPLIT_DIR = ROOT / "data/processed/frozen_splits"
OUT_DIR = ROOT / "results/methods_2_4_reproduction"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PHYS = [
    "MW", "LogP", "TPSA", "HBD", "HBA",
    "RotB", "HeavyAtoms", "RingCount", "FractionCSP3",
]

THRESHOLDS = ["0p6", "0p7"]
SEEDS = [42, 123, 456, 789, 2026]

RESIDUAL_ALPHA = 10.0

MODEL_PARAMS = {
    "RF": {
        "n_estimators": 500,
        "random_state": 42,
        "n_jobs": -1,
    },
    "LightGBM": {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "random_state": 42,
        "n_jobs": 1,
        "verbosity": -1,
    },
    "XGBoost": {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "random_state": 42,
        "n_jobs": 1,
        "tree_method": "hist",
        "eval_metric": "logloss",
    },
}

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


def make_model(name):
    if name == "RF":
        return RandomForestClassifier(**MODEL_PARAMS["RF"])
    if name == "LightGBM":
        return LGBMClassifier(**MODEL_PARAMS["LightGBM"])
    if name == "XGBoost":
        return XGBClassifier(**MODEL_PARAMS["XGBoost"])
    raise ValueError(name)


def prepare_split(features, threshold, seed, docking_cols):
    split = pd.read_csv(
        SPLIT_DIR / f"frozen_split_{threshold}_seed{seed}.csv"
    )

    df = features.merge(
        split[["compound_id", "bitter", "split_normalized"]],
        on="compound_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_split"),
    )

    if len(df) != 2339:
        raise ValueError("Unexpected number of compounds")

    if df["split_normalized"].isna().any():
        raise ValueError("Missing split assignments")

    if not (df["bitter"] == df["bitter_split"]).all():
        raise ValueError("Label mismatch")

    train = df[df["split_normalized"] == "train"]
    val = df[df["split_normalized"] == "val"]
    test = df[df["split_normalized"] == "test"]

    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("Empty split")

    P_train = train[PHYS].to_numpy(dtype=float)
    P_test = test[PHYS].to_numpy(dtype=float)

    D_train = train[docking_cols].to_numpy(dtype=float)
    D_test = test[docking_cols].to_numpy(dtype=float)

    residualizer = DockingResidualizer(
        alpha=RESIDUAL_ALPHA
    )

    R_train = residualizer.fit_transform(
        P_train, D_train
    )
    R_test = residualizer.transform(
        P_test, D_test
    )

    configurations = {
        "Physchem": (
            P_train,
            P_test,
        ),
        "RawDocking": (
            np.column_stack([P_train, D_train]),
            np.column_stack([P_test, D_test]),
        ),
        "LinearResidual": (
            np.column_stack([P_train, R_train]),
            np.column_stack([P_test, R_test]),
        ),
    }

    return train, val, test, configurations


def main():
    features = pd.read_csv(FEATURE_PATH)

    docking_cols = [
        c for c in features.columns
        if c.startswith("TAS2R")
    ]

    if len(docking_cols) != 25:
        raise ValueError("Expected 25 TAS2R docking columns")

    if features["compound_id"].duplicated().any():
        raise ValueError("Duplicate compound IDs")

    records = []

    for threshold in THRESHOLDS:
        for seed in SEEDS:

            train, val, test, configurations = prepare_split(
                features, threshold, seed, docking_cols
            )

            y_train = train["bitter"].to_numpy(dtype=int)
            y_test = test["bitter"].to_numpy(dtype=int)

            for classifier in ["RF", "LightGBM", "XGBoost"]:
                for name, (X_train, X_test) in configurations.items():

                    model = make_model(classifier)
                    model.fit(X_train, y_train)

                    prob = model.predict_proba(X_test)[:, 1]
                    pred = (prob >= 0.5).astype(int)

                    records.append({
                        "threshold": threshold,
                        "seed": seed,
                        "classifier": classifier,
                        "features": name,
                        "n_train": len(train),
                        "n_val": len(val),
                        "n_test": len(test),
                        "auc": roc_auc_score(y_test, prob),
                        "pr_auc": average_precision_score(
                            y_test, prob
                        ),
                        "f1": f1_score(y_test, pred),
                    })

            print(
                f"Completed: {threshold} seed={seed}",
                flush=True
            )

    result = pd.DataFrame(records)

    if len(result) != 90:
        raise ValueError(
            f"Expected 90 evaluations, got {len(result)}"
        )

    output = OUT_DIR / "all_classifiers_fixed.csv"
    result.to_csv(output, index=False)

    metadata = {
        "description": "Fixed-parameter classifier evaluation",
        "feature_table": str(FEATURE_PATH.relative_to(ROOT)),
        "split_directory": str(SPLIT_DIR.relative_to(ROOT)),
        "thresholds": THRESHOLDS,
        "seeds": SEEDS,
        "physchem_columns": PHYS,
        "docking_columns": docking_cols,
        "residual_alpha": RESIDUAL_ALPHA,
        "model_params": MODEL_PARAMS,
        "classification_threshold": 0.5,
        "validation_usage": "Not used for training or tuning",
        "test_usage": "Evaluation only",
        "versions": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "xgboost": xgboost.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }

    metadata_path = OUT_DIR / "all_classifiers_fixed_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\n=== Mean ROC-AUC ===")
    print(
        result.groupby(
            ["threshold", "classifier", "features"]
        )["auc"]
        .agg(["mean", "std"])
        .round(4)
        .to_string()
    )

    print("\n=== Mean PR-AUC ===")
    print(
        result.groupby(
            ["threshold", "classifier", "features"]
        )["pr_auc"]
        .agg(["mean", "std"])
        .round(4)
        .to_string()
    )

    print("\nSaved:", output)
    print("Saved:", metadata_path)


if __name__ == "__main__":
    main()
