# 2.3 Physicochemical Descriptors and Docking Score Adjustment

## Overview

This directory contains scripts for calculating physicochemical
descriptors and adjusting molecular docking scores using linear
regression-based residualization.

The analysis uses 2,339 compounds, nine physicochemical descriptors,
and docking scores against 25 human TAS2Rs.

## Scripts

| Script | Purpose |
|---|---|
| `01_build_tas2r_feature_table.py` | Calculate physicochemical descriptors and merge docking scores |
| `02_residualize_docking.py` | Apply train-only Ridge regression residualization |

## Physicochemical descriptors

Nine descriptors are calculated using RDKit:

1. Molecular weight (MW)
2. Calculated lipophilicity (LogP)
3. Topological polar surface area (TPSA)
4. Hydrogen bond donors (HBD)
5. Hydrogen bond acceptors (HBA)
6. Rotatable bonds (RotB)
7. Heavy atom count (HeavyAtoms)
8. Ring count (RingCount)
9. Fraction of sp3-hybridized carbon atoms (FractionCSP3)

Descriptors are calculated from `docking_smiles_candidate`,
the molecular representation selected for ligand preparation.

The feature table contains:

- Compound ID
- Binary bitterness label
- Nine physicochemical descriptors
- Docking scores for 25 TAS2Rs

Output:

`data/processed/tas2r_ml_features.csv`

Expected shape: 2,339 rows and 36 columns.

## Docking score adjustment

Docking scores can be influenced by physicochemical properties,
including molecular size.

A Ridge regression model is used to estimate the component of each
docking score that can be explained by the nine physicochemical
descriptors.

For each training split:

1. Fit a StandardScaler to training physicochemical descriptors.
2. Fit a separate StandardScaler to training docking scores.
3. Fit multi-output Ridge regression using the standardized
   training descriptors and docking scores.
4. Subtract the Ridge-predicted docking scores from the
   standardized observed docking scores.
5. Apply the fitted scalers and Ridge model to validation
   and test data without refitting.

The residual docking features are defined as:

    D_residual = D_standardized - Ridge(P_standardized)

where P represents the nine physicochemical descriptors and
D represents the 25 receptor docking scores.

The current implementation uses Ridge alpha = 10.0 by default.

The archived [Methods 2.4 classifier run metadata](../../results/methods_2_4_reproduction/all_classifiers_fixed_metadata.json) and [Methods 2.5 panel run metadata](../../results/methods_2_5_reproduction/all_panel_metadata.json) both record `alpha = 10.0`.

## Prevention of data leakage

The residualization model must be fitted exclusively on the
training partition of each evaluation split.

Validation and test data must not be used to estimate:

- Physicochemical descriptor means or standard deviations
- Docking score means or standard deviations
- Ridge regression coefficients

The residualization module is therefore called within the
machine learning evaluation workflow rather than applied
to the entire dataset before splitting.

The module does not use bitterness labels when fitting Ridge.

## Reproducibility verification

### Feature table

An earlier research-side check recalculated the feature table and compared it with the archived CSV. The inputs for that upstream calculation are held separately from this repository.

- Compounds: 2,339
- Physicochemical descriptors: 9
- Docking descriptors: 25
- Column order: identical
- Compound IDs: identical
- Maximum absolute numerical difference: 2.27e-13
- Result: PASS

### Ridge residualization

A functional verification was conducted using a stratified
random train/test split with random_state = 42.

- Training compounds: 1,871
- Test compounds: 468
- Training residual shape: (1871, 25)
- Test residual shape: (468, 25)
- All residual values finite: PASS
- Ridge coefficients unchanged after modifying test inputs: PASS
- Training residuals unchanged after modifying test inputs: PASS
- Result: PASS

This is a functional test, not a reproduction of the
archived classification performance.

## Relationship to Section 2.4

The residualization module must be integrated into the
machine learning evaluation pipeline.

Three feature configurations can be compared:

- Physchem: nine physicochemical descriptors
- RawDocking: physicochemical descriptors plus raw docking scores
- LinearResidual: physicochemical descriptors plus residualized
  docking scores

The downstream evaluator uses these three configurations on the fixed Butina splits.

Model performance should be evaluated using identical
train/validation/test splits across feature configurations.

## Remaining verification

The exact historical RDKit version for descriptor generation is unconfirmed. See [software and analysis provenance](../../docs/software_versions.md) for the recorded software versions and the public environment.

## Dependencies

- Python
- NumPy
- pandas
- RDKit
- scikit-learn
