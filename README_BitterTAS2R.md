# TAS2R-Informed Machine Learning for Bitterness Prediction

<!-- Optional: add a graphical abstract after placing the image in docs/graphical_abstract.png.
<p align="center">
  <img src="docs/graphical_abstract.png" width="500" alt="Study workflow">
</p>
-->

## Overview

This repository contains analysis scripts and selected datasets supporting a study of bitterness prediction using molecular physicochemical descriptors and docking scores against 25 human TAS2R receptors. We compare physicochemical features alone, their combination with raw docking scores, and their combination with docking scores residualized against physicochemical descriptors. We also examine receptor-feature importance and the predictive performance of reduced receptor panels.

The curated dataset contains 2,408 compounds (907 bitter and 1,501 non-bitter). The docking-based analysis uses 2,339 compounds (868 bitter and 1,471 non-bitter), with 25 receptor scores per compound. Molecular docking is computationally expensive; the provided feature table allows the machine-learning and figure-generation workflows to be used **without rerunning docking**.

## Paper

- **Title:** To be added upon manuscript finalization
- **Journal:** To be added
- **DOI:** To be added

## Requirements

The machine-learning and plotting workflows were developed in a conda environment with Python 3.11.17. Key packages include RDKit, NumPy, pandas, SciPy, scikit-learn, LightGBM, XGBoost, Matplotlib, Seaborn, and joblib.

```bash
conda env create -f environment.yml
conda activate bittertas2r
```

The version pins in `environment.yml` document the development environment; installation of all exact versions from conda-forge has not yet been independently verified. The docking pipeline may require additional software and structural inputs not covered by this environment.

## Repository structure

```text
.
├── README.md
├── environment.yml
├── src/
│   ├── 2.1_dataset_preparation/
│   ├── 2.2_molecular_docking/
│   ├── 2.3_physicochemical_descriptors/
│   ├── 2.4_machine_learning/
│   ├── 2.5_receptor_panel/
│   └── figures/
├── data/
│   └── processed/
│       ├── tas2r_ml_features.csv
│       └── frozen_splits/
└── results/
    ├── methods_2_4_reproduction/
    ├── methods_2_5_reproduction/
    │   └── step47_analysis/
    └── figures/
```

## Usage

Run the following commands from the repository root.

### 1. Input data and fixed splits

- `data/processed/tas2r_ml_features.csv`: physicochemical descriptors and receptor docking features for the docking-based analysis.
- `data/processed/frozen_splits/frozen_split_0p6_seed*.csv` and `frozen_split_0p7_seed*.csv`: ten frozen molecular-cluster data splits, using five seeds (42, 123, 456, 789, 2026) for each clustering threshold.

The scripts in `src/2.1_dataset_preparation/`, `src/2.2_molecular_docking/`, and `src/2.3_physicochemical_descriptors/` document upstream processing. **These upstream steps are not required to regenerate the published machine-learning figures from the supplied intermediate data.** Their complete end-to-end execution has not been verified in this public layout.

### 2. Compare machine-learning classifiers (Methods 2.4)

```bash
python src/2.4_machine_learning/03_evaluate_all_classifiers.py
```

This script evaluates Random Forest, LightGBM, and XGBoost with the Physchem, RawDocking, and LinearResidual feature sets using the frozen splits. Its principal output is:

```text
results/methods_2_4_reproduction/all_classifiers_fixed.csv
```

### 3. Evaluate receptor panels (Methods 2.5)

```bash
python src/2.5_receptor_panel/03_evaluate_all_panels.py
python src/2.5_receptor_panel/04_analyze_panel_stability.py
```

The panel evaluation produces, among other files:

```text
results/methods_2_5_reproduction/all_panel_metrics.csv
results/methods_2_5_reproduction/all_panel_selected_receptors.csv
results/methods_2_5_reproduction/all_panel_receptor_importance.csv
results/methods_2_5_reproduction/all_panel_cv_fold_importance.csv
```

The stability analysis uses outputs from both Methods 2.4 and 2.5 and generates summaries under `results/methods_2_5_reproduction/step47_analysis/`, including `receptor_selection_frequency.csv`.

`src/2.5_receptor_panel/02_cv_receptor_importance.py` is also provided for receptor-importance analysis. Its standalone inputs and outputs should be checked before adding it to an automated end-to-end pipeline.

**Note:** The machine-learning scripts have passed syntax and principal-input-file checks in the public directory, but the full training pipeline has not yet been rerun there. Run times may be substantial.

### 4. Reproduce Figures 2–4 without retraining

The repository includes the compact result tables required by the plotting scripts. Generate the figures with:

```bash
python src/figures/plot_figure2.py
python src/figures/plot_figure3.py
python src/figures/plot_figure4.py
```

- **Figure 2:** Model comparison and paired ROC-AUC differences.
- **Figure 3:** Receptor permutation importance and five-receptor selection frequency.
- **Figure 4:** ROC-AUC across reduced receptor-panel sizes, comparing importance-based and random selection.

Plots are saved to `results/figures/`. These three plotting commands have been successfully executed from the public repository directory, and their reported summaries matched the original analysis. Figure 1 is a conceptual workflow and is not generated by these scripts.

## Data Availability

This repository is intended to provide the processed docking-feature table, frozen data splits, analysis scripts, and compact results necessary to regenerate Figures 2–4. The original source datasets and any redistributed compound-level information remain subject to their respective licenses and reuse conditions; verify redistribution permissions before making the repository public.

Raw docking poses and other large intermediate files are not included. Users do not need to repeat the docking calculations to reproduce the downstream machine-learning figures.

## Reproducibility notes

- Feature residualization and receptor selection must be fitted using training data only, to avoid test-set leakage.
- The five seeds represent alternative data partitions of an overlapping dataset, not five independent experimental datasets.
- Receptor-feature importance reflects predictive contribution within these models and should not be interpreted as direct evidence of receptor activation.

## Author

BioRegDS (Data Science Unit, Department of Biological Regulation)
