# TAS2R-Informed Machine Learning for Bitterness Prediction

<p align="center">
  <img src="docs/graphical_abstract.png" width="500" alt="Graphical abstract of the BitterTAS2R study">
</p>

## Overview

This repository contains analysis scripts and aggregate results supporting a study of bitterness prediction using molecular physicochemical descriptors and docking scores against 25 human TAS2R receptors. We compare physicochemical features alone, their combination with raw docking scores, and their combination with docking scores residualized against physicochemical descriptors. We also examine receptor-feature importance and the predictive performance of reduced receptor panels.

The curated dataset contains 2,408 compounds (907 bitter and 1,501 non-bitter). The docking-based analysis uses 2,339 compounds (868 bitter and 1,471 non-bitter), with 25 receptor scores per compound. Figures 2–4 can be regenerated from the archived aggregate results without rerunning docking or training models.

## Associated manuscript

- **Title:** Integrating Human Bitter Taste Receptor Docking Profiles into Machine Learning for Bitterness Prediction
- **Author:** Hiroaki Iwata
- **Publication status:** Manuscript in preparation for submission

## Requirements

The machine-learning and plotting workflows were developed in a conda environment with Python 3.11.17. Key packages include RDKit, NumPy, pandas, SciPy, scikit-learn, LightGBM, XGBoost, Matplotlib, Seaborn, and joblib.

```bash
conda env create -f environment.yml
conda activate bittertas2r
```

The pins in `environment.yml` define the public downstream environment. It uses RDKit 2026.03.1, whereas the recorded dataset curation and split generation used RDKit 2026.09.1. A fresh Linux conda environment was built successfully from this file for the repository audit. See [Software and analysis provenance](docs/software_versions.md) for the recorded versions, their scope, and upstream dependencies.

## Repository structure

```text
.
├── README.md
├── environment.yml
├── docs/
├── src/
│   ├── 2.1_dataset_preparation/
│   ├── 2.2_molecular_docking/
│   ├── 2.3_physicochemical_descriptors/
│   ├── 2.4_machine_learning/
│   ├── 2.5_receptor_panel/
│   └── figures/
├── data/
│   ├── processed/
│   │   └── frozen_splits/       # Aggregate split summary
│   └── receptors/
└── results/
    ├── dataset_qc/
    ├── methods_2_4_reproduction/
    ├── methods_2_5_reproduction/
    │   └── step47_analysis/
    ├── figures/
    └── supplementary/
```

## Usage

Run the following commands from the repository root of a working copy. They write results under `results/` and can replace archived outputs at the same paths.

### 1. Source data and local inputs

The original compound structures and bitterness labels are available from [BitterSweet](https://github.com/cosylabiiit/bittersweet/tree/master/data), as described by [Tuwani, Wadhwa and Bagler (2019)](https://doi.org/10.1038/s41598-019-43664-y). The current repository version distributes receptor metadata and aggregate outputs. The compound-level feature table and individual split assignments are kept separately.

To rerun model training using the study inputs, supply these files locally:

- `data/processed/tas2r_ml_features.csv` with the study's physicochemical descriptors, docking scores, and labels.
- The ten `data/processed/frozen_splits/frozen_split_0p{6,7}_seed{42,123,456,789,2026}.csv` assignments. Whole Butina clusters were assigned to a single partition at each Tanimoto similarity threshold. The scripts join the feature and split tables on `compound_id`.

The upstream scripts in `src/2.1_dataset_preparation/`, `src/2.2_molecular_docking/`, and `src/2.3_physicochemical_descriptors/` document processing. They require additional inputs, including the study-specific SMILES corrections and receptor and docking intermediates. See the [data dictionary](data/README.md).

### 2. Compare machine-learning classifiers (Methods 2.4)

```bash
python src/2.4_machine_learning/03_evaluate_all_classifiers.py
```

With the local study inputs in place, this script evaluates Random Forest, LightGBM, and XGBoost with the Physchem, RawDocking, and LinearResidual feature sets using the frozen splits. Its principal output is:

```text
results/methods_2_4_reproduction/all_classifiers_fixed.csv
```

### 3. Evaluate receptor panels (Methods 2.5)

```bash
python src/2.5_receptor_panel/03_evaluate_all_panels.py
python src/2.5_receptor_panel/04_analyze_panel_stability.py
```

The panel evaluation writes the following files. The repository includes the archived metrics and overall receptor importance; the per-fold and selected-receptor outputs are generated when the panel evaluation runs.

```text
results/methods_2_5_reproduction/all_panel_metrics.csv
results/methods_2_5_reproduction/all_panel_selected_receptors.csv
results/methods_2_5_reproduction/all_panel_receptor_importance.csv
results/methods_2_5_reproduction/all_panel_cv_fold_importance.csv
```

The stability analysis uses outputs from both Methods 2.4 and 2.5 and generates summaries under `results/methods_2_5_reproduction/step47_analysis/`, including `receptor_selection_frequency.csv`.

`src/2.5_receptor_panel/02_cv_receptor_importance.py` is also provided for receptor-importance analysis. Its standalone inputs and outputs should be checked before adding it to an automated end-to-end pipeline.

Reproducibility checks used the original study feature table and fixed split files. Classifier evaluation and figure generation were verified in a fresh Linux conda environment. The full receptor-panel evaluation and stability analysis were verified in a separate working copy of the study environment. The regenerated classifier metrics, panel and stability results, and figure data matched the archived CSVs byte for byte.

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

The analysis code, environment specification, receptor metadata, and aggregate results are available in this repository. The source compound structures and labels are available from the [BitterSweet data directory](https://github.com/cosylabiiit/bittersweet/tree/master/data). See the [data inventory](data/README.md) for the files distributed here and the local inputs required for training.

## Reproducibility notes

- Feature residualization and receptor selection must be fitted using training data only, to avoid test-set leakage.
- The five seeds represent alternative data partitions of an overlapping dataset, not five independent experimental datasets.
- Receptor-feature importance reflects predictive contribution within these models and should not be interpreted as direct evidence of receptor activation.

## Author

Hiroaki Iwata (BioRegDS)
