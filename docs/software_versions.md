# Software and analysis provenance

| Component | Version or identifier | Scope and evidence |
|---|---|---|
| AlphaFold Protein Structure Database | `model_v6` | Downloaded monomer models for all 25 receptors. The model identifiers are recorded in the [receptor metadata](../data/receptors/tas2r_receptor_docking_parameters.csv). |
| RDKit | 2026.09.1 | Recorded in the [curation](../results/dataset_qc/cleaning_summary.json) and [split generation](../results/dataset_qc/stratified_split_diagnostics/metadata.json) metadata. |
| RDKit | 2026.03.1 | Pin in the [public downstream environment](../environment.yml). The exact historical RDKit versions used for ligand preparation and physicochemical descriptor calculation remain unconfirmed. |
| Meeko | 0.8.0 | All 25 archived receptor PDBQT files were reproduced byte-for-byte with this version. The archived ligands do not identify the Meeko version used for their conversion. |
| AutoDock Vina | 1.2.7, `f458505-mod` | Production log identifier matched the conda-forge 1.2.7 executable in the study environment. |
| scikit-learn, LightGBM, XGBoost | 1.9.1, 4.7.0, 3.4.2 | [Classifier execution metadata](../results/methods_2_4_reproduction/all_classifiers_fixed_metadata.json). |

The public conda environment is for downstream use after supplying the study’s prepared feature table and fixed split files locally, and for figure generation from the distributed aggregate results. The upstream workflow also depends on source files, structural inputs, and software such as Biopython, Requests, TM-align, Meeko, and Vina. The archived split metadata describe the partitioning stage. The downstream scripts use the frozen assignments.
