# 2.1 Dataset Preparation

This directory contains scripts for dataset cleaning, Butina clustering,
and cluster-disjoint data splitting.

## Execution

These commands document the upstream workflow. Run them from the project root of a separate working copy after supplying the original BitterSweet TSV files under `references/bittersweet/data/` and the study's `config/smiles_corrections.csv`. Supply the study’s original frozen split files locally for downstream model reproduction. The current repository version distributes their aggregate summary.

```bash
python src/2.1_dataset_preparation/01_clean_dataset.py
python src/2.1_dataset_preparation/02_analyze_butina.py
python src/2.1_dataset_preparation/03_create_cluster_splits.py
python src/2.1_dataset_preparation/04_finalize_splits.py
```

## Workflow

1. `01_clean_dataset.py`
   - Applies documented SMILES corrections.
   - Canonicalizes molecular structures.
   - Removes conflicting labels and merges duplicates.
   - Produces 2,408 unique compounds.

2. `02_analyze_butina.py`
   - Calculates Morgan fingerprints (radius 2, 2048 bits).
   - Performs Butina clustering at Tanimoto similarity thresholds
     of 0.6, 0.7, and 0.8.

3. `03_create_cluster_splits.py`
   - Generates cluster-disjoint train/validation/test splits.
   - Targets an 80:10:10 ratio while balancing positive labels.
   - Uses five random seeds: 42, 123, 456, 789, and 2026.

4. `04_finalize_splits.py`
   - Freezes splits for thresholds 0.6 and 0.7.
   - Calculates similarity and scaffold diagnostics.
   - Saves checksums and software version information.

## Reproducibility

The workflow was rerun and compared with the original analysis outputs.

- Cleaned dataset: 2,408 compounds
- Frozen splits: 10/10 configurations matched after SMILES canonicalization

One compound had an equivalent but differently written canonical SMILES
between the original and regenerated datasets.

Both representations were confirmed to have the same canonical SMILES
and InChIKey using RDKit 2025.03.3.

The regenerated frozen split files matched the original files after
SMILES canonicalization.

## Notes

The frozen splits contain 2,408 compounds. The subsequent docking-based
machine learning analysis uses 2,339 compounds.

Verify the original dataset's redistribution permissions before
publishing input files.
