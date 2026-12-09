# Data

The docking-based analysis used 2,339 compounds (868 bitter and 1,471 non-bitter). They were drawn from a curated set of 2,408 compounds (907 bitter and 1,501 non-bitter). The current repository version contains receptor metadata and an aggregate split summary. The study retains the compound-level analysis inputs separately.

## Files distributed in this version

| Path | Contents |
|---|---|
| [`processed/frozen_splits/frozen_split_summary.csv`](processed/frozen_splits/frozen_split_summary.csv) | Aggregate split counts and diagnostics for the 2,408 curated compounds across ten fixed splits. |
| [`receptors/tas2r_receptor_docking_parameters.csv`](receptors/tas2r_receptor_docking_parameters.csv) | UniProt accessions, AlphaFold model identifiers and versions, docking box centers and dimensions in Å, and Vina production settings for the 25 receptors. |

## Local inputs for model training

The modeling scripts expect `processed/tas2r_ml_features.csv` and ten individual `processed/frozen_splits/frozen_split_0p{6,7}_seed{42,123,456,789,2026}.csv` files under `data/`. Supply the original study versions locally to rerun training. For each split, join by `compound_id` starting from the 2,339 rows in the feature table. The 69 additional split records belong to the curated set. The split files hold the curated SMILES, while descriptors are calculated on the selected docking ligand, which can differ if a fragment was selected.

## Feature-table columns

| Column | Definition |
|---|---|
| `compound_id` | Study-specific compound identifier |
| `bitter` | Binary source-derived label (1 for bitter, 0 for non-bitter) |
| `MW` | RDKit molecular weight (g/mol) |
| `LogP` | RDKit estimate of the octanol/water partition coefficient, on a base-10 log scale |
| `TPSA` | Topological polar surface area (Å²) |
| `HBD`, `HBA` | Counts of hydrogen-bond donors and acceptors |
| `RotB` | Number of rotatable bonds |
| `HeavyAtoms` | Number of non-hydrogen atoms |
| `RingCount` | Number of rings |
| `FractionCSP3` | Fraction of carbon atoms with sp³ hybridization |
| `TAS2R*` | Raw AutoDock Vina docking score for the named receptor (kcal/mol), taken from the first reported mode |

Residualized docking features are generated within the training workflow. The raw score table retains the observed positive and extreme values.

## Fixed split format

- `cluster_id` identifies the Butina cluster at the threshold encoded in the filename. Whole clusters are assigned together. A cluster identifier is specific to its threshold.
- `split_normalized` gives the modeling partition (`train`, `val`, or `test`). `diagnostic_split` preserves the earlier naming of the same assignment. `original_splits` preserves the upstream BitterSweet split provenance.
- `bitter` and `smiles` carry the curated label and molecular representation. `n_source_rows`, `source_names`, and `source_references` record source provenance.
- `max_tanimoto_to_train`, `murcko_scaffold`, `nearest_train_row_index`, `nearest_train_smiles`, and `scaffold_present_in_train` are audit annotations. Several audit columns are intentionally blank where they do not apply. Bemis–Murcko scaffold annotations were used for overlap checks; the partitioning unit was the Butina cluster.

## Sources and use

The compound structures and labels originate from [Tuwani, Wadhwa and Bagler, *Scientific Reports* 9, 7155 (2019)](https://doi.org/10.1038/s41598-019-43664-y) and the [BitterSweet data directory](https://github.com/cosylabiiit/bittersweet/tree/master/data). The study’s local split files retain source references for individual compounds. Cite the BitterSweet paper and the relevant original sources when using these data. Receptor accessions and model identifiers refer to [UniProt](https://www.uniprot.org/) and the [AlphaFold Protein Structure Database](https://alphafold.ebi.ac.uk/).

Obtain the original TSV files directly from BitterSweet and follow the applicable source terms. The study-specific compound-level datasets, curation and exclusion records are held separately from this version.
