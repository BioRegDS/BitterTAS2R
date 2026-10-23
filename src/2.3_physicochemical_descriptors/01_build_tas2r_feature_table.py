from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/processed"

docking = pd.read_csv(
    OUT / "tas2r_docking_scores.csv"
)

ligands = pd.read_csv(
    OUT / "tas2r_ligand_candidates.csv"
)

ligands = ligands[
    ["compound_id", "bitter", "docking_smiles_candidate"]
].drop_duplicates("compound_id")

records = []

for _, row in ligands.iterrows():
    smi = row.docking_smiles_candidate

    if pd.isna(smi):
        continue

    mol = Chem.MolFromSmiles(str(smi))

    if mol is None:
        continue

    records.append({
        "compound_id": row.compound_id,
        "bitter": int(row.bitter),
        "MW": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": Descriptors.NumHDonors(mol),
        "HBA": Descriptors.NumHAcceptors(mol),
        "RotB": Descriptors.NumRotatableBonds(mol),
        "HeavyAtoms": mol.GetNumHeavyAtoms(),
        "RingCount": Descriptors.RingCount(mol),
        "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
    })

physchem = pd.DataFrame(records)

merged = docking.merge(
    physchem,
    on="compound_id",
    how="inner",
    validate="one_to_one",
)

receptor_cols = [
    c for c in merged.columns if c.startswith("TAS2R")
]

physchem_cols = [
    "MW", "LogP", "TPSA", "HBD", "HBA",
    "RotB", "HeavyAtoms", "RingCount", "FractionCSP3"
]

merged = merged[
    ["compound_id", "bitter"]
    + physchem_cols
    + receptor_cols
]

output = OUT / "tas2r_ml_features.csv"
merged.to_csv(output, index=False)

print("=== ML feature table ===")
print("Shape:", merged.shape)
print("Bitter:", int(merged.bitter.sum()))
print("Non-bitter:", int((merged.bitter == 0).sum()))

print("\nPhyschem features:", len(physchem_cols))
print("Docking features:", len(receptor_cols))

print("\nMissing values:")
print(merged.isna().sum().loc[lambda x: x > 0])

print("\nSaved:", output)

assert len(merged) == 2339
assert len(receptor_cols) == 25
assert merged[physchem_cols + receptor_cols].notna().all().all()
