from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

INPUT = ROOT / Path("data/processed/tas2r_ligand_candidates.csv")
OUTPUT = ROOT / Path("data/processed/tas2r_ligand_candidate_check.csv")

df = pd.read_csv(INPUT)

allowed = {"C", "H", "N", "O", "S", "F", "Cl", "Br", "I", "P"}

records = []
element_counts = Counter()

for _, row in df.iterrows():
    smiles = row["docking_smiles_candidate"]

    if pd.isna(smiles):
        continue

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        records.append({
            "compound_id": row["compound_id"],
            "bitter": int(row["bitter"]),
            "valid": False,
            "mw": None,
            "formal_charge": None,
            "unusual_elements": "",
            "smiles": smiles,
        })
        continue

    elements = {a.GetSymbol() for a in mol.GetAtoms()}
    unusual = elements - allowed

    for element in unusual:
        element_counts[element] += 1

    records.append({
        "compound_id": row["compound_id"],
        "bitter": int(row["bitter"]),
        "valid": True,
        "mw": Descriptors.MolWt(mol),
        "formal_charge": Chem.GetFormalCharge(mol),
        "unusual_elements": ",".join(sorted(unusual)),
        "smiles": smiles,
    })

result = pd.DataFrame(records)
result.to_csv(OUTPUT, index=False)

print("=== Candidate ligand check ===")
print("Total:", len(result))
print("Valid:", int(result.valid.sum()))

print("\n=== Formal charge ===")
print(result.formal_charge.value_counts(dropna=False).sort_index())

print("\n=== Unusual elements ===")
for element, count in element_counts.most_common():
    print(f"{element}: {count}")

print("\n=== Molecular weight ===")
for threshold in [450, 600, 800, 1000]:
    print(
        f"MW > {threshold}:",
        int((result.mw > threshold).sum())
    )

print("\n=== Unusual-element compounds ===")
print(
    result[result.unusual_elements != ""][
        ["compound_id", "formal_charge",
         "unusual_elements", "smiles"]
    ].to_string(index=False, max_colwidth=80)
)

print("\nSaved:", OUTPUT)
