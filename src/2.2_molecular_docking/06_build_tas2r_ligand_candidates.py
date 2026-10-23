from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import pandas as pd
from rdkit import Chem

INPUT = ROOT / Path("data/processed/bitter_clean.csv")
OUTPUT = ROOT / Path("data/processed/tas2r_ligand_candidates.csv")

df = pd.read_csv(INPUT)
records = []

for _, row in df.iterrows():
    cid = row["compound_id"]
    smiles = str(row["smiles"])

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        records.append({
            "compound_id": cid,
            "bitter": int(row["bitter"]),
            "status": "invalid_smiles",
            "docking_smiles_candidate": None,
            "n_organic_fragments": 0,
        })
        continue

    fragments = Chem.GetMolFrags(mol, asMols=True)

    organic = [
        frag for frag in fragments
        if any(atom.GetSymbol() == "C" for atom in frag.GetAtoms())
    ]

    organic_smiles = [
        Chem.MolToSmiles(frag, isomericSmiles=True)
        for frag in organic
    ]

    unique = sorted(set(organic_smiles))

    if len(organic) == 0:
        status = "no_organic"
        candidate = None

    elif len(unique) == 1:
        status = (
            "single_organic"
            if len(organic) == 1
            else "repeated_organic"
        )
        candidate = unique[0]

    else:
        status = "manual_review"
        candidate = None

    records.append({
        "compound_id": cid,
        "bitter": int(row["bitter"]),
        "status": status,
        "docking_smiles_candidate": candidate,
        "n_organic_fragments": len(organic),
    })

result = pd.DataFrame(records)
result.to_csv(OUTPUT, index=False)

print("=== Docking ligand candidates ===")
print(pd.crosstab(
    result["status"],
    result["bitter"],
    margins=True
))

print("\nCandidate SMILES available:",
      int(result.docking_smiles_candidate.notna().sum()))

print("Manual review:",
      int((result.status == "manual_review").sum()))

print("Saved:", OUTPUT)
