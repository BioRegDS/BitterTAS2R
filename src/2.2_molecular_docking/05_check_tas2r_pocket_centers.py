from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

BASE = ROOT / Path("data/receptors")
AF = BASE / "alphafold"

centers = pd.read_csv(BASE / "tas2r_pocket_centers.csv")
parser = PDBParser(QUIET=True)

records = []

for _, row in centers.iterrows():
    receptor = row["receptor"]

    structure = parser.get_structure(
        receptor, str(AF / f"{receptor}.pdb")
    )

    coords = np.array([
        atom.coord
        for atom in structure.get_atoms()
        if atom.element not in ("H", "D")
    ])

    center = np.array([
        row["center_x"],
        row["center_y"],
        row["center_z"],
    ])

    distances = np.linalg.norm(coords - center, axis=1)

    records.append({
        "receptor": receptor,
        "min_distance_A": distances.min(),
        "atoms_within_2A": int(np.sum(distances < 2)),
        "atoms_within_4A": int(np.sum(distances < 4)),
        "atoms_within_6A": int(np.sum(distances < 6)),
    })

df = pd.DataFrame(records)

output = BASE / "tas2r_pocket_center_check.csv"
df.to_csv(output, index=False)

print(df.round(2).to_string(index=False))
print("\nSaved:", output)
