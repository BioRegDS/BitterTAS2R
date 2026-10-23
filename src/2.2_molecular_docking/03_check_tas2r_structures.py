
from pathlib import Path
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, PPBuilder
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[2]
MASTER = ROOT / "data/receptors/tas2r_receptor_master_with_structures.csv"

df = pd.read_csv(MASTER)
parser = PDBParser(QUIET=True)
rows = []

for _, row in df.iterrows():
    receptor = row["receptor"]
    pdb_path = ROOT / row["alphafold_pdb_file"]
    fasta_path = ROOT / row["fasta_file"]

    fasta_seq = "".join(
        line.strip()
        for line in fasta_path.read_text().splitlines()
        if not line.startswith(">")
    )

    structure = parser.get_structure(receptor, pdb_path)
    chains = list(structure.get_chains())

    if len(chains) != 1:
        print(f"WARNING: {receptor} has {len(chains)} chains")

    residues = [
        r for r in structure.get_residues()
        if r.id[0] == " "
    ]

    pdb_seq = "".join(
        seq1(r.resname, custom_map={"UNK": "X"})
        for r in residues
    )

    ca_atoms = [
        r["CA"] for r in residues if "CA" in r
    ]

    plddt = np.array(
        [a.bfactor for a in ca_atoms],
        dtype=float
    )

    coords = np.array(
        [a.coord for a in structure.get_atoms()]
    )

    rows.append({
        "receptor": receptor,
        "uniprot": row["uniprot"],
        "fasta_length": len(fasta_seq),
        "pdb_residues": len(residues),
        "sequence_match": fasta_seq == pdb_seq,
        "ca_count": len(ca_atoms),
        "mean_plddt": round(float(plddt.mean()), 2),
        "median_plddt": round(float(np.median(plddt)), 2),
        "fraction_plddt_below_50": round(
            float(np.mean(plddt < 50)), 3
        ),
        "fraction_plddt_above_70": round(
            float(np.mean(plddt >= 70)), 3
        ),
        "coordinates_finite": bool(
            np.isfinite(coords).all()
        )
    })

result = pd.DataFrame(rows)

out = ROOT / "data/receptors/tas2r_structure_quality.csv"
result.to_csv(out, index=False)

print("\n=== TAS2R structure quality ===")
print(result.to_string(index=False))
print(f"\nSaved: {out}")

print("\n=== Summary ===")
print("Sequence matches:", result["sequence_match"].sum(), "/ 25")
print("Mean pLDDT range:",
      result["mean_plddt"].min(),
      "-",
      result["mean_plddt"].max())
print("Finite coordinates:",
      result["coordinates_finite"].sum(), "/ 25")
