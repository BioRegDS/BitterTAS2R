from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import subprocess
import time

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

INPUT = ROOT / Path("data/processed/tas2r_ligand_candidate_check.csv")
OUT = ROOT / Path("data/ligands/full")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

# Hg-containing compounds are not supported by this protocol.
df = df[
    ~df["unusual_elements"].fillna("").str.contains("Hg")
].copy()

records = []

for i, row in enumerate(df.itertuples(index=False), 1):
    cid = row.compound_id
    start = time.time()

    sdf = OUT / f"{cid}.sdf"
    pdbqt = OUT / f"{cid}.pdbqt"

    result = {
        "compound_id": cid,
        "bitter": int(row.bitter),
        "mw": row.mw,
        "formal_charge": row.formal_charge,
        "status": "failed",
        "embedding_method": "",
        "forcefield": "",
        "energy": None,
        "error": "",
        "seconds": None,
    }

    try:
        mol = Chem.MolFromSmiles(row.smiles)
        if mol is None:
            raise RuntimeError("Invalid SMILES")

        mol = Chem.AddHs(mol)

        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.maxIterations = 500

        embed_status = AllChem.EmbedMolecule(mol, params)
        method = "ETKDG"

        if embed_status != 0:
            mol.RemoveAllConformers()

            params.useRandomCoords = True
            params.randomSeed = 123
            params.maxIterations = 1000

            embed_status = AllChem.EmbedMolecule(mol, params)
            method = "ETKDG_random_coords"

        if embed_status != 0:
            raise RuntimeError("Embedding failed")

        result["embedding_method"] = method

        if AllChem.MMFFHasAllMoleculeParams(mol):
            props = AllChem.MMFFGetMoleculeProperties(mol)
            ff = AllChem.MMFFGetMoleculeForceField(mol, props)
            result["forcefield"] = "MMFF94"

        elif AllChem.UFFHasAllMoleculeParams(mol):
            ff = AllChem.UFFGetMoleculeForceField(mol)
            result["forcefield"] = "UFF"

        else:
            raise RuntimeError("No force field parameters")

        convergence = ff.Minimize(maxIts=2000)

        result["energy"] = round(ff.CalcEnergy(), 3)

        if convergence != 0:
            result["status"] = "optimization_not_converged"
            raise RuntimeError("Optimization not converged")

        writer = Chem.SDWriter(str(sdf))
        writer.write(mol)
        writer.close()

        proc = subprocess.run(
            [
                "mk_prepare_ligand.py",
                "-i", str(sdf),
                "-o", str(pdbqt),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )

        if proc.returncode != 0:
            raise RuntimeError(
                "Meeko: " + (proc.stderr or proc.stdout)[-500:]
            )

        if not pdbqt.exists() or pdbqt.stat().st_size == 0:
            raise RuntimeError("Missing or empty PDBQT")

        result["status"] = "success"

    except Exception as e:
        result["error"] = str(e)

        if result["status"] != "optimization_not_converged":
            result["status"] = "failed"

        # Never leave an invalid docking file from a failed attempt.
        if pdbqt.exists() and result["status"] != "success":
            pdbqt.unlink()

    result["seconds"] = round(time.time() - start, 2)
    records.append(result)

    if i % 100 == 0 or i == len(df):
        summary = pd.DataFrame(records)
        summary.to_csv(
            OUT / "preparation_summary.csv",
            index=False,
        )
        print(
            f"[{i}/{len(df)}] "
            f"success={(summary.status == 'success').sum()} "
            f"failed={(summary.status != 'success').sum()}",
            flush=True,
        )

summary = pd.DataFrame(records)
summary.to_csv(
    OUT / "preparation_summary.csv",
    index=False,
)

print("\n=== Full ligand preparation ===")
print(summary.status.value_counts())

print("\n=== Runtime ===")
print(summary.seconds.describe().round(2))

print("\n=== Failures ===")
print(
    summary[summary.status != "success"][
        ["compound_id", "mw", "status", "error"]
    ].to_string(index=False, max_colwidth=100)
)

print("\nSaved:", OUT / "preparation_summary.csv")
