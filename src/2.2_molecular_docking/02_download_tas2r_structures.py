
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
MASTER = ROOT / "data/receptors/tas2r_receptor_master.csv"
OUT = ROOT / "data/receptors/alphafold"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MASTER).fillna("")
session = requests.Session()

for i, row in df.iterrows():
    receptor = row["receptor"]
    accession = row["uniprot"]

    # AlphaFold DB APIで利用可能な構造を確認
    api = f"https://alphafold.ebi.ac.uk/api/prediction/{accession}"

    try:
        response = session.get(api, timeout=60)
        response.raise_for_status()
        entries = response.json()

        if not entries:
            raise ValueError("No AlphaFold prediction found")

        # APIが返す実際の構造URLを使用
        entry = entries[0]
        pdb_url = entry.get("pdbUrl")

        if not pdb_url:
            raise ValueError("No PDB URL available")

        pdb_response = session.get(pdb_url, timeout=120)
        pdb_response.raise_for_status()

        pdb_path = OUT / f"{receptor}.pdb"
        pdb_path.write_bytes(pdb_response.content)

        df.loc[i, "alphafold_pdb_file"] = str(
            pdb_path.relative_to(ROOT)
        )
        df.loc[i, "alphafold_status"] = "downloaded"
        df.loc[i, "alphafold_source_url"] = pdb_url

        print(f"OK  {receptor}: {pdb_path.name}")

    except Exception as exc:
        df.loc[i, "alphafold_status"] = "failed"
        df.loc[i, "alphafold_error"] = str(exc)
        print(f"FAIL {receptor}: {exc}")

output = ROOT / "data/receptors/tas2r_receptor_master_with_structures.csv"
df.to_csv(output, index=False)

print("\n=== Download summary ===")
print(df["alphafold_status"].value_counts().to_string())
print(f"\nSaved: {output}")
