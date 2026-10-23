from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import subprocess
import tempfile
import numpy as np
import pandas as pd

BASE = ROOT / Path("data/receptors")
AF = BASE / "alphafold"
REFERENCE = AF / "TAS2R16.pdb"

# Experimental salicin center transferred to TAS2R16 AlphaFold coordinates
CENTER16 = np.array([-11.382, 2.916, 9.583])

records = []

for path in sorted(AF.glob("TAS2R*.pdb")):
    receptor = path.stem

    if receptor == "TAS2R16":
        records.append({
            "receptor": receptor,
            "center_x": CENTER16[0],
            "center_y": CENTER16[1],
            "center_z": CENTER16[2],
            "tm_score": 1.0,
            "rmsd": 0.0,
        })
        continue

    with tempfile.TemporaryDirectory() as tmp:
        matrix_path = Path(tmp) / "matrix.txt"

        result = subprocess.run(
            [
                "TMalign",
                str(REFERENCE),
                str(path),
                "-m",
                str(matrix_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        rows = []
        for line in matrix_path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5 and parts[0] in ("0", "1", "2"):
                rows.append([float(x) for x in parts[1:]])

        if len(rows) != 3:
            raise RuntimeError(f"Invalid matrix: {receptor}")

        matrix = np.array(rows)
        translation = matrix[:, 0]
        rotation = matrix[:, 1:]

        center = rotation @ CENTER16 + translation

        tm_scores = []
        rmsd = np.nan

        import re

        for line in result.stdout.splitlines():
            if line.startswith("Aligned length="):
                match = re.search(r"RMSD=\s*([\d.]+)", line)
                if match:
                    rmsd = float(match.group(1))

            if line.startswith("TM-score="):
                match = re.search(r"TM-score=\s*([\d.]+)", line)
                if match:
                    tm_scores.append(float(match.group(1)))

        records.append({
            "receptor": receptor,
            "center_x": center[0],
            "center_y": center[1],
            "center_z": center[2],
            "tm_score": tm_scores[1] if len(tm_scores) == 2 else np.nan,
            "rmsd": rmsd,
        })

df = pd.DataFrame(records)
df = df.sort_values("receptor")

output = BASE / "tas2r_pocket_centers.csv"
df.to_csv(output, index=False)

print(df.round(3).to_string(index=False))
print("\nSaved:", output)
print("Receptors:", len(df))
print("Minimum TM-score:", round(df.tm_score.min(), 3))
print("Maximum RMSD:", round(df.rmsd.max(), 3))
