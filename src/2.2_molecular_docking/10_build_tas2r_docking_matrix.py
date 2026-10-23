from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import json

import numpy as np
import pandas as pd

STATUS_DIR = ROOT / Path("results/docking_full/status")
OUT = ROOT / Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

records = []
problems = []

for path in sorted(STATUS_DIR.glob("TAS2R*/*.json")):
    try:
        data = json.loads(path.read_text())

        receptor = data["receptor"]
        compound_id = data["compound_id"]
        score = data.get("score")

        if (
            not data.get("success", False)
            or score is None
            or not np.isfinite(float(score))
        ):
            problems.append(str(path))
            continue

        records.append({
            "compound_id": compound_id,
            "receptor": receptor,
            "score": float(score),
        })

    except (OSError, ValueError, TypeError, KeyError):
        problems.append(str(path))

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError("No valid docking results found")

duplicates = df.duplicated(
    ["compound_id", "receptor"]
).sum()

if duplicates:
    raise RuntimeError(
        f"Duplicate docking results: {duplicates}"
    )

matrix = df.pivot(
    index="compound_id",
    columns="receptor",
    values="score",
)

matrix = matrix.reindex(
    columns=sorted(
        matrix.columns,
        key=lambda x: int(x.replace("TAS2R", ""))
    )
)

matrix.columns.name = None
matrix = matrix.sort_index()

output = OUT / "tas2r_docking_scores.csv"
matrix.to_csv(output)

print("=== Docking matrix ===")
print("Valid records:", len(df))
print("Shape:", matrix.shape)
print("Missing values:", int(matrix.isna().sum().sum()))
print("Invalid status files:", len(problems))

print("\n=== Overall score distribution ===")
print(
    df.score.describe(
        percentiles=[.01, .05, .25, .5, .75, .95, .99]
    ).round(3)
)

print("\n=== Receptor-wise score summary ===")
summary = (
    df.groupby("receptor")
    .score.agg(["count", "mean", "std", "min", "max"])
    .round(3)
)
print(summary.to_string())

print("\n=== Compounds with incomplete docking ===")
missing_per_compound = matrix.isna().sum(axis=1)
print(
    missing_per_compound[
        missing_per_compound > 0
    ].head(20)
)

print("\n=== Receptor correlations ===")
corr = matrix.corr()
upper = corr.where(
    np.triu(
        np.ones(corr.shape, dtype=bool),
        k=1
    )
)
values = upper.stack()
print(
    values.describe().round(3)
)

print("\nSaved:", output)

if problems:
    problem_file = OUT / "tas2r_docking_invalid_files.txt"
    problem_file.write_text("\n".join(problems) + "\n")
    print("Problem list:", problem_file)

if matrix.shape != (2339, 25):
    print("WARNING: Unexpected matrix shape")

if matrix.isna().any().any():
    print("WARNING: Missing docking scores")
