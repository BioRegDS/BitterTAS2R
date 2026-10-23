from pathlib import Path
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/processed/bitter_clean.csv"
OUT = ROOT / "results/dataset_qc/butina"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

print("Columns:", df.columns.tolist())

smiles_col = next(
    (c for c in ["canonical_smiles", "smiles"] if c in df.columns),
    None
)
label_col = next(
    (c for c in ["bitter", "Bitter"] if c in df.columns),
    None
)

if smiles_col is None or label_col is None:
    raise ValueError("SMILES or label column not found")

labels = df[label_col].astype(int).to_numpy()
smiles = df[smiles_col].tolist()

mols = [Chem.MolFromSmiles(s) for s in smiles]
if any(m is None for m in mols):
    raise ValueError("Invalid SMILES found")

generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048
)
fps = [generator.GetFingerprint(m) for m in mols]

n = len(fps)
print(f"Compounds: {n}")
print(f"RDKit: {rdBase.rdkitVersion}")

# Butinaが要求する下三角距離行列
distances = []
for i in range(1, n):
    similarities = DataStructs.BulkTanimotoSimilarity(
        fps[i], fps[:i]
    )
    distances.extend(1.0 - s for s in similarities)

print(f"Pairwise distances: {len(distances):,}")

results = []

for threshold in [0.6, 0.7, 0.8]:
    print(f"\n=== Similarity threshold: {threshold} ===")

    clusters = Butina.ClusterData(
        distances,
        nPts=n,
        distThresh=1.0 - threshold,
        isDistData=True,
        reordering=True
    )

    assignments = np.full(n, -1, dtype=int)

    for cid, members in enumerate(clusters):
        for idx in members:
            assignments[idx] = cid

    if (assignments < 0).any():
        raise RuntimeError("Unassigned compounds")

    sizes = np.array([len(c) for c in clusters])
    singleton_count = int((sizes == 1).sum())

    cluster_df = pd.DataFrame({
        "cluster_id": np.arange(len(clusters)),
        "n_compounds": sizes,
        "n_positive": [
            int(labels[list(c)].sum()) for c in clusters
        ]
    })
    cluster_df["positive_rate"] = (
        cluster_df["n_positive"] / cluster_df["n_compounds"]
    )

    assignment_df = df.copy()
    assignment_df["cluster_id"] = assignments

    tag = str(threshold).replace(".", "p")

    cluster_df.to_csv(
        OUT / f"cluster_summary_{tag}.csv",
        index=False
    )
    assignment_df.to_csv(
        OUT / f"cluster_assignments_{tag}.csv",
        index=False
    )

    result = {
        "threshold": threshold,
        "n_clusters": len(clusters),
        "largest_cluster": int(sizes.max()),
        "top5_cluster_sizes": sorted(
            sizes.tolist(), reverse=True
        )[:5],
        "singleton_clusters": singleton_count,
        "compounds_in_singletons": singleton_count,
        "clusters_ge_10": int((sizes >= 10).sum()),
        "clusters_ge_50": int((sizes >= 50).sum()),
        "clusters_ge_100": int((sizes >= 100).sum())
    }
    results.append(result)

    for key, value in result.items():
        print(f"{key}: {value}")

with open(OUT / "butina_summary.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved to:", OUT)
