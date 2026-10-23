#!/usr/bin/env python3
"""Diagnostic group-stratified splits for BitterTAS2R (not final test splits)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / 'results/dataset_qc/butina'
OUT = ROOT / 'results/dataset_qc/stratified_split_diagnostics'
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 123, 456, 789, 2026]
THRESHOLDS = [0.6, 0.7]
RATIOS = np.array([0.8, 0.1, 0.1])
PARTS = ['train', 'validation', 'test']


def get_columns(df):
    smi = next((c for c in ('canonical_smiles', 'smiles', 'Canonical SMILES', 'SMILES') if c in df), None)
    lab = next((c for c in ('bitter', 'Bitter', 'label') if c in df), None)
    if smi is None or lab is None:
        raise ValueError(f'Cannot identify SMILES/label columns: {df.columns.tolist()}')
    return smi, lab


def objective(counts, positives, target_n, target_p):
    # Equal relative priority for compound count and positive count.
    # Target positive count implies matching prevalence when sizes match.
    return float(np.sum(((counts - target_n) / target_n) ** 2)
                 + np.sum(((positives - target_p) / np.maximum(target_p, 1)) ** 2))


def assign_groups(groups, seed, n_total, p_total):
    rng = np.random.default_rng(seed)
    sizes = groups['n'].to_numpy(dtype=int)
    pos = groups['p'].to_numpy(dtype=int)
    target_n = RATIOS * n_total
    target_p = RATIOS * p_total
    best = None
    # Multiple randomized restarts, without selecting based on model performance.
    for _ in range(12):
        assignments = np.full(len(groups), -1, dtype=np.int8)
        counts = np.zeros(3, dtype=int)
        positives = np.zeros(3, dtype=int)
        jitter = rng.random(len(groups))
        order = np.lexsort((jitter, -sizes))
        for i in order:
            costs = []
            for part in range(3):
                nc = counts.copy(); np_ = positives.copy()
                nc[part] += sizes[i]; np_[part] += pos[i]
                costs.append(objective(nc, np_, target_n, target_p))
            # Prefer the least-cost assignment; random tie breaking.
            minimum = min(costs)
            choices = [j for j, v in enumerate(costs) if abs(v - minimum) < 1e-12]
            part = int(rng.choice(choices))
            assignments[i] = part
            counts[part] += sizes[i]; positives[part] += pos[i]

        # Local search: move entire groups, never individual compounds.
        # Random order prevents deterministic group-ID artifacts.
        for _pass in range(15):
            improved = False
            for i in rng.permutation(len(groups)):
                old = int(assignments[i])
                current = objective(counts, positives, target_n, target_p)
                best_part, best_cost = old, current
                for new in range(3):
                    if new == old:
                        continue
                    nc = counts.copy(); np_ = positives.copy()
                    nc[old] -= sizes[i]; nc[new] += sizes[i]
                    np_[old] -= pos[i]; np_[new] += pos[i]
                    cost = objective(nc, np_, target_n, target_p)
                    if cost < best_cost - 1e-12:
                        best_part, best_cost = new, cost
                if best_part != old:
                    counts[old] -= sizes[i]; counts[best_part] += sizes[i]
                    positives[old] -= pos[i]; positives[best_part] += pos[i]
                    assignments[i] = best_part
                    improved = True
            if not improved:
                break
        cost = objective(counts, positives, target_n, target_p)
        if best is None or cost < best[0]:
            best = (cost, assignments.copy())
    return best[1]


def max_similarity(test_fps, train_fps):
    return np.array([max(DataStructs.BulkTanimotoSimilarity(fp, train_fps))
                     for fp in test_fps], dtype=float)


def main():
    records = []
    fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    for threshold in THRESHOLDS:
        tag = str(threshold).replace('.', 'p')
        path = IN_DIR / f'cluster_assignments_{tag}.csv'
        if not path.exists():
            raise FileNotFoundError(f'Missing {path}; run analyze_butina.py first')
        df = pd.read_csv(path)
        smiles_col, label_col = get_columns(df)
        labels = df[label_col].astype(int).to_numpy()
        if not set(np.unique(labels)).issubset({0, 1}):
            raise ValueError('Labels must be 0/1')
        groups = df.groupby('cluster_id', sort=True).agg(
            n=('cluster_id', 'size'), p=(label_col, 'sum')).reset_index()
        if len(df) != 2408:
            print(f'NOTE: {len(df)} rows (expected 2408 based on previous QC)')
        mols = [Chem.MolFromSmiles(str(s)) for s in df[smiles_col]]
        if any(m is None for m in mols):
            raise ValueError('Invalid SMILES in cluster assignments')
        fps = [fingerprint_generator.GetFingerprint(m) for m in mols]
        for seed in SEEDS:
            assigned = assign_groups(groups, seed, len(df), int(labels.sum()))
            mapping = dict(zip(groups['cluster_id'], assigned))
            parts = df['cluster_id'].map(mapping).to_numpy(dtype=int)
            if np.any(parts < 0):
                raise RuntimeError('Unassigned compound')
            # Assert strict group separation.
            if pd.DataFrame({'g': df['cluster_id'], 'p': parts}).groupby('g')['p'].nunique().max() != 1:
                raise AssertionError('Cluster leakage')
            indices = [np.flatnonzero(parts == k) for k in range(3)]
            train_fps = [fps[i] for i in indices[0]]
            test_sim = max_similarity([fps[i] for i in indices[2]], train_fps)
            val_sim = max_similarity([fps[i] for i in indices[1]], train_fps)
            record = {'threshold': threshold, 'seed': seed}
            for part, idx in zip(PARTS, indices):
                record[f'{part}_n'] = len(idx)
                record[f'{part}_positive_n'] = int(labels[idx].sum())
                record[f'{part}_positive_rate'] = float(labels[idx].mean())
            for name, sims in [('test', test_sim), ('validation', val_sim)]:
                record[f'{name}_smax_median'] = float(np.median(sims))
                record[f'{name}_smax_mean'] = float(np.mean(sims))
                for cutoff in (0.4, 0.6, 0.8):
                    record[f'{name}_smax_lt_{cutoff}'] = int(np.sum(sims < cutoff))
            records.append(record)
            output = df.copy()
            output['diagnostic_split'] = [PARTS[k] for k in parts]
            output['max_tanimoto_to_train'] = np.nan
            output.loc[indices[1], 'max_tanimoto_to_train'] = val_sim
            output.loc[indices[2], 'max_tanimoto_to_train'] = test_sim
            output.to_csv(OUT / f'diagnostic_split_{tag}_seed{seed}.csv', index=False)
            print(f'{threshold} seed={seed} '
                  f'n={record["train_n"]}/{record["validation_n"]}/{record["test_n"]} '
                  f'positive={record["train_positive_rate"]:.3f}/'
                  f'{record["validation_positive_rate"]:.3f}/'
                  f'{record["test_positive_rate"]:.3f} '
                  f'test Smax median={record["test_smax_median"]:.3f} '
                  f'Smax<0.4/0.6/0.8='
                  f'{record["test_smax_lt_0.4"]}/'
                  f'{record["test_smax_lt_0.6"]}/'
                  f'{record["test_smax_lt_0.8"]}')
    pd.DataFrame(records).to_csv(OUT / 'split_summary.csv', index=False)
    with (OUT / 'metadata.json').open('w') as f:
        json.dump({'seeds': SEEDS, 'thresholds': THRESHOLDS,
                   'ratios': RATIOS.tolist(), 'rdkit': rdBase.rdkitVersion,
                   'method': 'random-restart greedy whole-cluster allocation plus single-group local search',
                   'note': 'Diagnostic splits only; do not select based on model performance'}, f, indent=2)
    print('Saved:', OUT / 'split_summary.csv')


if __name__ == '__main__':
    main()
