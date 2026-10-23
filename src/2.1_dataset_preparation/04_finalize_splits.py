#!/usr/bin/env python3
"""Freeze existing cluster-stratified splits and annotate train similarities.

Run from ~/BitterTAS2R: python src/finalize_butina_splits.py
Does not change any split assignments or overwrite diagnostic input files.
"""
from pathlib import Path
import hashlib
import json
import re
import sys
import pandas as pd
import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/dataset_qc/stratified_split_diagnostics'
DEST = ROOT / 'data/processed/frozen_splits'
DEST.mkdir(parents=True, exist_ok=True)
EXPECTED = [(t, seed) for t in ('0p6', '0p7') for seed in (42,123,456,789,2026)]
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def column(df, choices, kind):
    for c in choices:
        if c in df.columns:
            return c
    raise ValueError(f'Missing {kind} column. Available: {df.columns.tolist()}')

def normalize_split(v):
    s = str(v).strip().lower()
    mapping = {'train':'train', 'training':'train', 'val':'val', 'valid':'val',
               'validation':'val', 'test':'test', 'testing':'test'}
    if s not in mapping:
        raise ValueError(f'Unknown split value: {v!r}')
    return mapping[s]

summary = []
manifest = {'rdkit_version':rdBase.rdkitVersion, 'python_version':sys.version.split()[0],
            'fingerprint':'Morgan radius=2 fpSize=2048',
            'split_files':{}}
for threshold, seed in EXPECTED:
    src = SOURCE / f'diagnostic_split_{threshold}_seed{seed}.csv'
    if not src.is_file():
        raise FileNotFoundError(src)
    df = pd.read_csv(src)
    smiles_col = column(df, ('canonical_smiles','smiles','Canonical SMILES','SMILES'), 'SMILES')
    label_col = column(df, ('bitter','Bitter','label','y'), 'label')
    split_col = column(df, ('diagnostic_split','split','subset','set','partition'), 'split')
    cluster_col = column(df, ('cluster_id','cluster','butina_cluster'), 'cluster')
    splits = df[split_col].map(normalize_split)
    if set(splits) != {'train','val','test'}:
        raise ValueError(f'{src.name}: missing split: {set(splits)}')
    if df[smiles_col].isna().any() or df[smiles_col].duplicated().any():
        raise ValueError(f'{src.name}: missing or duplicate SMILES')
    labs = df[label_col].astype(int)
    if not labs.isin([0,1]).all():
        raise ValueError(f'{src.name}: labels not binary')
    if (df.groupby(cluster_col)[split_col].nunique() > 1).any():
        raise ValueError(f'{src.name}: cluster leakage detected')
    mols = [Chem.MolFromSmiles(str(s)) for s in df[smiles_col]]
    if any(m is None for m in mols):
        raise ValueError(f'{src.name}: invalid molecule')
    fps = [GEN.GetFingerprint(m) for m in mols]
    scaffolds = [MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) for m in mols]
    train_idx = np.flatnonzero(splits.to_numpy() == 'train')
    train_fps = [fps[i] for i in train_idx]
    train_scaffolds = {scaffolds[i] for i in train_idx}
    if not train_idx.size:
        raise ValueError('No training compounds')
    out = df.copy()
    out['split_normalized'] = splits
    out['murcko_scaffold'] = scaffolds
    out['max_tanimoto_to_train'] = np.nan
    out['nearest_train_row_index'] = pd.Series([pd.NA]*len(out), dtype='Int64')
    out['nearest_train_smiles'] = pd.Series([pd.NA]*len(out), dtype='string')
    out['scaffold_present_in_train'] = pd.Series([pd.NA]*len(out), dtype='boolean')
    for idx in np.flatnonzero(splits.to_numpy() != 'train'):
        sim = DataStructs.BulkTanimotoSimilarity(fps[idx], train_fps)
        best_pos = int(np.argmax(sim))
        nearest = int(train_idx[best_pos])
        out.at[idx,'max_tanimoto_to_train'] = float(sim[best_pos])
        out.at[idx,'nearest_train_row_index'] = nearest
        out.at[idx,'nearest_train_smiles'] = str(df.iloc[nearest][smiles_col])
        out.at[idx,'scaffold_present_in_train'] = bool(scaffolds[idx] in train_scaffolds)
    dest = DEST / f'frozen_split_{threshold}_seed{seed}.csv'
    out.to_csv(dest, index=False)
    manifest['split_files'][src.name] = {'source_sha256':sha256(src),
                                         'output_file':dest.name, 'output_sha256':sha256(dest)}
    entry = {'threshold':threshold.replace('p','.'),'seed':seed}
    for part in ('train','val','test'):
        mask = splits == part
        entry[f'{part}_n'] = int(mask.sum())
        entry[f'{part}_positive_rate'] = float(labs[mask].mean())
        if part != 'train':
            sims = out.loc[mask,'max_tanimoto_to_train']
            entry[f'{part}_median_smax'] = float(sims.median())
            for cutoff in (0.4,0.6,0.8):
                entry[f'{part}_smax_lt_{cutoff}'] = int((sims < cutoff).sum())
            entry[f'{part}_scaffold_overlap_n'] = int(out.loc[mask,'scaffold_present_in_train'].sum())
    summary.append(entry)
    print(f"{threshold} seed={seed}: test median Smax={entry['test_median_smax']:.3f}, "
          f"test Smax<0.6={entry['test_smax_lt_0.6']}, "
          f"test Murcko overlap={entry['test_scaffold_overlap_n']}")

pd.DataFrame(summary).to_csv(DEST/'frozen_split_summary.csv',index=False)
(DEST/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n')
print('Saved:',DEST)
