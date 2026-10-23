#!/usr/bin/env python3
"""Reproducible, conservative BitterSweet dataset cleaning."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import pandas as pd
from rdkit import Chem, rdBase, RDLogger

RDLogger.DisableLog('rdApp.error')

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def canon(s):
    if not isinstance(s, str) or not s.strip():
        return None
    mol = Chem.MolFromSmiles(s.strip())
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol is not None else None

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    a = p.parse_args()
    root = a.root.resolve()
    source = root / 'references/bittersweet/data'
    out = root / 'data/processed'
    qc = root / 'results/dataset_qc'
    cfg = root / 'config/smiles_corrections.csv'
    for d in [out, qc, cfg.parent]: d.mkdir(parents=True, exist_ok=True)
    if not cfg.exists():
        pd.DataFrame(columns=['original_split','Name','original_smiles','corrected_smiles','reason','evidence']).to_csv(cfg,index=False)
    fixes = pd.read_csv(cfg, dtype=str).fillna('')
    required = ['original_split','Name','original_smiles','corrected_smiles','reason','evidence']
    if not set(required).issubset(fixes.columns):
        raise ValueError('Correction file must have columns: ' + ', '.join(required))
    mapping = {}
    for _, r in fixes.iterrows():
        key = (r['original_split'],r['Name'],r['original_smiles'])
        if not all(key) or not r['corrected_smiles'] or not r['reason'] or not r['evidence']:
            raise ValueError(f'Incomplete correction row: {key}')
        if key in mapping: raise ValueError(f'Duplicate correction key: {key}')
        if canon(r['corrected_smiles']) is None: raise ValueError(f'Invalid corrected SMILES: {key}')
        mapping[key] = r
    frames = []
    input_hashes = {}
    for split in ('train','test'):
        f = source / f'bitter-{split}.tsv'
        input_hashes[str(f.relative_to(root))] = sha256(f)
        t = pd.read_csv(f,sep='\t',dtype=str,keep_default_na=False)
        t['original_split'] = split
        t['source_row'] = range(2,len(t)+2)
        frames.append(t)
    df = pd.concat(frames,ignore_index=True)
    logs=[]; accepted=[]; pending=[]
    seen=set()
    for _, r in df.iterrows():
        split=r['original_split']; name=r['Name']; original=r['Canonical SMILES']
        key=(split,name,original)
        record={'original_split':split,'source_row':int(r['source_row']),'Name':name,
                'original_smiles':original,'Bitter':r['Bitter'],'Reference':r['Reference']}
        label={'True':1,'False':0}.get(r['Bitter'].strip())
        if label is None:
            logs.append({**record,'action':'exclude_invalid_label','details':'Label not True or False'});continue
        initial=canon(original)
        if key in mapping:
            seen.add(key)
            fix=mapping[key]
            selected=fix['corrected_smiles']
            normalized=canon(selected)
            action='approved_correction'
            details=f"{fix['reason']} | evidence: {fix['evidence']}"
        else:
            selected=original;normalized=initial
            action='valid_unmodified' if normalized else 'exclude_invalid_smiles'
            details=''
        if normalized is None:
            pending.append({**record,'action':action})
            logs.append({**record,'action':action,'details':details})
            continue
        accepted.append({**record,'canonical_smiles':normalized,'bitter':label,'action':action,'details':details})
    unused=set(mapping)-seen
    if unused: raise ValueError(f'Correction keys not found in source: {sorted(unused)}')
    v=pd.DataFrame(accepted)
    conflicts=v.groupby('canonical_smiles')['bitter'].nunique()
    bad=set(conflicts[conflicts>1].index)
    clean=[]
    for smiles,g in v.groupby('canonical_smiles',sort=True):
        if smiles in bad:
            for r in g.to_dict('records'):
                logs.append({**{k:r[k] for k in ['original_split','source_row','Name','original_smiles','Bitter','Reference']},'action':'exclude_conflicting_label','details':smiles})
            continue
        g=g.sort_values(['original_split','source_row'])
        for r in g.to_dict('records'):
            logs.append({**{k:r[k] for k in ['original_split','source_row','Name','original_smiles','Bitter','Reference']},'action':('retain' if len(g)==1 else 'merge_duplicate'),'details':f"{r['action']}; {r['details']}"})
        clean.append({'smiles':smiles,'bitter':int(g.iloc[0]['bitter']),
                      'n_source_rows':len(g),'source_names':' | '.join(sorted(set(g['Name']))),
                      'source_references':' | '.join(sorted(set(g['Reference']))),
                      'original_splits':' | '.join(sorted(set(g['original_split'])))})
    clean=pd.DataFrame(clean).sort_values('smiles').reset_index(drop=True)
    clean.insert(0,'compound_id',[f'BT{i:05d}' for i in range(1,len(clean)+1)])
    clean.to_csv(out/'bitter_clean.csv',index=False)
    pd.DataFrame(logs).to_csv(out/'cleaning_log.csv',index=False)
    pd.DataFrame(pending).to_csv(qc/'unresolved_smiles.csv',index=False)
    v[v['canonical_smiles'].isin(bad)].to_csv(qc/'excluded_label_conflicts.csv',index=False)
    summary={'input_rows':len(df),'valid_before_corrections':sum(canon(s) is not None for s in df['Canonical SMILES']),
             'approved_corrections_applied':len(seen),'unresolved_smiles_rows':len(pending),
             'conflicting_compounds_excluded':len(bad),'clean_compounds':len(clean),
             'positive':int(clean['bitter'].sum()),'negative':int((clean['bitter']==0).sum()),
             'rdkit_version':rdBase.rdkitVersion,'pandas_version':pd.__version__,
             'python_version':platform.python_version(),'source_sha256':input_hashes,
             'corrections_sha256':sha256(cfg)}
    (qc/'cleaning_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
