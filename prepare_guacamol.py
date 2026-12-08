"""Prepare the GuacaMol v1 dataset for the MolGPT pipeline (MW + HBD conditioning).

Input : guacamol_v1_train.smiles / guacamol_v1_valid.smiles / guacamol_v1_test.smiles
        (one SMILES per line, no header)
Output: datasets/guacamol_mw_hbd.csv          smiles,source,scaffold_smiles,mw,hbd  (mw/hbd standardised)
        datasets/guacamol_mw_hbd.scale.json   mean/std computed on TRAIN only
        datasets/guacamol_mw_hbd.stoi.json    vocabulary built from TRAIN only (+ '<' padding token)
        datasets/guacamol_mw_hbd.raw.csv      same rows with RAW (unscaled) mw/hbd, for inspection
        datasets/guacamol_mw_hbd.report.json  row counts after every cleaning step

Usage:
  python prepare_guacamol.py --train guacamol_v1_train.smiles --valid guacamol_v1_valid.smiles \
         --test guacamol_v1_test.smiles --max_tokens 100
  (add --max_train 200000 for a quick sanity subset)
"""
import argparse, json, os, re
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors as rd
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
# identical to the tokenizer used in train/dataset.py and train/train.py
REGEX = re.compile(r"(\[[^\]]+]|<|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])")


def read_smiles(path, source, limit=None, seed=42):
    """Read one SMILES per line. If limit is set, randomly keep only `limit` lines BEFORE any RDKit work."""
    with open(path) as f:
        smi = [l.split()[0] for l in f if l.strip()]
    if limit and len(smi) > limit:
        smi = pd.Series(smi).sample(limit, random_state=seed).tolist()
    return pd.DataFrame({'smiles': smi, 'source': source})


def clean(df, keep_stereo, max_tokens, rep, tag):
    n0 = len(df)
    mols = df['smiles'].map(Chem.MolFromSmiles)
    df = df[mols.notna()].copy(); mols = mols[mols.notna()]
    rep[f'{tag}_invalid_removed'] = n0 - len(df)
    # canonicalise so duplicates written differently are caught
    df['smiles'] = [Chem.MolToSmiles(m, isomericSmiles=keep_stereo) for m in mols]
    n1 = len(df)
    df = df.drop_duplicates('smiles').reset_index(drop=True)
    rep[f'{tag}_duplicates_removed'] = n1 - len(df)
    df['n_tok'] = df['smiles'].map(lambda s: len(REGEX.findall(s)))
    n2 = len(df)
    df = df[df['n_tok'] <= max_tokens].reset_index(drop=True)
    rep[f'{tag}_too_long_removed'] = n2 - len(df)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True); ap.add_argument('--valid', required=True)
    ap.add_argument('--test', default=None)
    ap.add_argument('--out_name', default='guacamol_mw_hbd')
    ap.add_argument('--out_dir', default='datasets')
    ap.add_argument('--max_tokens', type=int, default=100, help='drop SMILES with more tokens than this')
    ap.add_argument('--keep_stereo', action='store_true', help='keep @, /, \\ (default: strip stereo -> smaller vocab)')
    ap.add_argument('--max_train', type=int, default=None, help='random subset of train for quick runs (applied BEFORE cleaning, so it is fast)')
    ap.add_argument('--max_eval', type=int, default=None, help='random subset size for val and test (default: 10000 when --max_train is set)')
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rep = {}

    # take ~10% extra so that after removing invalid/duplicate/too-long rows we can still trim to max_train
    train_limit = int(a.max_train * 1.1) if a.max_train else None
    eval_limit = a.max_eval or (10000 if a.max_train else None)
    parts = {'train': read_smiles(a.train, 'train', train_limit, a.seed),
             'val': read_smiles(a.valid, 'val', eval_limit, a.seed)}
    if a.test:
        parts['test'] = read_smiles(a.test, 'test', eval_limit, a.seed)
    for k, v in parts.items():
        rep[f'{k}_raw'] = len(v)
        print(f'cleaning {k}: {len(v)} molecules ...', flush=True)
        parts[k] = clean(v, a.keep_stereo, a.max_tokens, rep, k)

    # no molecule may appear in more than one split (prevents leakage)
    train_set = set(parts['train']['smiles'])
    for k in [k for k in parts if k != 'train']:
        before = len(parts[k])
        parts[k] = parts[k][~parts[k]['smiles'].isin(train_set)].reset_index(drop=True)
        rep[f'{k}_overlap_with_train_removed'] = before - len(parts[k])
    if 'test' in parts:
        val_set = set(parts['val']['smiles'])
        before = len(parts['test'])
        parts['test'] = parts['test'][~parts['test']['smiles'].isin(val_set)].reset_index(drop=True)
        rep['test_overlap_with_val_removed'] = before - len(parts['test'])

    if a.max_train and len(parts['train']) > a.max_train:
        parts['train'] = parts['train'].sample(a.max_train, random_state=a.seed).reset_index(drop=True)
        rep['train_subsampled_to'] = a.max_train

    # vocabulary from TRAIN only; val/test rows containing unseen tokens are dropped
    vocab = sorted({t for s in parts['train']['smiles'] for t in REGEX.findall(s)} | {'<'})
    vset = set(vocab)
    for k in [k for k in parts if k != 'train']:
        before = len(parts[k])
        ok = parts[k]['smiles'].map(lambda s: all(t in vset for t in REGEX.findall(s)))
        parts[k] = parts[k][ok].reset_index(drop=True)
        rep[f'{k}_unseen_token_removed'] = before - len(parts[k])
    json.dump({t: i for i, t in enumerate(vocab)}, open(f'{a.out_dir}/{a.out_name}.stoi.json', 'w'), indent=1)

    df = pd.concat(parts.values(), ignore_index=True).drop(columns='n_tok')
    mols = df['smiles'].map(Chem.MolFromSmiles)
    df['mw'] = [Descriptors.MolWt(m) for m in mols]
    df['hbd'] = [rd.CalcNumHBD(m) for m in mols]
    df['scaffold_smiles'] = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]   # '' for acyclic molecules
    df = df[['smiles', 'source', 'scaffold_smiles', 'mw', 'hbd']]
    df.to_csv(f'{a.out_dir}/{a.out_name}.raw.csv', index=False)

    # statistics from the TRAIN split only
    tr = df[df['source'] == 'train']
    stats = {p: {'mean': float(tr[p].mean()), 'std': float(tr[p].std())} for p in ['mw', 'hbd']}
    json.dump(stats, open(f'{a.out_dir}/{a.out_name}.scale.json', 'w'), indent=2)
    for p in ['mw', 'hbd']:
        df[p] = (df[p] - stats[p]['mean']) / stats[p]['std']
    df.to_csv(f'{a.out_dir}/{a.out_name}.csv', index=False)

    rep['final_rows_per_split'] = df['source'].value_counts().to_dict()
    rep['vocab_size'] = len(vocab)
    rep['max_tokens_in_data'] = int(max(len(REGEX.findall(s)) for s in df['smiles']))
    rep['acyclic_molecules_with_empty_scaffold'] = int((df['scaffold_smiles'] == '').sum())
    rep['train_stats'] = stats
    json.dump(rep, open(f'{a.out_dir}/{a.out_name}.report.json', 'w'), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == '__main__':
    main()
