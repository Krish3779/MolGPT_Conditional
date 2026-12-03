"""Add custom property columns to a MolGPT dataset CSV.

Usage:
  python add_props.py in.csv out.csv --props mw hbd hba rotb --scale
Writes out.csv (+ out.scale.json with the means/stds used; reuse them at generation time).
Columns are lowercase, because MolGPT lowercases CSV headers and --props must match.
"""
import argparse, json
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, QED, rdMolDescriptors as rd
from rdkit.Chem.Scaffolds import MurckoScaffold
try:
    from rdkit.Contrib.SA_Score import sascorer
except ImportError:
    try:
        import os, sys
        from rdkit.Chem import RDConfig
        sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
        import sascorer
    except ImportError:
        sascorer = None

PROPS = {
    "mw":   Descriptors.MolWt,
    "logp": Crippen.MolLogP,
    "qed":  QED.qed,
    "tpsa": rd.CalcTPSA,
    "hbd":  rd.CalcNumHBD,
    "hba":  rd.CalcNumHBA,
    "rotb": rd.CalcNumRotatableBonds,
    "rings": rd.CalcNumRings,
    "fsp3": rd.CalcFractionCSP3,
}
if sascorer is not None:
    PROPS["sas"] = sascorer.calculateScore

def scaffold(m):
    return MurckoScaffold.MurckoScaffoldSmiles(mol=m)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--props", nargs="+", required=True, choices=sorted(PROPS))
    ap.add_argument("--scale", action="store_true", help="standardize using TRAIN split stats")
    a = ap.parse_args()

    df = pd.read_csv(a.inp)
    df.columns = df.columns.str.lower()
    mols = df["smiles"].map(Chem.MolFromSmiles)
    df = df[mols.notna()].reset_index(drop=True)
    mols = mols[mols.notna()].reset_index(drop=True)

    for p in a.props:
        df[p] = [PROPS[p](m) for m in mols]
    if "scaffold_smiles" not in df:           # train.py requires this column
        df["scaffold_smiles"] = [scaffold(m) for m in mols]

    if a.scale:
        split_col = "split" if "split" in df else "source" if "source" in df else None
        ref = df[df[split_col] == "train"] if split_col else df
        stats = {p: {"mean": float(ref[p].mean()), "std": float(ref[p].std())} for p in a.props}
        for p in a.props:
            df[p] = (df[p] - stats[p]["mean"]) / stats[p]["std"]
        json.dump(stats, open(a.out.replace(".csv", ".scale.json"), "w"), indent=2)
        print("scaling stats:", stats)

    df.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(df)} rows, props={a.props}")


if __name__ == "__main__":
    main()
