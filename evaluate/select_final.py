"""Pick a final shortlist of generated molecules that look easiest to make in a lab.

Filters and ranking (all computed with RDKit):
  1. valid + de-duplicated (canonical SMILES), per condition
  2. SA score <= --max_sas            (1 = easy ... 10 = hard; heuristic, NOT a synthesis plan)
  3. no PAINS / Brenk structural alerts (reactive, unstable or assay-interfering groups), unless --allow_alerts
  4. optional: similarity to known (training) molecules >= --min_sim
  5. rank by SA score (low first), then QED (high first); keep --top per condition

Usage:
  python select_final.py --input gen_mw_hbd.csv --top 5 --max_sas 4 \
      --train datasets/moses2.csv --out final_molecules.csv --image final_molecules.png
"""
import argparse, os, sys
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, Descriptors, AllChem
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

RDLogger.DisableLog("rdApp.*")
try:
    from rdkit.Contrib.SA_Score import sascorer
except ImportError:
    try:
        from rdkit.Chem import RDConfig
        sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
        import sascorer
    except ImportError:
        sys.exit("SA score module not found in this RDKit install; cannot continue.")

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True, help="CSV from generate_props.py (needs a 'smiles' column)")
ap.add_argument("--top", type=int, default=5, help="molecules to keep per condition")
ap.add_argument("--max_sas", type=float, default=4.0, help="keep SA score <= this (3-4.5 is a common rule of thumb)")
ap.add_argument("--allow_alerts", action="store_true", help="do not remove PAINS/Brenk structural alerts")
ap.add_argument("--train", default=None, help="training CSV with a 'smiles' column, to report similarity to known molecules")
ap.add_argument("--min_sim", type=float, default=0.0, help="require max Tanimoto similarity to --train >= this")
ap.add_argument("--out", default="final_molecules.csv")
ap.add_argument("--image", default="final_molecules.png")
a = ap.parse_args()

df = pd.read_csv(a.input)
if "condition" not in df: df["condition"] = "all"
df["mol"] = df.smiles.map(Chem.MolFromSmiles)
n0 = len(df)
df = df[df.mol.notna()].copy()
df["smiles"] = df.mol.map(Chem.MolToSmiles)
df = df.drop_duplicates(["condition", "smiles"]).reset_index(drop=True)
print(f"{n0} rows -> {len(df)} valid, unique (per condition)")

df["sas"] = df.mol.map(sascorer.calculateScore)
df["qed"] = df.mol.map(QED.qed)
df["mw_calc"] = df.mol.map(Descriptors.MolWt)

params = FilterCatalogParams()
params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
cat = FilterCatalog(params)
df["alerts"] = df.mol.map(lambda m: "; ".join(sorted({e.GetDescription() for e in cat.GetMatches(m)})))

if a.train:
    fp = lambda m: AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)
    tr = pd.read_csv(a.train).smiles.dropna().unique()
    trfps = [fp(m) for m in (Chem.MolFromSmiles(s) for s in tr) if m is not None]
    df["max_sim_train"] = df.mol.map(lambda m: max(DataStructs.BulkTanimotoSimilarity(fp(m), trfps)))

keep = df.sas <= a.max_sas
print(f"SA score <= {a.max_sas}: {keep.sum()} of {len(df)}")
if not a.allow_alerts:
    keep &= df.alerts == ""
    print(f"... and no PAINS/Brenk alerts: {keep.sum()}")
if a.train and a.min_sim > 0:
    keep &= df.max_sim_train >= a.min_sim
    print(f"... and similarity to training >= {a.min_sim}: {keep.sum()}")

final = (df[keep].sort_values(["sas", "qed"], ascending=[True, False])
         .groupby("condition", sort=False).head(a.top))
final = final.sort_values(["condition", "sas"]).reset_index(drop=True)
cols = ["condition", "smiles", "sas", "qed", "mw_calc"] + (["max_sim_train"] if a.train else []) + ["alerts"]
out = final[cols].round(3)
out.to_csv(a.out, index=False)
print(f"\nFinal shortlist ({len(out)} molecules) saved to {a.out}")
print(out.drop(columns="alerts").to_string(index=False))
short = df[~keep].condition.value_counts()
for c in df.condition.unique():
    if (final.condition == c).sum() < a.top:
        print(f"note: condition {c} has only {(final.condition == c).sum()} molecules passing the filters (asked for {a.top})")

if len(final):
    try:
        from rdkit.Chem import Draw
        legends = [f"{r.condition}  SA {r.sas:.2f}  QED {r.qed:.2f}" for r in final.itertuples()]
        Draw.MolsToGridImage(list(final.mol), molsPerRow=min(4, len(final)), subImgSize=(280, 230), legends=legends).save(a.image)
        print("picture saved to", a.image)
    except Exception as e:
        print("could not draw picture (", type(e).__name__, "): install libxrender1 in the container, see notes")
