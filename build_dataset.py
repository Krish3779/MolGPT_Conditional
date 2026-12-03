import pandas as pd
from rdkit import Chem
from rdkit.Chem import QED, Crippen
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.rdMolDescriptors import CalcTPSA
import os, sys
from rdkit.Chem import RDConfig
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer

SAMPLE_SIZE = 20000  # small subset for a fast local demo

url = "https://media.githubusercontent.com/media/molecularsets/moses/master/data/dataset_v1.csv"
raw = pd.read_csv(url)
print("Raw columns:", list(raw.columns))
print("Raw shape:", raw.shape)

train_smiles = raw[raw['SPLIT'] == 'train']['SMILES'].tolist()[:SAMPLE_SIZE]
test_smiles = raw[raw['SPLIT'] == 'test']['SMILES'].tolist()[:2000]

rows = []
for split, smiles_list in [('train', train_smiles), ('test', test_smiles)]:
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
            rows.append({
                'smiles': smi,
                'split': split,
                'scaffold_smiles': scaffold,
                'qed': QED.qed(mol),
                'sas': sascorer.calculateScore(mol),
                'logp': Crippen.MolLogP(mol),
                'tpsa': CalcTPSA(mol),
            })
        except Exception:
            continue

df = pd.DataFrame(rows)
os.makedirs('datasets', exist_ok=True)
df.to_csv('datasets/moses2.csv', index=False)
print(df.shape)
print(df.head(3))
