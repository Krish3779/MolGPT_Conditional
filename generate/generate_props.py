"""Property-conditioned generation for models trained with the patched train.py.

Reads weights/<run>.json (written by train.py) so vocab/block size/props always match training.

Example (raw units; they are standardized with the stats file written by add_props.py --scale):
  python generate/generate_props.py --run weights/mw_hbd --scale_json datasets/moses_mw_hbd.scale.json \
      --targets 250,1 350,2 450,3 --gen_size 2000 --out gen_mw_hbd.csv
"""
import os, sys, re, json, math, argparse
import numpy as np, pandas as pd, torch
from tqdm import tqdm
from rdkit import Chem
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from add_props import PROPS                      # same calculators used to build the training CSV
from model import GPT, GPTConfig
from utils import sample, get_mol

ap = argparse.ArgumentParser()
ap.add_argument('--run', required=True, help='path prefix of weights/<run> (.pt and .json)')
ap.add_argument('--targets', nargs='+', required=True, help='comma-separated raw values, one tuple per condition, in --props order of training')
ap.add_argument('--scale_json', default=None, help='stats json from add_props.py --scale (omit if you trained on unscaled values)')
ap.add_argument('--gen_size', type=int, default=1000)
ap.add_argument('--batch_size', type=int, default=256)
ap.add_argument('--temperature', type=float, default=1.0)
ap.add_argument('--out', default='generated.csv')
a = ap.parse_args()

cfg = json.load(open(a.run + '.json'))
props = cfg['props'] if cfg['num_props'] else []
stats = json.load(open(a.scale_json)) if a.scale_json else None
device = 'cuda' if torch.cuda.is_available() else 'cpu'

stoi = cfg['stoi']; itos = {i: c for c, i in stoi.items()}
regex = re.compile(r"(\[[^\]]+]|<|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])")

mconf = GPTConfig(cfg['vocab_size'], cfg['block_size'], num_props=cfg['num_props'],
                  n_layer=cfg['n_layer'], n_head=cfg['n_head'], n_embd=cfg['n_embd'],
                  scaffold=cfg['scaffold'], scaffold_maxlen=cfg['scaffold_maxlen'],
                  lstm=cfg['lstm'], lstm_layers=cfg['lstm_layers'])
model = GPT(mconf)
model.load_state_dict(torch.load(a.run + '.pt', map_location=device))
model.to(device).eval()

conditions = [[float(v) for v in t.split(',')] for t in a.targets] if props else [None]
frames = []
for cond in conditions:
    if cond is not None:
        assert len(cond) == len(props), f'need {len(props)} values for props {props}'
        scaled = [(v - stats[p]['mean']) / stats[p]['std'] if stats else v for v, p in zip(cond, props)]
        p = torch.tensor([scaled], dtype=torch.float).repeat(a.batch_size, 1).unsqueeze(1).to(device)  # (B,1,n_props)
    else:
        p = None
    x0 = torch.tensor([stoi[s] for s in regex.findall('C')], dtype=torch.long)[None].repeat(a.batch_size, 1).to(device)
    smiles = []
    for _ in tqdm(range(math.ceil(a.gen_size / a.batch_size)), desc=str(cond)):
        y = sample(model, x0, cfg['block_size'], temperature=a.temperature, sample=True, top_k=None, prop=p, scaffold=None)
        for row in y:
            m = get_mol(''.join(itos[int(i)] for i in row).replace('<', ''))
            if m: smiles.append(Chem.MolToSmiles(m))
    df = pd.DataFrame({'smiles': smiles})
    n_total = math.ceil(a.gen_size / a.batch_size) * a.batch_size
    print(f'{cond}: valid {len(df)/n_total:.3f}  unique {df.smiles.nunique()/max(len(df),1):.3f}')
    if cond is not None:
        df['condition'] = str(tuple(cond))
        mols = df.smiles.map(Chem.MolFromSmiles)
        for pn, tv in zip(props, cond):                       # achieved vs target, in raw units
            df[pn] = [PROPS[pn](m) for m in mols]
            print(f'   {pn}: target {tv}  achieved mean {df[pn].mean():.2f}  MAE {np.abs(df[pn]-tv).mean():.2f}')
    frames.append(df)
pd.concat(frames).to_csv(a.out, index=False)
print('saved', a.out)
