"""Apply the custom-property edits to train/*.py and generate/utils.py (generate/generate.py is left alone)."""
import sys
if "weights/{args.run_name}.json" in open('train/train.py').read():
    sys.exit('Edits were already applied - nothing to do.')

def sub(path, old, new):
    s = open(path).read()
    assert old in s, f'pattern not found in {path}: {old[:50]!r}'
    open(path, 'w').write(s.replace(old, new, 1))

GETMOL = '''from rdkit import Chem
def get_mol(smiles):
    """Same behaviour as moses.utils.get_mol: Mol or None if invalid."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return mol
'''
for p in ['train/utils.py', 'generate/utils.py']:
    sub(p, 'from moses.utils import get_mol\n', GETMOL)
sub('train/trainer.py', 'from moses.utils import get_mol\n', 'from utils import get_mol\n')
sub('train/trainer.py', ".to('cuda')", ".to(self.device)")

sub('train/train.py', 'import wandb\n', '''import os, json
try:
    import wandb
except ImportError:           # wandb optional: fall back to a no-op logger
    class _W:
        def init(self, *a, **k): pass
        def log(self, *a, **k): pass
    wandb = _W()
''')
sub('train/train.py', "parser.add_argument('--num_props', type=int, default = 0,",
    "parser.add_argument('--num_props', type=int, default = None,")
sub('train/train.py', "    args = parser.parse_args()\n",
    "    args = parser.parse_args()\n    if args.num_props is None:      # default: one input per property column\n        args.num_props = len(args.props)\n")
sub('train/train.py', "parser.add_argument('--learning_rate', type=int,", "parser.add_argument('--learning_rate', type=float,")
sub('train/train.py', "scaffold=args.scaffold, scaffold_maxlen=scaffold_max_len,",
    "scaffold=args.scaffold, scaffold_maxlen=scaffold_max_len if args.scaffold else 0,")
sub('train/train.py', "ckpt_path=f'../cond_gpt/weights/{args.run_name}.pt'", "ckpt_path=f'weights/{args.run_name}.pt'")
sub('train/train.py', "    trainer = Trainer(model,", '''    os.makedirs('weights', exist_ok=True)
    stoi = {ch: i for i, ch in enumerate(sorted(whole_string))}
    json.dump({'stoi': stoi, 'props': args.props, 'num_props': args.num_props,
               'vocab_size': train_dataset.vocab_size, 'block_size': train_dataset.max_len,
               'scaffold': args.scaffold, 'scaffold_maxlen': scaffold_max_len if args.scaffold else 0,
               'n_layer': args.n_layer, 'n_head': args.n_head, 'n_embd': args.n_embd,
               'lstm': args.lstm, 'lstm_layers': args.lstm_layers},
              open(f'weights/{args.run_name}.json', 'w'), indent=2)
    trainer = Trainer(model,''')
sub('train/train.py', "    df = trainer.train(wandb)\n\n    df.to_csv(f'{args.run_name}.csv', index=False)",
    "    df = trainer.train(wandb)\n    if df is not None:\n        df.to_csv(f'{args.run_name}.csv', index=False)")
sub('train/train.py', "num_workers=10", "num_workers=2")
sub('train/dataset.py', 'import re\n', 'import re\nimport math\n')
print('edits applied')
