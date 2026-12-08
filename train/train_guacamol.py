"""Train MolGPT on GuacaMol with property conditioning (default: MW + HBD).

Separate from train.py so the MOSES experiment stays untouched. Differences from train.py:
  * vocabulary comes from datasets/<data_name>.stoi.json (built from the GuacaMol TRAIN split only
    by prepare_guacamol.py) - nothing is hard-coded or shared with MOSES
  * splits come from the 'source' column (train / val)
  * acyclic molecules (empty scaffold) are kept
  * refuses to overwrite an existing weights file unless --overwrite is given

Run from the repo root:
  python train/train_guacamol.py --run_name guacamol_mw_hbd --batch_size 384 --max_epochs 10
"""
import argparse, json, os, re
import pandas as pd
import torch
from utils import set_seed
from model import GPT, GPTConfig
from trainer import Trainer, TrainerConfig
from dataset import SmileDataset

try:
    import wandb
except ImportError:           # wandb optional: fall back to a no-op logger
    class _W:
        def init(self, *a, **k): pass
        def log(self, *a, **k): pass
    wandb = _W()

PATTERN = r"(\[[^\]]+]|<|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_name', type=str, required=True, help="name of the run; weights saved as weights/<run_name>.pt")
    parser.add_argument('--data_name', type=str, default='guacamol_mw_hbd', help="datasets/<data_name>.csv")
    parser.add_argument('--vocab_json', type=str, default=None,
                        help="default: datasets/<data_name>.stoi.json")
    parser.add_argument('--props', nargs="+", default=['mw', 'hbd'], help="property columns used as conditions")
    parser.add_argument('--num_props', type=int, default=None, help="default: len(props)")
    parser.add_argument('--scaffold', action='store_true', default=False, help='also condition on scaffold')
    parser.add_argument('--lstm', action='store_true', default=False)
    parser.add_argument('--lstm_layers', type=int, default=0)
    parser.add_argument('--n_layer', type=int, default=8)
    parser.add_argument('--n_head', type=int, default=8)
    parser.add_argument('--n_embd', type=int, default=256)
    parser.add_argument('--max_epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=384)
    parser.add_argument('--learning_rate', type=float, default=6e-4)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--debug', action='store_true', default=False)
    parser.add_argument('--overwrite', action='store_true', default=False, help="allow overwriting existing weights")
    args = parser.parse_args()
    if args.num_props is None:
        args.num_props = len(args.props)
    if args.vocab_json is None:
        args.vocab_json = f'datasets/{args.data_name}.stoi.json'

    ckpt = f'weights/{args.run_name}.pt'
    if os.path.exists(ckpt) and not args.overwrite:
        raise SystemExit(f'{ckpt} already exists - pick a new --run_name or pass --overwrite')

    set_seed(42)
    wandb.init(project="lig_gpt", name=args.run_name)

    # ---- data -------------------------------------------------------------------------------
    data = pd.read_csv(f'datasets/{args.data_name}.csv')
    data.columns = data.columns.str.lower()
    data['scaffold_smiles'] = data['scaffold_smiles'].fillna('')     # acyclic molecules have no scaffold
    data = data.dropna(axis=0).reset_index(drop=True)
    for p in args.props:
        assert p in data.columns, f'property {p!r} not in datasets/{args.data_name}.csv ({list(data.columns)})'

    train_data = data[data['source'] == 'train'].reset_index(drop=True)
    val_data = data[data['source'] == 'val'].reset_index(drop=True)
    print(f'train: {len(train_data)}  val: {len(val_data)}')

    smiles, vsmiles = train_data['smiles'], val_data['smiles']
    prop = train_data[args.props].values.tolist()
    vprop = val_data[args.props].values.tolist()
    scaffold, vscaffold = train_data['scaffold_smiles'], val_data['scaffold_smiles']

    regex = re.compile(PATTERN)
    max_len = max(len(regex.findall(i.strip())) for i in list(smiles) + list(vsmiles))
    scaffold_max_len = max(len(regex.findall(i.strip())) for i in list(scaffold) + list(vscaffold))
    print('Max len:', max_len, ' Scaffold max len:', scaffold_max_len)

    pad = lambda s, n: s + '<' * (n - len(regex.findall(s.strip())))
    smiles = [pad(i, max_len) for i in smiles]
    vsmiles = [pad(i, max_len) for i in vsmiles]
    scaffold = [pad(i, scaffold_max_len) for i in scaffold]
    vscaffold = [pad(i, scaffold_max_len) for i in vscaffold]

    # ---- vocabulary: GuacaMol-train-only, from prepare_guacamol.py ---------------------------------
    whole_string = list(json.load(open(args.vocab_json)).keys())
    assert '<' in whole_string, "vocab must contain the '<' padding token"
    print('Vocabulary:', args.vocab_json, '->', len(whole_string), 'tokens')

    train_dataset = SmileDataset(args, smiles, whole_string, max_len, prop=prop, aug_prob=0,
                                 scaffold=scaffold, scaffold_maxlen=scaffold_max_len)
    valid_dataset = SmileDataset(args, vsmiles, whole_string, max_len, prop=vprop, aug_prob=0,
                                 scaffold=vscaffold, scaffold_maxlen=scaffold_max_len)

    mconf = GPTConfig(train_dataset.vocab_size, train_dataset.max_len, num_props=args.num_props,
                      n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
                      scaffold=args.scaffold, scaffold_maxlen=scaffold_max_len if args.scaffold else 0,
                      lstm=args.lstm, lstm_layers=args.lstm_layers)
    model = GPT(mconf)

    tconf = TrainerConfig(max_epochs=args.max_epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
                          lr_decay=True, warmup_tokens=0.1 * len(train_data) * max_len,
                          final_tokens=args.max_epochs * len(train_data) * max_len,
                          num_workers=args.num_workers, ckpt_path=ckpt, block_size=train_dataset.max_len,
                          generate=False)

    os.makedirs('weights', exist_ok=True)
    stoi = {ch: i for i, ch in enumerate(sorted(whole_string))}     # same mapping SmileDataset uses
    json.dump({'stoi': stoi, 'props': args.props, 'num_props': args.num_props,
               'vocab_size': train_dataset.vocab_size, 'block_size': train_dataset.max_len,
               'scaffold': args.scaffold, 'scaffold_maxlen': scaffold_max_len if args.scaffold else 0,
               'n_layer': args.n_layer, 'n_head': args.n_head, 'n_embd': args.n_embd,
               'lstm': args.lstm, 'lstm_layers': args.lstm_layers,
               'data_name': args.data_name, 'vocab_json': args.vocab_json},
              open(f'weights/{args.run_name}.json', 'w'), indent=2)

    trainer = Trainer(model, train_dataset, valid_dataset, tconf, train_dataset.stoi, train_dataset.itos)
    df = trainer.train(wandb)
    if df is not None:
        df.to_csv(f'{args.run_name}.csv', index=False)
