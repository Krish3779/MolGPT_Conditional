#!/bin/bash
# GuacaMol experiment: MW + HBD conditioning. Run from the repo root.
# Nothing here touches the MOSES files (datasets/moses_*, weights/mw_hbd.*, ...).
set -e

# 1) download the official GuacaMol v1 splits (figshare project 56639) and verify checksums
mkdir -p raw_guacamol && cd raw_guacamol
[ -f guacamol_v1_train.smiles ] || wget -O guacamol_v1_train.smiles https://ndownloader.figshare.com/files/13612760
[ -f guacamol_v1_valid.smiles ] || wget -O guacamol_v1_valid.smiles https://ndownloader.figshare.com/files/13612766
[ -f guacamol_v1_test.smiles  ] || wget -O guacamol_v1_test.smiles  https://ndownloader.figshare.com/files/13612757
echo "05ad85d871958a05c02ab51a4fde8530  guacamol_v1_train.smiles
e53db4bff7dc4784123ae6df72e3b1f0  guacamol_v1_valid.smiles
677b757ccec4809febd83850b43e1616  guacamol_v1_test.smiles" | md5sum -c -
cd ..

# 2) clean, dedupe, MW/HBD, train-only stats, train-only vocab  (add --max_train 200000 for a quick first run)
python prepare_guacamol.py --train raw_guacamol/guacamol_v1_train.smiles \
    --valid raw_guacamol/guacamol_v1_valid.smiles --test raw_guacamol/guacamol_v1_test.smiles \
    --max_tokens 100

# 3) train a separate model (own run name -> own weights/guacamol_mw_hbd.pt + .json)
python train/train_guacamol.py --run_name guacamol_mw_hbd --data_name guacamol_mw_hbd \
    --props mw hbd --batch_size 384 --max_epochs 10

# 4) conditional generation (raw units; scaled internally with the GuacaMol train stats)
python generate/generate_props.py --run weights/guacamol_mw_hbd \
    --scale_json datasets/guacamol_mw_hbd.scale.json \
    --targets 250,1 350,2 450,3 --gen_size 2000 --out gen_guacamol_mw_hbd.csv
