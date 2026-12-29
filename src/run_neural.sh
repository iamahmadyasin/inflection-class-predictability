#!/usr/bin/env bash
# Title: Neural measure on CPU
# Description: Runs neural_xent.py (seed 1, 160 training lexemes) on the tables listed in
#   LIST, three at a time. This was the first, smaller run of the neural measure; the main
#   runs used neural_xent_gpu.py on Kaggle.
# Inputs: LIST (one table name per line, e.g. results/neural/neural_subset.txt), WORK_DIR
#   (with tables/ and cells/), SRC_DIR
# Outputs: WORK_DIR/neural/{table}_s1.json and .log
# Dependencies: bash, xargs, Python 3 with pandas and PyTorch
# Author: Ahmad Yasin
# License: MIT

LIST=$1
W=$2
SRC=$3
mkdir -p "$W/neural"
xargs -P 3 -I{} bash -c "[ -f $W/neural/{}_s1.json ] || timeout 3000 python $SRC/neural_xent.py \
  $W/tables/{}.tsv $W/cells/{}.txt $W/neural/{}_s1.json --threads 1 --seed 1 \
  > $W/neural/{}_s1.log 2>&1; echo {} done" < "$LIST"
