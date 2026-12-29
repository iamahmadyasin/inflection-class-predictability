#!/usr/bin/env bash
# Title: Data for the neural runs
# Description: Packs the tables, cell samples and neural_xent_gpu.py into the three
#   zip files that were uploaded as private Kaggle datasets for kaggle/neural_kaggle.ipynb:
#   the core tables, the added tables, and the Paralex tables with phonemic lemmas.
# Inputs: WORK/tables, WORK/cells, WORK/tables_added, WORK/cells_added, WORK/pxn
#   (written by run_all.sh); environment variable WORK (default work).
# Outputs: WORK/kaggle/neural_data_1.zip, neural_data_2.zip, neural_data_3.zip
# Dependencies: bash, zip
# Author: Ahmad Yasin
# License: MIT

set -euo pipefail
WORK="${WORK:-work}"
OUT="$WORK/kaggle"
mkdir -p "$OUT"
pack() {
  local name="$1" tab="$2" cel="$3" tmp
  tmp=$(mktemp -d)
  mkdir -p "$tmp/tables" "$tmp/cells"
  cp "$tab"/*_?.tsv "$tmp/tables/"
  cp "$cel"/*.txt "$tmp/cells/"
  cp src/neural_xent_gpu.py "$tmp/"
  (cd "$tmp" && zip -qr "$OLDPWD/$OUT/$name.zip" .)
  rm -r "$tmp"
}
pack neural_data_1 "$WORK/tables" "$WORK/cells"
pack neural_data_2 "$WORK/tables_added" "$WORK/cells_added"
pack neural_data_3 "$WORK/pxn/tables" "$WORK/pxn/cells"
