#!/usr/bin/env bash
# Title: Fragmentation for every table
# Description: Runs src/export_pairs.py and src/gn_fragmentation.R on every table with
#   Qumin output, four tables at a time.
# Inputs: PKG_DIR, QUMIN_OUT_DIR, OUT_DIR, SRC_DIR, optional comma-separated table names
#   (default: every table with Qumin output)
# Outputs: OUT_DIR/{table}.csv
# Dependencies: bash, Python 3 with pandas, R with analogyR
# Author: Ahmad Yasin
# License: MIT

set -euo pipefail
PKG=$1
QOUT=$2
OUT=$3
SRC=$4
NAMES=${5:-}
mkdir -p "$OUT"
one() {
  local n=$1
  [ -f "$OUT/$n.csv" ] && return 0
  python -I "$SRC/export_pairs.py" "$PKG" "$QOUT" "$n" "$OUT/$n.items.csv"
  LC_ALL=C.UTF-8 Rscript "$SRC/gn_fragmentation.R" "$OUT/$n.items.csv" "$OUT/$n.csv.tmp"
  mv "$OUT/$n.csv.tmp" "$OUT/$n.csv"
  rm "$OUT/$n.items.csv"
}
export -f one
export PKG QOUT OUT SRC
if [[ -n "$NAMES" ]]; then
  tr ',' '\n' <<< "$NAMES"
else
  for d in "$QOUT"/*/entropies.csv; do basename "$(dirname "$d")"; done
fi | xargs -P 4 -I{} bash -c 'one {}'
