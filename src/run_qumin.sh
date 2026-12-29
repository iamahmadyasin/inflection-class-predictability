#!/usr/bin/env bash
# Title: Run Qumin
# Description: Runs Qumin 4.0 entropy computation on every package, one output folder per
#   table. If Qumin stops because some form pairs got no pattern, the lexemes concerned are
#   removed with drop_unpatterned.py and Qumin is run once more.
# Inputs: PKG_DIR, OUT_DIR, SRC_DIR
# Outputs: OUT_DIR/{table}/entropies.csv, microclasses.txt, patterns/ and run.log
# Dependencies: bash, Qumin 4.0 (patched, see README.md), Python 3
# Author: Ahmad Yasin
# License: MIT

PKG=$(realpath "$1")
OUT=$(realpath "$2")
SRC=$3
run() {
  (cd "$OUT/$1" && timeout 2400 qumin action=pred data="$PKG/$1/package.json" cpus=4 pred.vis=false \
    pred.exportApplicable=true hydra.run.dir=. > run.log 2>&1)
}
for p in "$PKG"/*/; do
  n=$(basename "$p")
  [ -f "$OUT/$n/entropies.csv" ] && continue
  rm -rf "${OUT:?}/$n"
  mkdir -p "$OUT/$n"
  start=$(date +%s)
  run "$n"
  e=$?
  if [ $e -ne 0 ] && grep -q "not aligned" "$OUT/$n/run.log"; then
    python -I "$SRC/drop_unpatterned.py" "$PKG/$n" "$OUT/$n"
    mv "$OUT/$n/run.log" "$PKG/$n/first_run.log"
    rm -rf "$OUT/$n/patterns" "$OUT/$n/metadata.json"
    run "$n"
    e=$?
  fi
  echo "$n exit=$e secs=$(($(date +%s) - start))"
done
