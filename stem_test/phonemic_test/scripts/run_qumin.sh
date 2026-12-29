#!/usr/bin/env bash
# One package through Qumin 4.0 (repository patch applied), with the repository's own rule for lexemes it cannot align.
# Usage: run_qumin.sh WORK_DIR NAME REPO_SRC CPUS
W=$(realpath "$1"); n=$2; SRC=$(realpath "$3"); C=$4; O="$W/qumin/$n"; mkdir -p "$O"; cd "$O" || exit 1
run() { timeout 2400 qumin action=pred data="$W/pkgs/$n/package.json" cpus="$C" pred.vis=false pred.exportApplicable=true hydra.run.dir=. > run.log 2>&1; }
s=$(date +%s); run; e=$?
if [ $e -ne 0 ] && grep -q "not aligned" run.log; then
  python -I "$SRC/drop_unpatterned.py" "$W/pkgs/$n" "$O"; mv run.log "$W/pkgs/$n/first_run.log"; rm -rf "$O/patterns" "$O/metadata.json"; run; e=$?
fi
echo "$n exit=$e secs=$(($(date +%s)-s)) dropped=$(cat "$W/pkgs/$n/dropped_lexemes.txt" 2>/dev/null | wc -l)"
