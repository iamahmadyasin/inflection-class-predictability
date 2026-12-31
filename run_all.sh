#!/usr/bin/env bash
# Title: Reproduce the analysis
# Description: Runs the analysis from the repository root: data download, tables,
#   Qumin, measures, null models, checks, known and new words, fragmentation, class
#   sizes, correlations and figures. The neural
#   measure runs on a GPU outside this script (see kaggle/); its results are in
#   results/neural_kaggle*.csv. Set ANALYSIS_ONLY=1 to start from the per-table
#   results in results/ and redo only the statistics and the figures.
# Inputs: data/sources.tsv; environment variables DATA (default data), WORK
#   (default work), NCORES (default 4), ANALYSIS_ONLY (default 0)
# Outputs: data/, work/, results/, figures/
# Dependencies: bash, git, Python 3 with the packages in requirements.txt, Qumin 4.0
#   with patches/qumin_patternstore.patch; for the full run also R with analogyR
#   (https://gitlab.com/mguzmann89/analogyR)
# Author: Ahmad Yasin
# License: MIT

set -euo pipefail
export DATA="${DATA:-data}" WORK="${WORK:-work}"
NCORES="${NCORES:-4}"
PY="python -I"
R=results

tables_and_qumin() {
  local um="$1" tab="$2" cel="$3" pkg="$4" qout="$5"
  $PY src/prep_unimorph.py "$um" "$tab"
  $PY src/make_cells.py "$tab" "$cel"
  for t in "$tab"/*_?.tsv; do
    n=$(basename "$t" .tsv)
    $PY src/to_paralex.py "$t" "$pkg/$n" "$cel/$n.txt"
  done
  mkdir -p "$qout"
  bash src/run_qumin.sh "$pkg" "$qout" src
}

nulls() {
  local pkg="$1" qout="$2" out="$3"
  $PY src/null_model.py "$pkg" "$out/null_model_by_table.csv"
  $PY src/null_analog.py "$pkg" "$qout" "$out/null_analog_by_table.csv" 20 "$NCORES"
}

if [[ "${ANALYSIS_ONLY:-0}" != "1" ]]; then
  mkdir -p "$WORK" "$R/phonemic" "$R/nonie" "$R/paralex" "$R/extended"
  bash src/get_data.sh

  tables_and_qumin "$DATA/unimorph/core" "$WORK/tables" "$WORK/cells" "$WORK/pkgs" "$WORK/qumin_out"
  $PY src/measures.py "$WORK/tables" "$WORK/cells" "$WORK/pkgs" "$WORK/qumin_out" "$R/measures.csv"
  nulls "$WORK/pkgs" "$WORK/qumin_out" "$R"
  $PY src/whole_word.py "$WORK/pkgs" "$WORK/qumin_out" "$R/whole_word_by_table.csv" 60 5 "$NCORES"

  $PY src/phonemize.py "$WORK/pkgs" "$WORK/pkgs_ipa"
  cp "$WORK/pkgs_ipa/phonemize_log.csv" "$R/phonemic/"
  mkdir -p "$WORK/qumin_out_ipa"
  bash src/run_qumin.sh "$WORK/pkgs_ipa" "$WORK/qumin_out_ipa" src
  $PY src/measures.py "$WORK/tables" "$WORK/cells" "$WORK/pkgs_ipa" "$WORK/qumin_out_ipa" "$R/phonemic/measures.csv"
  nulls "$WORK/pkgs_ipa" "$WORK/qumin_out_ipa" "$R/phonemic"

  tables_and_qumin "$DATA/unimorph/added" "$WORK/tables_added" "$WORK/cells_added" "$WORK/pkgs_added" "$WORK/qumin_added"
  $PY src/measures.py "$WORK/tables_added" "$WORK/cells_added" "$WORK/pkgs_added" "$WORK/qumin_added" "$R/nonie/measures.csv"
  nulls "$WORK/pkgs_added" "$WORK/qumin_added" "$R/nonie"

  $PY src/paralex_prep.py "$DATA/paralex" "$WORK/px"
  mkdir -p "$WORK/px/q_onehot"
  bash src/run_qumin.sh "$WORK/px/onehot" "$WORK/px/q_onehot" src
  $PY src/measures.py "$WORK/px/tables" "$WORK/px/cells" "$WORK/px/onehot" "$WORK/px/q_onehot" "$R/paralex/measures.csv"
  nulls "$WORK/px/onehot" "$WORK/px/q_onehot" "$R/paralex"
  $PY src/paralex_neural_prep.py "$DATA/paralex" "$WORK/pxn"

  # known and new words, fragmentation and class sizes (added tables: the 22 kept ones)
  KEPT=$($PY -c "import sys; sys.path.insert(0, 'src'); from genera import NEW_UNRELIABLE; import os; print(','.join(sorted(n for n in os.listdir('$WORK/qumin_added') if os.path.exists('$WORK/qumin_added/' + n + '/entropies.csv') and n not in NEW_UNRELIABLE)))")
  bash src/gn_fragmentation.sh "$WORK/pkgs" "$WORK/qumin_out" "$WORK/gn_frag" src
  bash src/gn_fragmentation.sh "$WORK/pkgs_added" "$WORK/qumin_added" "$WORK/gn_frag_added" src "$KEPT"
  $PY src/known_new.py "$WORK/pkgs" "$WORK/qumin_out" "$WORK/known_new_core.csv" 20 "$NCORES" "$WORK/gn_frag"
  $PY src/known_new.py "$WORK/pkgs_added" "$WORK/qumin_added" "$WORK/known_new_added.csv" 20 "$NCORES" "$WORK/gn_frag_added" "$KEPT"
  $PY src/concat_csv.py "$R/known_new_by_table.csv" "$WORK/known_new_core.csv" "$WORK/known_new_added.csv"
  $PY src/known_new_null.py "$WORK/pkgs" "$WORK/qumin_out" "$WORK/known_new_null_core.csv" 20 "$NCORES"
  $PY src/known_new_null.py "$WORK/pkgs_added" "$WORK/qumin_added" "$WORK/known_new_null_added.csv" 20 "$NCORES" "$KEPT"
  $PY src/concat_csv.py "$R/known_new_null_by_table.csv" "$WORK/known_new_null_core.csv" "$WORK/known_new_null_added.csv"
  $PY src/null_strict.py "$WORK/pkgs" "$WORK/qumin_out" "$WORK/null_strict_core.csv" 20 "$NCORES"
  $PY src/null_strict.py "$WORK/pkgs_added" "$WORK/qumin_added" "$WORK/null_strict_added.csv" 20 "$NCORES" "$KEPT"
  $PY src/concat_csv.py "$R/null_strict_by_table.csv" "$WORK/null_strict_core.csv" "$WORK/null_strict_added.csv"
  mkdir -p "$WORK/gn_pick" "$WORK/gn_pick_added"
  for f in "$WORK"/gn_frag/*.csv; do LC_ALL=C.UTF-8 Rscript src/gn_fragmentation_pick.R "$f" "$WORK/gn_pick/$(basename "$f")"; done
  for f in "$WORK"/gn_frag_added/*.csv; do LC_ALL=C.UTF-8 Rscript src/gn_fragmentation_pick.R "$f" "$WORK/gn_pick_added/$(basename "$f")"; done
  $PY src/gn_pick_analyze.py "$WORK/pkgs" "$WORK/qumin_out" "$WORK/gn_pick" "$WORK/gn_pick_core.csv" "$NCORES"
  $PY src/gn_pick_analyze.py "$WORK/pkgs_added" "$WORK/qumin_added" "$WORK/gn_pick_added" "$WORK/gn_pick_added.csv" "$NCORES"
  $PY src/concat_csv.py "$R/gn_fragmentation_pick_by_table.csv" "$WORK/gn_pick_core.csv" "$WORK/gn_pick_added.csv"
  $PY src/class_sizes.py "$WORK/qumin_out" "$WORK/qumin_added" "$R/class_sizes_by_table.csv"
  $PY src/sample_sizes.py "$WORK/tables" "$R/measures.csv" "$WORK/tables_added" "$R/nonie/measures.csv" "$R/sample_sizes.csv"
fi

$PY src/analyze.py "$R/measures.csv" "$R/neural" "$R"
$PY src/null_analyze.py "$R/measures_with_neural.csv" "$R/null_model_by_table.csv" "$R"
$PY src/null_analog_analyze.py "$R/measures_with_neural.csv" "$R/null_analog_by_table.csv" "$R"
$PY src/family_model.py "$R"
$PY src/whole_word_analyze.py "$R"
$PY src/phon_compare.py "$R"
$PY src/paralex_compare.py "$R" "$R/paralex" "$R/paralex"
$PY src/combine_extended.py "$R"
$PY src/extended_analysis.py "$R" "$R/nonie" "$R/extended"
$PY src/family_model.py "$R/extended"
if [[ -d "$WORK/tables" && -d "$WORK/tables_added" ]]; then
  mkdir -p "$WORK/tables_all" "$WORK/cells_all"
  cp "$WORK"/tables/*_?.tsv "$WORK"/tables_added/*_?.tsv "$WORK/tables_all/"
  cp "$WORK"/cells/*.txt "$WORK"/cells_added/*.txt "$WORK/cells_all/"
  $PY src/neural_analyze.py "$R/extended" "$WORK/tables_all" "$WORK/cells_all"
else
  echo "work/tables not found: using the neural summaries already in results/extended"
fi
$PY src/paralex_neural.py "$R" "$R/paralex" "$R/extended/neural_by_table.csv" "$R/neural_kaggle_3.csv" "$R/paralex"
$PY src/known_new_analyze.py "$R"
$PY src/known_new_null_analyze.py "$R"
$PY src/null_strict_analyze.py "$R"
$PY src/pareto_test.py "$R"
$PY src/class_size_analyze.py "$R"
$PY src/figures.py .
$PY src/stem_figure.py .
