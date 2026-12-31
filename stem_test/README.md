# Planned test of stem shape on unused words (29 December 2026)

This folder holds the confirmatory test reported in the paper's section on stem shape: the plan
written before any unused word was drawn or scored (PLAN.md), the deviations (DEVIATIONS.md), the
scripts and the per-table and summary results. FROZEN_sha256.txt lists the checksums of the plan
and scripts as they were frozen before scoring; the files here are byte-for-byte those files, so
`sha256sum -c` on its non-comment lines still passes. For that reason the scripts keep the paths of
the machine they ran on (for example `/mnt/project-files/brief_05/results/` for this repository's
`results/` and `/home/user/repo/src/` for `src/`); adjust them to run the test again.
scripts/f1_tolerant.py was written after the main test was seen and is exploratory.
scripts/table_intervals.py was also written afterwards: it repeats the scoring of marks A and B word by
word (reproducing the published errors exactly) and gives each table a 95% interval from 2,000 resamples
of word families (results/table_intervals.csv), drawn in figures/stem_cut.pdf.
No word forms are stored here.

Two follow-up checks sit in their own folders, each with its own plan or note, frozen checksums,
scripts, results and RESULTS.md:
- phonemic_test/: the same test on phonemic forms of French verbs, Estonian nouns and verbs, and
  European Portuguese verbs (Paralex lexicons), 2,500 unused words per table, with spelling twins
  where the lexicon has them. PLAN.md was frozen before scoring; scripts/explore_*.py were written
  afterwards and are exploratory.
- mark_B_check/: a post-hoc control for the comparison with the ending-only guesser (patterns
  shuffled among words with the same true ending). NOTE.md fixed its reading before scoring. Its
  frozen list includes ../phonemic_test/scripts/score.py, which the control reuses, so run
  `sha256sum -c` from inside mark_B_check/.
The console logs of the scoring runs are not included (the RESULTS.md files still mention
stats_output.txt); the CSV files hold the same figures. Each folder's plan and scripts are
byte-for-byte the files that ran, so their checksums still pass.

Author: Ahmad Yasin. License: MIT.
