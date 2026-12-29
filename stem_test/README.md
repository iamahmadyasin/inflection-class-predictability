# Planned test of stem shape on unused words (29 December 2026)

This folder holds the confirmatory test reported in the paper's section on stem shape: the plan
written before any unused word was drawn or scored (PLAN.md), the deviations (DEVIATIONS.md), the
scripts and the per-table and summary results. FROZEN_sha256.txt lists the checksums of the plan
and scripts as they were frozen before scoring; the files here are byte-for-byte those files, so
`sha256sum -c` on its non-comment lines still passes. For that reason the scripts keep the paths of
the machine they ran on (for example `/mnt/project-files/brief_05/results/` for this repository's
`results/` and `/home/user/repo/src/` for `src/`); adjust them to run the test again.
scripts/f1_tolerant.py was written after the main test was seen and is exploratory.
No word forms are stored here.

Author: Ahmad Yasin. License: MIT.
