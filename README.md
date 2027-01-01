# How arbitrary are inflection classes? Stem shape, chance, and the prediction of new words

**Authors:** Ahmad Yasin ([ORCID 0009-0003-2304-6730](https://orcid.org/0009-0003-2304-6730)) · iamahmadyasinedu@gmail.com; Nisa Fatima ([ORCID 0009-0003-4978-4846](https://orcid.org/0009-0003-4978-4846))

This repository contains the analysis pipeline, derived per-table complexity measures, null-model baselines, and figure scripts for a cross-linguistic study of how far a word's form reveals its inflection class, across 77 noun and verb tables from 50 languages (11 families). It also holds the plans, scripts and results of two tests planned in advance on unused words (`stem_test/`).

## Overview

In a canonical system of inflection classes, nothing in a word's stem reveals the class it belongs to (Corbett 2009). This project measures how far real systems depart from that ideal. On tables built from UniMorph, a classifier predicts how held-out words inflect from one of their forms, and its errors are compared with shuffles in which patterns move only among words with the same visible ending. The main test was planned in advance and run on 500 unused words from each of 37 tables, with word families kept apart; a second planned test repeats it on phonemic lexicons from Paralex (French verbs, Estonian nouns and verbs, European Portuguese verbs).

As a second question, the project asks how the number of inflection classes relates to prediction. It evaluates Qumín conditional entropy on known words, an analogical classifier and a character-level neural Transformer on new words, and one Qumín-style predictor scored both ways, each against shuffled null models that preserve inflection-class counts and class sizes. It also computes Guzmán Naranjo's (2024) fragmentation with his own analogyR package and applies the Pareto test of Cotterell et al. (2019).

**Key findings:**

- **Stems help predict inflection beyond the ending:** On 500 unused words per table, the rest of the word lowered the classifier's errors below a shuffle within the same visible ending in 36 of 37 tables, with a median cut of 24% (95% CI [20, 32]); the cut ranges from 6% to 61%. Added to a guesser that sees only the ending, the stem lowered its errors in 31 of 37 tables, with a median cut of 17%, and a post-hoc control left 16.0%. The effect survives merging sound-rule variants and a linear whole-word classifier, and appears in phonemic transcriptions of French, Estonian and Portuguese. It is supported for Indo-European and Uralic; in Turkic it fades once sound rules with exceptions are merged, and the other families are too thinly sampled.
- **Two unrelated dimensions of size:** Paradigm cell count and inflection-class count are uncorrelated (ρ = +0.02) and point in opposite directions against predictability.
- **Known words follow chance:** Once the arithmetic chance baseline is held constant, conditional entropy on known words shows no dependence on the number of inflection classes (ρ = +0.02, 95% CI [−0.23, 0.29]), supporting the low conditional entropy conjecture.
- **New words get harder beyond chance:** Held-out prediction error rises with the number of inflection classes beyond chance, against a shuffle that keeps what each word's visible exponent reveals (ρ = +0.39, 95% CI [0.14, 0.57]) and more clearly against a shuffle that keeps only the classes (ρ = +0.56, [0.36, 0.71]). Against the stricter shuffle the effect holds within Indo-European (ρ = +0.58) but is not detectable in the other families (ρ = +0.21, [−0.31, 0.56]). Against the lenient shuffle it holds in mixed-effects models, with whole-word SVMs, on Epitran IPA and Paralex phonemic lexicons, and with a neural Transformer.
- **The difference lies between known and new words:** Scored on known words, one Qumín-style predictor shows no clear link with the number of classes once chance is held constant (ρ = +0.20, [−0.03, 0.42]). Scored on new words, it does (ρ = +0.57, [0.36, 0.73]). The extra cost of new over known words grows with the number of classes, but in bits most of that growth also appears in shuffled tables with the same classes; in error counts, part of it exceeds the shuffled baseline (ρ = +0.43, [0.11, 0.66]).
- **Fragmentation is a different property:** Guzmán Naranjo's fragmentation predicts held-out error within tables, but across tables it is unrelated to the number of classes (ρ = +0.09, [−0.19, 0.34]) and rises with the number of cells (ρ = +0.80).
- **Small classes carry most of the effect:** The number of classes moves almost in step with the share of words that are alone in their class (ρ = +0.93). Counting only classes of at least five words, the link with held-out error falls to ρ = +0.22 ([−0.05, 0.48]), and to ρ = +0.17 ([−0.06, 0.41]) against the stricter shuffle.

## Repository Structure

```text
.
├── run_all.sh              # End-to-end pipeline (supports ANALYSIS_ONLY=1)
├── requirements.txt        # Python dependencies (pinned versions)
├── CITATION.cff            # Citation metadata (v0.3.0)
├── LICENSE                 # MIT License (code)
├── stem_test/              # Planned tests on unused words: plans, frozen checksums, scripts, results
│   ├── phonemic_test/      # The same test on Paralex phonemic lexicons
│   └── mark_B_check/       # Post-hoc control for the ending-only comparison
├── data/
│   └── sources.tsv         # 63 pinned UniMorph and Paralex repository commits
├── patches/
│   └── qumin_patternstore.patch  # Required patch for Qumín 4.0
├── kaggle/
│   └── neural_kaggle.ipynb # GPU notebook for Transformer cross-entropy runs
├── src/                    # 48 preprocessing, modeling, null, analysis, and figure scripts
├── results/                # Derived per-table measures and correlation summaries
│   ├── extended/           # Main 77-table analysis (and 86-table candidate set)
│   ├── nonie/              # 31 added candidate tables
│   ├── paralex/            # Paralex phonemic lexicon checks
│   ├── phonemic/           # Epitran IPA checks (36 core tables)
│   ├── neural_kaggle*.csv  # GPU Transformer runs (366 runs total, 306 used)
│   ├── known_new_*.csv     # One predictor scored on known and new words
│   ├── known_new_null_*.csv # The same, against shuffled tables
│   ├── null_strict_*.csv   # Stricter shuffles for held-out error
│   ├── gn_fragmentation_pick_by_table.csv  # Fragmentation, Guzmán Naranjo's way
│   ├── pareto_test.csv     # Pareto test of Cotterell et al. (2019)
│   ├── class_size*.csv     # Class sizes and the small-class analysis
│   └── sample_sizes.csv    # Lexemes sampled and left after Qumín's alignment
└── figures/                # Generated figures (PDF and PNG)
```

Note: Raw UniMorph and Paralex word forms are not redistributed in this repository; `results/` stores only derived per-table measures.

## Requirements & Setup

### Environment

Tested on Linux (4 cores, 15 GB RAM) with Python 3.13.18.

The following package versions reproduce the committed results byte-for-byte:

- numpy==2.5.5, pandas==3.1.2, scipy==1.18.1, statsmodels==0.15.0, scikit-learn==1.10.0
- matplotlib==3.11.2, epitran==1.36.0, qumin==4.0
- torch (required only for the neural scripts)

The full pipeline also needs R with Guzmán Naranjo's [analogyR](https://gitlab.com/mguzmann89/analogyR) package (GPL-3), installed separately, to compute fragmentation. The fast path below does not need R.

Install Python dependencies:

```bash
pip install -r requirements.txt
```

### Required Qumín 4.0 Patch

If you are running the full pipeline from raw data, apply `patches/qumin_patternstore.patch` to Qumín 4.0 so that pattern files with missing patterns can be read back cleanly (dropping rows with no pattern and parsing decimal pattern IDs). From your Python environment's `site-packages` directory, run:

```bash
patch -p1 < /path/to/inflection-class-predictability/patches/qumin_patternstore.patch
```

### Optional System Tools

`git`, `bash`, and `zip` (the latter only for packing Kaggle archives via `src/make_kaggle_data.sh`).

## Reproducing the Results

### 1. Fast Path: Analysis and Figures Only (~65 minutes)

To recompute all correlations, mixed-effects models, and figures (`figures/`) directly from the derived measures in `results/`:

```bash
ANALYSIS_ONLY=1 bash run_all.sh
```

(Most of the runtime is spent on bootstrap confidence intervals, with 1,000 or 2,000 resamples depending on the script. The analysis scripts run on a single core.)

### 2. Full Pipeline (Many hours on 4 cores)

To clone all 63 upstream repositories at their pinned commits, preprocess the UniMorph and Paralex tables, run Qumín, compute all E- and I-complexity measures, run the 1,000-shuffle entropy and 20-shuffle analogical null models, execute the whole-word SVM and Epitran IPA checks, score the known-word and new-word predictor, compute fragmentation with analogyR, count class sizes, and recompute every correlation and figure:

```bash
bash run_all.sh
```

### 3. Neural Transformer Runs (GPU)

The neural cross-entropy measure (`src/neural_xent_gpu.py`) was executed on Kaggle T4 GPUs using `kaggle/neural_kaggle.ipynb` (data packaged via `src/make_kaggle_data.sh`). All 366 run outputs are already saved in `results/neural_kaggle.csv`, `results/neural_kaggle_2.csv`, and `results/neural_kaggle_3.csv`. Of these, 306 enter the analyses: 292 on the 77 tables and 14 on the Paralex lexicons. The other 60 are 40 runs on tables excluded from the analysis and 20 discarded runs (the rows starting with `px_` in `results/neural_kaggle_2.csv`, which paired spelling lemmas with phonemic forms).

## Data Sources

All upstream repositories and exact commit hashes are listed in `data/sources.tsv` and fetched automatically by `src/get_data.sh`:

- **UniMorph:** 59 language repositories from [github.com/unimorph](https://github.com/unimorph) (34 core languages, 25 added languages).
- **Paralex:** 4 phonemic lexicons from [gitlab.com/sbeniamine](https://gitlab.com/sbeniamine) (Vlexique for French verbs, Eesthetic for Estonian nouns and verbs, VeLePor for European Portuguese verbs, and Aravelex for Arabic verbs, excluded during screening). Sampled words with a placeholder such as "#DEF#" for a defective cell are left out; the neural Paralex results in `results/neural_kaggle_3.csv` come from samples that still include 11 such Estonian nouns.

## Licences

- **Code:** Licensed under the MIT License.
- **Figures (`figures/`):** Licensed under CC BY 4.0.
- **Upstream Data:** UniMorph (primarily CC BY-SA) and Paralex lexicons (Vlexique CC BY-NC-SA 4.0; Eesthetic CC BY-SA 4.0; VeLePor CC BY-SA 4.0; Aravelex CC BY-SA 3.0) are downloaded at runtime and not redistributed here.

## AI Use

Anthropic's Claude was used in developing the code in this repository and in the associated analysis. The authors directed the work, reviewed the AI-assisted code, and verified its outputs.

## Citation

If you use this code or derived dataset, please cite the repository (see `CITATION.cff`):

```bibtex
@misc{yasin2026inflection,
  author       = {Yasin, Ahmad and Fatima, Nisa},
  title        = {How arbitrary are inflection classes? Stem shape, chance, and the prediction of new words},
  year         = {2026},
  version      = {0.3.0},
  url          = {https://github.com/iamahmadyasin/inflection-class-predictability}
}
```
