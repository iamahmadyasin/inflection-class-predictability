# Confirmatory test: does a word's stem help to predict its inflection? Plan, 2026-12-29T17:07Z

Written before any fresh word was drawn into a table or scored. Not to be edited afterwards; deviations go in DEVIATIONS.md. What was looked at before writing: the exploratory results on the paper's own samples, and the NUMBER of unused complete words per table (no forms, patterns or scores of unused words).

## Claim
Beyond what the ending of the given form reveals, the shape of the stem helps to predict which alternation pattern a new word follows.

## Data
- Source: the same UniMorph files at the same pinned commits, same cell rules, same 15 sampled cells as the paper.
- Fresh words: from each table, complete lexemes NOT in the paper's sample (checked in code); 500 drawn at random, seed 2 (scripts/draw.py). Tables: those in the paper's 77 with at least 1,000 complete lexemes.
- PRIMARY: the 37 core tables (31 Indo-European, 4 Uralic, 1 Turkic, 1 Kartvelian): cat_V ces_N dan_N deu_N deu_V eng_V fao_N fin_N fin_V fra_V gle_N hbs_N hbs_V hun_N hun_V hye_N isl_N kat_N kmr_N lat_N lav_N mkd_N mkd_V nld_V nob_N nob_V pol_N ron_N ron_V rus_N rus_V slv_N spa_V swe_N swe_V tur_N ukr_N.
- SECONDARY, for coverage: the 13 added tables: ady_N aym_N aym_V crh_N olo_N olo_V sah_N shp_N tat_N tyv_N tyv_V vep_N vep_V.
- Patterns: Qumin 4.0 with the repository's patch, run on the fresh words alone. Lexemes Qumin cannot align are dropped as in the paper. A table with fewer than 200 lexemes left is excluded and named.
- Training and testing both happen inside the fresh 500 words.

## Measures (non-letters decoded as one character each)
- Folds: five, with all words that share their last three stem segments kept in one fold ("families apart").
- Predictor: the paper's ending classifier (longest shared ending, up to six segments, majority pattern).
- Lenient shuffle (paper's, across all words): not part of the marks.
- Stricter shuffle: patterns exchanged only among words with the same exponent in the given cell; 20 shuffles.
- Fair ending-only guesser: a form's ending is the longest exponent that fits it, among exponents carried by at least two TRAINING words in that cell; it never sees the test word's other forms. It predicts the majority pattern of training words given the same ending by the same rule. Like-for-like comparison: the same guesser with the stem added (longest shared ending among training words with that same ending).

## Marks (all on the 37 primary tables; error averaged over cell pairs)
- A. Stem against chance: the classifier's error is below the stricter shuffle in at least 75% of tables AND the median cut (1 - error / shuffled error) is at least 10%.
- B. Stem against a fair ending-only guesser: adding the stem lowers the guesser's error in at least 75% of tables AND the median cut is at least 10%.
Ties and zero-error tables count as "does not help". Medians skip tables where the cut is undefined (0/0).

## What each outcome means
- A and B met: the headline is confirmed on new words of the same languages.
- A met, B missed: the stem carries information, but its practical gain over the ending is not established; the headline is not adopted as worded.
- A missed: the headline is dropped, whatever B shows.
- Family wording: "in Uralic and Turkic too" is kept only if, over primary and secondary tables together, each of the two has a median cut of at least 10% and helps in at least 75% of its tables, on A.
- The test covers new words, not new languages. It cannot show the claim is universal.

## Exploratory values on the paper's own samples, for comparison
A: 73 of 77 tables, median cut 22%. B: 63 of 77, 13.5% (the 55 core tables: 45, 13.5%). Paper's classifier directly against the fair guesser: lower error in 46 of 77 only; reported again here, with no mark.

## Planned follow-ups, only if A is met (same fresh data, same marks)
- F1. Sound-rule variants merged. For each cell pair, two patterns carried by at least five words each are merged when the last stem segments, or the last stem vowels, of their words are disjoint; groups are built most frequent first and need every pair in them disjoint. Rarer patterns stay as they are. Mark A is then recomputed. This also removes true classes that sound predicts without exception, so it is a strict test. Sinks the claim if the median cut falls below 10%.
- F2. Second predictor: the paper's whole-word linear classifier (letter sequences of length 1 to 4) with families apart, against the stricter shuffle: up to 60 random cell pairs, 5 shuffles. Same marks.
- The neural model is not run (no GPU here).

Reported whatever the result: language and genus bootstrap intervals, nouns and verbs, each family group.
