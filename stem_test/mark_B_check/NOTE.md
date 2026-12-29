# Is the earlier 17% inflated? How the check will be read. 2026-12-29T19:10Z

**A post-hoc robustness check, not a new confirmation.** The fresh-word test's results were known, and so was the fault: in the phonemic test this control came out above zero in three of four tables. Its size is also already known for one of the 37 tables (French verbs in spelling: below zero, one shuffle). Nothing below has been run on the other 36 or on the 13 added tables.

## What is checked
Mark B of the fresh-word test: adding the stem to a fair ending-only guesser cut errors in 31 of 37 tables, median 16.7%. The guesser sometimes cuts the wrong ending, and a longer matching string can repair that. That gain is ending information, not stem.

## Data
The same fresh words (seed 2), cells, folds and Qumin patterns, rebuilt from the pinned commits. Before anything else the rebuild must give the published errors of the guesser with and without the stem in every table (fresh_fair.csv). Tables that differ are named, and the check goes on only with those that match.

## Control
Patterns shuffled among words with the same true exponent in the given cell (20 shuffles). A stem can't help there, so any cut is credit that belongs to the ending. Because a shuffled table can also give a cut below zero (the stem only adds noise), the net is conservative: net = real cut - max(control cut, 0).

## Reading, fixed now, on the 37 primary tables
- **17% stands** if the median control is at most 2%, the net is above zero in at least 75% of tables, its median is at least 10%, and it is within 2 points of 16.7%.
- **Quote a lower number (the net)** if the net is above zero in at least 75% of tables with a median of at least 10%, but the first line fails.
- **Rest on mark A alone** otherwise.
The 75% and 10% are the fresh-word test's own marks. The 2 points are a judgement.
Tables with no errors (0/0) count as "does not help" and are left out of medians, as before.
Families (Indo-European, Uralic, Turkic, other) are reported without marks, over all 50 tables. Intervals: 2,000 draws of languages; per table, of word families.

## Options for a guesser without the fault
- **S:** uses every known ending that fits the form, not only the longest. Still blind to the word's other forms.
- **T:** both sides are given the word's true ending. That uses the word's other forms, but equally on both sides, so it isolates the stem; it is not a guesser a speaker meeting one form could use.
One counts as free of the fault if its median control is at most 2% and no more than 3 of the 37 tables have a control above 10%. These are options to report, not a replacement mark.
