# Is the earlier 17% inflated? Results, 29 December 2026

**The 17% stands, under the reading fixed in NOTE.md before scoring.** This is a post-hoc robustness check, not a new confirmation.

## Rebuild
All 50 tables were rebuilt from the pinned commits and seed. The published errors of the guesser with and without the stem came back in every table (largest difference below 1e-15): 31 of 37 primary tables, median 16.7%.

## Control on the 37 primary tables (patterns shuffled within the true exponent, 20 shuffles)
- Median control: -9.0% [-10.8, -7.2]. With useless patterns the stem makes the guesser worse, not better.
- Control above zero in 6 of 37: Spanish verbs 11.9%, Irish nouns 8.1%, Latin nouns 7.7%, Finnish verbs 3.2%, Dutch verbs 1.0%, Turkish nouns 0.5%.
- What is left (real cut minus any positive control): **31 of 37 tables, median 16.0% [11.2, 21.3]**, against 16.7% before.

| Sample | Tables | Real cut | Control | Left | Helps |
|---|---|---|---|---|---|
| Primary | 37 | 16.7% | -9.0% | 16.0% | 31 |
| Added (secondary) | 13 | 19.1% | -7.9% | 19.1% | 11 |
| Indo-European | 31 | 16.7% | -9.4% | 16.0% | 25 |
| Uralic (4 primary, 4 added) | 8 | 24.1% | -6.5% | 22.5% | 8 |
| Turkic (1 primary, 5 added) | 6 | 19.7% | -1.8% | 19.4% | 6 |
| Other families | 5 | 11.7% | -23.8% | 11.7% | 3 |

Per table, with intervals over word families: results/control_by_table.csv.

## What still cuts against it
- Six of the 37 tables get no help from the stem on this measure: Faroese nouns, French verbs, Serbo-Croatian verbs, Icelandic nouns, Kurmanji nouns (no errors at all) and Russian verbs.
- Where the control is well above zero, that table's own figure should not be quoted without it: Spanish verbs fall from 22% to 10%, Irish nouns from 25% to 17%, Latin nouns from 19% to 11%.
- A negative control means the stem carries a cost when it is useless. It does not license a figure above 16.7%.
- The phonemic tables are different: there the control was above zero in three of four. Their figures on this measure need the control beside them.

## Two other guessers (options, chosen before scoring; not replacement marks)
| Guesser | Real cut, 37 tables | Helps | Control | Highest control |
|---|---|---|---|---|
| S: uses every known ending that fits the form | 14.2% [7.6 to 20.5 after its control] | 31 | -8.6% | 5.7% |
| T: both sides are told the word's true ending | 25.0% [16.0, 32.1] | 34 | -14.2% | below 0 in every table |

Exploratory, on the phonemic tables (five samples pooled):

| Table | S cut / control | T cut | T control |
|---|---|---|---|
| French verbs | 26.8% / 9.3% | 33.0% [27.4, 38.2] | -17.5% |
| Estonian nouns | 10.0% / 3.2% | 20.8% [17.6, 24.4] | -3.7% |
| Estonian verbs | 8.6% / -1.6% | 17.9% [13.4, 22.3] | -2.0% |
| Portuguese verbs | 22.7% / 12.1% | 15.6% [10.8, 21.6] | -6.1% |

S does not cure the fault in sound. T does, everywhere tested. T needs the word's other forms to know its true ending, equally on both sides. So it isolates the stem, but it does not describe someone who has met only one form.

## What the paper can quote
- Keep 17% (31 of 37), and add that a shuffled control gives no median gain and leaves 16%.
- Mark A (24%) stays the main figure, since it does not have this fault.
- For the phonemic tables, quote A, or T labelled as exploratory. Don't quote B there without its control.

## Suggested sentence
"Adding the stem to a guesser that sees only the ending cut errors by a median of 17% (31 of 37 tables); in a control with patterns shuffled among words with the same ending, the stem gave no median gain, and 16% remained after subtracting any positive control."

## Files
NOTE.md, FROZEN_sha256.txt (19:10 UTC, before scoring), scripts/, results/. scripts/explore_phonemic.py was written afterwards. scripts/draw.py is the rebuild's draw. No word forms are stored here.
