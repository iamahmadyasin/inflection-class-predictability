# Does the stem effect hold on phonemic forms? Results, 29 December 2026

**Marks A and B are both met, B with a warning.** 2,500 unused words per table (five disjoint samples of 500, 15 cells); no word was lost in alignment.

## Marks (sound), cut in error with 95% interval over word families
| Table | A: against the stricter shuffle | B: stem added to the ending-only guesser | Families |
|---|---|---|---|
| French verbs | 31.4% [27.9, 34.7] meets | 28.8% [23.7, 33.8] meets | 1,398 |
| Estonian nouns | 17.0% [14.0, 20.1] meets | 16.6% [13.8, 19.5] meets | 1,543 |
| Estonian verbs | 10.6% [8.6, 12.8] meets, barely | 8.7% [1.9, 14.2] misses the 10% bar | 987 |
| Portuguese verbs | 15.2% [12.8, 17.9] meets | 26.2% [21.7, 30.6] meets | 1,567 |
| Rule: at least 3 of 4 | 4 of 4, met | 3 of 4, met | |

Estonian verbs: two of the five samples fall below 10% on A (8.1%, 9.4%), and the interval includes values below 10%. The effect there is above zero, but its size is at the bar, not clearly above it.

## What cuts against it
1. **The planned control for B failed.** With patterns shuffled among words with the same exponent, B should show about zero or less. It showed 10.5% (French), 6.3% (Estonian nouns), -2.1% (Estonian verbs), 14.6% (Portuguese). The likely reason: the ending-only guesser often cuts a different ending from the real one (21 to 74% of words, by sample), and a longer matching string then repairs that, which is ending information and not stem information. So B overstates the stem's part.
   Exploratory, with ten shuffles: B minus the control is 17.9% [15.6, 20.2], 10.4% [8.0, 13.1], 10.8% [8.3, 13.5] and 11.5% [8.7, 14.6]. All are above zero, but three sit close to 10%. This was not planned and carries no mark.
   Mark A does not have this fault, because its shuffle keeps the real exponent.
   The fresh-word test's own B figure (17%) had no such control. It should get one before the paper quotes it. On the one table rebuilt here (French verbs, spelling) the control was below zero.
2. **Spelling flattered Estonian nouns.** Same words, cells and folds: the A cut is 35.3% in spelling and 17.0% in sound (difference -18.3 points [-21.1, -15.5]).
3. **Prediction is harder in sound.** On those same words and folds, errors with the stem are 8.7% against 7.3% (French), 22.8% against 14.1% (Estonian nouns), 16.2% against 8.1% (Estonian verbs).

## Sound against spelling, same words, cells and folds (sound minus spelling, points)
| Table | A | B |
|---|---|---|
| French verbs | +6.1 [2.9, 9.2] | +1.5 [-4.8, 7.9], no clear difference |
| Estonian nouns | -18.3 [-21.1, -15.5] | -4.1 [-9.0, 1.1], no clear difference |
| Estonian verbs | +4.6 [0.9, 8.8] | +25.6 [15.3, 37.4] (spelling -16.8%, sound 8.7%) |

VeLePor has no spelling, and the paper has no Portuguese table. With each version's own families, spelling meets A in 2 of 3 tables and B in 1 of 3.

## Follow-ups (same rule)
| Table | F1 sound-rule variants merged | F1 tolerant | F2 linear classifier |
|---|---|---|---|
| French verbs | 29.5% [25.9, 32.9] | 26.7% [23.1, 30.2] | 26.1% [22.8, 29.4] |
| Estonian nouns | 15.8% [12.6, 19.2] | 11.7% [9.2, 14.3] | 20.0% [17.2, 22.6] |
| Estonian verbs | 10.7% [8.7, 13.0] | 10.7% [8.6, 12.9] | 19.9% [16.8, 23.3] |
| Portuguese verbs | 14.5% [12.1, 17.2] | 14.5% [12.0, 17.2] | 16.9% [13.8, 20.1] |

All four tables meet the rule on each.

## What the paper can and can't say
- Can: in French, Estonian and European Portuguese the stem effect is present in phonemic forms, so it is not produced by spelling. It survives merging sound-rule variants.
- Can't: that it holds in sound for the other languages; anything beyond Indo-European and Uralic; that it is as strong in sound as in spelling (Estonian nouns: about half on A); that B's figures are all stem.
- Should say: Eesthetic's forms were made by rule from annotated spelling and VeLePor's from pronunciation dictionaries and text-to-speech tools, so only partly independent of spelling. "Stem" means what a word's 15 sampled forms share.
- Intervals cover word families, not redrawn training words; the five samples are listed in results/marks_by_table.csv.

## Suggested sentence
"In phonemic transcription, on 2,500 previously unused words per table, knowing the stem cut prediction errors by 31% for French verbs, 17% for Estonian nouns, 11% for Estonian verbs and 15% for European Portuguese verbs, compared with tables whose patterns were shuffled among words with the same ending (all 95% intervals above zero), so in these languages the effect is not an artefact of spelling."

## Found on the way
The paper's present Estonian noun sample from Eesthetic holds 11 words (of 500) with "#DEF#" placeholders, which mark missing forms but were read as real forms. This touches the paper's current Paralex check, not this test, which left such words out.

## Files
PLAN.md, FROZEN_sha256.txt, DEVIATIONS.md, scripts/, results/ (stats_output.txt, marks_by_table.csv, sound_vs_spelling.csv, explore_net.csv). No word forms are stored here.

## Added 19:52 UTC, after the check of the earlier 17% (see mark_B_check/RESULTS.md)
- "B minus the control" above subtracts a control that is below zero for Estonian verbs, which flatters that table. Counting only positive controls, Estonian verbs stay at 8.7% [1.9, 12.7], so three tables, not four, are above 10%.
- The fresh-word test's 17% has now had the same control and stands.
- A comparison where both sides are told the word's true ending is free of the fault: French verbs 33.0%, Estonian nouns 20.8%, Estonian verbs 17.9%, Portuguese verbs 15.6%, all intervals above zero (exploratory).
