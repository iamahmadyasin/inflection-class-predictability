# Does the stem effect hold on phonemic forms? Plan, 2026-12-29T18:11Z

Written before any word below was put in a table, given patterns or scored. Not edited afterwards; changes go in DEVIATIONS.md.
Seen before writing: the fresh-word test's results; the published measures of the paper's own Paralex samples (its ending classifier against the lenient shuffle, no A or B); the lexicons' documentation, symbol lists and word counts. The scoring script was checked on the earlier fresh French SPELLING table, whose result was already known; it gave the same numbers.

## Question
The fresh-word test found that a word's stem helps to predict its inflection beyond what its ending gives away. Most tables there are in ordinary spelling. Does it hold when the forms are phonemic?

## Data
- Vlexique (French verbs), Eesthetic (Estonian nouns, verbs), VeLePor (European Portuguese verbs), at the commits pinned in the repository. Four tables, three languages, two families (Indo-European: two; Uralic: two).
- Cells: the 15 the paper sampled for these lexicons. Each phonemic symbol of the lexicon (long and overlong sounds, diphthongs, nasal and stressed vowels, palatalised consonants included) is one segment. First form where a cell has several, as in the paper.
- Words: complete lexemes whose lemma is in none of the earlier samples (the paper's Paralex and UniMorph samples, the fresh-word draw), without #DEF# placeholder forms, one entry per lemma. Seed 2; five disjoint samples of 500 per table, 2,500 words. Training and testing stay inside one sample, so training size matches the fresh-word test.
- Spelling twins: Vlexique and Eesthetic give the spelling of the same forms, so French verbs, Estonian nouns and Estonian verbs are also run in spelling on the same words and cells. VeLePor has no spelling.
- Patterns: Qumin 4.0 with the repository's patch; words it cannot align are dropped as in the paper.

## Measures: as in the fresh-word test
Five folds with word families (same last three stem segments) kept together; ending classifier; A against the stricter shuffle (patterns exchanged only among words with the same exponent in the given cell, 20 shuffles); B the fair ending-only guesser with the stem added against the same guesser without it.
Cut = 1 - (error with stem) / (comparison error), pooled over the 2,500 words. 95% interval: 2,000 bootstrap draws over word families. The five samples' own cuts are listed too, because the bootstrap does not redraw the training words.

## Marks
A share of tables means little with four, so each table has to stand by itself.
- A table meets A (or B) if its cut is at least 10% (the fresh-word test's bar) AND its 95% interval lies above zero.
- Mark A (or B) is met if at least 3 of the 4 tables meet it. Three of four necessarily includes both families and at least two languages, and one table may fail as some did in spelling. French verbs is the likely one: in the fresh-word test, in spelling, its cut was 7.6% on A and -3.5% on B.

## What each outcome means
- A and B met: the effect is not an artefact of spelling, in these three languages. Any table that fails is named beside it.
- A met, B missed: stems carry information in sound, but a practical gain over the ending is not shown on phonemic forms; the paper says so.
- A missed: the spelling objection stands and the headline must be limited to written forms.
- Whatever the result: nothing about other families, and nothing about languages beyond these three.

## Also reported, no mark on the headline
- Sound against spelling on the same words, cells and folds (folds from the phonemic stems): difference in cut with a paired interval. An interval across zero is "no clear difference", not "the same".
- Control: B on patterns shuffled within exponents; the cut should be about zero or below.
- Follow-ups, run whatever A shows, read by the same rule: F1 sound-rule variants merged (strict), F1 tolerant (rules with up to 10% exceptions), F2 linear classifier on whole-word sequences (60 cell pairs, 5 shuffles). F1 matters more here, since phonemic forms may show more sound rules.

## Known limits, before results
- Eesthetic's phonemic forms were produced by rule from annotated spelling (with quantity, stress and palatalisation marks), and VeLePor's from pronunciation dictionaries and text-to-speech tools. They are not independent field transcriptions.
- Vlexique writes neutral mid vowels with cover symbols and keeps optional schwas.
- The sound classes and the pattern labels are Qumin's; the measures were chosen before in the fresh-word test.
