# nca-linguist

Rules found in a small data set of a language never met, as experts for the Elisa agent. A problem is given the
way a linguistics olympiad sets it: text with rows of cells (tabs, upright bars or runs of spaces between them),
gaps written `(a)` or `__(3)__`, an instruction, and the things asked. Each expert answers what it can from the
data and leaves the rest empty; it raises `LookupError` when it can answer nothing.

No rule of any language is written here. No data set is in the distribution.

## Experts

All four take the data, the instruction and the asks, and give one answer per ask.

| Expert | What it finds |
|---|---|
| `linguist/number-system` | The values of a language's numeral morphs, then numerals read and numbers written out |
| `linguist/form-of` | One form of a word from another, by the changes the data's rows show |
| `linguist/words-to-gaps` | Listed words put into the gaps of a table of related languages |
| `linguist/lists-paired` | A list of phrases and a list of their translations out of order, paired |

## Forms taught between agents

`anchors.Speaker` learns one form of a word from another part by part, on the core's `nca.learning.exchange`
(theory chapter 82), so that speakers can teach each other. A form is taken apart at five anchors of the word: its
beginning, its first sound, its last two sounds and its last vowel. At each, the sound may stay, go or become
another, and sounds may be put in after it. A sound put in is written in every way that fits (itself, or a copy of
a sound of the word: the last or first vowel, the n-th sound, a sound at a set distance), and the ways used are
the fewest that cover the pairs met, so an ending that repeats the word's last vowel is one thing to learn and
not one for each vowel. What is put at an anchor is told whole by one tree of questions or sound by sound by a
tree for each, whichever is shorter to write down.

Two speakers that each met part of a language pass parts with `nca.learning.exchange.exchange(
[first.mind, second.mind])`: a part is taken only if it is right on every pair the receiver holds, and a refused
part goes back with the pairs it failed on. `anchors.unmet` names the words worth asking of the world: those with
most read of them that no speaker has met, one place of the word at a time.

On made-up languages (an ending, a prefix, two endings stacked, a vowel copied; 24 languages a kind) a speaker
taught by its own mistakes needs 5 to 7 pairs, and two speakers that each met one side of a language form the
joinings neither met after sending each other about five pairs where pooling sends 48. On real paradigms it does
not pass `Edges`, `Forms` and `Parts` (within three points of them on eleven languages), so `forms.solve` does
not use it. Needs a core that has `nca.learning.exchange`.

## Forms by endings, on the core's proposing learner

`endings.Endings` learns one form of a word from another with no list of vowels, sound classes or tree of
questions, on the core's `nca.learning.exchange.Proposed` (theory 82.9 to 82.12). A way is "take this ending off,
put that one on", read from a pair where its two words part, with up to three letters before that kept. A word's
places are its own last three letters, last two and last one; belief in a way is drawn down that chain, so the
pairs decide how much of a word's end a change goes by. Two learners teach each other with `hand` and `take`: the
endings seen to change and a table of numbers, none of the pairs. A change inside a word or at its beginning is
not made, and `forms.solve` does not use this learner.

Measured on UniMorph from 24 pairs of a cell (three cells a language, 100 other words; 29 November 2026; no
UniMorph file is in this package): on the eleven languages it was developed on 79.5% where the model `forms`
chooses has 72.6%. Scored once on 26 further languages that mark forms at the end, in three sets: 66.0% against
69.2% (four languages), 61.8% against 64.8% (thirteen), 64.6% against 58.2% (nine); together 63.5% against 63.0%
over 6,687 forms. On eight languages that mark forms at a word's beginning or inside (Arabic, Maltese, Navajo,
Swahili, Tagalog, Cebuano, Ganda, Shona) it forms nothing right where `forms` has 17 to 86%. Two learners taught twelve pairs each and then each other: 72.3 and 73.8% alone, 79.6 and
79.5% after, 79.5% for one learner taught all 24.

## Number systems

`numerals.System` takes numerals with their values, equations of numerals (`a + b = c`, `a × b = c`, no value
given), or numerals whose values are listed out of order. A numeral is a row of morphs; each is a number, an
adder (a bound ending that adds its number) or a link. A link closes a group and groups are summed; inside a
group a number after a smaller one multiplies it, or, as a second grammar, every number multiplies. The values
are found by search so that everything given comes out true: small values first, then the values of one base at
a time (1 to the base and its powers), then a wide range. A fused word is cut where another word of the data is
its beginning or end. A number is written out by the given numeral whose shape fits it: its digit morphs become
slots, the rest stays, and trailing parts may fall away. The search is bounded to twelve seconds.

Not handled: numerals fused with no word of the data to cut at, several shapes of one number, subtraction.

## Forms of words

A form is a cell of up to three words. `forms.columns` finds the pairs of columns that hold forms of one word (most rows share a stretch of letters, or
are alike by sound class, as related languages are). Three models learn the way from one column to the other.
`Edges` reads a change at each end of the word; `Forms` decides what each sound becomes from the three sounds on
each side, which a change inside a word needs. `Parts` is `Edges` with what is put at the word's end taken apart,
a tree for each place of it: where an ending's consonant goes by one thing and its vowel by another, each is
learned from the rows that show its values, and an ending no row shows whole can be made. It is used only where
its trees together ask no more questions than the one tree of whole endings, so endings with nothing in common
are learned as before. Each model chooses by a tree of questions about the word: the classes of the neighbouring
sounds, and for `Parts` of the word's last vowel and last consonant wherever they stand, the word's syllables and
what it holds, sounds farther in, and single sounds by name last. A tree either takes the question that settles
most, or the best among the nearest kind that tells anything. A pair of columns takes the model and the kind of
tree that predicts its own rows best when each row is left out in turn.

A gap is filled from the other cells of its row. An ask that names a word is carried from the first column of
forms to the column the instruction names; an ask that names a column, under an instruction that names a word of
another, is carried to that column.

Sound classes come from `nca-phonetics` where it is installed (`pip install nca-linguist[classes]`); without it
a sound is only a vowel or a consonant, and the rules are coarser.

## Related words

`matching.solve` takes the words an instruction lists and gives each gap of a table one of them, so that the sum
is greatest of the likeness to the words of its row (sounds compared by the classes they share under the best
alignment) and the share of its letter pairs that at least two words of its column have. On the one problem of
this kind it was measured on it is little better than chance.

## Lists paired

`pairing.lists` finds a numbered and a lettered list, side by side in one row or one after the other, where each
label runs on from the one before. `pairing.solve` pairs them: two phrases that share much (letter runs, each
weighted by how rare it is) should have translations that share much (words, weighted alike), and the pairing
with the greatest sum over pairs of phrases of the two likenesses is searched by annealing with a fixed number of
steps and a fixed seed. Small lists with some pairs given come out mostly right; lists of fifteen to twenty
entries are often little better than chance.

## Measured

On 117 published olympiad problems kept for development (UKLO problems from LingOly, IOL problems from Linguini;
neither is in this package), scored by exact match with the official answers as the mean share of asks right
per problem: phonology 16.0, sound change 10.3, meaning systems 18.8, morphology 8.9, syntax 3.4, with these
experts answering before a research translator that is not part of the package. Sentences to translate are
mostly beyond it.

## Tests

```
python -m pytest -q tests
```
