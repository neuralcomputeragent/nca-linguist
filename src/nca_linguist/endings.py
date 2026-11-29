"""One form of a word from another by endings taken off and put on, on the core's proposing learner (core §82.9–82.12).

A way is "take this ending off, put that one on", read from a pair at the place where its two words part, with up
to three letters before that place kept as part of the ending. For a new word the ways proposed are those whose
ending the word has; a way whose ending is longer was borne out by more letters of the word. A word's places are
its own last three letters, its last two and its last one, and belief in a way is drawn down that chain, so the
pairs decide how much of a word's ending a change goes by. There is no list of vowels, sound classes or tree of
questions, and a change inside a word or at its beginning is not made.

``Endings`` is one agent's learner. Two that met different words teach each other with ``hand`` and ``take``: the
endings seen to change and a table of numbers, none of the pairs. This needs a core whose
``nca.learning.exchange.Proposed`` takes ``chance`` and ``wider``.
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping

from nca.learning.exchange import Proposed

Way = tuple[str, str]
#: Letters before the parting kept in a way, letters of a word that make its narrowest place, and the chance that
#: a way not meant fits one more letter of a word.
KEPT, DEEP, CHANCE = 3, 3, 0.25


def ways(lemma: str, form: str) -> set[Way]:
    """The endings a pair shows changing: from where the two words part, and with one to ``KEPT`` letters before it."""
    parted = next((at for at, (a, b) in enumerate(zip(lemma, form, strict=False)) if a != b), min(len(lemma), len(form)))
    return {(lemma[parted - kept:], form[parted - kept:]) for kept in range(KEPT + 1) if 0 < parted >= kept}


def _wider(place: str) -> list[str]:
    return [place[-deep:] for deep in range(len(place) - 1, 0, -1)]


class Endings:
    """One learner of one form."""

    def __init__(self, pairs: list[tuple[str, str]] = ()) -> None:
        self.ways: set[Way] = set()
        self.learner: Proposed[str] = Proposed(self._propose, lambda way: 0.5, chance=CHANCE, wider=_wider)
        self.learn(pairs)

    def _propose(self, place: Hashable, word: str) -> list[tuple[Way, str, int]]:
        return [((off, on), word[:len(word) - len(off)] + on, len(off)) for off, on in sorted(self.ways) if word.endswith(off)]

    def learn(self, pairs: list[tuple[str, str]]) -> None:
        """Take pairs of a word and its form."""
        for lemma, form in pairs:
            self.ways |= ways(lemma, form)
        self.learner.learn([(lemma[-DEEP:], lemma, form) for lemma, form in pairs])

    def made(self, word: str) -> str | None:
        """The form of a word, or ``None`` where no ending met fits it."""
        return self.learner.writes(word[-DEEP:], word)

    def hand(self) -> tuple[set[Way], Mapping[Hashable, float], Mapping[tuple[Hashable, Hashable], float]]:
        """What this learner gives a peer: the endings it has seen change, and its table of belief."""
        return (set(self.ways), *self.learner.table())

    def take(self, given: tuple[set[Way], Mapping[Hashable, float], Mapping[tuple[Hashable, Hashable], float]]) -> tuple[Hashable, ...]:
        """Take a peer's endings and its table, place by place; gives the places left out because a pair held
        here that was formed right would then be formed wrong."""
        seen_ways, seen, credit = given
        self.ways |= seen_ways
        return self.learner.take(seen, credit)
