"""Forms by endings taken off and put on, on a made-up language, alone and by two learners that teach each other."""
from __future__ import annotations

import itertools
from random import Random

import pytest

pytest.importorskip("nca.learning.exchange")

from nca_linguist.endings import Endings, ways  # noqa: E402

STEMS = ["".join(parts) for parts in itertools.product(("t", "m", "s"), "aeiou", ("k", "n", "r"), "aeiou", ("", "p", "l"))]
Random(7).shuffle(STEMS)
TAUGHT, TEST = STEMS[:48], STEMS[48:148]


def plural(word: str) -> str:
    """A word in ``a`` loses it for ``ot``; after another vowel ``n``; after a consonant ``er`` or, where the last
    vowel is ``o`` or ``u``, ``ar``."""
    if word[-1] == "a":
        return word[:-1] + "ot"
    if word[-1] in "eiou":
        return word + "n"
    return word + ("ar" if word[-2] in "ou" else "er")


def right(learner: Endings, words: list[str]) -> int:
    return sum(learner.made(word) == plural(word) for word in words)


def test_a_pair_shows_its_change_with_up_to_three_letters_before_it() -> None:
    assert ways("taka", "takot") == {("a", "ot"), ("ka", "kot"), ("aka", "akot"), ("taka", "takot")}
    assert ways("abc", "xbc") == set()


def test_endings_are_learned_from_pairs_and_go_by_the_end_of_the_word() -> None:
    learner = Endings([(word, plural(word)) for word in TAUGHT])
    assert right(learner, TEST) >= 0.9 * len(TEST)
    assert Endings().made("taka") is None


def test_two_learners_that_met_different_words_teach_each_other_without_sending_a_pair() -> None:
    first = Endings([(word, plural(word)) for word in TAUGHT if word[-1] in "aeiou"])
    second = Endings([(word, plural(word)) for word in TAUGHT if word[-1] not in "aeiou"])
    assert right(first, TEST) < 0.8 * len(TEST) and right(second, TEST) < 0.8 * len(TEST)
    ours, theirs = first.hand(), second.hand()
    first.take(theirs)
    second.take(ours)
    assert right(first, TEST) >= 0.9 * len(TEST) and right(second, TEST) >= 0.9 * len(TEST)
