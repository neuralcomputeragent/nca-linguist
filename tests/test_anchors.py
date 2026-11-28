"""A form learned part by part on made-up languages, alone and by two speakers that each met part of one."""
from __future__ import annotations

import itertools

import pytest

pytest.importorskip("nca.learning.exchange")

from nca.learning.exchange import exchange  # noqa: E402

from nca_linguist.anchors import Speaker, unmet  # noqa: E402

VOWELS = "aeiou"
STEMS = ["".join(parts) for parts in itertools.product(("", "t", "m"), "aiu", ("k", "s", "n"), "aeo", ("", "p", "l"))]


def plural(word: str) -> str:
    """After a vowel ``n`` and after a consonant ``t``; then ``i`` where the word begins with a consonant, else ``u``."""
    return word + ("n" if word[-1] in VOWELS else "t") + ("u" if word[0] in VOWELS else "i")


def echo(word: str) -> str:
    """After a vowel ``n`` and after a consonant ``t``; then the word's last vowel again."""
    return word + ("n" if word[-1] in VOWELS else "t") + [sound for sound in word if sound in VOWELS][-1]


def taught(language: object, words: list[str]) -> Speaker:
    """A speaker given, one at a time, the first word it gets wrong."""
    speaker = Speaker()
    for _ in range(20):
        wrong = next((word for word in words if speaker.says(word) != language(word)), None)
        if wrong is None:
            break
        speaker.learn([(wrong, language(wrong))])
    return speaker


def test_an_ending_whose_sounds_go_by_different_things_is_learned_from_a_few_pairs() -> None:
    speaker = taught(plural, STEMS[::2])
    assert len(speaker.mind.cases) <= 6
    assert all(speaker.says(word) == plural(word) for word in STEMS)


def test_a_sound_that_copies_the_last_vowel_is_one_thing_to_learn_not_one_for_each_vowel() -> None:
    speaker = taught(echo, STEMS[::2])
    assert len(speaker.mind.cases) <= 5
    assert all(speaker.says(word) == echo(word) for word in STEMS)


def test_two_speakers_that_each_met_one_side_form_what_neither_met_after_an_exchange() -> None:
    first = Speaker([(word, plural(word)) for word in STEMS if word[0] not in VOWELS][::4])
    second = Speaker([(word, plural(word)) for word in STEMS if word[-1] not in VOWELS][::4])
    neither = [word for word in STEMS if word[0] in VOWELS and word[-1] in VOWELS]
    assert sum(first.says(word) == plural(word) for word in neither) == 0
    assert sum(second.says(word) == plural(word) for word in neither) == 0
    _, sent = exchange([first.mind, second.mind])
    assert all(first.says(word) == plural(word) and second.says(word) == plural(word) for word in neither)
    assert sent < (len(first.mind.cases) + len(second.mind.cases)) / 4


def test_the_words_worth_asking_are_new_in_one_place_at_a_time() -> None:
    speaker = Speaker([(word, plural(word)) for word in ("tikap", "mukel", "tasop")])
    asked = unmet([speaker], ["ikapo", "ikap", "tikapo", "mukel"], 1)
    assert asked in (["ikap"], ["tikapo"])
    assert unmet([speaker], ["mukel", "tasop"], 3) == []
