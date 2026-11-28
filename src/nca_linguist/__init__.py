"""Rules found in a small data set of a language never met, as experts for the Elisa agent.

A problem is given as a linguistics olympiad sets it: some text with rows of cells (tabs, upright bars or runs of
spaces between them), gaps written ``(a)`` or ``__(3)__``, an instruction, and the things asked. Four experts
answer what they can and leave the rest:

``linguist/number-system``  the values of a language's numeral morphs, found by search so that every numeral or
equation given comes out true; then numerals read and numbers written out (``numerals``).
``linguist/form-of``  one form of a word from another, by rules learned from the rows that hold both (``forms``).
``linguist/words-to-gaps``  listed words put into a table of related languages by likeness of sound (``matching``).
``linguist/lists-paired``  phrases and their translations given out of order, paired (``pairing``).

No language's rules are written here, and no data set is in the distribution.
"""
from __future__ import annotations

from nca.abi import Contract, Manifest, seq_type
from nca.objects import Composite, Constructor, Primitive, Ref, Store

from . import forms, matching, numerals, pairing

DATA = Constructor("linguist.data", "1", 0, "A problem's data as text: rows of cells, with gaps named in brackets.")
QUESTION = Constructor("linguist.question", "1", 0, "The instruction a group of asks stands under, as text.")
ASK = Constructor("linguist.ask", "1", 0, "One thing asked: the name of a gap, a word, a numeral or a number.")
ANSWER = Constructor("linguist.answer", "1", 0, "An answer as text; empty where none was found.")
CONTRACT = Contract((DATA.type(), QUESTION.type(), seq_type(ASK.type())), seq_type(ANSWER.type()))
NUMBER_SYSTEM = Manifest("linguist/number-system", "1", CONTRACT)
FORM_OF = Manifest("linguist/form-of", "1", CONTRACT)
WORDS_TO_GAPS = Manifest("linguist/words-to-gaps", "1", CONTRACT)
LISTS_PAIRED = Manifest("linguist/lists-paired", "1", CONTRACT)


def _answered(found: list[str | None]) -> tuple[str, ...]:
    if all(answer is None for answer in found):
        raise LookupError("nothing asked here could be answered from the data")
    return tuple(answer or "" for answer in found)


class NumberSystem:
    """Numerals read and numbers written out, from numerals with their values or equations of numerals."""

    manifest = NUMBER_SYSTEM

    def invoke(self, data: str, question: str, asks: tuple[str, ...]) -> tuple[str, ...]:
        return _answered(numerals.solve(data, question, list(asks)))


class FormOf:
    """A form of a word from another form of it, by the changes the data's own rows show."""

    manifest = FORM_OF

    def invoke(self, data: str, question: str, asks: tuple[str, ...]) -> tuple[str, ...]:
        return _answered(forms.solve(data, question, list(asks)))


class WordsToGaps:
    """The words a question lists, each put into the gap of a table whose row and column it is most like."""

    manifest = WORDS_TO_GAPS

    def invoke(self, data: str, question: str, asks: tuple[str, ...]) -> tuple[str, ...]:
        return _answered(matching.solve(data, question, list(asks)))


class ListsPaired:
    """A numbered and a lettered list, one of phrases and one of their translations out of order, paired."""

    manifest = LISTS_PAIRED

    def invoke(self, data: str, question: str, asks: tuple[str, ...]) -> tuple[str, ...]:
        return _answered(pairing.solve(data, question, list(asks)))


def contribute(store: Store) -> Ref:
    items = (DATA, QUESTION, ASK, ANSWER, *(Primitive(kind.manifest, f"{__name__}:{kind.__name__}", {}) for kind in (NumberSystem, FormOf, WordsToGaps, ListsPaired)))
    return store.put(Composite("linguist", "1", tuple(store.put(item) for item in items)))
