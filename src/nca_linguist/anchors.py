"""One form of a word from another, learned part by part so that agents can teach it to each other (core §82).

A form is taken apart at five anchors of the word: its beginning, its first sound, its last two sounds and its
last vowel. At each, the sound itself may stay, go or become another, and sounds may be put in after it; a sound
put in is written in every way that fits, as itself or as a copy of a sound of the word, and the ways used are
the fewest that cover the pairs met. What is put at an anchor is told whole by one tree of questions about the
word, or sound by sound by a tree for each, whichever is shorter to write down.

``Speaker`` is one agent's learner. Its ``mind`` is the core's ``ByParts``: speakers that each met part of a
language pass their parts to each other with ``nca.learning.exchange.exchange``, and ``unmet`` names the words
worth asking of the world. This needs a core that has ``nca.learning.exchange``.
"""
from __future__ import annotations

import collections
import difflib
import math
from collections.abc import Hashable, Mapping, Sequence

from nca.learning.exchange import ByParts, least_met

from .forms import symbols, terms

Word = tuple[str, ...]
START = "#"
ANCHORS = ("S0", "S1", "E2", "E1")
SAME, GONE, PAD = ("same",), ("gone",), ("pad",)


def vowels(word: Word) -> list[int]:
    return [at for at, sound in enumerate(word) if "vowel" in terms(sound)]


def places(word: Word) -> dict[str, int]:
    """Where each anchor stands in the word with its beginning put before it."""
    n = len(word)
    out = {"S0": 0, "S1": 1, "E1": n, "E2": n - 1}
    held = vowels(word)
    if held:
        out["V"] = held[-1] + 1
    return out


def read(word: Word) -> frozenset[tuple]:
    """What a rule may ask of a word."""
    out: set[tuple] = set()
    for name, order in (("e", list(reversed(word))[:3]), ("s", list(word[:3]))):
        for d, sound in enumerate(order, 1):
            out.add((name, d, 1, sound))
            out |= {(name, d, 0, term) for term in terms(sound)}
    held = vowels(word)
    for name, at in (("V", held[-1:]), ("F", held[:1])):
        for one in at:
            out.add((name, 0, 1, word[one]))
            out |= {(name, 0, 0, term) for term in terms(word[one])}
    consonants = [s for s in word if "vowel" not in terms(s)]
    if consonants:
        out |= {("K", 0, 0, term) for term in terms(consonants[-1])}
    out.add(("n", 0, 0, len(held)))
    return frozenset(out)


def rank(feature: tuple) -> tuple:
    """Which question is asked first when two settle as much: of the sounds at the word's edges before its last
    and first vowel wherever they stand, of broad classes before narrow, of classes before single sounds."""
    name, d, named, what = feature
    level = 5 if named else (0 if name in "es" else 1) if d <= 1 else 2 if name == "n" else 1 + d
    return (level, what not in ("vowel", "consonant"), name, d, str(what))


def spread(labels: list) -> float:
    counts = collections.Counter(labels)
    return sum(count * math.log(len(labels) / count) for count in counts.values())


def tree(cases: list[tuple[frozenset, Hashable]]) -> tuple:
    labels = [label for _, label in cases]
    if len(set(labels)) == 1:
        return ("leaf", labels[0])
    best, value = None, 1e-9
    for feature in sorted({f for found, _ in cases for f in found}, key=rank):
        yes = [label for found, label in cases if feature in found]
        no = [label for found, label in cases if feature not in found]
        if yes and no:
            gain = spread(labels) - spread(yes) - spread(no)
            if gain > value + 1e-9:
                best, value = feature, gain
    if best is None:
        return ("leaf", collections.Counter(labels).most_common(1)[0][0])
    return ("ask", best, tree([c for c in cases if best in c[0]]), tree([c for c in cases if best not in c[0]]))


def leaves(node: tuple) -> list[Hashable]:
    return [node[1]] if node[0] == "leaf" else leaves(node[2]) + leaves(node[3])


class Rule:
    """A tree over what is read of a word. A case may hold several ways of writing its value; the ways used are the
    fewest that cover the cases, the most common first."""

    def __init__(self, cases: list[tuple[Word, Hashable]]) -> None:
        left = [(at, word, value if isinstance(value, frozenset) else frozenset([value])) for at, (word, value) in enumerate(cases)]
        self.given: dict[int, Hashable] = {}
        while left:
            counts = collections.Counter(way for _, _, ways in left for way in ways)
            way = max(counts, key=lambda w: (counts[w], isinstance(w, tuple) and w[0] == "lit", repr(w)))
            self.given |= {at: way for at, _, ways in left if way in ways}
            left = [one for one in left if way not in one[2]]
        self.tree = tree([(read(word), self.given[at]) for at, (word, _) in enumerate(cases)])
        self.asked = self._count(self.tree)

    def _count(self, node: tuple) -> int:
        return 0 if node[0] == "leaf" else 1 + self._count(node[2]) + self._count(node[3])

    def __call__(self, word: Word) -> Hashable:
        node, found = self.tree, read(word)
        while node[0] == "ask":
            node = node[2] if node[1] in found else node[3]
        return node[1]


def ways(whole: Word, at: int, sound: str) -> frozenset:
    """Every way of writing a sound made beside place ``at``: itself, or a copy of a sound of the word."""
    out: set[tuple] = {("lit", sound)}
    for d in range(-2, 4):
        if 1 <= at + d < len(whole) and whole[at + d] == sound:
            out.add(("rel", d))
    held = vowels(whole[1:])
    if held and whole[held[-1] + 1] == sound:
        out.add(("V",))
    if held and whole[held[0] + 1] == sound:
        out.add(("F",))
    for k in range(1, min(4, len(whole))):
        if whole[k] == sound:
            out.add(("abs", k))
    return frozenset(out)


def chunks(word: Word, form: Word) -> list[tuple[Hashable, list[str]]]:
    """What each sound of the word, and its beginning, became (itself, nothing or another sound) and the sounds put
    in after it."""
    whole, made = (START, *word), (START, *form)
    out: list[list] = [[SAME, []] for _ in whole]
    for kind, i1, i2, j1, j2 in difflib.SequenceMatcher(None, whole, made, autojunk=False).get_opcodes():
        if kind == "insert":
            out[i1 - 1][1] += made[j1:j2]
        elif kind == "delete":
            for i in range(i1, i2):
                out[i][0] = GONE
        elif kind == "replace":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                out[i][0] = ("lit", made[j])
            for i in range(i1 + (j2 - j1), i2):
                out[i][0] = GONE
            if j2 - j1 > i2 - i1:
                out[i2 - 1][1] += made[j1 + (i2 - i1):j2]
    return [(self_, list(added)) for self_, added in out]


def apart(word: Word, form: str) -> Mapping[Hashable, Hashable] | None:
    """What became of each anchor: the sound itself, and the sounds put in after it, each in every way it may be
    written."""
    if len(word) < 3:
        return None
    whole, parts, at = (START, *word), chunks(word, symbols(form)), places(word)
    anchored = set(at.values())
    if any((self_ != SAME or added) and place not in anchored for place, (self_, added) in enumerate(parts)):
        return None
    return {name: (parts[place][0], tuple(ways(whole, place, sound) for sound in parts[place][1]) if name != "V" else ())
            for name, place in at.items()}


def together(word: Word, parts: Mapping[Hashable, Hashable]) -> str | None:
    whole, at = (START, *word), places(word)
    selves: dict[int, Hashable] = {}
    added: dict[int, list[str]] = {}
    for name, place in at.items():
        said, codes = parts.get(name, (SAME, ()))
        if said != SAME:
            selves[place] = said
        sounds = [written(whole, place, min(way, key=repr) if isinstance(way, frozenset) else way) for way in codes] if name != "V" else []
        if None in sounds:
            return None
        if sounds:
            added[place] = sounds
    out: list[str] = []
    for place, sound in enumerate(whole):
        said = selves.get(place, SAME)
        if place and said != GONE:
            out.append(sound if said == SAME else said[1])
        out += added.get(place, [])
    return "".join(out)


def written(whole: Word, at: int, way: Hashable) -> str | None:
    held = vowels(whole[1:])
    if way[0] == "lit":
        return way[1]
    if way[0] == "rel":
        return whole[at + way[1]] if 1 <= at + way[1] < len(whole) else None
    if way[0] == "abs":
        return whole[way[1]] if way[1] < len(whole) else None
    if way[0] in ("V", "F"):
        return whole[(held[-1] if way[0] == "V" else held[0]) + 1] if held else None
    return None


def right(said: Hashable, holds: Hashable) -> bool:
    """Whether what a rule gives for an anchor is one of the ways the case may be written."""
    return said == holds or (isinstance(said, tuple) and len(said) == 2 and said[0] == holds[0] and len(said[1]) == len(holds[1])
                             and all(way in ways_ for way, ways_ in zip(said[1], holds[1])))


class Anchor:
    """The rule of one anchor: what is put there told whole by one tree, or sound by sound by a tree for each,
    whichever is shorter to write down, its questions and what its leaves hold counted together."""

    def __init__(self, cases: list[tuple[Word, Hashable]]) -> None:
        longest = max(len(holds[1]) for _, holds in cases)
        self.self_ = Rule([(word, holds[0]) for word, holds in cases])
        self.count = Rule([(word, len(holds[1])) for word, holds in cases])
        self.each = [Rule([(word, holds[1][k] if k < len(holds[1]) else PAD) for word, holds in cases]) for k in range(longest)]
        labels = [(self.self_.given[at], tuple(self.each[k].given[at] for k in range(len(holds[1])))) for at, (_, holds) in enumerate(cases)]
        self.whole = Rule(list(zip([word for word, _ in cases], labels)))
        apart_ = sum(rule.asked + len(leaves(rule.tree)) for rule in (self.self_, self.count, *self.each))
        whole = self.whole.asked + sum(1 + len(leaf[1]) for leaf in leaves(self.whole.tree))
        self.by_parts = apart_ <= whole
        self.asked = self.self_.asked + self.count.asked + sum(rule.asked for rule in self.each) if self.by_parts else self.whole.asked

    def __call__(self, word: Word) -> Hashable:
        if not self.by_parts:
            return self.whole(word)
        return (self.self_(word), tuple(rule(word) for rule in self.each[:self.count(word)]))


class Table:
    """The rule of whole answers: each word met gives its form, and no other word gives any."""

    def __init__(self, cases: list[tuple[Word, Hashable]]) -> None:
        self.rows = dict(cases)
        self.asked = len(self.rows)

    def __call__(self, word: Word) -> Hashable:
        return self.rows.get(word)


def fit(place: Hashable, cases: list[tuple[Word, Hashable]]) -> Anchor | Table:
    return Table(cases) if cases and isinstance(cases[0][1], str) else Anchor(cases)


class Speaker:
    """One agent's learner of a form: ``learn`` pairs of a word and its form, ``says`` the form of a word."""

    def __init__(self, pairs: Sequence[tuple[str, str]] = ()) -> None:
        self.mind: ByParts = ByParts(fit, lambda rule: rule.asked, apart, together, right=right)
        self.learn(pairs)

    def learn(self, pairs: Sequence[tuple[str, str]]) -> None:
        self.mind.learn([(symbols(one), "".join(symbols(two))) for one, two in pairs])

    def says(self, word: str) -> str | None:
        a = symbols(word)
        known = dict(self.mind.cases).get(a)
        made = known if known is not None else self.mind.says(a) if self.mind.cases else None
        return made or None


def classes(word: Word) -> list[tuple]:
    """What is read of a word by class at its edges and of its vowels: what a word may be new in."""
    return [feature for feature in read(word) if not feature[2] and feature[1] <= 1]


def unmet(speakers: Sequence[Speaker], pool: Sequence[str], count: int) -> list[str]:
    """Up to ``count`` words of a pool to ask of the world: those with most read of them that no speaker has met,
    one place of the word at a time, so that what the answer changes can be laid to that place."""
    met = [word for speaker in speakers for word, _ in speaker.mind.cases]
    asked = least_met([symbols(word) for word in pool], met, classes, count, where=lambda reading: reading[:2])
    return ["".join(word) for word in asked]
