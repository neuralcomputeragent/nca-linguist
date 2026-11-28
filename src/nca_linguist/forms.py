"""One form of a word from another, learned from the rows of a table that hold both.

Three models of a change are kept. ``Edges`` reads a change at each end of the word and chooses it by a tree of
questions about the word. ``Parts`` is ``Edges`` with what is put at the word's end taken apart, a tree for each
place of it, so that an ending whose sounds are decided by different things is learned from fewer rows and may be
one that no row shows whole. ``Forms`` decides what each sound becomes from the three sounds on each side, which a
change inside a word needs. A tree asks first about the classes of the neighbouring sounds, and for ``Parts`` of
the word's last vowel and last consonant wherever they stand, then about the word's syllables and what it holds,
then about sounds farther in, and about single sounds by name last. A pair of columns takes the model that
predicts its own rows better when each row is left out in turn.
"""
from __future__ import annotations

import collections
import difflib
import functools
import math
import re
import unicodedata

from .tables import gap, rows

try:  # the sound classes of the phonetics package where it is installed; without it a sound is a vowel or a consonant
    from nca_phonetics import alphabet as _alphabet
except ImportError:
    _alphabet = None

Symbols = tuple[str, ...]
WINDOW = 2
VOWEL, CONSONANT = 20, 21
"""The places of a question about the word's last vowel and about its last consonant, wherever they stand."""


def symbols(word: str) -> Symbols:
    out: list[str] = []
    for char in unicodedata.normalize("NFC", word.strip().lower()):
        if out and (unicodedata.combining(char) or char in "ːʰʲʷ"):
            out[-1] += char
        else:
            out.append(char)
    return tuple(out)


@functools.lru_cache(maxsize=4096)
def terms(sound: str) -> frozenset[str]:
    """What is said of a sound: the alphabet's terms where it knows the sound, and vowel or consonant."""
    said: set[str] = set()
    if _alphabet is not None:
        try:
            said = set(_alphabet.described(sound))
            said |= set(_alphabet.broader(frozenset(said)))
        except Exception:  # noqa: BLE001 - a letter the alphabet does not hold is only itself
            said = set()
    base = unicodedata.normalize("NFD", sound)[:1]
    said.add("vowel" if base in "aeiouyæøœɑɒɔəɛɜɪʊʌɨʉɯɵ" else "consonant")
    return frozenset(said)


def _shared(a: Symbols, b: Symbols) -> tuple[int, int, int]:
    """Where the longest stretch two words share begins in each, and its length."""
    best = (0, 0, 0)
    for i in range(len(a)):
        for j in range(len(b)):
            n = 0
            while i + n < len(a) and j + n < len(b) and a[i + n] == b[j + n]:
                n += 1
            if n > best[2]:
                best = (i, j, n)
    return best


START, END = "#", "$"


def outcomes(read: Symbols, made: Symbols) -> list[tuple]:
    """What each sound of a word, and its beginning, became in the other form: itself, nothing, other sounds, or
    itself with sounds put in after it. A sound made that is the sound read is written as a copy, and one that is
    the sound before or after it as a copy of that."""
    whole = (START, *read)
    chunks: list[list[str]] = [[] for _ in whole]
    for kind, i1, i2, j1, j2 in difflib.SequenceMatcher(None, whole, (START, *made), autojunk=False).get_opcodes():
        if kind == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                chunks[i].append(made[j - 1] if j else START)
        elif kind == "insert":
            chunks[i1 - 1] += [made[j - 1] for j in range(j1, j2)]
        elif kind == "replace":
            if i2 - i1 == j2 - j1:
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    chunks[i].append(made[j - 1])
            else:
                chunks[i1] += [made[j - 1] for j in range(j1, j2)]
    out = []
    for at, chunk in enumerate(chunks):
        before = whole[at - 1] if at else None
        after = whole[at + 1] if at + 1 < len(whole) else None
        out.append(tuple("C" if sound == whole[at] else "P" if sound == before else "N" if sound == after else sound for sound in chunk))
    return out


def around(read: Symbols, at: int, whole_word: frozenset[tuple]) -> frozenset[tuple]:
    """What may decide a sound's outcome: itself and the three sounds on each side by class and by name, the word's
    edges among them, and what the word holds as a whole."""
    whole = (START, *read, END)
    out: set[tuple] = set(whole_word)
    for step in range(-3, 4):
        place = at + step
        if 0 <= place < len(whole):
            sound = whole[place]
            out.add((step, 1, sound))
            if sound not in (START, END):
                out |= {(step, 0, term) for term in terms(sound)}
    return frozenset(out)


def whole_of(read: Symbols) -> frozenset[tuple]:
    out = {(8, 0, term) for sound in read for term in terms(sound)}
    out.add((9, 0, sum("vowel" in terms(sound) and (not at or "vowel" not in terms(read[at - 1])) for at, sound in enumerate(read))))
    return frozenset(out)


@functools.lru_cache(maxsize=65536)
def likeness(one: str, two: str) -> float:
    """How alike two words sound: the best alignment of their sounds, each pair counted by the classes it shares."""
    a, b = symbols(one), symbols(two)
    if not a or not b:
        return 0.0
    best = [[0.0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            same = 1.0 if a[i - 1] == b[j - 1] else len(terms(a[i - 1]) & terms(b[j - 1])) / len(terms(a[i - 1]) | terms(b[j - 1])) - 0.2
            best[i][j] = max(best[i - 1][j - 1] + same, best[i - 1][j] - 0.1, best[i][j - 1] - 0.1)
    return best[-1][-1] / max(len(a), len(b))


def _order(feature: tuple) -> tuple:
    """Which question is asked first when two settle as much: the classes of the neighbouring sounds and of the
    word's last vowel and last consonant, then the word's syllables and what it holds, then sounds farther in, then
    single sounds by name."""
    place, kind, what = feature
    rank = (5 if what not in (START, END) else 0) if kind else 0 if abs(place) < 2 or place >= VOWEL else 1 if place == 9 else 2 if place == 8 else 3
    place = 2 * abs(place) + (place < 0) if place < 8 else place
    return (rank, place, kind, str(what))


def _spread(labels: list) -> float:
    counts = collections.Counter(labels)
    return sum(count * math.log(len(labels) / count) for count in counts.values())


def tree(cases: list[tuple[frozenset[tuple], object]], near_first: bool = False) -> object:
    """A tree of questions that tells the cases' labels apart: the question that settles most, nearest the edge first."""
    labels = [label for _, label in cases]
    if len(set(labels)) == 1:
        return ("leaf", labels[0])
    best, value, level = None, 1e-9, None
    for feature in sorted({feature for found, _ in cases for feature in found}, key=_order):
        if near_first and best is not None and _order(feature)[0] != level:
            break  # a nearer kind of question told something: none farther is asked here
        yes = [label for found, label in cases if feature in found]
        no = [label for found, label in cases if feature not in found]
        if yes and no:
            gain = _spread(labels) - _spread(yes) - _spread(no)
            if gain > value + 1e-9:
                best, value, level = feature, gain, _order(feature)[0]
    if best is None:
        return ("leaf", collections.Counter(labels).most_common(1)[0][0])
    return ("ask", best, tree([case for case in cases if best in case[0]], near_first), tree([case for case in cases if best not in case[0]], near_first))


def told(node: object, found: frozenset[tuple]) -> object:
    while node[0] == "ask":
        node = node[2] if node[1] in found else node[3]
    return node[1]


class Forms:
    """The way from one column of forms to another: what each sound becomes, decided by its surroundings."""

    def __init__(self, pairs: list[tuple[str, str]], near_first: bool = False) -> None:
        self.known = {}
        self.pairs = pairs
        self.near_first = near_first
        self._trust: float | None = None
        cases = []
        for one, two in pairs:
            a, b = symbols(one), symbols(two)
            self.known[a] = b
            if 2 * _shared(a, b)[2] < min(len(a), len(b)) and _near(one, two) < 0.45:
                continue
            held = whole_of(a)
            cases += [(around(a, at, held), outcome) for at, outcome in enumerate(outcomes(a, b))]
        self.count = len(cases)
        self.tree = tree(cases, near_first) if cases else None

    def trust(self) -> float:
        """The share of its own pairs the way gets right when each is learned without."""
        if self._trust is None:
            pairs = self.pairs[:30]
            good = 0
            for at, (one, two) in enumerate(pairs):
                made = type(self)(pairs[:at] + pairs[at + 1:], self.near_first).made(one)
                good += made is not None and made[0] == "".join(symbols(two))
            self._trust = good / max(1, len(pairs))
        return self._trust

    def made(self, word: str) -> tuple[str, tuple] | None:
        a = symbols(word)
        if a in self.known:
            return "".join(self.known[a]), (2, self.count)
        if self.tree is None or not a:
            return None
        whole, held, out = (START, *a, END), whole_of(a), []
        for at in range(len(a) + 1):
            for part in told(self.tree, around(a, at, held)):
                out.append({"C": whole[at], "P": whole[at - 1] if at else "", "N": whole[at + 1]}.get(part, part))
        return "".join(sound for sound in out if sound not in (START, END)), (1, self.count)


WINDOW = 2


def _pattern(read: Symbols, made: Symbols) -> tuple:
    """What was made, in terms of what was read: the place of a sound kept, the place of the sound before where a
    sound is said twice, and otherwise the new sound itself."""
    out: list = []
    for kind, i1, i2, j1, j2 in difflib.SequenceMatcher(None, read, made, autojunk=False).get_opcodes():
        if kind == "equal":
            out += range(i1, i2)
        else:
            for at in range(j1, j2):
                out.append(out[-1] if out and isinstance(out[-1], int) and read[out[-1]] == made[at] else made[at])
    return tuple(out)


def features(word: Symbols, tiers: bool = False) -> frozenset[tuple]:
    """What may decide a change at the end of a word: its last five sounds by class and by name, two neighbours
    alike, and what the word holds as a whole; with ``tiers`` also its last vowel and its last consonant, wherever
    they stand."""
    out: set[tuple] = set(whole_of(word))
    for place, kind in ((VOWEL, "vowel"), (CONSONANT, "consonant")) if tiers else ():
        last = next((sound for sound in reversed(word) if kind in terms(sound)), None)
        if last is not None:
            out.add((place, 1, last))
            out |= {(place, 0, term) for term in terms(last)}
    for back in range(min(5, len(word))):
        sound = word[len(word) - 1 - back]
        out.add((back, 1, sound))
        out |= {(back, 0, term) for term in terms(sound)}
        if back and sound == word[len(word) - back]:
            out.add((back, 2, "same as next"))
    return frozenset(out)


def _made(read: Symbols, pattern: tuple) -> Symbols | None:
    if any(isinstance(part, int) and part >= len(read) for part in pattern):
        return None
    return tuple(read[part] if isinstance(part, int) else part for part in pattern)


class Edges(Forms):
    tiers = False
    """Whether the word's last vowel and last consonant are asked about, wherever they stand."""

    def __init__(self, pairs: list[tuple[str, str]], near_first: bool = False) -> None:
        self.known = {}
        self.pairs = pairs
        self.near_first = near_first
        self._trust: float | None = None
        ends, starts = [], []
        for one, two in pairs:
            a, b = symbols(one), symbols(two)
            self.known[a] = b
            i, j, n = _shared(a, b)
            if 2 * n < min(len(a), len(b)):
                continue
            keep = min(n, WINDOW)
            read, made = a[i + n - keep:], b[j + n - keep:]
            ends.append((features(a, self.tiers), (len(read), _pattern(read, made))))
            read, made = tuple(reversed(a[:i + keep])), tuple(reversed(b[:j + keep]))
            starts.append((features(tuple(reversed(a)), self.tiers), (len(read), _pattern(read, made))))
        self.count = len(ends)
        self.ends = ends
        self.end = tree(ends, near_first) if ends else None
        self.start = tree(starts, near_first) if starts else None

    def _endings(self, found: frozenset[tuple]) -> list[tuple]:
        """The readings of a word's end to be tried in turn: how many sounds are read and what is made of them."""
        return [told(self.end, found)]

    def made(self, word: str) -> tuple[str, tuple] | None:
        a = symbols(word)
        if a in self.known:
            return "".join(self.known[a]), (2, self.count)
        if self.end is None or not a:
            return None
        tails = ((size, _made(a[-size:], pattern)) for size, pattern in self._endings(features(a, self.tiers)) if size <= len(a))
        size, tail = next(((size, tail) for size, tail in tails if tail is not None), (0, None))
        if tail is None:
            return None
        whole = a[:len(a) - size] + tail
        size, pattern = told(self.start, features(tuple(reversed(a)), self.tiers))
        head = _made(tuple(reversed(a[:size])), pattern) if size <= len(whole) and whole[:size] == a[:size] else None
        if head is not None:
            whole = tuple(reversed(head)) + whole[size:]
        return "".join(whole), (1, self.count)


def _asked(node: object) -> int:
    """How many questions a tree asks."""
    return 0 if node[0] == "leaf" else 1 + _asked(node[2]) + _asked(node[3])


class Parts(Edges):
    """``Edges`` with the change at the word's end taken apart: how many sounds are read, how long what is made is,
    and each place of what is made, with a tree of questions for each. Each part is then settled by the rows that
    show its values, not by rows that show every joining of them, and a joining no row shows can be made. The
    parts are used only where their trees together ask no more questions than the one tree of whole endings; where
    endings have nothing in common that tree is the plainer account. A part may go by the word's last vowel or last
    consonant wherever it stands, so those are asked about here."""

    tiers = True

    def __init__(self, pairs: list[tuple[str, str]], near_first: bool = False) -> None:
        super().__init__(pairs, near_first)
        self.parts: list[object] | None = None
        if self.ends:
            longest = max(len(pattern) for _, (_, pattern) in self.ends)
            apart = [[(found, size) for found, (size, _) in self.ends], [(found, len(pattern)) for found, (_, pattern) in self.ends]]
            apart += [[(found, pattern[place] if place < len(pattern) else None) for found, (_, pattern) in self.ends] for place in range(longest)]
            parts = [tree(cases, near_first) for cases in apart]
            if sum(map(_asked, parts)) <= _asked(self.end):
                self.parts = parts

    def _endings(self, found: frozenset[tuple]) -> list[tuple]:
        whole = super()._endings(found)
        if self.parts is None:
            return whole
        size, length = told(self.parts[0], found), told(self.parts[1], found)
        pattern = tuple(told(part, found) for part in self.parts[2:2 + length])
        return whole if None in pattern else [(size, pattern), *whole]


def _form(cell: str) -> str | None:
    """A cell as a form, if it is one: up to three words, no quotes, no digits."""
    cell = cell.strip().strip("[]")
    inner = re.sub(r"(?<=\w)[’'](?=\w)", "", cell)
    return cell if cell and len(cell.split()) <= 3 and not re.search(r"[‘’'\"“”\d(),=?!]", inner) and gap(cell) is None else None


def _alike(a: str, b: str) -> float:
    x, y = symbols(a), symbols(b)
    return _shared(x, y)[2] / max(1, min(len(x), len(y)))


def _near(a: str, b: str) -> float:
    return likeness(a, b)


def columns(context: str) -> tuple[list[list[str]], list[tuple[int, int]]]:
    """The rows of a problem's tables, and the pairs of columns that hold forms of one word."""
    table = [row for row in rows(context) if len(row) >= 2]
    width = max(map(len, table), default=0)
    pairs = []
    for i in range(width):
        for j in range(width):
            both = [(row[i], row[j]) for row in table if len(row) > max(i, j) and _form(row[i]) and _form(row[j])]
            if i != j and len(both) >= 4 and sum(_alike(a, b) >= 0.5 or _near(a, b) >= 0.45 for a, b in both) >= 0.7 * len(both):
                pairs.append((i, j))
    return table, pairs


def _clean(item: str) -> list[str]:
    """What an ask may name as its word: its cells, without labels and without a quoted meaning."""
    out = []
    for part in re.split(r"\\t|\t|\s{2,}|\s(?=[‘'“\"(])", item.strip()):
        part = re.sub(r"^\w+:\s*", "", part.strip())
        part = part.split(" Translation:")[0].strip()
        if _form(part):
            out.append(part)
    return out


def solve(context: str, prompt: str, items: list[str]) -> list[str | None]:
    table, pairs = columns(context)
    if not pairs:
        return [None] * len(items)
    learners = {}
    for i, j in pairs:
        both = [(row[i], row[j]) for row in table if len(row) > max(i, j) and _form(row[i]) and _form(row[j])]
        learners[(i, j)] = max((Edges(both), Forms(both), Edges(both, True), Forms(both, True), Parts(both), Parts(both, True)), key=lambda learner: learner.trust())
    where = {gap(cell): (at, column) for at, row in enumerate(table) for column, cell in enumerate(row) if gap(cell)}
    heads = next((row for row in table if sum(_form(cell) is None or cell.endswith(":") for cell in row) >= 1), [])
    words = set(re.findall(r"\w+", prompt.lower()))
    target = max(range(len(heads)), key=lambda at: len(words & set(re.findall(r"\w+", heads[at].lower()))), default=None) if heads else None
    prose = set(re.findall(r"\w+", " ".join(cell for row in rows(context) if len(row) == 1 for cell in row).lower()))
    out: list[str | None] = []
    for item in items:
        name = gap(item.strip())
        tries = []
        fixed = None
        if name in where:
            at, column = where[name]
            tries = [(learners[(i, j)], table[at][i]) for i, j in pairs if j == column and i < len(table[at]) and _form(table[at][i])]
        elif name is None and not any(item.strip() in row for row in table):
            named = _clean(item)
            if named:
                ways = [(i, j) for i, j in pairs if i < j and (target is None or j == target)] or [(i, j) for i, j in pairs if i < j]
                tries = [(learners[way], named[0]) for way in ways]
        titles = next((row for row in table if item.strip() in row), [])
        if not tries and name is None and titles and len(item.strip()) <= 12:
            heads_, target_column = titles, titles.index(item.strip())  # the ask names a column; the question names a word of another
            said = [word for word in re.findall(r"[^\s‘’'\",.?!]+", prompt) if _form(word) and word not in heads_]
            forms_here = [row[c] for row in table for c in {i for i, _ in pairs} if c < len(row) and _form(row[c])]
            said = [word for word in said if word.lower() not in prose and any(_near(word, other) >= 0.6 for other in forms_here)]
            if said:
                named_columns = [heads_.index(word) for word in re.findall(r"\w+", prompt.split(said[-1])[0]) if word in heads_]
                sources = [c for c in named_columns[-1:] if (c, target_column) in learners] or [i for i, j in pairs if j == target_column]
                tries = [(learners[(c, target_column)], said[-1]) for c in sources[:1]]
                if named_columns[-1:] == [target_column]:
                    tries, fixed = [], said[-1]
        answers = [(made[1][0], learner.trust(), made[0]) for learner, word in tries for made in [learner.made(word)] if made is not None]
        answers = [answer for answer in answers if answer[0] == 2 or answer[1] > 0]
        out.append(fixed if fixed is not None else max(answers)[2] if answers else None)
    return out
