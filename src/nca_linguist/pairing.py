"""Phrases matched to their translations given out of order.

The pairing is chosen under which two phrases that share much (letter runs, each weighted by how rare it is) have
translations that share much (words, weighted alike): the greatest sum over pairs of phrases of the two
likenesses, both centred. It is searched by annealing with a fixed number of steps and a fixed seed, so the answer
does not depend on the machine. Pairs the data already gives count as fixed.
"""
from __future__ import annotations

import functools
import math
import random
import re

from .tables import plain, rows

def tokens(text: str) -> list[str]:
    return re.findall(r"'s\b|[^\s,;!.?()']+(?:'(?!s\b)[^\s,;!.?()']*)*|\?", plain(text))


LINE = re.compile(r"^\(?(\d{1,2}|[A-Za-z])[.)]\s+(\S.*)$")


LABEL = re.compile(r"^\(?(\d{1,2}|[A-Za-z])[.)]?$")
LOOSE = re.compile(r"^\(?(\d{1,2}|[A-Za-z])[.)]?\s+(\S.*)$")


def _next(label: str) -> str:
    return str(int(label) + 1) if label.isdigit() else chr(ord(label) + 1)


def lists(text: str) -> list[list[tuple[str, str]]]:
    """The numbered and the lettered lists of a text, each as labels with their entries: a label runs on from the
    one before it (1, 2, 3 or A, B, C), whether it stands in its own cell or before its entry."""
    found: list[tuple[str, str]] = []
    for row in rows(text):
        at = 0
        while at < len(row):
            label, loose = LABEL.match(row[at]), LOOSE.match(row[at])
            if label and at + 1 < len(row) and row[at + 1] and not LABEL.match(row[at + 1]):
                found.append((label.group(1), row[at + 1]))
                at += 2
            else:
                if loose:
                    found.append((loose.group(1), loose.group(2).strip()))
                at += 1
    out: list[list[tuple[str, str]]] = []
    open_: dict[str, list[tuple[str, str]]] = {}
    for label, entry in found:
        kind = "digit" if label.isdigit() else "upper" if label.isupper() else "lower"
        if kind in open_ and _next(open_[kind][-1][0]) == label:
            open_[kind].append((label, entry))
        elif label in ("1", "A", "a"):
            open_[kind] = [(label, entry)]
            out.append(open_[kind])
    return [one for one in out if len(one) >= 3]


def _pieces(phrase: str) -> set[str]:
    out = set()
    for word in plain(phrase).split():
        out.add(" " + word + " ")
        out |= {word[a:b] for a in range(len(word)) for b in range(a + 2, len(word) + 1)}
    return out


@functools.lru_cache(maxsize=16)
def paired(text: str) -> dict[str, str] | None:
    found = lists(text)
    best = None
    for at, one in enumerate(found):
        for two in found[at + 1:]:
            if len(one) == len(two) and one[0][0].isdigit() != two[0][0].isdigit() and (best is None or len(one) > len(best[0])):
                best = (one, two)
    if best is None:
        return None
    one, two = best
    spoken = [len(tokens(entry)) for _, entry in one], [len(tokens(entry)) for _, entry in two]
    ascii_share = [sum(entry.isascii() for _, entry in side) for side in (one, two)]
    if (sum(spoken[0]), ascii_share[0]) > (sum(spoken[1]), ascii_share[1]):
        one, two = two, one  # ``one`` is the language, ``two`` its translations
    known = [(row[0], row[1]) for row in rows(text) if len(row) == 2 and not LOOSE.match(row[0]) and not LABEL.match(row[0]) and len(row[0]) < 60]
    phrases = [entry for _, entry in one] + [a for a, _ in known]
    meanings = [entry for _, entry in two] + [b for _, b in known]
    n = len(one)

    def likeness(texts: list[list[str]]) -> list[list[float]]:
        """How alike each two of some texts are: the cosine of their features, each weighted by how rare it is, centred."""
        count: dict[str, int] = {}
        for features in texts:
            for feature in set(features):
                count[feature] = count.get(feature, 0) + 1
        vectors = []
        for features in texts:
            vector = {feature: math.log(len(texts) / count[feature]) for feature in set(features) if 1 < count[feature]}
            norm = math.sqrt(sum(value * value for value in vector.values())) or 1.0
            vectors.append({feature: value / norm for feature, value in vector.items()})
        table = [[sum(value * b.get(feature, 0.0) for feature, value in a.items()) if a is not b else 0.0 for b in vectors] for a in vectors]
        mean = sum(map(sum, table)) / max(1, len(table) * (len(table) - 1))
        return [[value - mean if i != j else 0.0 for j, value in enumerate(row)] for i, row in enumerate(table)]

    spoken_like = likeness([sorted(_pieces(phrase)) for phrase in phrases])
    meant_like = likeness([tokens(meaning) for meaning in meanings])
    total = len(phrases)

    def worth(order: list[int]) -> float:
        place = order + list(range(n, total))
        return sum(spoken_like[i][j] * meant_like[place[i]][place[j]] for i in range(total) for j in range(i + 1, total))

    rng = random.Random(0)
    top, value = None, -1e9
    steps = 60000
    for _ in range(3):  # annealing with a fixed number of steps: the answer does not depend on the machine's speed
        order = list(range(n))
        rng.shuffle(order)
        place = order + list(range(n, total))
        now = worth(order)
        best_here, best_order = now, list(order)
        heat = 0.05
        for step in range(steps):
            a, b = rng.randrange(n), rng.randrange(n)
            if a == b:
                continue
            pa, pb = place[a], place[b]
            row_a, row_b, meant_a, meant_b = spoken_like[a], spoken_like[b], meant_like[pa], meant_like[pb]
            change = sum((row_a[k] - row_b[k]) * (meant_b[place[k]] - meant_a[place[k]]) for k in range(total) if k != a and k != b)
            if change > 0 or rng.random() < math.exp(change / (heat * (1 - step / steps) + 1e-6)):
                place[a], place[b] = pb, pa
                now += change
                if now > best_here + 1e-9:
                    best_here, best_order = now, place[:n]
        if best_here > value:
            top, value = list(best_order), best_here
    if top is None:
        return None
    out = {}
    for at, meaning in enumerate(top):
        out[one[at][0]], out[two[meaning][0]] = two[meaning][0], one[at][0]
        out[plain(one[at][1])], out[plain(two[meaning][1])] = two[meaning][0], one[at][0]
    return out


def solve(context: str, prompt: str, items: list[str]) -> list[str | None]:
    found = paired(context + "\n" + prompt)
    if found is None:
        return [None] * len(items)
    out: list[str | None] = []
    for item in items:
        label = LOOSE.match(item.strip() + " .")
        key = re.sub(r"^\(?(\d{1,2}|[A-Z])[.)]?\s+", "", item.strip())
        out.append(found.get(plain(key)) or (found.get(label.group(1)) if label else None) or found.get(item.strip().rstrip(".")))
    return out
