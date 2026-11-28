"""Listed words put into the gaps of a table of related languages, by likeness of sound to the row and of spelling to the column."""
from __future__ import annotations

import collections
import itertools
import re

from .forms import likeness
from .tables import gap, rows


def _pairs(word: str) -> set[str]:
    marked = "#" + word.lower() + "$"
    return {marked[at:at + 2] for at in range(len(marked) - 1)}


def solve(context: str, prompt: str, items: list[str]) -> list[str | None]:
    table = [row for row in rows(context) if len(row) >= 2]
    where = {gap(cell): (at, column) for at, row in enumerate(table) for column, cell in enumerate(row) if gap(cell)}
    names = [gap(item.strip()) for item in items]
    listed = max(([part.strip() for part in line.split(",")] for line in re.split(r"\\n|\n", prompt)), key=len, default=[])
    if len(listed) < 3 or len(listed) != len(where) or any(name not in where for name in names) or any(" " in word for word in listed):
        return [None] * len(items)
    gaps = sorted(where)
    filled: dict[str, str] = {}
    for _ in range(3):
        def worth(name: str, word: str) -> float:
            at, column = where[name]
            mates = [filled.get(gap(cell), "") if gap(cell) else cell for c, cell in enumerate(table[at]) if c != column]
            mates = [mate for mate in mates if mate and " " not in mate]
            column_words = [filled.get(gap(row[column]), "") if gap(row[column]) else row[column]
                            for row in table[1:] if len(row) > column and row is not table[at]]
            counts = collections.Counter(pair for other in column_words if other for pair in _pairs(other))
            seen = {pair for pair, count in counts.items() if count >= 2}  # the column's habits, not one word of it
            return sum(likeness(word, mate) for mate in mates) / max(1, len(mates)) + len(_pairs(word) & seen) / len(_pairs(word))

        score = [[worth(name, word) for word in listed] for name in gaps]
        try:
            from scipy.optimize import linear_sum_assignment

            chosen = dict(zip(*linear_sum_assignment([[-value for value in row] for row in score])))
        except ImportError:
            chosen, used = {}, set()
            for i, j in sorted(itertools.product(range(len(gaps)), range(len(listed))), key=lambda ij: -score[ij[0]][ij[1]]):
                if i not in chosen and j not in used:
                    chosen[i] = j
                    used.add(j)
        filled = {gaps[i]: listed[j] for i, j in chosen.items()}
    return [filled.get(name) for name in names]
