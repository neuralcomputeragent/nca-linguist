"""Number systems by search: values for the morphs of numerals that make every given numeral and equation true."""
from __future__ import annotations

import functools
import itertools
import re
import time
import unicodedata

from .tables import gap, rows

OPS = {"+": "+", "×": "*", "x": "*", "·": "*", "*": "*", "−": "-", "–": "-", "-": "-", "=": "="}
SMALL = list(range(1, 13))
BASES = [sorted(set(range(1, max(base, 10) + 1)) | {base ** k for k in (2, 3, 4) if base ** k <= 200000}) for base in (10, 20, 5, 6, 8, 12, 4, 15, 60)]
WIDE = sorted(set(range(1, 31)) | {m * b ** k for b in (5, 6, 8, 10, 12, 15, 20, 60) for k in (1, 2, 3) for m in range(1, 10) if m * b ** k <= 20000})


def plain(text: str) -> str:
    """A numeral or an equation as compared here: one normal form, lower case, single spaces; its signs are kept."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).lower()).strip().rstrip(".")


def morphs(text: str) -> list[str]:
    """A numeral as morphs; one that was joined to the morph before it by a hyphen begins with the hyphen."""
    return re.findall(r"-?[^\s\-]+", plain(text).replace(" -", "-").replace("- ", "-"))


class System:
    def __init__(self, given: list[tuple[str, int]], equations: list[str], later: int = 0) -> None:
        self.later = later  # how many of the last equations come from the asks: they are fitted after the data
        self.given = [(morphs(text), value) for text, value in given]
        self.equations = [self._sides(text) for text in equations]
        words = {m for row, _ in self.given for m in row} | {m for sides in self.equations for side in sides for part in side if isinstance(part, list) for m in part}
        self.cut: dict[str, list[str]] = {}
        for word in sorted(words, key=len):  # a fused word is cut where another word is its beginning or its end
            bare = word.lstrip("-")
            for other in sorted(words, key=len, reverse=True):
                core = other.lstrip("-")
                if core != bare and len(core) >= 3 and len(bare) - len(core) >= 2:
                    if bare.startswith(core):
                        self.cut[word] = [word[:len(word) - len(bare)] + core, "~" + bare[len(core):]]
                        break
                    if bare.endswith(core):
                        self.cut[word] = [word[:len(word) - len(bare)] + bare[:len(bare) - len(core)], "~" + core]
                        break
        self.given = [(self._split(row), value) for row, value in self.given]
        self.equations = [[self._split(part) if isinstance(part, list) else part for side in sides for part in side + ["="]][:-1] for sides in self.equations]
        rows_ = [row for row, _ in self.given] + [part for eq in self.equations for part in eq if isinstance(part, list)]
        self.names = sorted({m.lstrip("-~") for row in rows_ for m in row})
        inner = {m.lstrip("-~") for row in rows_ for m in row[1:-1]}
        edge = {m.lstrip("-~") for row in rows_ for m in (row[0], row[-1])}
        self.links = inner - edge
        self.bound = {m.lstrip("-~") for row in rows_ for m in row if m.startswith("~")} - {row[0].lstrip("-~") for row in rows_}
        self.value: dict[str, tuple[str, int]] = {}
        self.grammar = "packing"

    @staticmethod
    def _sides(text: str) -> list[list]:
        sides = []
        for side in plain(text).split("="):
            parts: list = []
            for chunk in re.split(r"\s([+×x·*−–])\s", side.strip()):
                parts.append(OPS[chunk] if chunk in OPS else morphs(chunk))
            sides.append(parts)
        return sides

    def _split(self, row: list[str]) -> list[str]:
        out: list[str] = []
        for m in row:
            out += self._split(self.cut[m]) if m in self.cut else [m]
        return out

    def worth(self, row: list[str], value: dict[str, tuple[str, int]] | None = None) -> int | None:
        value = self.value if value is None else value
        total, group = 0, None
        for m in row:
            kind, number = value.get(m.lstrip("-~"), (None, 0))
            if kind is None:
                return None
            if kind == "link":
                total, group = total + (group or 0), None
            elif kind == "add":
                group = (group or 0) + number
            elif group is None:
                group = number
            elif self.grammar == "product" or number > group:
                group *= number
            else:
                total, group = total + group, number
        return total + (group or 0)

    def _true(self, value: dict[str, tuple[str, int]]) -> bool:
        seen: dict[int, str] = {}
        for name, (kind, number) in value.items():
            if kind == "atom":
                if number in seen and seen[number][:4] != name[:4]:
                    return False
                seen[number] = name
        return True

    def _holds(self, at: int, value: dict[str, tuple[str, int]]) -> bool:
        if at < len(self.given):
            row, want = self.given[at]
            got = self.worth(row, value)
            if isinstance(want, frozenset):  # numerals given with their values out of order: each is one of them, no two the same
                others = [self.worth(other, value) for other, wanted in self.given if wanted is want and other is not row]
                return got in want and got not in others
            return got == want
        sides: list[int] = []
        total, product = 0, None
        sign = 1
        for part in [*self.equations[at - len(self.given)], "="]:
            if isinstance(part, list):
                number = self.worth(part, value)
                if number is None:
                    return False
                product = number if product is None else product * number
            elif part == "*":
                continue
            else:  # a plus, a minus or the equals sign closes the product before it
                total += sign * (product or 0)
                product = None
                sign = -1 if part == "-" else 1
                if part == "=":
                    sides.append(total)
                    total = 0
        return len(set(sides)) == 1

    def solve(self, seconds: float = 20.0) -> bool:
        limit = time.time() + seconds
        fallback = None
        needs = [{m.lstrip("-~") for m in row} for row, _ in self.given] + [{m.lstrip("-~") for part in eq if isinstance(part, list) for m in part} for eq in self.equations]
        rows_ = [row for row, _ in self.given] + [part for eq in self.equations for part in eq if isinstance(part, list)]
        often = sorted(self.links, key=lambda name: -sum(name in [m.lstrip("-~") for m in row] for row in rows_))
        for links in [set(often[:1]), set(often[:2]), set()] + [{name} for name in often[1:3]]:
            for grammar in ("packing", "product"):
                for domain in [SMALL, *BASES, WIDE]:
                    self.grammar = grammar
                    start = {name: ("link", 0) for name in links}
                    first = set(range(len(needs) - self.later))
                    found = self._search(start, first, needs, domain, limit)
                    if found is not None and self.later:
                        more = self._search(found, set(range(len(needs))) - first, needs, WIDE, limit)
                        if more is None:
                            fallback = fallback or (grammar, found)
                            continue
                        found = more
                    if found is not None:
                        self.value = found
                        return True
                    if time.time() > limit:
                        break
        if fallback:
            self.grammar, self.value = fallback
            return True
        return False

    def _search(self, value: dict, left: set[int], needs: list[set[str]], domain: list[int], limit: float) -> dict | None:
        if not left:
            return value
        if time.time() > limit:
            return None
        at = min(left, key=lambda one: (len(needs[one] - value.keys()), one))
        unknown = sorted(needs[at] - value.keys())
        if len(unknown) > (5 if domain is SMALL else 2 if domain is WIDE else 3):
            return None
        choices = [[("atom", number) for number in domain] + ([("add", number) for number in domain] if name in self.bound else []) for name in unknown]
        for chosen in itertools.product(*choices):
            tried = {**value, **dict(zip(unknown, chosen))}
            if self._holds(at, tried) and self._true(tried):
                found = self._search(tried, left - {at}, needs, domain, limit)
                if found is not None:
                    return found
            if time.time() > limit:
                return None
        return None

    def written(self, number: int) -> str | None:
        """A number written as the given numeral whose shape fits it, its digit morphs as slots."""
        atoms = {name: n for name, (kind, n) in self.value.items() if kind == "atom"}
        rows_ = [row for row, _ in self.given] + [part for eq in self.equations for part in eq if isinstance(part, list)]
        bases = {self.value[m.lstrip("-~")][1] for row in rows_ for at, m in enumerate(row) if self.value[m.lstrip("-~")][0] == "add" or (
            at and self.value[m.lstrip("-~")][0] == "atom" and self.value[row[at - 1].lstrip("-~")][0] == "atom"
            and self.value[m.lstrip("-~")][1] > self.value[row[at - 1].lstrip("-~")][1])}
        least = min(bases, default=10 ** 9)
        digits: dict[int, str] = {}
        for name, n in sorted(atoms.items(), key=lambda item: -len(item[0])):
            if n < least:
                digits[n] = name
        for row in rows_:
            if len(row) == 1 and self.worth(row) == number:
                return self._join(row)
        best = None
        for row in sorted(rows_, key=len):
            slots = [at for at, m in enumerate(row) if m.lstrip("-~") in atoms and atoms[m.lstrip("-~")] < least]
            for keep in range(len(row), 0, -1):
                short = row[:keep]
                if short and self.value[short[-1].lstrip("-~")][0] == "link":
                    continue
                mine = [at for at in slots if at < keep]
                for chosen in itertools.product(sorted(digits), repeat=len(mine)):
                    tried = list(short)
                    for at, n in zip(mine, chosen):
                        tried[at] = row[at][:len(row[at]) - len(row[at].lstrip("-~"))] + digits[n]
                    if self.worth(tried) == number:
                        score = (len(row) - keep, len(row))
                        if best is None or score < best[0]:
                            best = (score, tried)
                        break
        return self._join(best[1]) if best else None

    @staticmethod
    def _join(row: list[str]) -> str:
        out = ""
        for m in row:
            out += m[1:] if m.startswith("~") else m if m.startswith("-") or not out else " " + m
        return out

    def rewritten(self, text: str) -> str | None:
        """An equation of numerals in figures."""
        out = []
        for part in [p for side in self._sides(text) for p in side + ["="]][:-1]:
            if isinstance(part, list):
                number = self.worth(self._split(part))
                if number is None:
                    return None
                out.append(str(number))
            else:
                out.append({"*": "×", "==": "="}.get(part, part))
        return " ".join(out)


def _reading(context: str) -> tuple[list[tuple[str, object]], list[str]]:
    """Numerals with their values, equations of numerals, and numerals whose values are given as a set out of order."""
    given: list[tuple[str, object]] = []
    equations, alone, lists = [], [], []
    for row in rows(context):
        cells = [re.sub(r"^\d+[.)]\s+", "", cell) for cell in row if cell]
        numbers = [cell for cell in cells if re.fullmatch(r"\d+", cell)]
        texts = [cell for cell in cells if not re.fullmatch(r"\d+", cell) and gap(cell) is None]
        parts = [part.strip() for part in cells[0].split(",")] if len(cells) == 1 else []
        if len(numbers) == 1 and len(texts) == 1 and len(cells) == 2:
            given.append((texts[0], int(numbers[0])))
        elif len(numbers) >= 5:
            lists.append([int(number) for number in numbers])
        elif len(parts) >= 5 and all(re.fullmatch(r"\d+", part) for part in parts):
            lists.append([int(part) for part in parts])
        elif len(parts) >= 5 and not re.search(r"\d", cells[0]) and max(len(part.split()) for part in parts) <= 4:
            alone.append(parts)
        elif len(cells) == 1 and "=" in cells[0] and not re.search(r"\d", cells[0]):
            equations.append(cells[0])
        elif len(cells) == 1 and not re.search(r"\d|[.:?]$", cells[0]) and len(cells[0].split()) <= 8:
            alone.append([cells[0]])
    if not given and not equations and lists:
        flat = [text for part in alone for text in part] if any(len(part) > 1 for part in alone) else [part[0] for part in alone]
        if any(len(part) > 1 for part in alone):
            flat = max(alone, key=len)
        for numbers in reversed(lists):
            if len(numbers) == len(flat):
                want = frozenset(numbers)
                given = [(text, want) for text in flat]
                break
    return given, equations


def system(context: str, items: list[str]) -> System | None:
    return _system(context, tuple(item for item in items if "=" in item and not re.search(r"\d", item)))


@functools.lru_cache(maxsize=64)
def _system(context: str, stated: tuple[str, ...]) -> System | None:
    given, equations = _reading(context)
    more = [item for item in stated if item not in equations]
    if len(given) + len(equations) < 3:
        return None
    found = System(given, equations + more, len(more))
    return found if found.solve(12.0) else None


def solve(context: str, prompt: str, items: list[str]) -> list[str | None]:
    del prompt
    found = system(context, [re.sub(r"^\d+[.)]\s+", "", item) for item in items])
    if found is None:
        return [None] * len(items)
    table = {gap(cell): next((int(c) for c in row if re.fullmatch(r"\d+", c)), None) for row in rows(context) for cell in row if gap(cell)}
    out: list[str | None] = []
    for item in items:
        item = re.sub(r"^\d+[.)]\s+", "", item.strip())
        if gap(item) and table.get(gap(item)) is not None:
            out.append(found.written(table[gap(item)]))
        elif re.fullmatch(r"\d+", item):
            out.append(found.written(int(item)))
        elif "=" in item:
            out.append(found.rewritten(item))
        elif item:
            number = found.worth(found._split(morphs(item)))
            out.append(None if number is None else str(number))
        else:
            out.append(None)
    return out
