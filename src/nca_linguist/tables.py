"""A problem's text as rows of cells, and the gaps among them."""
from __future__ import annotations

import re
import unicodedata

GAP = re.compile(r"^[_\s]*\(\s*(\w{1,3})\s*\)[_\s]*$")


def plain(text: str) -> str:
    """A text as it is compared: one normal form, lower case, single spaces, no closing stop or quotes round it."""
    text = unicodedata.normalize("NFC", text).lower().replace("’", "'").replace("‘", "'")
    text = re.sub(r"\s*\+\s*", "", text)  # the collections mark word-internal boundaries with a plus; it is not part of an answer
    text = re.sub(r"\s+", " ", text).strip().strip("\"'“”").strip()
    return re.sub(r"[.!]+$", "", text).strip()


def rows(context: str) -> list[list[str]]:
    """The lines of a text, each cut into cells at tabs or upright bars."""
    out = []
    for line in context.split("\n"):
        cells = [cell.strip() for cell in re.split(r"\t+|(?:\\t)+|\s\|\s|\s{3,}", line.strip())]
        if any(cells):
            out.append(cells)
    return out


def gap(cell: str) -> str | None:
    """The name of the gap a cell stands for, if it is one."""
    found = GAP.match(cell)
    return found.group(1).lower() if found else None
