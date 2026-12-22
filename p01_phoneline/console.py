"""Printing helpers: headings and aligned tables with units, for every CLI demo.

What it is: two tiny functions so every subcommand prints the same way.
Why it exists: the tour copies this output verbatim, and you compare your own
run against it line by line, so the format must be stable and labelled.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence


def heading(text: str) -> None:
    print(f"\n== {text} ==")


def print_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    """Print rows under headers, each column padded to its widest cell."""
    cells = [[str(h) for h in headers]] + [[_cell(v) for v in row] for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    for index, row in enumerate(cells):
        print("  ".join(cell.rjust(width) if index and _is_number(cell) else cell.ljust(width)
                        for cell, width in zip(row, widths)).rstrip())
        if index == 0:
            print("  ".join("-" * width for width in widths))


def _is_number(text: str) -> bool:
    """Numbers are right-aligned so their digits line up; text is left-aligned."""
    try:
        float(text.rstrip("x%"))
        return True
    except ValueError:
        return text in ("inf", "-inf", "nan", "-")


def _cell(value: object) -> str:
    if isinstance(value, float):
        if value == float("inf"):
            return "inf"
        return f"{value:.2f}"
    return str(value)


def short_path(path: str | Path) -> str:
    """Path relative to the current directory (voicelab/) when possible."""
    try:
        return str(Path(path).resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def kv(label: str, value: object, unit: str = "") -> None:
    """One labelled line: 'label ........ value unit'."""
    text = _cell(value) if isinstance(value, float) else str(value)
    print(f"{label:<50} {text} {unit}".rstrip())
