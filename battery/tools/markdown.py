"""Markdown formatting shared by CI and tool reviews."""

import re
from collections.abc import Iterable, Sequence


def plain(value: object) -> str:
    """Keep catalog labels and file names inside a single Markdown cell."""
    text = " ".join(str(value).split())
    return re.sub(r"([\\`*_{}\[\]()<>#+!|~&])", r"\\\1", text)


def table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = [" | ".join(headers), " | ".join("---" for _ in headers)]
    lines.extend(" | ".join(plain(value) for value in row) for row in rows)
    return "\n".join(f"| {line} |" for line in lines)
