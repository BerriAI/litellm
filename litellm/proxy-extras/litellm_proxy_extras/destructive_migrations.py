"""Destructive migrations: SQL files the proxy runs after startup, not ``prisma migrate deploy``.

Each one lives at ``destructive_migrations/<name>/migration.sql``. The proxy runs a file once, after every
live worker has reported the same newest migration for the quiet window, and records its name in
``LiteLLM_DestructiveMigration``. See "Destructive Migrations" in ``migration_runbook.md``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

_PACKAGE_DIR: Final = Path(__file__).parent
_COMMENT: Final = r"--[^\n]*|/\*.*?\*/"
_QUOTED: Final = r"""'(?:[^']|'')*'|"(?:[^"]|"")*"|(\$[A-Za-z_]*\$).*?\1"""
_UNSPLITTABLE_OR_SEMICOLON: Final = re.compile(f"{_COMMENT}|{_QUOTED}|;", re.DOTALL)
_COMMENTS: Final = re.compile(_COMMENT, re.DOTALL)


def split_statements(sql: str) -> tuple[str, ...]:
    """Split a SQL file on the semicolons that end a statement, leaving quoted text, DO bodies and comments whole."""
    ends: Final = tuple(match.end() for match in _UNSPLITTABLE_OR_SEMICOLON.finditer(sql) if match.group() == ";")
    pieces: Final = tuple(sql[start:end] for start, end in zip((0, *ends), (*ends, len(sql))))
    return tuple(piece.strip() for piece in pieces if _COMMENTS.sub("", piece).strip(" \t\r\n;"))


def shipped_destructive_migrations(
    destructive_dir: Path = _PACKAGE_DIR / "destructive_migrations",
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Every destructive migration this build ships as ``(name, statements)``, in the order they run."""
    if not destructive_dir.is_dir():
        return ()
    return tuple(
        (path.parent.name, split_statements(path.read_text()))
        for path in sorted(destructive_dir.glob("*/migration.sql"))
    )
