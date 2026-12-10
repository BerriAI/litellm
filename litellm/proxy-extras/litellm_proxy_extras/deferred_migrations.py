"""Deferred migrations: SQL files the proxy runs after startup, not ``prisma migrate deploy``.

Each one lives at ``deferred_migrations/<name>/migration.sql``. The proxy runs a file once, after every
live worker has reported the same migration number for the quiet window, and records its name in
``LiteLLM_DeferredMigration``. See "Deferred Migrations" in ``migration_runbook.md``.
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
    ends: Final = tuple(
        match.end() for match in _UNSPLITTABLE_OR_SEMICOLON.finditer(sql) if match.group() == ";"
    )
    pieces: Final = tuple(sql[start:end] for start, end in zip((0, *ends), (*ends, len(sql))))
    return tuple(piece.strip() for piece in pieces if _COMMENTS.sub("", piece).strip(" \t\r\n;"))


def shipped_deferred_migrations(
    deferred_dir: Path = _PACKAGE_DIR / "deferred_migrations",
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Every deferred migration this build ships as ``(name, statements)``, in the order they run."""
    if not deferred_dir.is_dir():
        return ()
    return tuple(
        (path.parent.name, split_statements(path.read_text())) for path in sorted(deferred_dir.glob("*/migration.sql"))
    )
