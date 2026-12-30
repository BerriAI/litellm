"""Destructive migrations: SQL files the proxy runs after startup, not ``prisma migrate deploy``.

Each one lives at ``destructive_migrations/<name>.sql``. The proxy runs a file once, after every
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
_DROPPED_INDEX: Final = re.compile(
    r'\bDROP\s+INDEX\s+(?:IF\s+EXISTS\s+)?(?:"[^"]+"\.)?"(?P<index>[^"]+)"', re.IGNORECASE
)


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
    return tuple((path.stem, split_statements(path.read_text())) for path in sorted(destructive_dir.glob("*.sql")))


def record_shipped_destructive_migrations_sql() -> str:
    names: Final = ", ".join(f"('{name}')" for name, _ in shipped_destructive_migrations())
    return f'INSERT INTO "LiteLLM_DestructiveMigration" ("migration_name") VALUES {names} ON CONFLICT DO NOTHING;'


def filter_destructive_migration_diff(
    diff_sql: str, migrations: tuple[tuple[str, tuple[str, ...]], ...] | None = None
) -> str:
    """A schema diff without the index drops a shipped destructive migration makes, which the proxy runs once no
    older release is live. The schema already leaves those indexes out, so the diff would drop them at startup."""
    shipped: Final = shipped_destructive_migrations() if migrations is None else migrations
    owned: Final = frozenset(
        match["index"]
        for _, statements in shipped
        for statement in statements
        for match in _DROPPED_INDEX.finditer(statement)
    )
    statements: Final = split_statements(diff_sql)
    kept: Final = tuple(statement for statement in statements if not _drops_only(statement, owned))
    return diff_sql if len(kept) == len(statements) else "\n\n".join(kept)


def _drops_only(statement: str, owned: frozenset[str]) -> bool:
    match: Final = _DROPPED_INDEX.match(_COMMENTS.sub("", statement).strip())
    return match is not None and match["index"] in owned
