#!/usr/bin/env python3
"""Report what a version bump does to the proxy's Postgres schema.

A release does not say what it does to the database. The migrations ship inside the
`litellm-proxy-extras` package (`litellm_proxy_extras/migrations/<timestamp>_<name>/migration.sql`)
and the first pod that boots a new version applies them with `prisma migrate deploy`, while the
generated release notes list commit titles, where a column addition reads as a feature ("add
lifecycle timestamps"). An operator upgrading a multi-replica deployment therefore cannot see,
from the release, which of those migrations the pods still running the previous version survive.

This script diffs the migration set between two refs, classifies every statement by what it does
to a pod still running the base version, and renders the result as markdown (for the release body)
or JSON. Severities, worst first:

- `breaking`: the old pods cannot recover on their own. A column they select is dropped, renamed
  or changed to a type their client cannot read, or a NOT NULL now rejects the rows they write
- `write-reject`: a new constraint the old pods never enforced. Rows they write that violate it
  are rejected; whether any do depends on the data
- `prepared-plan`: the result type of a query the old pods have prepared changes (a whole-row
  `SELECT <alias>.*` gains a column, or a column widens), so the plans cached on their pooled
  connections are rejected with `cached plan must not change result type` until those
  connections are recreated
- `lock`: the migration takes a blocking lock, or rewrites rows, on a table already serving traffic
- `info`: no effect on the old pods (new tables, changes to them, columns they do not know)

The evidence for what the old pods read and write is the base version itself: `schema.prisma` at
`--base` lists every column the old Prisma client selects and inserts, and the source tree at
`--base` holds the raw `SELECT <alias>.*` queries. Nothing is hardcoded, so the report keeps
working as the schema and those queries move.

    python3 litellm/scripts/ci_cd/migration_impact.py --base v1.93.0 --head v1.99.0

Standard library only, so it runs on a bare checkout with no `uv sync`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import reduce
from itertools import accumulate, chain, pairwise
from pathlib import Path
from types import MappingProxyType
from typing import Final, TypeAlias

MIGRATIONS_DIR: Final = "litellm-proxy-extras/litellm_proxy_extras/migrations"
MIGRATIONS_DIRS: Final = ("litellm/proxy-extras/litellm_proxy_extras/migrations", MIGRATIONS_DIR)
# git pathspec wildcards cross directory boundaries, so these reach every file under each tree.
SOURCE_GLOBS: Final = ("litellm/*.py", "enterprise/*.py")
TABLE_MARKER: Final = re.compile(r'\bFROM\s+"', re.IGNORECASE)
# `*` inside a view is expanded when the view is created, so it holds no per-connection plan.
VIEW_MARKER: Final = re.compile(r"\bCREATE\s+(?:OR\s+REPLACE\s+)?(?:MATERIALIZED\s+)?VIEW\b", re.IGNORECASE)

BREAKING: Final = "breaking"
WRITE_REJECT: Final = "write-reject"
PREPARED_PLAN: Final = "prepared-plan"
LOCK: Final = "lock"
UNRATED: Final = "unrated"
INFO: Final = "info"
SEVERITY_ORDER: Final = (BREAKING, WRITE_REJECT, PREPARED_PLAN, LOCK, UNRATED, INFO)
SEVERITY_LABEL: Final = {
    BREAKING: "BREAKING",
    WRITE_REJECT: "WRITE-REJECT",
    PREPARED_PLAN: "PREPARED-PLAN",
    LOCK: "LOCK",
    UNRATED: "UNRATED",
    INFO: "INFO",
}
SCHEMA_PATHS: Final = ("schema.prisma", "litellm/proxy/schema.prisma")
PRISMA_SCALARS: Final = frozenset(
    {"String", "Int", "BigInt", "Float", "Decimal", "Boolean", "DateTime", "Json", "Bytes"}
)
# Postgres types a column of each Prisma type can become and still be read by the old client.
# Anything else is rated breaking: the plan is rejected once, and the retry cannot map the value.
WIDENING: Final = {
    "Int": frozenset({"INT", "INT4", "INTEGER", "BIGINT", "INT8", "NUMERIC", "DECIMAL", "DOUBLE", "REAL", "FLOAT"}),
    "BigInt": frozenset({"BIGINT", "INT8", "NUMERIC", "DECIMAL"}),
    "Float": frozenset({"DOUBLE", "REAL", "FLOAT", "NUMERIC", "DECIMAL"}),
    "Decimal": frozenset({"NUMERIC", "DECIMAL"}),
    "String": frozenset({"TEXT", "VARCHAR", "CHARACTER", "CHAR", "CITEXT"}),
    "DateTime": frozenset({"TIMESTAMP", "TIMESTAMPTZ"}),
    "Json": frozenset({"JSON", "JSONB"}),
    "Boolean": frozenset({"BOOLEAN", "BOOL"}),
}

# Words that can follow a table name where an alias would sit, so they are never read as one.
ALIAS_STOPWORDS: Final = frozenset(
    {
        "as",
        "cross",
        "except",
        "fetch",
        "for",
        "full",
        "group",
        "having",
        "inner",
        "join",
        "left",
        "limit",
        "intersect",
        "natural",
        "offset",
        "on",
        "order",
        "outer",
        "returning",
        "right",
        "set",
        "tablesample",
        "union",
        "using",
        "values",
        "where",
        "window",
    }
)

_DOLLAR_QUOTED: Final = re.compile(r"\$(?P<tag>(?:[A-Za-z_][A-Za-z_0-9]*)?)\$(?P<body>.*?)\$(?P=tag)\$", re.DOTALL)
_SQL_TOKEN: Final = re.compile(
    r"(?P<quoted>[Ee]'(?:\\.|''|[^'\\])*'|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\")"
    r"|(?P<dollar>\$(?P<tag>(?:[A-Za-z_][A-Za-z_0-9]*)?)\$.*?\$(?P=tag)\$)"
    r"|(?P<line>--[^\n]*)|(?P<block>/\*)|(?P<semicolon>;)",
    re.DOTALL,
)
_COMMENT_EDGE: Final = re.compile(r"/\*|\*/")
_WHERE: Final = re.compile(r"\bWHERE\b", re.IGNORECASE)
_UNIQUE_IF_NOT_EXISTS: Final = re.compile(
    r"\bCREATE\s+UNIQUE\s+INDEX\s+(?:CONCURRENTLY\s+)?IF\s+NOT\s+EXISTS\b", re.IGNORECASE
)
_NULLS_NOT_DISTINCT: Final = re.compile(r"\bNULLS\s+NOT\s+DISTINCT\b", re.IGNORECASE)
_INDEX_CHANGE: Final = re.compile(r"\b(?:DROP|ALTER)\s+INDEX\b(?P<body>.*)", re.IGNORECASE | re.DOTALL)

_CREATE_TABLE: Final = re.compile(
    r'\bCREATE\s+TABLE\s+(?P<if_not_exists>IF\s+NOT\s+EXISTS\s+)?(?:"?\w+"?\.)?"?(?P<table>\w+)"?', re.IGNORECASE
)
_ALTER_TABLE: Final = re.compile(
    r'\bALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?(?:"?\w+"?\.)?"?(?P<table>\w+)"?', re.IGNORECASE
)
_DROP_TABLE: Final = re.compile(r'\bDROP\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:"?\w+"?\.)?"?(?P<table>\w+)"?', re.IGNORECASE)
_CREATE_INDEX: Final = re.compile(
    r'\bCREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+NOT\s+EXISTS\s+)?"?\w+"?\s+ON\s+(?:ONLY\s+)?(?:"?\w+"?\.)?"?(?P<table>\w+)"?',
    re.IGNORECASE,
)
# The `SET` is what separates a backfill from the `ON UPDATE CASCADE` of a foreign key.
_UPDATE: Final = re.compile(
    r'\bUPDATE\s+(?:ONLY\s+)?(?:"?\w+"?\.)?"?(?P<table>\w+)"?(?:\s+(?:AS\s+)?(?!SET\b)\w+)?\s+SET\b', re.IGNORECASE
)
_INSERT: Final = re.compile(r'\bINSERT\s+INTO\s+(?:"?\w+"?\.)?"?(?P<table>\w+)"?', re.IGNORECASE)

_TRUNCATE: Final = re.compile(r'\bTRUNCATE\s+(?:TABLE\s+)?(?:ONLY\s+)?(?:"?\w+"?\.)?"?(?P<table>\w+)"?', re.IGNORECASE)
_TRUNCATE_LIST: Final = re.compile(
    r"\bTRUNCATE\s+(?:TABLE\s+)?(?:ONLY\s+)?(?P<tables>.*?)"
    r"(?:\s+(?:RESTART|CONTINUE)\s+IDENTITY)?(?:\s+(?:CASCADE|RESTRICT))?\s*;?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_CASCADE: Final = re.compile(r"\bCASCADE\s*;?\s*$", re.IGNORECASE)
_ONLY: Final = re.compile(r'(?<!")\bONLY\b(?!")', re.IGNORECASE)
_SCHEMA_PREFIX: Final = re.compile(r'"?\w+"?\.')
_DELETE: Final = re.compile(r'\bDELETE\s+FROM\s+(?:ONLY\s+)?(?:"?\w+"?\.)?"?(?P<table>\w+)"?', re.IGNORECASE)
_DROP_VIEW: Final = re.compile(r"\bDROP\s+(?:MATERIALIZED\s+)?VIEW\b", re.IGNORECASE)
_DROP_TYPE: Final = re.compile(r"\bDROP\s+TYPE\s+(?:IF\s+EXISTS\s+)?(?P<types>.*)", re.IGNORECASE)
_RENAME_TYPE: Final = re.compile(r'\bALTER\s+TYPE\s+(?:"?\w+"?\.)?"?(?P<type>\w+)"?\s+RENAME\b', re.IGNORECASE)
# `ADD "c" TEXT` and `DROP "c"` are the same clauses as `ADD COLUMN` and `DROP COLUMN`; the keyword is optional.
_BARE_ADD: Final = re.compile(
    r"\bADD\s+(?!(?:COLUMN|CONSTRAINT|PRIMARY|UNIQUE|FOREIGN|CHECK|EXCLUDE|GENERATED|VALUE)\b)", re.IGNORECASE
)
_BARE_DROP: Final = re.compile(r"\bDROP\s+(?!(?:COLUMN|CONSTRAINT|NOT|DEFAULT|IDENTITY|EXPRESSION)\b)", re.IGNORECASE)
_QUOTED_SPLIT: Final = re.compile(r"""('(?:''|[^'])*'|"(?:""|[^"])*")""")
_DROP_COLUMN: Final = re.compile(r"\bDROP\s+COLUMN\b", re.IGNORECASE)
_ADD_COLUMN: Final = re.compile(r"\bADD\s+COLUMN\b", re.IGNORECASE)
# One ALTER TABLE carries many comma-separated clauses; split only at a clause keyword so the commas
# inside `NUMERIC(10,2)` or `ARRAY[]::TEXT[]` stay put.
_CLAUSE_SPLIT: Final = re.compile(r",\s*(?=(?:ADD|ALTER|DROP)\s+(?:COLUMN|CONSTRAINT)\b)", re.IGNORECASE)
# Column and table renames only; `ALTER INDEX ... RENAME TO` and `RENAME CONSTRAINT` change nothing a pod reads.
_RENAME: Final = re.compile(r"\bRENAME\s+(?:COLUMN\b|TO\b)", re.IGNORECASE)
_ALTER_TYPE: Final = re.compile(r"\bALTER\s+(?:COLUMN\s+)?\S+\s+(?:SET\s+DATA\s+)?TYPE\b", re.IGNORECASE)
_SET_NOT_NULL: Final = re.compile(r"\bSET\s+NOT\s+NULL\b", re.IGNORECASE)
# `DROP NOT NULL` relaxes a column and `IS NOT NULL` is a predicate; neither adds a constraint.
_NOT_NULL: Final = re.compile(r"(?<!DROP )(?<!IS )\bNOT\s+NULL\b", re.IGNORECASE)
_DEFAULT: Final = re.compile(r"\bDEFAULT\b", re.IGNORECASE)
_CONCURRENTLY: Final = re.compile(r"\bCONCURRENTLY\b", re.IGNORECASE)
# A constraint can be added without a name: `ADD UNIQUE (...)`, `ADD CHECK (...)`.
_ADD_CONSTRAINT: Final = re.compile(
    r"\bADD\s+(?:CONSTRAINT|PRIMARY\s+KEY|UNIQUE|FOREIGN\s+KEY|CHECK|EXCLUDE)\b", re.IGNORECASE
)
_NOT_VALID: Final = re.compile(r"\bNOT\s+VALID\b", re.IGNORECASE)
_UNIQUE_INDEX: Final = re.compile(r"\bCREATE\s+UNIQUE\s+INDEX\b", re.IGNORECASE)

_DROP_COLUMN_NAME: Final = re.compile(r'\bDROP\s+COLUMN\s+(?:IF\s+EXISTS\s+)?"?(?P<column>\w+)"?', re.IGNORECASE)
_RENAME_COLUMN: Final = re.compile(r'\bRENAME\s+(?:COLUMN\s+)?"?(?P<column>\w+)"?\s+TO\b', re.IGNORECASE)
_RENAME_TABLE: Final = re.compile(r"\bRENAME\s+TO\b", re.IGNORECASE)
_SET_NOT_NULL_COLUMN: Final = re.compile(
    r'\bALTER\s+(?:COLUMN\s+)?"?(?P<column>\w+)"?\s+SET\s+NOT\s+NULL', re.IGNORECASE
)
_TYPE_CHANGE: Final = re.compile(
    r'\bALTER\s+(?:COLUMN\s+)?"?(?P<column>\w+)"?\s+(?:SET\s+DATA\s+)?TYPE\s+(?P<type>\w+)', re.IGNORECASE
)
_CONSTRAINT_COLUMNS: Final = re.compile(
    r"\b(?:FOREIGN\s+KEY|UNIQUE|PRIMARY\s+KEY)\s*\((?P<columns>[^)]*)\)", re.IGNORECASE
)
_CONSTRAINT_OPEN: Final = re.compile(r"\b(?:CHECK|EXCLUDE\b[^(]*)\s*\(", re.IGNORECASE)
# Consume quoted text before looking for a REFERENCES keyword, e.g. in a column default.
_REFERENCE: Final = re.compile(
    _QUOTED_SPLIT.pattern + r'|\bREFERENCES\s+(?:"?\w+"?\s*\.\s*)?"?(?P<table>\w+)"?', re.IGNORECASE
)
_INDEX_OPEN: Final = re.compile(r'\bON\s+(?:ONLY\s+)?(?:"?\w+"?\.)?"?\w+"?\s*(?:USING\s+\w+\s*)?\(', re.IGNORECASE)
_DROP_TABLE_LIST: Final = re.compile(
    r"\bDROP\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?P<tables>.*?)(?:\s+(?:CASCADE|RESTRICT))?\s*;?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_DROP_INDEX_LIST: Final = re.compile(
    r"\bDROP\s+INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+EXISTS\s+)?(?P<indexes>.*)", re.IGNORECASE
)
_RENAME_INDEX: Final = re.compile(
    r'\bALTER\s+INDEX\s+(?:IF\s+EXISTS\s+)?(?:"?\w+"?\.)?"?(?P<old>\w+)"?\s+RENAME\s+TO\s+"?(?P<new>\w+)"?',
    re.IGNORECASE,
)
_INDEX_REFERENCE: Final = re.compile(r'(?:"?\w+"?\.)?"?(?P<index>\w+)"?')
_QUOTED_IDENTIFIER: Final = re.compile(r'"(?P<name>\w+)"')
_QUOTED_TEXT: Final = re.compile(r"""'[^']*'|"[^"]*\"""")
_LEADING_NAME: Final = re.compile(r'\s*(?:"(?P<quoted>[^"]+)"|(?P<name>\w+))')
_BARE_WORD: Final = re.compile(r"\b(?P<name>[A-Za-z_]\w*)\b")
_ADDED_COLUMN_NAME: Final = re.compile(r'\bADD\s+COLUMN\s+(?:IF\s+NOT\s+EXISTS\s+)?"?(?P<column>\w+)"?', re.IGNORECASE)
_INDEX_NAME: Final = re.compile(
    r'\bCREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+NOT\s+EXISTS\s+)?"?(?P<index>\w+)"?', re.IGNORECASE
)

_MODEL_BLOCK: Final = re.compile(r"^\s*model\s+(?P<model>\w+)\s*\{(?P<body>.*?)^\s*\}", re.MULTILINE | re.DOTALL)
_ENUM_NAME: Final = re.compile(r"^\s*enum\s+(?P<name>\w+)", re.MULTILINE)
_PRISMA_FIELD: Final = re.compile(
    r"^\s*(?P<name>\w+)\s+(?P<type>\w+)(?P<optional>\?)?(?P<array>\[\])?(?P<rest>[^\n]*)$", re.MULTILINE
)
_FIELD_MAP: Final = re.compile(r'@map\("(?P<name>[^"]+)"\)')
_TABLE_MAP: Final = re.compile(r'@@map\("(?P<name>[^"]+)"\)')

_SQL_LITERAL: Final = re.compile(r"(?P<quote>\"{3}|'{3})(?P<body>.*?)(?P=quote)", re.DOTALL)
_FROM_JOIN: Final = re.compile(
    r'\b(?:FROM|JOIN)\s+"(?P<table>\w+)"(?:\s+AS)?(?:\s+(?P<alias>[A-Za-z_]\w*))?', re.IGNORECASE
)
_STAR_ALIAS: Final = re.compile(r"\b(?P<alias>[A-Za-z_]\w*)\.\*")
_JSON_AGG_ROW: Final = re.compile(r"\bjsonb?_agg\s*\(\s*[A-Za-z_]\w*\.\*\s*\)", re.IGNORECASE)
_BARE_STAR: Final = re.compile(r"\bSELECT\s+\*", re.IGNORECASE)
# Release tags an operator could actually be running: 1.99.0, v1.99.0, 1.99.0.post1, v1.99.0-stable.
_STABLE_TAG: Final = re.compile(r"^v?\d+\.\d+\.\d+(?:\.post\d+|-stable(?:\.patch\.\d+)?)?$")


@dataclass(frozen=True, slots=True)
class StarRead:
    """A query that reads a whole table row, i.e. one whose result type follows the schema."""

    table: str
    alias: str
    joined: tuple[str, ...]
    location: str


@dataclass(frozen=True, slots=True)
class Column:
    """One column as the base version's Prisma client knows it."""

    required: bool
    prisma_type: str


Schema: TypeAlias = Mapping[str, Mapping[str, Column]]


@dataclass(frozen=True, slots=True)
class UpgradeContext:
    """Everything a statement is rated against: what this upgrade creates, and what the old pods use."""

    fresh_tables: frozenset[str]
    star_reads: tuple[StarRead, ...]
    schema: Schema | None
    dropped_indexes: frozenset[str] = frozenset()
    # (table, column) added by this upgrade with a DEFAULT: the old pods write that default on every insert.
    defaulted_columns: frozenset[tuple[str, str]] = frozenset()
    # Unique indexes that exist at the base, by name: what a dropped-and-recreated key used to cover.
    base_unique_indexes: Mapping[str, tuple[str, tuple[str, ...]]] = field(default_factory=lambda: MappingProxyType({}))

    # Enum types the old client's schema declares; None when that schema could not be read.
    base_enums: frozenset[str] | None = None
    # The table of every unique index that exists at the base, by index name.
    base_unique_tables: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def column(self, table: str, column: str) -> Column | None:
        return None if self.schema is None else self.schema.get(table, {}).get(column)

    def knows_table(self, table: str) -> bool:
        return self.schema is None or table in self.schema

    def knows_column(self, table: str, column: str) -> bool:
        """Whether the old client selects or writes this column. Without a schema, assume it does."""
        return self.schema is None or self.column(table, column) is not None

    def writes(self, table: str, column: str) -> bool:
        """Whether rows the old pods insert carry a value here: a column they know, or a default they get."""
        return self.knows_column(table, column) or (table, column) in self.defaulted_columns

    def replaced_key(self, table: str, columns: Sequence[str]) -> bool:
        """Whether a dropped unique index on this table covered a subset of `columns`: the new key then rejects
        nothing the old key did not already reject."""
        for name in self.dropped_indexes:
            found: Final = self.base_unique_indexes.get(name)
            if found is not None and found[0] == table and set(found[1]) <= set(columns):
                return True
        return False


@dataclass(frozen=True, slots=True)
class Finding:
    severity: str
    migration: str
    table: str
    statement: str
    effect: str

    def as_dict(self) -> Mapping[str, str]:
        return {
            "severity": self.severity,
            "migration": self.migration,
            "table": self.table,
            "statement": self.statement,
            "effect": self.effect,
        }


@dataclass(frozen=True, slots=True)
class Report:
    base: str
    head: str
    migrations: tuple[str, ...]
    findings: tuple[Finding, ...]
    star_reads: tuple[StarRead, ...]
    schema_tables: int | None = None

    @property
    def worst(self) -> str | None:
        for severity in SEVERITY_ORDER:
            if any(finding.severity == severity for finding in self.findings):
                return severity
        return None


class GitError(RuntimeError):
    """A git command the report depends on could not be run."""


def _git(repo: Path, *args: str) -> str:
    result: Final = subprocess.run(("git", "-C", str(repo), *args), check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def _git_or_none(repo: Path, *args: str) -> str | None:
    try:
        return _git(repo, *args)
    except GitError:
        return None


def _spell_out_column(statement: str) -> str:
    """Write the optional COLUMN keyword into an ALTER TABLE, so every rule reads one spelling."""
    guarded: Final = _innermost(statement).lstrip()
    if _ALTER_TABLE.match(guarded) is None:
        return statement
    spelled: Final = "".join(
        part if index % 2 else _BARE_DROP.sub("DROP COLUMN ", _BARE_ADD.sub("ADD COLUMN ", part))
        for index, part in enumerate(_QUOTED_SPLIT.split(guarded))
    )
    return statement[: len(statement) - len(guarded)] + spelled


def normalize(statement: str) -> str:
    return _spell_out_column(" ".join(statement.split()).strip())


def _end_block_comment(sql: str, start: int) -> int:
    depth = 1  # rebind-ok: nested block comments require a depth counter
    for edge in _COMMENT_EDGE.finditer(sql, start):
        depth += 1 if edge.group() == "/*" else -1
        if depth == 0:
            return edge.end()
    return len(sql)


def _sql_tokens(sql: str) -> Iterator[tuple[str, str]]:
    position = 0  # rebind-ok: scan the SQL once from left to right
    while match := _SQL_TOKEN.search(sql, position):
        if match.start() > position:
            yield "text", sql[position : match.start()]
        if match.lastgroup == "block":
            yield "comment", " "
            position = _end_block_comment(sql, match.end())
        else:
            yield match.lastgroup or "text", " " if match.lastgroup == "line" else match.group()
            position = match.end()
    yield "text", sql[position:]


_CREATE_ROUTINE: Final = re.compile(r"\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:FUNCTION|PROCEDURE)\b", re.IGNORECASE)


def split_statements(sql: str) -> tuple[str, ...]:
    """Split a migration into single-line statements, descending into dollar-quoted bodies."""
    tokens: Final = tuple(_sql_tokens(sql))
    ends: Final = (0, *(i + 1 for i, (kind, _) in enumerate(tokens) if kind == "semicolon"), len(tokens) + 1)
    top_level: Final = tuple(
        normalize("".join(" " if kind == "dollar" else text for kind, text in tokens[start : end - 1]))
        for start, end in zip(ends, ends[1:])
    )
    # A function's body runs when the function is called, not when the migration is applied.
    # Each block's statements follow the statement that holds the block, so the result is in execution order.
    in_order: Final = chain.from_iterable(
        (statement, *(() if _CREATE_ROUTINE.match(statement) else _block_statements(tokens[start : end - 1])))
        for start, end, statement in zip(ends, ends[1:], top_level)
    )
    return tuple(statement for statement in in_order if statement)


def _block_statements(tokens: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    bodies: Final = (
        match.group("body")
        for kind, text in tokens
        if kind == "dollar" and (match := _DOLLAR_QUOTED.fullmatch(text)) is not None
    )
    return tuple(chain.from_iterable(split_statements(body) for body in bodies))


def statement_table(statement: str) -> str:
    for pattern in (_CREATE_TABLE, _ALTER_TABLE, _DROP_TABLE, _CREATE_INDEX, _UPDATE, _INSERT, _TRUNCATE, _DELETE):
        match: Final = pattern.search(statement)
        if match is not None:
            return match.group("table")
    return ""


def migration_names(repo: Path, ref: str) -> tuple[str, ...]:
    """The migration directories at `ref`, skipping `migration_lock.toml` and any stray file."""
    listing: Final = _git(repo, "ls-tree", ref, *(f"{directory}/" for directory in MIGRATIONS_DIRS))
    # <mode> <type> <object>\t<path>
    entries: Final = tuple(line.partition("\t") for line in listing.splitlines())
    return tuple(sorted({Path(path).name for meta, _, path in entries if meta.split()[1:2] == ["tree"]}))


def read_migration(repo: Path, ref: str, name: str) -> str | None:
    """The SQL of one migration, or None when the directory has no `migration.sql` (Prisma skips it too)."""
    texts: Final = (
        _git_or_none(repo, "show", f"{ref}:{directory}/{name}/migration.sql") for directory in MIGRATIONS_DIRS
    )
    return next((text for text in texts if text is not None), None)


def _after_table_statement(live: Mapping[str, bool], statement: str) -> Mapping[str, bool]:
    """Track live names in migration order. True means the table was created during this upgrade."""
    sql: Final = _innermost(statement).lstrip()
    created: Final = _CREATE_TABLE.match(sql)
    if created is not None:
        name: Final = created.group("table")
        return live if name in live else {**live, name: True}
    dropped: Final = _DROP_TABLE_LIST.match(sql)
    if dropped is not None:
        removed: Final = _identifiers(_SCHEMA_PREFIX.sub("", dropped.group("tables")))
        return {table: fresh for table, fresh in live.items() if table not in removed}
    altered: Final = _ALTER_TABLE.match(sql)
    if altered is None:
        return live
    renamed: Final = re.match(r'\s+RENAME\s+TO\s+"?(\w+)"?', sql[altered.end() :], re.IGNORECASE)
    old: Final = altered.group("table")
    if renamed is None or old not in live:
        return live
    return {renamed.group(1) if table == old else table: fresh for table, fresh in live.items()}


def _model_columns(body: str, enums: frozenset[str]) -> Mapping[str, Column]:
    declared: Final = tuple(_PRISMA_FIELD.finditer(body))
    return MappingProxyType(
        {
            (_FIELD_MAP.search(one.group("rest")) or one).group("name"): Column(
                required=one.group("optional") is None, prisma_type=one.group("type")
            )
            for one in declared
            if one.group("type") in PRISMA_SCALARS or one.group("type") in enums
        }
    )


def parse_prisma_schema(text: str) -> Schema:
    """The tables and columns a Prisma client generated from this schema selects and writes.

    Relation fields are not columns and are skipped; `@map` / `@@map` give the real names.
    """
    enums: Final = frozenset(_ENUM_NAME.findall(text))
    return MappingProxyType(
        {
            (_TABLE_MAP.search(block.group("body")) or block).group(
                "name" if _TABLE_MAP.search(block.group("body")) else "model"
            ): _model_columns(block.group("body"), enums)
            for block in _MODEL_BLOCK.finditer(text)
        }
    )


def load_base_enums(repo: Path, ref: str) -> frozenset[str] | None:
    texts: Final = (_git_or_none(repo, "show", f"{ref}:{path}") for path in SCHEMA_PATHS)
    return next((frozenset(_ENUM_NAME.findall(text)) for text in texts if text is not None), None)


def load_base_schema(repo: Path, ref: str) -> Schema | None:
    texts: Final = (_git_or_none(repo, "show", f"{ref}:{path}") for path in SCHEMA_PATHS)
    return next((parsed for text in texts if text is not None and (parsed := parse_prisma_schema(text))), None)


def _folded(match: re.Match[str], group: str) -> str:
    """The name as Postgres stores it: a quoted name keeps its case and a bare one is lowercased."""
    name: Final = match.group(group)
    return name if match.string[match.start(group) - 1 : match.start(group)] == '"' else name.lower()


def dropped_index_names(statement: str) -> tuple[str, ...]:
    """Every index a `DROP INDEX` names: it can list several, each with a schema in front."""
    listed: Final = _DROP_INDEX_LIST.search(statement)
    if listed is None:
        return ()
    references: Final = (_INDEX_REFERENCE.match(entry.strip()) for entry in listed.group("indexes").split(","))
    return tuple(_folded(reference, "index") for reference in references if reference is not None)


def _identifiers(fragment: str) -> tuple[str, ...]:
    """Every name in the fragment, quoted or bare. Bare words include keywords and literals, so callers keep
    only the ones that are columns of the table at hand."""
    quoted: Final = tuple(match.group("name") for match in _QUOTED_IDENTIFIER.finditer(fragment))
    unquoted: Final = _QUOTED_IDENTIFIER.sub(" ", re.sub(r"'[^']*'", " ", fragment))
    bare: Final = tuple(match.group("name") for match in _BARE_WORD.finditer(unquoted))
    return tuple(dict.fromkeys(quoted + bare))


def _defaulted_columns(statements: Iterable[str]) -> frozenset[tuple[str, str]]:
    """(table, column) pairs these statements add with a DEFAULT."""
    clauses: Final = chain.from_iterable(
        ((statement, clause) for clause in _CLAUSE_SPLIT.split(statement)) for statement in statements
    )
    return frozenset(
        (statement_table(statement), added.group("column"))
        for statement, clause in clauses
        if (added := _ADDED_COLUMN_NAME.search(clause)) is not None and _DEFAULT.search(clause) is not None
    )


def _base_statements(repo: Path, ref: str, names: Sequence[str]) -> tuple[str, ...]:
    sources: Final = (sql for name in names if (sql := read_migration(repo, ref, name)) is not None)
    return tuple(chain.from_iterable(split_statements(source) for source in sources))


def unique_index_tables(statements: Sequence[str]) -> Mapping[str, str]:
    """The table of every unique index the base migrations created and did not drop afterwards, by index name."""
    # Statements come in migration order, so each one changes the set the ones before it left.
    return MappingProxyType(reduce(_after_index_statement, statements, {}))


def _after_index_statement(live: Mapping[str, str], statement: str) -> Mapping[str, str]:
    """The live unique indexes once `statement` has run, by the name Postgres stores."""
    created: Final = _INDEX_NAME.search(statement)
    renamed: Final = _RENAME_INDEX.search(statement)
    if created is not None:
        name: Final = _folded(created, "index")
        rest: Final = {index: table for index, table in live.items() if index != name}
        return {**rest, name: statement_table(statement)} if _UNIQUE_INDEX.search(statement) else rest
    if renamed is not None:
        old: Final = _folded(renamed, "old")
        kept: Final = {index: table for index, table in live.items() if index != old}
        return {**kept, _folded(renamed, "new"): live[old]} if old in live else kept
    gone: Final = frozenset(dropped_index_names(statement))
    return {index: table for index, table in live.items() if index not in gone} if gone else live


def unique_indexes(statements: Sequence[str]) -> Mapping[str, tuple[str, tuple[str, ...]]]:
    """Non-partial unique indexes without ambiguous history at the base ref."""
    definitions: Final = {
        _folded(named, "index"): statement
        for statement in statements
        if _UNIQUE_INDEX.search(statement) is not None and (named := _INDEX_NAME.search(statement)) is not None
    }
    partial: Final = frozenset(
        _folded(partial_named, "index")
        for statement in statements
        if _UNIQUE_INDEX.search(statement) is not None
        and (_WHERE.search(statement) is not None or _UNIQUE_IF_NOT_EXISTS.search(statement) is not None)
        and (partial_named := _INDEX_NAME.search(statement)) is not None
    )
    changed: Final = (match.group("body") for statement in statements if (match := _INDEX_CHANGE.search(statement)))
    uncertain_names: Final = partial | frozenset(chain.from_iterable(_identifiers(body) for body in changed))
    ambiguous: Final = frozenset(name.lower() for name in uncertain_names)
    return MappingProxyType(
        {
            name: (statement_table(statement), _index_columns(statement))
            for name, statement in definitions.items()
            if name.lower() not in ambiguous
            and not any(_is_expression(element) for element in _index_elements(statement))
        }
    )


def _constraint_columns(statement: str) -> tuple[str, ...]:
    """Names a new constraint mentions: the listed columns, and every name inside a CHECK or EXCLUDE body."""
    listed: Final = tuple(
        chain.from_iterable(_identifiers(match.group("columns")) for match in _CONSTRAINT_COLUMNS.finditer(statement))
    )
    bare: Final = _QUOTED_TEXT.sub(lambda quoted: "_" * len(quoted.group()), statement)
    elements: Final = chain.from_iterable(
        _parenthesized_elements(statement[opened.end() :]) for opened in _CONSTRAINT_OPEN.finditer(bare)
    )
    inside: Final = tuple(chain.from_iterable(_identifiers(element) for element in elements))
    return tuple(dict.fromkeys(listed + inside))


def _index_elements(statement: str) -> tuple[str, ...]:
    opened: Final = _INDEX_OPEN.search(statement)
    return () if opened is None else _parenthesized_elements(statement[opened.end() :])


def _parenthesized_elements(tail: str) -> tuple[str, ...]:
    """Split after an opening parenthesis, stopping at its matching close."""
    # Parentheses and commas inside a string or a quoted name are text, so blank them before counting.
    bare: Final = _QUOTED_TEXT.sub(lambda quoted: "_" * len(quoted.group()), tail)
    depths: Final = tuple(accumulate((1 if char == "(" else -1 if char == ")" else 0 for char in bare), initial=1))
    end: Final = next((position for position, depth in enumerate(depths[1:]) if depth == 0), len(tail))
    cuts: Final = (-1, *(position for position in range(end) if bare[position] == "," and depths[position] == 1), end)
    return tuple(tail[start + 1 : stop].strip() for start, stop in pairwise(cuts))


def _is_expression(element: str) -> bool:
    """Whether a key element computes a value. A parenthesis inside a quoted name or a string is text."""
    return "(" in _QUOTED_TEXT.sub("", element)


def _index_columns(statement: str) -> tuple[str, ...]:
    """The column each plain index element names. Sort order, NULLS placement, and operator classes follow it."""
    leading: Final = (
        _LEADING_NAME.match(element) for element in _index_elements(statement) if not _is_expression(element)
    )
    return tuple(dict.fromkeys(name.group("quoted") or name.group("name") for name in leading if name is not None))


def _alias_map(body: str) -> tuple[Mapping[str, str], tuple[str, ...]]:
    matches: Final = tuple(_FROM_JOIN.finditer(body))
    tables: Final = tuple(dict.fromkeys(match.group("table") for match in matches))
    aliases: Final = MappingProxyType(
        {
            match.group("alias"): match.group("table")
            for match in matches
            if match.group("alias") is not None and match.group("alias").lower() not in ALIAS_STOPWORDS
        }
    )
    return aliases, tables


def _star_reads_in_literal(body: str, location: str) -> tuple[StarRead, ...]:
    aliases, tables = _alias_map(body)
    result_columns: Final = _JSON_AGG_ROW.sub(" ", body)
    starred: Final = tuple(
        (aliases[match.group("alias")], match.group("alias"))
        for match in _STAR_ALIAS.finditer(result_columns)
        if match.group("alias") in aliases
    )
    bare: Final = ((tables[0], "*"),) if not starred and _BARE_STAR.search(body) and len(tables) == 1 else ()
    return tuple(
        StarRead(table=table, alias=alias, joined=tuple(other for other in tables if other != table), location=location)
        for table, alias in dict.fromkeys(starred + bare)
    )


def star_reads_in_source(text: str, path: str) -> tuple[StarRead, ...]:
    """Find whole-row reads (`SELECT v.*`, `SELECT *`) in the SQL literals of one source file."""
    literals: Final = (
        literal
        for literal in _SQL_LITERAL.finditer(text)
        if TABLE_MARKER.search(literal.group("body")) is not None
        and "SELECT" in literal.group("body").upper()
        and VIEW_MARKER.search(literal.group("body")) is None
    )
    return tuple(
        chain.from_iterable(
            _star_reads_in_literal(
                "".join(token for _, token in _sql_tokens(literal.group("body"))),
                f"{path}:{text.count(chr(10), 0, literal.start()) + 1}",
            )
            for literal in literals
        )
    )


def discover_star_reads(repo: Path, ref: str) -> tuple[StarRead, ...]:
    listing: Final = _git_or_none(repo, "grep", "-l", "-i", "--fixed-strings", "SELECT", ref, "--", *SOURCE_GLOBS)
    paths: Final = tuple(line.split(":", 1)[1] if ":" in line else line for line in (listing or "").splitlines())
    sources: Final = (
        (path, text) for path in paths if (text := _git_or_none(repo, "show", f"{ref}:{path}")) is not None
    )
    return tuple(chain.from_iterable(star_reads_in_source(text, path) for path, text in sources))


def _shape(read: StarRead) -> str:
    return "SELECT *" if read.alias == "*" else f"SELECT {read.alias}.*"


def _star_read_for(table: str, star_reads: Sequence[StarRead]) -> StarRead | None:
    matches: Final = [read for read in star_reads if read.table == table]
    return max(matches, key=lambda read: len(read.joined)) if matches else None


def _joined_read_for(table: str, star_reads: Sequence[StarRead]) -> StarRead | None:
    return next((read for read in star_reads if table in read.joined), None)


@dataclass(frozen=True, slots=True)
class _Site:
    """One statement under rating, with what the rules need to know about it."""

    migration: str
    statement: str
    table: str
    context: UpgradeContext
    star: StarRead | None

    @property
    def where(self) -> str:
        return f" ({_inline_code(self.star.location)})" if self.star is not None else ""

    def rate(self, severity: str, effect: str) -> Finding:
        return Finding(
            severity=severity, migration=self.migration, table=self.table, statement=self.statement, effect=effect
        )

    def knows(self, column: str) -> bool:
        return self.context.knows_column(self.table, column)


def _rule_new_table(site: _Site) -> Finding | None:
    if _TRUNCATE.search(site.statement) is not None or _DROP_TABLE.search(site.statement) is not None:
        return None
    create: Final = _CREATE_TABLE.search(site.statement)
    if site.table not in site.context.fresh_tables:
        if create is None:
            return None
        if create.group("if_not_exists"):
            return site.rate(INFO, "Table already exists, so IF NOT EXISTS skips this definition.")
    # Even an empty referencing table takes a SHARE ROW EXCLUSIVE lock on its parent.
    if create is not None or _ALTER_TABLE.search(site.statement) is not None:
        parents: Final = (match.group("table") for match in _REFERENCE.finditer(site.statement))
        for parent in parents:
            if not parent or parent == site.table or parent in site.context.fresh_tables:
                continue
            if site.context.knows_table(parent):
                return site.rate(LOCK, f"Adding a foreign key can block writes to {_inline_code(parent)} until commit.")
    if create is not None:
        return site.rate(INFO, "New table. The previous version does not read or write it.")
    return site.rate(INFO, "Table is created by this same upgrade, so no old pod reads or writes it yet.")


def _rule_drop(site: _Site) -> Finding | None:
    dropped_tables: Final = _DROP_TABLE_LIST.search(site.statement)
    if dropped_tables is not None:
        listed: Final = _SCHEMA_PREFIX.sub("", dropped_tables.group("tables"))
        live: Final = frozenset(_identifiers(listed)) - site.context.fresh_tables
        if not live:
            return site.rate(INFO, "Drops a table created by this same upgrade, so no old pod reads or writes it.")
        if any(site.context.knows_table(table) for table in live):
            return site.rate(
                BREAKING, "Drops a table the previous version still queries. Old pods keep failing until they are gone."
            )
        if _CASCADE.search(site.statement) is not None:
            return site.rate(
                UNRATED,
                "Drops a table the previous version does not know, and `CASCADE` also drops the views that depend "
                "on it, which this report does not track. Read it before a rolling upgrade.",
            )
        return site.rate(INFO, "Drops a table the previous version does not know.")
    dropped: Final = tuple(match.group("column") for match in _DROP_COLUMN_NAME.finditer(site.statement))
    if not dropped:
        return None
    column: Final = next((column for column in dropped if site.knows(column)), dropped[0])
    if site.knows(column):
        return site.rate(
            BREAKING,
            f"Drops {_inline_code(column)}, which the previous version's client selects on every read of this table{site.where}. "
            "Old pods keep failing until they are gone; reconnecting does not help.",
        )
    return site.rate(INFO, f"Drops {_inline_code(column)}, a column the previous version does not know.")


def _rule_rename(site: _Site) -> Finding | None:
    renamed: Final = _RENAME_COLUMN.search(site.statement)
    if renamed is not None:
        old_name: Final = renamed.group("column")
        if site.knows(old_name):
            return site.rate(
                BREAKING,
                f"Renames {_inline_code(old_name)}, which the previous version still selects and writes by that name{site.where}. "
                "Old pods cannot recover on their own.",
            )
        return site.rate(INFO, f"Renames {_inline_code(old_name)}, a column the previous version does not know.")
    if _ALTER_TABLE.search(site.statement) is None or _RENAME_TABLE.search(site.statement) is None:
        return None
    if site.context.knows_table(site.table):
        return site.rate(BREAKING, "Renames a table the previous version still queries by its old name.")
    return site.rate(INFO, "Renames a table the previous version does not know.")


def _rule_not_null(site: _Site) -> Finding | None:
    if _ADD_COLUMN.search(site.statement) is not None and _adds_not_null_without_default(site.statement):
        return site.rate(BREAKING, "Adds a NOT NULL column with no default, so inserts from the previous version fail.")
    required: Final = [match.group("column") for match in _SET_NOT_NULL_COLUMN.finditer(site.statement)]
    if required:
        unguarded: Final = [
            column
            for column in required
            if not (
                known.required
                if (known := site.context.column(site.table, column)) is not None
                else (site.table, column) in site.context.defaulted_columns
            )
        ]
        if unguarded or site.context.schema is None:
            return site.rate(
                BREAKING,
                f"Requires {', '.join(_inline_code(column) for column in (unguarded or required))}, which the previous version may write as NULL. "
                "Those writes are now rejected.",
            )
        return site.rate(
            LOCK,
            "Rows the previous version writes already carry a value here, its own or the column's new default. "
            "The table is scanned under an exclusive lock to check existing rows, and the migration fails if one "
            "holds a NULL.",
        )
    return None


def _rule_type_change(site: _Site) -> Finding | None:
    altered: Final = list(_TYPE_CHANGE.finditer(site.statement))
    if not altered:
        return None
    changes: Final = [match for match in altered if site.knows(match.group("column"))]
    if not changes:
        return site.rate(INFO, "Changes the type of a column the previous version does not know.")
    narrowing: Final = [
        f"{_inline_code(match.group('column'))} to {match.group('type').upper()}"
        for match in changes
        if (known := site.context.column(site.table, match.group("column"))) is None
        or match.group("type").upper() not in WIDENING.get(known.prisma_type, frozenset())
    ]
    if narrowing:
        return site.rate(
            BREAKING,
            f"Changes {', '.join(narrowing)}, which the previous version's client cannot be shown to read. Its "
            "prepared plans are rejected once, and the retry may still fail to map the value.",
        )
    return site.rate(
        PREPARED_PLAN,
        "Widens a column's type. Every prepared query on the previous version that returns it is rejected with "
        "`cached plan must not change result type` until its connection is recreated, then reads it fine.",
    )


def _rule_constraint(site: _Site) -> Finding | None:
    if _ADD_CONSTRAINT.search(site.statement) is not None:
        if site.context.schema is None:
            return site.rate(
                WRITE_REJECT,
                "Adds a rule the previous version never enforced. Rows it writes that violate the rule are now "
                "rejected; whether any do depends on the data.",
            )
        checked: Final = [
            column for column in _constraint_columns(site.statement) if site.context.writes(site.table, column)
        ]
        if checked:
            return site.rate(
                WRITE_REJECT,
                f"Adds a rule on {', '.join(_inline_code(column) for column in checked)} that the previous version never enforced. Rows it writes "
                "that violate the rule are now rejected; whether any do depends on the data.",
            )
        if _NOT_VALID.search(site.statement) is not None:
            return site.rate(
                INFO, "Constraint on columns the previous version does not write, with no validation scan."
            )
        return site.rate(LOCK, "Validates the constraint against every existing row while holding the table lock.")
    if _UNIQUE_INDEX.search(site.statement) is None:
        return None
    has_expression: Final = any(_is_expression(element) for element in _index_elements(site.statement))
    covered: Final = _index_columns(site.statement)
    nulls_not_distinct: Final = _NULLS_NOT_DISTINCT.search(site.statement) is not None
    if not covered and not has_expression:
        return None
    # Under the default NULLS DISTINCT, a plain column the old pods leave NULL keeps their rows from colliding.
    if not nulls_not_distinct and not all(site.context.writes(site.table, column) for column in covered):
        return None
    if not nulls_not_distinct and site.context.replaced_key(site.table, covered):
        return None  # the key it replaces already rejected everything this one does
    if has_expression:
        return site.rate(
            WRITE_REJECT,
            "Makes a key that includes an expression unique, which the previous version never enforced. An expression "
            "can turn a value the old pods leave NULL into one that collides, so duplicate rows they write may be "
            "rejected; whether any are depends on the data.",
        )
    return site.rate(
        WRITE_REJECT,
        f"Makes {', '.join(_inline_code(column) for column in covered)} unique, which the previous version never enforced. Duplicate rows it "
        "writes are now rejected; whether any are depends on the data.",
    )


def _rule_whole_row_read(site: _Site) -> Finding | None:
    if _ADD_COLUMN.search(site.statement) is None or site.star is None:
        return None
    return site.rate(
        PREPARED_PLAN,
        f"Read whole-row by {_inline_code(_shape(site.star))}{site.where}, so the prepared plans cached on the previous "
        "version's pooled connections are rejected with `cached plan must not change result type` until those "
        "connections are recreated.",
    )


def _rule_lock(site: _Site) -> Finding | None:
    if _CREATE_INDEX.search(site.statement) is not None and _CONCURRENTLY.search(site.statement) is None:
        joined: Final = _joined_read_for(site.table, site.context.star_reads)
        read_note: Final = (
            f" The table is joined by {_inline_code(_shape(joined))} ({_inline_code(joined.location)}), so that read waits too."
            if joined is not None
            else ""
        )
        return site.rate(
            LOCK,
            "Blocks writes to the table (reads continue) until the index is built; the wait scales with the "
            f"table's size.{read_note}",
        )
    if _UPDATE.search(site.statement) is not None:
        return site.rate(LOCK, "Rewrites existing rows, so it holds row locks for as long as the backfill runs.")
    return None


def _rule_other_objects(site: _Site) -> Finding | None:
    if _DROP_VIEW.search(site.statement) is not None:
        return site.rate(
            BREAKING,
            "Drops a view. This report does not track which views the previous version queries, so treat it as "
            "still in use.",
        )
    dropped: Final = _DROP_TYPE.search(site.statement)
    renamed: Final = _RENAME_TYPE.search(site.statement)
    types: Final = (
        _identifiers(dropped.group("types")) if dropped is not None else (renamed.group("type"),) if renamed else ()
    )
    if not types:
        return None
    enums: Final = site.context.base_enums
    if enums is None or any(name in enums for name in types):
        return site.rate(BREAKING, "Drops or renames a type the previous version's schema still declares.")
    return site.rate(INFO, "Drops or renames a type the previous version does not know.")


def _rule_delete(site: _Site) -> Finding | None:
    truncated: Final = _TRUNCATE_LIST.search(site.statement)
    if truncated is not None:
        listed: Final = _ONLY.sub("", _SCHEMA_PREFIX.sub("", truncated.group("tables")))
        # CASCADE also empties every table that references a target, and those are not named here.
        targets: Final = frozenset() if _CASCADE.search(site.statement) else frozenset(_identifiers(listed))
        if targets and targets <= site.context.fresh_tables:
            return site.rate(INFO, "Empties tables created by this same upgrade, so no old pod reads or writes them.")
        if targets and not any(site.context.knows_table(table) for table in targets):
            return site.rate(INFO, "Empties tables the previous version's schema does not declare.")
        return site.rate(
            LOCK,
            "Empties the table under an exclusive lock, so reads and writes wait, and rows the previous version "
            "wrote are gone.",
        )
    if _DELETE.search(site.statement) is not None:
        if not site.context.knows_table(site.table):
            return site.rate(INFO, "Deletes rows from a table the previous version's schema does not declare.")
        return site.rate(LOCK, "Deletes existing rows, so it holds row locks for as long as the delete runs.")
    return None


# Statement kinds that add something, or change nothing an old pod reads or writes.
_HARMLESS: Final = re.compile(
    r"""\s*(?:$|(?:END|DO|DECLARE|RAISE|RETURN|NULL|EXCEPTION|WHEN|PERFORM|SELECT|GRANT|COMMENT\s+ON)\b
    |SET\s+(?:LOCAL\s+)?(?:lock_timeout|statement_timeout)\b
    |CREATE\s+(?:TYPE|TABLE|SEQUENCE|EXTENSION|(?:UNIQUE\s+)?INDEX)\b
    |CREATE\s+(?:OR\s+REPLACE\s+)?(?:FUNCTION|PROCEDURE|(?:MATERIALIZED\s+)?VIEW)\b
    |(?:DROP|ALTER)\s+INDEX\b
    |ALTER\s+TYPE\s+\S+\s+ADD\s+VALUE\b
    |ALTER\s+TABLE\b)""",
    re.IGNORECASE | re.VERBOSE | re.DOTALL,
)
_BLOCK_OPENER: Final = re.compile(r"\s*(?:BEGIN|IF|ELSIF|ELSE|FOR|WHILE|LOOP)\b", re.IGNORECASE)
_BLOCK_GUARD: Final = re.compile(
    r"\s*(?:(?P<bare>BEGIN|ELSE|LOOP)|(?P<condition>IF|ELSIF)|(?P<loop>FOR|WHILE))\b", re.IGNORECASE
)
_GUARD_TOKEN: Final = re.compile(r"[()]|\b(?:CASE|END|THEN|LOOP)\b", re.IGNORECASE)
_GUARD_DEPTH: Final = MappingProxyType({"(": 1, "CASE": 1, ")": -1, "END": -1})


def _guard_end(bare: str, start: int, terminator: str) -> int | None:
    """Where a guard's condition ends: its terminator outside every parenthesis and CASE expression."""
    tokens: Final = tuple(_GUARD_TOKEN.finditer(bare, start))
    depths: Final = accumulate(
        (_GUARD_DEPTH.get(token.group().upper(), 0) for token in tokens), lambda depth, step: max(depth + step, 0)
    )
    return next(
        (token.end() for token, depth in zip(tokens, depths) if depth == 0 and token.group().upper() == terminator),
        None,
    )


def _innermost(statement: str) -> str:
    """The statement a PL/pgSQL block opener guards: `IF ... THEN <statement>` runs `<statement>`."""
    bare: Final = _QUOTED_TEXT.sub(lambda quoted: "_" * len(quoted.group()), statement)
    guard: Final = _BLOCK_GUARD.match(bare)
    if guard is None:
        return statement
    end: Final = (
        guard.end()
        if guard.group("bare")
        else _guard_end(bare, guard.end(), "THEN" if guard.group("condition") else "LOOP")
    )
    return statement if end is None else _innermost(statement[end:])


_ALTER_TABLE_HEAD: Final = re.compile(
    r'\s*ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?(?:"[^"]*"|\w+)(?:\.(?:"[^"]*"|\w+))?\s*', re.IGNORECASE
)
_INNER_PARENS: Final = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
# The ALTER TABLE clauses the rules above rate; any other clause is one nobody has looked at.
_RATED_CLAUSE: Final = re.compile(
    r"""\s*(?:ADD\b(?!\s+GENERATED\b)
    |DROP\s+(?!CONSTRAINT\b|EXPRESSION\b|IDENTITY\b)
    |RENAME\b
    |ALTER\s+(?:COLUMN\s+)?\S+\s+(?:SET\s+DEFAULT|DROP\s+DEFAULT|SET\s+NOT\s+NULL|DROP\s+NOT\s+NULL|TYPE|SET\s+DATA\s+TYPE)\b)""",
    re.IGNORECASE | re.VERBOSE,
)


UNRATED_CLAUSE_NOTE: Final = "Another clause of this statement has no rule, so read the whole statement."


def _strip_parens(text: str) -> str:
    stripped: Final = _INNER_PARENS.sub("", text)
    return stripped if stripped == text else _strip_parens(stripped)


def _rule_unrated_clause(site: _Site) -> Finding | None:
    """One ALTER TABLE can carry many clauses, so a clause no rule covers must not hide behind one that is rated."""
    statement: Final = _innermost(site.statement)
    head: Final = _ALTER_TABLE_HEAD.match(statement)
    if head is None:
        return None
    flat: Final = _strip_parens(_QUOTED_TEXT.sub("_", statement[head.end() :]))
    if all(_RATED_CLAUSE.match(clause) is not None for clause in flat.split(",")):
        return None
    return site.rate(
        UNRATED, "Has an `ALTER TABLE` clause no rule covers, so it is not rated. Read it before a rolling upgrade."
    )


def _rule_unique_key_drop(site: _Site) -> Finding | None:
    tables: Final = (site.context.base_unique_tables.get(name) for name in dropped_index_names(site.statement))
    table: Final = next((table for table in tables if table is not None and site.context.knows_table(table)), None)
    if table is None:
        return None
    return site.rate(
        WRITE_REJECT,
        f"Drops a unique key of {_inline_code(table)}. An upsert from the previous version that names its columns "
        "in `ON CONFLICT` is rejected, and one that does not can insert a duplicate.",
    )


def _rule_rest(site: _Site) -> Finding:
    if _ADD_COLUMN.search(site.statement) is not None:
        return site.rate(INFO, "Adds a nullable column to a table the previous version does not read whole-row.")
    if _INSERT.search(site.statement) is not None:
        return site.rate(INFO, "Inserts rows. The previous version is not affected.")
    if _HARMLESS.match(_innermost(site.statement)) is not None:
        return site.rate(INFO, "No effect on the previous version.")
    return site.rate(UNRATED, "No rule covers this statement, so it is not rated. Read it before a rolling upgrade.")


RULES: Final = (
    _rule_drop,
    _rule_rename,
    _rule_not_null,
    _rule_type_change,
    _rule_constraint,
    _rule_whole_row_read,
    _rule_lock,
    _rule_other_objects,
    _rule_delete,
    _rule_unique_key_drop,
    _rule_unrated_clause,
)


def classify(migration: str, statement: str, context: UpgradeContext) -> Finding:
    """Rate one statement by what it does to a pod still running the base version."""
    table: Final = statement_table(statement)
    site: Final = _Site(migration, statement, table, context, _star_read_for(table, context.star_reads))
    new_table: Final = _rule_new_table(site)
    if new_table is not None:
        return new_table
    findings: Final = tuple(found for rule in RULES if (found := rule(site)) is not None)
    worst: Final = min(findings, key=lambda finding: SEVERITY_ORDER.index(finding.severity), default=_rule_rest(site))
    if worst.severity == UNRATED or all(finding.severity != UNRATED for finding in findings):
        return worst
    return replace(worst, effect=f"{worst.effect} {UNRATED_CLAUSE_NOTE}")


def _adds_not_null_without_default(statement: str) -> bool:
    """True when any `ADD COLUMN` clause of the statement is NOT NULL and has no DEFAULT of its own."""
    return any(
        _NOT_NULL.search(clause) is not None and _DEFAULT.search(clause) is None
        for clause in _CLAUSE_SPLIT.split(statement)
        if _ADD_COLUMN.search(clause) is not None
    )


def _context_for(
    statements: Sequence[str],
    fresh_tables: frozenset[str],
    star_reads: tuple[StarRead, ...],
    schema: Schema | None,
    defaulted: frozenset[tuple[str, str]],
    base_unique: Mapping[str, tuple[str, tuple[str, ...]]],
    base_enums: frozenset[str] | None = None,
    base_unique_tables: Mapping[str, str] = MappingProxyType({}),
) -> UpgradeContext:
    dropped: Final = frozenset(chain.from_iterable(dropped_index_names(statement) for statement in statements))
    return UpgradeContext(
        fresh_tables, star_reads, schema, dropped, defaulted, base_unique, base_enums, base_unique_tables
    )


def _classify_in_order(
    migrations: Mapping[str, tuple[str, ...]], context: UpgradeContext, existing: frozenset[str]
) -> Iterator[Finding]:
    live: Mapping[str, bool] = dict.fromkeys(existing, False)  # rebind-ok: each statement sees the prior table state
    for name, statements in migrations.items():
        for statement in statements:
            after: Final = _after_table_statement(live, statement)
            creating: Final = _CREATE_TABLE.match(_innermost(statement).lstrip())
            visible: Final = after if creating is not None else live
            fresh: Final = frozenset(table for table, new in visible.items() if new)
            target: Final = creating.group("table") if creating is not None else ""
            current: Final = fresh - {target} if target in live else fresh
            yield classify(name, statement, replace(context, fresh_tables=current))
            live = after


def build_report(repo: Path, base: str, head: str) -> Report:
    base_names: Final = frozenset(migration_names(repo, base))
    new_names: Final = tuple(name for name in migration_names(repo, head) if name not in base_names)
    # The plans that break are the ones the old pods hold, so the queries that matter are the base version's.
    star_reads: Final = discover_star_reads(repo, base)

    statements_by_migration: Final = MappingProxyType(
        {name: split_statements(sql) for name in new_names if (sql := read_migration(repo, head, name)) is not None}
    )
    all_statements: Final = tuple(chain.from_iterable(statements_by_migration.values()))
    schema: Final = load_base_schema(repo, base)
    history: Final = _base_statements(repo, base, sorted(base_names))
    existing: Final = frozenset(reduce(_after_table_statement, history, {})) | frozenset(schema or ())
    defaulted: Final = _defaulted_columns(all_statements)
    index_statements: Final = tuple(sql for sql in history if "INDEX" in sql.upper())

    # Every new migration is applied in one deploy, so an index dropped in one file is gone for all of them.
    context: Final = _context_for(
        all_statements,
        frozenset(),
        star_reads,
        schema,
        defaulted,
        unique_indexes(index_statements),
        load_base_enums(repo, base),
        unique_index_tables(index_statements),
    )
    findings: Final = tuple(_classify_in_order(statements_by_migration, context, existing))
    ranked: Final = sorted(findings, key=lambda finding: (SEVERITY_ORDER.index(finding.severity), finding.migration))
    return Report(
        base=base,
        head=head,
        migrations=new_names,
        findings=tuple(ranked),
        star_reads=star_reads,
        schema_tables=None if schema is None else len(schema),
    )


PROCEDURE: Final = MappingProxyType(
    {
        BREAKING: (
            "**Do not run the old and new versions side by side.** Take the previous version out of service before "
            "the new version applies these migrations, or split the change across two releases."
        ),
        WRITE_REJECT: (
            "Writes from the previous version that break the new rule are rejected until those pods are gone. Confirm "
            "the previous version already satisfies it on your data; if you cannot, do not overlap the two versions."
        ),
        PREPARED_PLAN: (
            "Expect the queries cited above to fail on pods still running the previous version until their pooled "
            "connections are recreated. LiteLLM recreates them on the first such failure as of `1.98.0`; on older "
            "versions, or to avoid the failures entirely, set `general_settings.database_disable_prepared_statements: "
            "true` before upgrading, or drain the old pods before the new ones migrate."
        ),
        LOCK: "Apply these migrations in a maintenance window, or during a traffic trough, and watch for lock waits.",
        UNRATED: (
            "This report has no rule for the statements marked UNRATED. Read each one and decide whether a pod on "
            "the previous version can run alongside it before you start a rolling upgrade."
        ),
        INFO: "Safe to apply during a rolling upgrade.",
    }
)


def _cited_reads(report: Report) -> tuple[StarRead, ...]:
    """The whole-row reads that actually bear on this release, one per table."""
    tables: Final = {finding.table for finding in report.findings if finding.severity != INFO}
    representatives: Final = (_star_read_for(table, report.star_reads) for table in sorted(tables))
    return tuple(read for read in representatives if read is not None)


def _inline_code(value: str) -> str:
    text: Final = " ".join(value.split()).replace("|", "\\|")
    fence: Final = "`" * (1 + max((len(run) for run in re.findall(r"`+", text)), default=0))
    padding: Final = " " if "`" in text else ""
    return f"{fence}{padding}{text}{padding}{fence}"


def _evidence_line(report: Report) -> str:
    schema_note: Final = (
        f"no `schema.prisma` at {_inline_code(report.base)}, so drops, renames and constraints are rated as if the previous "
        "version used every column"
        if report.schema_tables is None
        else f"columns the previous version uses: `schema.prisma` at {_inline_code(report.base)} ({report.schema_tables} tables)"
    )
    cited: Final = _cited_reads(report)
    shapes: Final = ", ".join(
        sorted(
            {
                f"{_inline_code(_shape(read))} on {_inline_code(read.table)} ({_inline_code(read.location)})"
                for read in cited
            }
        )
    )
    reads_note: Final = (f"whole-row reads: {shapes}",) if cited else ()
    return f"<sub>Evidence: {'; '.join((schema_note, *reads_note))}.</sub>"


def render_markdown(report: Report) -> str:
    if not report.migrations:
        return f"## Database Schema Changes\n\nNo database schema changes since {_inline_code(report.base)}.\n"

    count: Final = len(report.migrations)
    notable: Final = tuple(finding for finding in report.findings if finding.severity != INFO)
    rows: Final = tuple(
        f"| **{SEVERITY_LABEL[finding.severity]}** | {_inline_code(finding.migration)} | {_inline_code(_clip(finding.statement))} | "
        f"{finding.effect} |"
        for finding in notable[:MAX_ROWS]
    )
    overflow: Final = (
        (
            (
                f"| | | | ...and {len(notable) - MAX_ROWS} more, worst first. Run "
                f"{_inline_code(f'python3 litellm/scripts/ci_cd/migration_impact.py --base {report.base} --head {report.head}')} for the full list. |"
            ),
        )
        if len(notable) > MAX_ROWS
        else ()
    )
    worst: Final = report.worst
    quiet: Final = (
        ("| **INFO** | - | - | Nothing in this release affects a pod running the previous version. |",)
        if worst is None or worst == INFO
        else ()
    )
    lines: Final = (
        "## Database Schema Changes",
        "",
        (
            f"This release adds **{count} migration{'' if count == 1 else 's'}** to `litellm-proxy-extras`, applied by "
            f"the first pod that boots (`prisma migrate deploy`). Rated against a pod still running {_inline_code(report.base)}:"
        ),
        "",
        "| | Migration | Statement | Effect on pods still on the previous version |",
        "|:--:|:--|:--|:--|",
        *rows,
        *overflow,
        *quiet,
        "",
        PROCEDURE[worst or INFO],
        "",
        _evidence_line(report),
        "",
    )
    return "\n".join(lines)


_DDL_START: Final = re.compile(
    r"\b(?:ALTER\s+TABLE|(?:CREATE|DROP)\s+TRIGGER|CREATE\s+(?:UNIQUE\s+)?INDEX|CREATE\s+TABLE|DROP\s+TABLE|DROP\s+INDEX|UPDATE|INSERT\s+INTO)\b",
    re.IGNORECASE,
)
MAX_ROWS: Final = 20


def _clip(statement: str, limit: int = 90) -> str:
    """Render a statement for the table: the DDL itself, clipped, without its `DO $$` preamble."""
    match: Final = None if _BLOCK_OPENER.match(statement) is None else _DDL_START.search(statement)
    ddl: Final = statement[match.start() :] if match is not None else statement
    clipped: Final = ddl if len(ddl) <= limit else f"{ddl[: limit - 1]}…"
    return clipped


def render_json(report: Report) -> str:
    payload: Final = {
        "base": report.base,
        "head": report.head,
        "worst_severity": report.worst,
        "schema_tables": report.schema_tables,
        "migrations": list(report.migrations),
        "findings": [finding.as_dict() for finding in report.findings],
        "star_reads": [
            {"table": read.table, "alias": read.alias, "joined": list(read.joined), "location": read.location}
            for read in report.star_reads
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def default_base(repo: Path, head: str) -> str:
    """The newest stable release reachable from `head`, which is what an operator upgrades from.

    Pre-release tags are skipped: a release cut on top of `v1.102.0-rc.2` still has to tell the
    operator what changed since the last version they could have been running.
    """
    # Version order, not date order: a backport release branch reaches only its own line's tags,
    # and two tags cut in the same second sort arbitrarily by date.
    listing: Final = _git_or_none(repo, "tag", "--merged", head, "--sort=-v:refname")
    head_sha: Final = (_git_or_none(repo, "rev-parse", head) or "").strip()
    for line in (listing or "").splitlines():
        tag = line.strip()
        if not _STABLE_TAG.match(tag):
            continue
        tagged = (_git_or_none(repo, "rev-list", "-n", "1", tag) or "").strip()
        if tagged and tagged != head_sha:
            return tag
    described: Final = _git_or_none(repo, "describe", "--tags", "--abbrev=0", f"{head}^")
    if described is None or not described.strip():
        raise GitError(f"found no release tag before {head}; pass --base explicitly (the checkout may lack tags)")
    return described.strip()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser: Final = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", help="ref of the version being upgraded FROM (default: the tag before --head)")
    parser.add_argument("--head", default="HEAD", help="ref of the version being upgraded TO (default: HEAD)")
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[3]), help="path to the repository")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--output", help="write the report here instead of stdout")
    parser.add_argument(
        "--fail-on",
        choices=(BREAKING, WRITE_REJECT, PREPARED_PLAN, LOCK, UNRATED),
        help="exit 1 when a finding at this severity or worse is present",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args: Final = parse_args(argv)
    repo: Final = Path(args.repo)
    try:
        base: Final = args.base or default_base(repo, args.head)
        report: Final = build_report(repo, base, args.head)
    except GitError as error:
        sys.stderr.write(f"migration impact report skipped: {error}\n")
        return 2

    rendered: Final = render_markdown(report) if args.format == "markdown" else render_json(report)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)

    worst: Final = report.worst
    if args.fail_on and worst is not None and SEVERITY_ORDER.index(worst) <= SEVERITY_ORDER.index(args.fail_on):
        sys.stderr.write(f"migration impact: found {worst} changes between {base} and {args.head}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
