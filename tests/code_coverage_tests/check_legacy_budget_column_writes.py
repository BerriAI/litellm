#!/usr/bin/env python3
"""Fails when a change adds a write of a legacy budget column outside ``litellm/proxy/applied_budgets``.

The legacy columns are the ones ``schema.prisma`` marks with ``// applied-budgets-legacy``. A write site is a Prisma
``create``, ``create_many``, ``update``, ``update_many``, or ``upsert`` on a marked table, or on a table the call does not name, whose literal ``data`` names
a marked column, or a SQL string or ``.sql`` file that updates or inserts a marked column of a marked table, or of a table whose name is
filled in at runtime. Each
file under ``litellm/`` that changed since ``--base=<git ref>`` may not hold more write sites than it did there.
A ``data`` mapping built at runtime is not seen.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final, NamedTuple

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
SCHEMA: Final = REPO_ROOT / "litellm/proxy/schema.prisma"
MARKER: Final = "// applied-budgets-legacy"
SHARED: Final = "litellm/proxy/applied_budgets/"
UNKNOWN_TABLE: Final = "a table named at runtime"
WRITES: Final = frozenset({"create", "create_many", "update", "update_many", "upsert"})

_MODEL: Final = re.compile(r"^model (\w+) \{")
_FIELD: Final = re.compile(r"^\s+(\w+)\s")
_STATEMENT: Final = re.compile(
    r"\b(?:UPDATE|INSERT\s+INTO)\s+(?:ONLY\s+)?\"?(LiteLLM_\w+|\{\w+\})\"?(.*?)(?=\bUPDATE\b|\bINSERT\s+INTO\b|;|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_SET: Final = re.compile(r"\bSET\b(.*?)(?=\bWHERE\b|\bFROM\b|\bRETURNING\b|\Z)", re.IGNORECASE | re.DOTALL)
_INSERTED: Final = re.compile(r"^\s*(?:AS\s+\w+\s*)?\(([^)]*)\)", re.IGNORECASE)


_SET_FRAGMENT: Final = re.compile(r"^\s*SET\b(.*)", re.IGNORECASE | re.DOTALL)


def _assigns(column: str) -> str:
    return rf"(?:(?<![\w.]){column}|\"{column}\")\s*=(?!=)"


class Site(NamedTuple):
    path: str
    line: int
    table: str
    column: str


def legacy_columns(schema: str) -> Mapping[str, frozenset[str]]:
    found: Final[dict[str, set[str]]] = {}  # mutable-ok: filled while reading the schema once
    model: str | None = None  # rebind-ok: tracks the model the current line belongs to
    for line in schema.splitlines():
        opened = _MODEL.match(line)
        if opened is not None:
            model = opened.group(1)
        elif line.startswith("}"):
            model = None
        elif model is not None and MARKER in line and (field := _FIELD.match(line)) is not None:
            found.setdefault(model, set()).add(field.group(1))
    return MappingProxyType({table: frozenset(columns) for table, columns in found.items()})


def _sql_sites(path: str, line: int, sql: str, legacy: Mapping[str, frozenset[str]]) -> Iterator[Site]:
    tables: Final = {table.lower(): table for table in legacy}
    every: Final = frozenset().union(*legacy.values())
    fragment: Final = _SET_FRAGMENT.match(sql)
    if fragment is not None and any(re.search(_assigns(column), fragment.group(1)) for column in every):
        yield Site(
            path, line, UNKNOWN_TABLE, next(c for c in sorted(every) if re.search(_assigns(c), fragment.group(1)))
        )
        return
    for statement in _STATEMENT.finditer(sql):
        named_table = statement.group(1)
        table = UNKNOWN_TABLE if named_table.startswith("{") else tables.get(named_table.lower())
        if table is None:
            continue
        columns = every if table == UNKNOWN_TABLE else legacy[table]
        rest = statement.group(2)
        inserted = _INSERTED.match(rest)
        assigned = " ".join(found.group(1) for found in _SET.finditer(rest))
        for column in sorted(columns):
            named = rf"(?<![\w.]){column}\b|\"{column}\""
            if (inserted is not None and re.search(named, inserted.group(1))) or re.search(_assigns(column), assigned):
                yield Site(path, line, table, column)
                break


def _literal_keys(node: ast.expr) -> Iterator[str]:
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                yield key.value
            yield from _literal_keys(value)
    elif isinstance(node, (ast.List, ast.Tuple)):
        for item in node.elts:
            yield from _literal_keys(item)


def _receiver_names(node: ast.expr) -> Iterator[str]:
    if isinstance(node, ast.Attribute):
        yield node.attr.lower()
        yield from _receiver_names(node.value)
    elif isinstance(node, ast.Name):
        yield node.id.lower()


def _text(node: ast.expr) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(part.value if isinstance(part, ast.Constant) else "{interpolated}" for part in node.values)  # type: ignore[misc]  # constant parts of an f-string are str
    return None


def python_sites(path: str, source: str, legacy: Mapping[str, frozenset[str]]) -> tuple[Site, ...]:
    try:
        tree: Final = ast.parse(source)
    except SyntaxError:
        return ()
    accessors: Final = {table.lower(): table for table in legacy}
    every: Final = frozenset().union(*legacy.values())
    sites: Final[list[Site]] = []  # mutable-ok: collected over one walk of the tree
    inside_fstring: Final = {
        id(part) for node in ast.walk(tree) if isinstance(node, ast.JoinedStr) for part in ast.walk(node)
    } - {id(node) for node in ast.walk(tree) if isinstance(node, ast.JoinedStr)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in WRITES:
            names = tuple(_receiver_names(node.func.value))
            table = next(
                (accessors[name] for name in names if name in accessors),
                None if any(name.startswith("litellm_") for name in names) else UNKNOWN_TABLE,
            )
            data = next((keyword.value for keyword in node.keywords if keyword.arg == "data"), None)
            if table is not None and data is not None:
                written = sorted((every if table == UNKNOWN_TABLE else legacy[table]).intersection(_literal_keys(data)))
                if written:
                    sites.append(Site(path, node.lineno, table, written[0]))
        elif isinstance(node, (ast.Constant, ast.JoinedStr)) and id(node) not in inside_fstring:
            text = _text(node)
            if text is not None:
                sites.extend(_sql_sites(path, node.lineno, text, legacy))
    return tuple(sites)


def sites_in(path: str, source: str, legacy: Mapping[str, frozenset[str]]) -> tuple[Site, ...]:
    if path.endswith(".py"):
        return python_sites(path, source, legacy)
    return tuple(_sql_sites(path, 1, source, legacy))


def _git(args: Sequence[str]) -> str | None:
    proc: Final = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)
    return proc.stdout if proc.returncode == 0 else None


def changed_files(base: str) -> tuple[str, ...]:
    listed: Final = _git(["diff", "--name-only", "--diff-filter=ACMR", base, "--", "litellm"])
    if listed is None:
        raise SystemExit(f"cannot diff against {base}")
    return tuple(
        path
        for path in listed.splitlines()
        if path.endswith((".py", ".sql")) and not path.startswith(SHARED) and "/migrations/" not in path
    )


def added_sites(base: str, legacy: Mapping[str, frozenset[str]]) -> tuple[tuple[str, int, tuple[Site, ...]], ...]:
    grown: Final[list[tuple[str, int, tuple[Site, ...]]]] = []  # mutable-ok: one entry per file that grew
    for path in changed_files(base):
        current = REPO_ROOT / path
        if not current.is_file():
            continue
        now = sites_in(path, current.read_text(encoding="utf-8"), legacy)
        before = len(sites_in(path, _git(["show", f"{base}:{path}"]) or "", legacy))
        if len(now) > before:
            grown.append((path, before, now))
    return tuple(grown)


def main(argv: Sequence[str] | None = None) -> int:
    parser: Final = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    args: Final = parser.parse_args(argv)
    legacy: Final = legacy_columns(SCHEMA.read_text(encoding="utf-8"))
    if not legacy:
        raise SystemExit(f"{SCHEMA} marks no column with {MARKER}")
    grown: Final = added_sites(args.base, legacy)
    for path, before, now in grown:
        print(f"{path}: {len(now)} legacy budget column write sites, {before} at {args.base}")
        for site in now:
            print(f"  {site.path}:{site.line} writes {site.table}.{site.column}")
    if grown:
        print(
            "\nWrite budget limits and spend through litellm/proxy/applied_budgets"
            " (apply_entity_limits, add_linked_spend, and the functions beside them), which keeps the applied"
            " budget and the legacy column in step for every migration mode."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
