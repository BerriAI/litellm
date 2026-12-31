#!/usr/bin/env python3
"""Fail CI on reads of tables that grow with traffic when nothing bounds the rows they read.

One admin page load or one background flush that reads every row of a growing table pins Postgres.
Reported under litellm/: a Prisma `find_many` or `count` on a growing table with no `take=` (one that can
be None, such as a mapping `.get` with no default or a call whose return annotation allows None, is no
bound) and a `group_by`, each with no equality filter on a column `litellm/proxy/schema.prisma` declares
unique by itself, and SQL that reads a growing table with neither a `LIMIT` on a non-aggregate statement
nor an equality on such a column in every `OR` branch of a filter. `LIMIT ALL` and `LIMIT NULL` are no
limit, and row-collecting aggregates such as `array_agg` count as aggregates like `COUNT`. SQL is read from
Python string literals, the `.sql` files under litellm/rust, and the string literals and `concat!` calls of
the `.rs` files there outside `tests/` directories and `#[cfg(test)]` modules. A Python f-string slot or
concatenated value in table position counts as the table it names when it resolves to string constants
(module, imported, class, and record values, and every entry of a mapping indexed by an unknown key).
Postgres folds an unquoted name to lowercase, so a mixed-case table counts only double-quoted, which keeps
prose that names a table from reading as SQL. Unique expression indexes the schema cannot declare,
`LOWER(column)`, come from the migrations. A view whose `CREATE VIEW` (in the scanned sources or the
migrations) reads a growing table without a bound grows too: one that aggregates it reads every row on each
read, so only a marker accepts a read of it, while one that only filters or projects is bounded by a `LIMIT`
or an equality on a column unique in every growing table it reads, and a materialized one by a `LIMIT`.
Receivers resolve through repositories, helper functions and the tuples they return, `self` attributes,
local names, FastAPI `Depends` providers, and the call sites, in any module that imports it, of a function
that takes the table as an argument. A receiver that can be one of several tables is checked against each,
and one that does not resolve is skipped.
Record a real bound with `# bounded-read-ok: <reason>` (`// bounded-read-ok: <reason>` in Rust) on the
reported line or alone on the line above, or with `-- bounded-read-ok: <reason>` anywhere in a `.sql` file.

Existing findings live in `unbounded_reads_baseline.txt`, keyed without line numbers. A finding the
baseline lacks fails the run, as does an entry no finding matches; `--update-baseline` rewrites it.

Usage: python check_unbounded_reads.py [--update-baseline] [--baseline FILE] [--schema FILE]
       [--migrations DIR] [files-or-dirs...]
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import tokenize
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import cache, reduce
from itertools import accumulate, chain, groupby, takewhile
from pathlib import Path
from types import MappingProxyType
from typing import Final, TypeAlias, TypeVar

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_TARGETS: Final = ("litellm",)
SQL_ROOTS: Final = ("litellm/rust",)
DEFAULT_SCHEMA: Final = REPO_ROOT / "litellm" / "proxy" / "schema.prisma"
DEFAULT_MIGRATIONS: Final = REPO_ROOT / "litellm" / "proxy-extras" / "litellm_proxy_extras" / "migrations"
DEFAULT_BASELINE: Final = Path(__file__).resolve().with_name("unbounded_reads_baseline.txt")
MODULE_SCOPE: Final = "<module>"
SQL_FILE_SCOPE: Final = "<file>"
BASELINE_HEADER: Final = (
    "# Grandfathered findings of check_unbounded_reads.py: path scope kind table subject occurrence.\n"
    "# Fix a site and delete its line; regenerate with `check_unbounded_reads.py --update-baseline`.\n"
)

GROWING_TABLES: Final = frozenset(
    {
        "LiteLLM_SpendLogs",
        "LiteLLM_SpendLogDelivery",
        "LiteLLM_SpendLogToolIndex",
        "LiteLLM_SpendLogGuardrailIndex",
        "LiteLLM_EndUserTable",
        "LiteLLM_VerificationToken",
        "LiteLLM_UserTable",
        "LiteLLM_AuditLog",
        "LiteLLM_ErrorLogs",
    }
)
GROWING_PATTERN: Final = re.compile(r"LiteLLM_Daily\w+")
PASS_THROUGH_REPOSITORIES: Final = frozenset({"BaseRepository", "PrismaTableRepository"})
EQUALITY_OPERATORS: Final = frozenset({"equals", "in"})
READ_METHODS: Final = frozenset({"find_many", "count", "group_by"})
TAKE_BOUNDED: Final = frozenset({"find_many", "count"})
READ_CALL: Final = re.compile(r"\.(?:find_many|count|group_by)\s*\(")
NON_METHOD_DECORATORS: Final = frozenset({"staticmethod", "classmethod"})
PARAMETER_DEFAULTS: Final = frozenset({"Query", "Body", "Field", "Param", "Path", "Header", "Form"})
PARENS: Final = frozenset({"(", ")"})
TABLE_PROPERTY: Final = "table"
MAX_RESOLUTION_DEPTH: Final = 32
MIN_REASON_LEN: Final = 3
SLOT: Final = "\x00"
NEVER: Final = r"(?!x)x"

MARKER: Final = re.compile(r"#\s*bounded-read-ok(?::[ \t]*(?P<reason>[^#]*))?")
SQL_MARKER: Final = re.compile(r"--\s*bounded-read-ok(?::[ \t]*(?P<reason>[^\n]*))?")
RUST_MARKER: Final = re.compile(r"//\s*bounded-read-ok(?::[ \t]*(?P<reason>[^\n]*))?")

RUST_TOKEN: Final = re.compile(
    r"(?P<comment>//[^\n]*|/\*(?:[^/*]|/(?!\*)|\*(?!/)|/\*(?:[^*]|\*(?!/))*\*/)*\*/)"
    r'|(?P<raw>[bc]?r(?P<hashes>#*)"(?P<raw_text>.*?)"(?P=hashes))'
    r'|(?P<plain>[bc]?"(?P<text>(?:[^"\\]|\\.)*)")'
    r"|(?P<char>'(?:[^'\\\n]|\\(?:x[0-9A-Fa-f]{2}|u\{[0-9A-Fa-f]{1,6}\}|.))')"
    r"|(?P<word>[A-Za-z_]\w*!?)"
    r"|(?P<punct>\S)",
    re.DOTALL,
)
RUST_ESCAPE: Final = re.compile(
    r"\\(?:\n\s*|x(?P<byte>[0-9A-Fa-f]{2})|u\{(?P<code>[0-9A-Fa-f]{1,6})\}|(?P<char>.))", re.DOTALL
)
RUST_ESCAPES: Final = MappingProxyType({"n": "\n", "r": "\r", "t": "\t", "0": "\0"})
RUST_TEST_ATTRIBUTE: Final = ("#", "[", "cfg", "(", "test", ")", "]")
RUST_TEST_INNER_ATTRIBUTE: Final = ("#", "!", "[", "cfg", "(", "test", ")", "]")
RUST_TEST_MODULE: Final = re.compile(
    r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]\s*(?:#\s*\[[^\]]*\]\s*)*(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+(\w+)\s*;"
)
RUST_SKIPPED_DIRECTORIES: Final = frozenset({"tests", "target"})
RUST_MODULE_ROOTS: Final = frozenset({"lib.rs", "main.rs", "mod.rs"})
RUST_SCOPED_ITEMS: Final = frozenset({"fn", "mod", "trait", "impl", "macro_rules!"})
RUST_ITEM_BOUNDARIES: Final = frozenset({"{", "}", ";", "]", "unsafe", "default"})
OPENERS: Final = frozenset({"(", "[", "{"})
CLOSERS: Final = frozenset({")", "]", "}"})

CLASS_DEFINITION: Final = re.compile(r"^[ \t]*class[ \t]+(\w+)", re.MULTILINE)
FUNCTION_DEFINITION: Final = re.compile(r"^[ \t]*(?:async[ \t]+)?def[ \t]+(\w+)", re.MULTILINE)
MODEL_BLOCK: Final = re.compile(r"^model\s+(?P<name>\w+)\s*\{(?P<body>.*?)^\}", re.MULTILINE | re.DOTALL)
SCHEMA_COMMENT: Final = re.compile(r"(?:^|\s)//.*$")
FIELD: Final = re.compile(r"^\s*(?P<name>\w+)\s+\w")
FIELD_KEY: Final = re.compile(r"@(?:id|unique)\b")
FIELD_COLUMN: Final = re.compile(r'@map\(\s*"(?P<column>[^"]+)"')
BLOCK_KEY: Final = re.compile(r"^\s*@@(?:id|unique)\(\s*(?:fields\s*:\s*)?\[\s*(?P<field>\w+)\s*\]")
MODEL_TABLE: Final = re.compile(r'^\s*@@map\(\s*"(?P<table>[^"]+)"', re.MULTILINE)
MIGRATION_INDEX: Final = re.compile(
    r'\bCREATE\s+(?P<unique>UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+NOT\s+EXISTS\s+)?"?(?P<name>\w+)"?\s+'
    r'ON\s+(?:ONLY\s+)?(?:"?public"?\.)?"?(?P<table>\w+)"?\s*(?:USING\s+\w+\s*)?\(\s*'
    r'(?:LOWER\s*\(\s*"?(?P<lowered>\w+)"?\s*\)|[^,)]*)',
    re.IGNORECASE,
)
MIGRATION_DROP: Final = re.compile(
    r'\bDROP\s+INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+EXISTS\s+)?(?:"?public"?\.)?"?(?P<name>\w+)"?', re.IGNORECASE
)

SQL_COMMENT: Final = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)
SQL_STATEMENT: Final = re.compile(r"[^;]+")
SQL_LIMIT: Final = re.compile(r"\bLIMIT\b(?!\s+(?:ALL|NULL)\b)", re.IGNORECASE)
SQL_AGGREGATE: Final = re.compile(
    r"\b(?:COUNT|SUM|AVG|MIN|MAX|BOOL_AND|BOOL_OR|EVERY|BIT_AND|BIT_OR|BIT_XOR|STDDEV(?:_POP|_SAMP)?|VARIANCE|"
    r"VAR_POP|VAR_SAMP|\w*AGG(?:_STRICT|_UNIQUE)*)\s*\(|\bWITHIN\s+GROUP\b|\bGROUP\s+BY\b|\bDISTINCT\b(?!\s+FROM\b)",
    re.IGNORECASE,
)
SQL_TABLE_SLOT: Final = re.compile(
    rf'\b(?:FROM|JOIN|UPDATE)\s+(?:ONLY\s+)?(?:"?public"?\s*\.\s*)?"?{SLOT}', re.IGNORECASE
)
LOWERED_TABLE_SLOT: Final = re.compile(
    r'(?:from|join|update)\s+(?:only\s+)?(?:"?public"?\s*\.\s*)?"?(?:\{|["\']+\s*\+)'
)
LOWERED_VIEW_STATEMENT: Final = re.compile(r"create\s+(?:or\s+replace\s+)?(?:\w+\s+)?view\b")
VIEW_DEFINITION: Final = re.compile(
    r"\bCREATE\s+(?:OR\s+REPLACE\s+)?(?:(?:TEMP|TEMPORARY|RECURSIVE)\s+)?(?P<materialized>MATERIALIZED\s+)?VIEW\s+"
    r'(?:IF\s+NOT\s+EXISTS\s+)?(?:"?\w+"?\s*\.\s*)?(?:"(?P<quoted>[^"]+)"|(?P<plain>\w+))'
    r"(?:\s*\([^)]*\))?(?:\s+WITH\s*\([^)]*\))?\s+AS\b(?P<body>[^;]*)",
    re.IGNORECASE,
)
SQL_SUBQUERY: Final = re.compile(r"\s*(?:SELECT|WITH)\b", re.IGNORECASE)
SQL_FILTER_START: Final = re.compile(r"\b(?:WHERE|ON|USING)\b", re.IGNORECASE)
SQL_CLAUSE_TOKEN: Final = re.compile(
    r"[()]|\b(?:WHERE|ON|USING|JOIN|GROUP\s+BY|ORDER\s+BY|LIMIT|OFFSET|HAVING|UNION|INTERSECT|EXCEPT|RETURNING|"
    r"WINDOW|FETCH)\b",
    re.IGNORECASE,
)
SQL_OR_TOKEN: Final = re.compile(r"[()]|\bOR\b", re.IGNORECASE)
SQL_AND_TOKEN: Final = re.compile(r"[()]|\bAND\b", re.IGNORECASE)
SQL_PAREN_TOKEN: Final = re.compile(r"[()]")
SQL_NOT_AN_ALIAS: Final = (
    "WHERE|JOIN|INNER|LEFT|RIGHT|FULL|CROSS|OUTER|NATURAL|LATERAL|ON|USING|GROUP|ORDER|LIMIT|OFFSET|SET|"
    "UNION|INTERSECT|EXCEPT|HAVING|WINDOW|RETURNING|FOR|AS|WITH|AND|OR|SELECT|VALUES|FETCH|INTO|TABLESAMPLE|"
    "WHEN|THEN|ELSE|END"
)

FunctionNode: TypeAlias = ast.FunctionDef | ast.AsyncFunctionDef
T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class Table:
    model: str
    sql_name: str
    fields: frozenset[str]
    columns: frozenset[str]
    lowered: frozenset[str] = frozenset()
    view_of: frozenset[str] = frozenset()
    aggregated: bool = False

    @property
    def accessor(self) -> str:
        return self.model.lower()

    @property
    def growing(self) -> bool:
        return bool(self.view_of) or any(
            name in GROWING_TABLES or GROWING_PATTERN.fullmatch(name) for name in (self.model, self.sql_name)
        )


@dataclass(frozen=True, slots=True)
class ViewDefinition:
    name: str
    body: str
    materialized: bool


@dataclass(frozen=True, slots=True, eq=False)
class Schema:
    by_accessor: Mapping[str, Table]
    by_sql_name: Mapping[str, Table]
    references: re.Pattern[str]
    lowered_mentions: re.Pattern[str]
    tables: tuple[Table, ...] = ()
    definitions: tuple[ViewDefinition, ...] = ()

    def mentioned(self, text: str) -> bool:
        return self.lowered_mentions.search(text.lower()) is not None


def _field_entry(line: str) -> tuple[str, str, bool] | None:
    match: Final = FIELD.match(line)
    if match is None:
        return None
    column: Final = FIELD_COLUMN.search(line)
    name: Final = match.group("name")
    return name, column.group("column") if column else name, FIELD_KEY.search(line) is not None


def _table(model: str, body: str) -> Table:
    lines: Final = tuple(SCHEMA_COMMENT.sub("", line) for line in body.splitlines())
    entries: Final = tuple(entry for entry in map(_field_entry, lines) if entry is not None)
    column_of: Final = {field: column for field, column, _ in entries}
    block_keys: Final = frozenset(match.group("field") for match in map(BLOCK_KEY.match, lines) if match)
    keyed: Final = frozenset(field for field, _, key in entries if key) | block_keys
    mapped: Final = MODEL_TABLE.search(body)
    return Table(
        model=model,
        sql_name=mapped.group("table") if mapped else model,
        fields=keyed,
        columns=frozenset(column_of.get(field, field) for field in keyed),
    )


def _alternation(names: Iterable[str]) -> str:
    return "|".join(sorted((re.escape(name) for name in names), key=len, reverse=True)) or NEVER


LowerIndexes: TypeAlias = Mapping[str, tuple[str, str] | None]


def _migration_step(indexes: LowerIndexes, match: re.Match[str]) -> LowerIndexes:
    name: Final = match.group("name").lower()
    lowered: Final = match.groupdict().get("lowered")
    unique: Final = match.groupdict().get("unique")
    entry: Final = (match.group("table").lower(), lowered.lower()) if lowered and unique else None
    return MappingProxyType({**indexes, name: entry})


def lower_indexes(migrations: Iterable[str]) -> frozenset[tuple[str, str]]:
    statements: Final = (
        match
        for text in migrations
        for match in sorted(
            (*MIGRATION_INDEX.finditer(text), *MIGRATION_DROP.finditer(text)), key=lambda found: found.start()
        )
    )
    live: Final = reduce(_migration_step, statements, MappingProxyType({}))
    return frozenset(entry for entry in live.values() if entry is not None)


def read_migrations(directory: Path) -> tuple[str, ...]:
    return tuple(path.read_text(encoding="utf-8") for path in sorted(directory.rglob("*.sql")))


def _schema(tables: tuple[Table, ...], views: tuple[Table, ...], definitions: tuple[ViewDefinition, ...]) -> Schema:
    readable: Final = (*tables, *views)
    names: Final = tuple(table.sql_name for table in readable if table.growing)
    growing: Final = _alternation(names)
    folded: Final = _alternation(name for name in names if name == name.lower())
    return Schema(
        by_accessor=MappingProxyType({table.accessor: table for table in tables}),
        by_sql_name=MappingProxyType({table.sql_name.lower(): table for table in readable}),
        references=re.compile(
            rf'\b(?P<keyword>FROM|JOIN|UPDATE)\s+(?:ONLY\s+)?(?:"?public"?\s*\.\s*)?'
            rf'(?:"(?P<quoted>(?-i:{growing}))"|(?P<folded>{folded})(?![\w"]))'
            rf"(?:\s+(?:AS\s+)?(?!(?:{SQL_NOT_AN_ALIAS})\b)(?P<alias>[A-Za-z_]\w*))?",
            re.IGNORECASE,
        ),
        lowered_mentions=re.compile(_alternation(name.lower() for name in names)),
        tables=tables,
        definitions=definitions,
    )


def parse_schema(text: str, lowered: frozenset[tuple[str, str]] = frozenset()) -> Schema:
    parsed: Final = tuple(_table(match.group("name"), match.group("body")) for match in MODEL_BLOCK.finditer(text))
    tables: Final = tuple(
        replace(table, lowered=frozenset(column for name, column in lowered if name == table.sql_name.lower()))
        for table in parsed
    )
    return _schema(tables, (), ())


@dataclass(frozen=True, slots=True)
class Finding:
    path: Path
    line: int
    kind: str
    message: str
    scope: str = MODULE_SCOPE
    table: str = ""
    subject: str = ""

    def render(self) -> str:
        return f"{self.path}:{self.line}: {self.kind} {self.message}"


@dataclass(frozen=True, slots=True)
class Marker:
    reason: str
    standalone: bool

    @property
    def valid(self) -> bool:
        return len(self.reason) >= MIN_REASON_LEN


@dataclass(frozen=True, slots=True)
class Markers:
    by_line: Mapping[int, Marker]

    def exempt(self, line: int) -> bool:
        same: Final = self.by_line.get(line)
        above: Final = self.by_line.get(line - 1)
        return (same is not None and same.valid) or (above is not None and above.standalone and above.valid)


def read_markers(source: str) -> Markers:
    if "bounded-read-ok" not in source:
        return Markers({})
    try:
        tokens: Final = tuple(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, SyntaxError):
        return Markers({})
    return Markers(
        {
            token.start[0]: Marker(
                reason=(match.group("reason") or "").strip(),
                standalone=not token.line[: token.start[1]].strip(),
            )
            for token in tokens
            if token.type == tokenize.COMMENT
            for match in (MARKER.search(token.string),)
            if match is not None
        }
    )


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int
    qualname: str


def _spans(node: ast.AST, prefix: str) -> Iterator[Span]:
    for child in ast.iter_child_nodes(node):
        match child:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
                yield Span(child.lineno, child.end_lineno or child.lineno, prefix + name)
                yield from _spans(child, f"{prefix}{name}.")
            case _:
                yield from _spans(child, prefix)


def scope_finder(tree: ast.AST) -> Callable[[int], str]:
    spans: Final = cache(lambda: tuple(_spans(tree, "")))

    def scope_of(line: int) -> str:
        enclosing: Final = tuple(span for span in spans() if span.start <= line <= span.end)
        return max(enclosing, key=lambda span: (span.start, -span.end)).qualname if enclosing else MODULE_SCOPE

    return scope_of


@dataclass(frozen=True, slots=True, eq=False)
class Module:
    path: Path
    source: str
    tree: ast.Module


@dataclass(frozen=True, slots=True, eq=False)
class ClassInfo:
    module: Module
    node: ast.ClassDef


@dataclass(frozen=True, slots=True, eq=False)
class FunctionInfo:
    module: Module
    node: FunctionNode


@dataclass(frozen=True, slots=True)
class TableValue:
    accessors: frozenset[str]


@dataclass(frozen=True, slots=True)
class Instance:
    cls: ClassInfo


@dataclass(frozen=True, slots=True)
class TupleValue:
    items: tuple[Value | None, ...]


Value: TypeAlias = TableValue | Instance | TupleValue


@dataclass(frozen=True, slots=True)
class Frame:
    node: FunctionNode
    arguments: Mapping[str, Value | None]


@dataclass(frozen=True, slots=True)
class Context:
    module: Module
    frames: tuple[Frame, ...]
    active: frozenset[int] = frozenset()

    def entering(self, key: int) -> Context | None:
        if key in self.active or len(self.active) >= MAX_RESOLUTION_DEPTH:
            return None
        return replace(self, active=self.active | {key})


@dataclass(frozen=True, slots=True)
class Bound:
    expr: ast.expr
    context: Context


@dataclass(frozen=True, slots=True)
class Rebound:
    bounds: tuple[Bound, ...]


@dataclass(frozen=True, slots=True, eq=False)
class Index:
    schema: Schema
    class_files: Mapping[str, tuple[Path, ...]]
    function_files: Mapping[str, tuple[Path, ...]]
    module_files: Mapping[str, tuple[Path, ...]]
    sources: Mapping[Path, str]
    load: Callable[[Path], Module | Finding]


def _grouped(items: Iterable[tuple[T, object]]) -> Mapping[T, tuple]:
    ordered: Final = sorted(items, key=lambda item: str(item[0]))
    return MappingProxyType(
        {key: tuple(value for _, value in group) for key, group in groupby(ordered, key=lambda item: item[0])}
    )


def _decorator_names(node: FunctionNode) -> frozenset[str]:
    return frozenset(
        name
        for decorator in node.decorator_list
        for name in (
            decorator.id
            if isinstance(decorator, ast.Name)
            else decorator.attr
            if isinstance(decorator, ast.Attribute)
            else "",
        )
    )


def _is_callable_definition(node: FunctionNode) -> bool:
    return not _decorator_names(node) & {"overload", "setter", "deleter"}


def _definitions(node: ast.AST, in_class: bool) -> Iterator[tuple[ast.AST, bool]]:
    for child in ast.iter_child_nodes(node):
        match child:
            case ast.ClassDef():
                yield child, in_class
                yield from _definitions(child, True)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                yield child, in_class
            case ast.stmt() | ast.excepthandler() | ast.match_case():
                yield from _definitions(child, in_class)
            case _:
                continue


@cache
def module_classes(module: Module) -> Mapping[str, tuple[ClassInfo, ...]]:
    return _grouped(
        (node.name, ClassInfo(module, node))
        for node, _ in _definitions(module.tree, False)
        if isinstance(node, ast.ClassDef)
    )


@cache
def module_functions(module: Module) -> Mapping[str, tuple[FunctionInfo, ...]]:
    return _grouped(
        (node.name, FunctionInfo(module, node))
        for node, in_class in _definitions(module.tree, False)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not in_class and _is_callable_definition(node)
    )


@cache
def class_at(module: Module) -> Mapping[int, ClassInfo]:
    return MappingProxyType({id(info.node): info for infos in module_classes(module).values() for info in infos})


def parse_module(path: Path, source: str) -> Module | Finding:
    try:
        return Module(path, source, ast.parse(source, filename=str(path)))
    except (SyntaxError, ValueError) as exc:
        return Finding(path, getattr(exc, "lineno", None) or 0, "unreadable", str(exc))


def _module_name(path: Path) -> str:
    return path.parent.name if path.stem == "__init__" else path.stem


def build_index(schema: Schema, sources: Mapping[Path, str]) -> Index:
    return Index(
        schema=schema,
        class_files=_grouped(
            (name, path) for path, source in sources.items() for name in set(CLASS_DEFINITION.findall(source))
        ),
        function_files=_grouped(
            (name, path) for path, source in sources.items() for name in set(FUNCTION_DEFINITION.findall(source))
        ),
        module_files=_grouped((_module_name(path), path) for path in sources),
        sources=sources,
        load=cache(lambda path: parse_module(path, sources[path])),
    )


def _single(found: tuple[T, ...]) -> T | None:
    return found[0] if len(found) == 1 else None


def _loaded(index: Index, paths: tuple[Path, ...]) -> Iterator[Module]:
    return (module for module in map(index.load, paths) if isinstance(module, Module))


def _imported_names(node: ast.ImportFrom) -> Iterator[tuple[str, tuple[str, str]]]:
    return ((alias.asname or alias.name, (node.module or "", alias.name)) for alias in node.names)


@cache
def module_imports(module: Module) -> Mapping[str, tuple[str, str]]:
    found: Final = (
        node for node in ast.walk(module.tree) if isinstance(node, ast.ImportFrom) and node.module and not node.level
    )
    return MappingProxyType(dict(chain.from_iterable(map(_imported_names, found))))


def _defines_module(path: Path, dotted: str) -> bool:
    parts: Final = tuple(dotted.split("."))
    stem: Final = path.with_suffix("").parts
    return stem[-len(parts) :] == parts or stem[-len(parts) - 1 :] == (*parts, "__init__")


def _candidates(files: Mapping[str, tuple[Path, ...]], module: Module, name: str) -> tuple[str, tuple[Path, ...]]:
    imported: Final = module_imports(module).get(name)
    if imported is None:
        return name, files.get(name, ())
    source, original = imported
    paths: Final = files.get(original, ())
    return original, tuple(path for path in paths if _defines_module(path, source)) or paths


def find_class(index: Index, module: Module, name: str) -> ClassInfo | None:
    local: Final = module_classes(module).get(name, ())
    if local:
        return _single(local)
    original, paths = _candidates(index.class_files, module, name)
    return _single(tuple(info for found in _loaded(index, paths) for info in module_classes(found).get(original, ())))


def find_function(index: Index, module: Module, name: str) -> FunctionInfo | None:
    local: Final = module_functions(module).get(name, ())
    if local:
        return _single(local)
    original, paths = _candidates(index.function_files, module, name)
    return _single(tuple(info for found in _loaded(index, paths) for info in module_functions(found).get(original, ())))


def _scope_nodes(node: ast.AST) -> Iterator[ast.AST]:
    for child in ast.iter_child_nodes(node):
        yield child
        if not isinstance(
            child,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Lambda,
                ast.ListComp,
                ast.SetComp,
                ast.DictComp,
                ast.GeneratorExp,
            ),
        ):
            yield from _scope_nodes(child)


def _unpacked(elements: list[ast.expr], value: ast.expr | None) -> tuple[ast.expr | None, ...]:
    star: Final = next((at for at, element in enumerate(elements) if isinstance(element, ast.Starred)), len(elements))
    return tuple(
        None
        if value is None or isinstance(element, ast.Starred)
        else ast.Subscript(value=value, slice=ast.Constant(at if at < star else at - len(elements)), ctx=ast.Load())
        for at, element in enumerate(elements)
    )


def _target_names(target: ast.expr, value: ast.expr | None) -> Iterator[tuple[str, ast.expr | None]]:
    match target:
        case ast.Name(id=name):
            yield name, value
        case ast.Tuple(elts=elts) | ast.List(elts=elts):
            yield from chain.from_iterable(
                _target_names(element, part) for element, part in zip(elts, _unpacked(elts, value))
            )
        case ast.Starred(value=inner):
            yield from _target_names(inner, None)
        case _:
            return


def _bindings_of(node: ast.AST) -> Iterator[tuple[str, ast.expr | None]]:
    match node:
        case ast.Assign(targets=targets, value=value):
            yield from (pair for target in targets for pair in _target_names(target, value))
        case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value):
            yield name, value
        case ast.AugAssign(target=target) | ast.For(target=target) | ast.AsyncFor(target=target):
            yield from _target_names(target, None)
        case ast.withitem(optional_vars=ast.expr() as target):
            yield from _target_names(target, None)
        case ast.NamedExpr(target=ast.Name(id=name), value=value):
            yield name, value
        case ast.ExceptHandler(name=str(name)) | ast.MatchAs(name=str(name)) | ast.MatchStar(name=str(name)):
            yield name, None
        case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
            yield from ((alias.asname or alias.name.split(".")[0], None) for alias in aliases)
        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
            yield name, None
        case _:
            return


def _parameters(node: FunctionNode) -> tuple[str, ...]:
    arguments: Final = node.args
    return tuple(
        arg.arg
        for arg in (
            *arguments.posonlyargs,
            *arguments.args,
            *((arguments.vararg,) if arguments.vararg else ()),
            *arguments.kwonlyargs,
            *((arguments.kwarg,) if arguments.kwarg else ()),
        )
    )


@cache
def scope_bindings(node: ast.AST) -> Mapping[str, tuple[ast.expr | None, ...]]:
    parameters: Final = _parameters(node) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else ()
    return _grouped(
        (
            *((name, None) for name in parameters),
            *(pair for child in _scope_nodes(node) for pair in _bindings_of(child)),
        )
    )


def _bindings(values: tuple[ast.expr | None, ...], context: Context) -> Bound | Rebound | None:
    known: Final = tuple(value for value in values if value is not None)
    if not known or len(known) < len(values):
        return None
    return Bound(known[0], context) if len(known) == 1 else Rebound(tuple(Bound(value, context) for value in known))


def _parameter_defaults(node: FunctionNode) -> Mapping[str, ast.expr | None]:
    arguments: Final = node.args
    positional: Final = (*arguments.posonlyargs, *arguments.args)
    defaulted: Final = positional[len(positional) - len(arguments.defaults) :]
    return MappingProxyType(
        {
            **{arg.arg: default for arg, default in zip(defaulted, arguments.defaults)},
            **{arg.arg: default for arg, default in zip(arguments.kwonlyargs, arguments.kw_defaults)},
        }
    )


def _parameter_annotations(node: FunctionNode) -> Mapping[str, ast.expr | None]:
    arguments: Final = node.args
    return MappingProxyType(
        {arg.arg: arg.annotation for arg in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)}
    )


def _depends_target(expr: ast.expr | None) -> ast.expr | None:
    match expr:
        case ast.Call(func=ast.Name(id="Depends") | ast.Attribute(attr="Depends"), args=[target, *_]):
            return target
        case ast.Call(func=ast.Name(id="Depends") | ast.Attribute(attr="Depends"), keywords=keywords):
            return next((keyword.value for keyword in keywords if keyword.arg == "dependency"), None)
        case ast.Subscript(
            value=ast.Name(id="Annotated") | ast.Attribute(attr="Annotated"), slice=ast.Tuple(elts=[_, *metadata])
        ):
            return next((target for target in map(_depends_target, metadata) if target is not None), None)
        case _:
            return None


def _module_alias(module: ast.Module, annotation: ast.expr | None) -> ast.expr | None:
    if not isinstance(annotation, ast.Name):
        return None
    values: Final = scope_bindings(module).get(annotation.id, ())
    return values[0] if len(values) == 1 else None


@cache
def provided_by(module: ast.Module, node: FunctionNode, name: str) -> ast.Call | None:
    annotation: Final = _parameter_annotations(node).get(name)
    declared: Final = (_parameter_defaults(node).get(name), annotation, _module_alias(module, annotation))
    target: Final = next((found for found in map(_depends_target, declared) if found is not None), None)
    return None if target is None else ast.Call(func=target, args=[], keywords=[])


def _parameter_value(frame: Frame, name: str, context: Context, level: int) -> Bound | Value | None:
    if name in frame.arguments:
        return frame.arguments[name]
    provider: Final = provided_by(context.module.tree, frame.node, name)
    return None if provider is None else Bound(provider, replace(context, frames=context.frames[: level - 1]))


def lookup(name: str, context: Context, depth: int | None = None) -> Bound | Rebound | Value | None:
    level: Final = len(context.frames) if depth is None else depth
    if level == 0:
        return _bindings(scope_bindings(context.module.tree).get(name, ()), replace(context, frames=()))
    frame: Final = context.frames[level - 1]
    bindings: Final = scope_bindings(frame.node)
    if name not in bindings:
        return lookup(name, context, level - 1)
    if name in _parameters(frame.node):
        return _parameter_value(frame, name, context, level) if len(bindings[name]) == 1 else None
    return _bindings(bindings[name], replace(context, frames=context.frames[:level]))


@cache
def return_values(node: FunctionNode) -> tuple[ast.expr | None, ...]:
    return tuple(child.value for child in _scope_nodes(node) if isinstance(child, ast.Return))


@cache
def class_function(node: ast.ClassDef, name: str) -> FunctionNode | None:
    found: Final = tuple(
        child
        for child in node.body
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
        and child.name == name
        and _is_callable_definition(child)
    )
    return found[-1] if found else None


@cache
def table_name(node: ast.ClassDef) -> str | None:
    found: Final = tuple(
        value
        for child in node.body
        for target, value in (
            (child.targets[0], child.value)
            if isinstance(child, ast.Assign) and len(child.targets) == 1
            else (child.target, child.value)
            if isinstance(child, ast.AnnAssign)
            else (None, None),
        )
        if isinstance(target, ast.Name)
        and target.id == "table_name"
        and isinstance(value, ast.Constant)
        and isinstance(value.value, str)
    )
    return str(found[-1].value) if found else None


def self_parameter(node: FunctionNode) -> str | None:
    positional: Final = (*node.args.posonlyargs, *node.args.args)
    if not positional or _decorator_names(node) & NON_METHOD_DECORATORS:
        return None
    return positional[0].arg


def _assigned_attribute(child: ast.AST, owner: str, attr: str) -> ast.expr | None:
    match child:
        case ast.Assign(targets=[ast.Attribute(value=ast.Name(id=name), attr=assigned)], value=value):
            return value if name == owner and assigned == attr else None
        case ast.AnnAssign(target=ast.Attribute(value=ast.Name(id=name), attr=assigned), value=ast.expr() as value):
            return value if name == owner and assigned == attr else None
        case _:
            return None


@cache
def self_assignments(node: ast.ClassDef, attr: str) -> tuple[tuple[FunctionNode, str, ast.expr], ...]:
    methods: Final = tuple(
        (method, owner)
        for method in node.body
        if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
        for owner in (self_parameter(method),)
        if owner is not None
    )
    return tuple(
        (method, owner, value)
        for method, owner in methods
        for child in _scope_nodes(method)
        for value in (_assigned_attribute(child, owner, attr),)
        if value is not None
    )


def _base_name(base: ast.expr) -> str | None:
    match base:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
        case ast.Subscript(value=inner):
            return _base_name(inner)
        case _:
            return None


@cache
def mro(index: Index, cls: ClassInfo, seen: frozenset[int] = frozenset()) -> tuple[ClassInfo, ...]:
    if id(cls) in seen:
        return ()
    bases: Final = tuple(
        base
        for name in map(_base_name, cls.node.bases)
        if name is not None
        for base in (find_class(index, cls.module, name),)
        if base is not None
    )
    chain: Final = (cls, *(ancestor for base in bases for ancestor in mro(index, base, seen | {id(cls)})))
    return tuple(dict.fromkeys(chain))


def defines_method(index: Index, cls: ClassInfo, method: str) -> bool:
    return any(
        class_function(owner.node, method) is not None
        for owner in mro(index, cls)
        if owner.node.name not in PASS_THROUGH_REPOSITORIES
    )


def _agree(left: Value | None, right: Value | None) -> Value | None:
    match left, right:
        case TableValue(accessors=ours), TableValue(accessors=theirs):
            return TableValue(ours | theirs)
        case TupleValue(items=ours), TupleValue(items=theirs) if len(ours) == len(theirs):
            return TupleValue(tuple(_agree(mine, other) for mine, other in zip(ours, theirs)))
        case _:
            return left if left == right else None


def _agreed(values: Iterator[Value | None]) -> Value | None:
    first: Final = next(values, None)
    return None if first is None else reduce(_agree, values, first)


def _bind_arguments(
    index: Index, node: FunctionNode, bound_self: Value | None, call: ast.Call | None, context: Context
) -> Mapping[str, Value | None]:
    positional: Final = tuple(arg.arg for arg in (*node.args.posonlyargs, *node.args.args))
    passed: Final = () if call is None else tuple(takewhile(lambda arg: not isinstance(arg, ast.Starred), call.args))
    leading: Final = () if bound_self is None else (bound_self,)
    values: Final = (*leading, *(resolve(index, arg, context) for arg in passed))
    keywords: Final = () if call is None else call.keywords
    return MappingProxyType(
        {
            **dict(zip(positional, values)),
            **{keyword.arg: resolve(index, keyword.value, context) for keyword in keywords if keyword.arg is not None},
        }
    )


def inline(
    index: Index, module: Module, node: FunctionNode, bound_self: Value | None, call: ast.Call | None, context: Context
) -> Value | None:
    inner: Final = context.entering(id(node))
    returns: Final = return_values(node)
    if inner is None or not returns or any(value is None for value in returns):
        return None
    frame: Final = Frame(node, _bind_arguments(index, node, bound_self, call, inner))
    body_context: Final = Context(module, (frame,), inner.active)
    return _agreed(resolve(index, value, body_context) for value in returns if value is not None)


def _assigned_member(index: Index, owner: ClassInfo, attr: str, instance: Instance, context: Context) -> Value | None:
    return _agreed(
        resolve(index, value, entered)
        for method, parameter, value in self_assignments(owner.node, attr)
        for entered in (
            Context(owner.module, (Frame(method, MappingProxyType({parameter: instance})),), context.active).entering(
                id(value)
            ),
        )
        if entered is not None
    )


def class_member(index: Index, instance: Instance, attr: str, context: Context) -> Value | None:
    for owner in mro(index, instance.cls):
        method = class_function(owner.node, attr)
        if method is not None:
            return inline(index, owner.module, method, instance, None, context)
        declared = table_name(owner.node) if attr == TABLE_PROPERTY else None
        if declared is not None:
            return TableValue(frozenset({declared})) if declared in index.schema.by_accessor else None
        if self_assignments(owner.node, attr):
            return _assigned_member(index, owner, attr, instance, context)
    return None


def find_method(index: Index, instance: Instance, attr: str) -> tuple[ClassInfo, FunctionNode] | None:
    return next(
        (
            (cls, method)
            for cls, method in ((cls, class_function(cls.node, attr)) for cls in mro(index, instance.cls))
            if method is not None
        ),
        None,
    )


def _call_member(index: Index, call: ast.Call, owner: ast.expr, attr: str, context: Context) -> Value | None:
    receiver: Final = resolve(index, owner, context)
    found: Final = find_method(index, receiver, attr) if isinstance(receiver, Instance) else None
    return None if found is None else inline(index, found[0].module, found[1], receiver, call, context)


def _element(value: Value | None, at: int) -> Value | None:
    return value.items[at] if isinstance(value, TupleValue) and -len(value.items) <= at < len(value.items) else None


def _call_named(index: Index, call: ast.Call, name: str, context: Context) -> Value | None:
    cls: Final = find_class(index, context.module, name)
    if cls is not None:
        return Instance(cls)
    function: Final = find_function(index, context.module, name)
    return None if function is None else inline(index, function.module, function.node, None, call, context)


def _resolve_bound(index: Index, bound: Bound) -> Value | None:
    entered: Final = bound.context.entering(id(bound.expr))
    return None if entered is None else resolve(index, bound.expr, entered)


def _resolve_name(index: Index, name: str, context: Context) -> Value | None:
    found: Final = lookup(name, context)
    match found:
        case Bound():
            return _resolve_bound(index, found)
        case Rebound(bounds=bounds):
            return _agreed(_resolve_bound(index, bound) for bound in bounds)
        case _:
            return found


def resolve(index: Index, expr: ast.expr, context: Context) -> Value | None:
    match expr:
        case ast.Await(value=inner):
            return resolve(index, inner, context)
        case ast.Attribute(attr=attr) if attr in index.schema.by_accessor:
            return TableValue(frozenset({attr}))
        case ast.Attribute(value=owner, attr=attr):
            receiver = resolve(index, owner, context)
            return class_member(index, receiver, attr, context) if isinstance(receiver, Instance) else None
        case ast.Tuple(elts=elts) if not any(isinstance(element, ast.Starred) for element in elts):
            return TupleValue(tuple(resolve(index, element, context) for element in elts))
        case ast.Subscript(value=inner, slice=ast.Constant(value=int(at))):
            return _element(resolve(index, inner, context), at)
        case ast.Call(func=ast.Name(id="getattr"), args=[_, ast.Constant(value=str(attr)), *_]):
            return TableValue(frozenset({attr})) if attr in index.schema.by_accessor else None
        case ast.Call(func=ast.Name(id="cast") | ast.Attribute(attr="cast"), args=[_, inner]):
            return resolve(index, inner, context)
        case ast.Call(func=ast.Name(id=name)):
            return _call_named(index, expr, name, context)
        case ast.Call(func=ast.Attribute(value=owner, attr=attr)):
            return _call_member(index, expr, owner, attr, context)
        case ast.Name(id=name):
            return _resolve_name(index, name, context)
        case ast.IfExp(body=body, orelse=orelse):
            return _agreed(resolve(index, branch, context) for branch in (body, orelse))
        case _:
            return None


def _default_arguments(node: FunctionNode, cls: ClassInfo | None) -> Mapping[str, Value | None]:
    owner: Final = None if cls is None else self_parameter(node)
    return MappingProxyType({} if owner is None or cls is None else {owner: Instance(cls)})


def calls_matching(
    index: Index,
    module: Module,
    node: ast.AST,
    frames: tuple[Frame, ...],
    cls: ClassInfo | None,
    matches: Callable[[ast.Call], bool],
) -> Iterator[tuple[ast.Call, Context]]:
    for child in ast.iter_child_nodes(node):
        match child:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                frame = Frame(child, _default_arguments(child, cls))
                yield from calls_matching(index, module, child, (*frames, frame), None, matches)
            case ast.ClassDef():
                yield from calls_matching(index, module, child, frames, class_at(module).get(id(child)), matches)
            case ast.Call() if matches(child):
                yield child, Context(module, frames)
                yield from calls_matching(index, module, child, frames, cls, matches)
            case _:
                yield from calls_matching(index, module, child, frames, cls, matches)


def _is_read_call(call: ast.Call) -> bool:
    return isinstance(call.func, ast.Attribute) and call.func.attr in READ_METHODS


def _called_name(call: ast.Call) -> str:
    match call.func:
        case ast.Name(id=called) | ast.Attribute(attr=called):
            return called
        case _:
            return ""


def _is_named_call(call: ast.Call) -> bool:
    return bool(_called_name(call))


@cache
def calls_by_name(index: Index, module: Module) -> Mapping[str, tuple[tuple[ast.Call, Context], ...]]:
    found: Final = calls_matching(index, module, module.tree, (), None, _is_named_call)
    return _grouped((_called_name(call), (call, context)) for call, context in found)


def value_tables(index: Index, value: Value | None) -> tuple[Table, ...]:
    if not isinstance(value, TableValue):
        return ()
    return tuple(index.schema.by_accessor[accessor] for accessor in sorted(value.accessors))


def read_tables(index: Index, call: ast.Call, context: Context) -> tuple[Table, ...]:
    if not isinstance(call.func, ast.Attribute):
        return ()
    target: Final = resolve(index, call.func.value, context)
    match target:
        case TableValue():
            return value_tables(index, target)
        case Instance(cls=cls) if not defines_method(index, cls, call.func.attr):
            return value_tables(index, class_member(index, target, TABLE_PROPERTY, context))
        case _:
            return ()


def _is_none(expr: ast.expr) -> bool:
    return isinstance(expr, ast.Constant) and expr.value is None


def _annotation_allows_none(annotation: ast.expr | None) -> bool:
    match annotation:
        case None:
            return False
        case ast.Constant(value=str(text)):
            return re.search(r"\b(?:None|Optional)\b", text) is not None
        case _:
            return any(
                (isinstance(node, ast.Constant) and node.value is None)
                or (isinstance(node, ast.Name) and node.id == "Optional")
                or (isinstance(node, ast.Attribute) and node.attr == "Optional")
                for node in ast.walk(annotation)
            )


def _default_is_none(default: ast.expr | None) -> bool:
    match default:
        case ast.Constant(value=None):
            return True
        case ast.Call(func=ast.Name(id=name) | ast.Attribute(attr=name), args=args, keywords=keywords) if (
            name in PARAMETER_DEFAULTS
        ):
            passed: Final = (*args[:1], *(keyword.value for keyword in keywords if keyword.arg == "default"))
            return any(_is_none(value) for value in passed)
        case _:
            return False


def _parameter_may_be_none(node: FunctionNode, name: str) -> bool:
    return _default_is_none(_parameter_defaults(node).get(name)) or _annotation_allows_none(
        _parameter_annotations(node).get(name)
    )


def _assigned_may_be_none(index: Index, values: tuple[ast.expr | None, ...], context: Context) -> bool:
    return any(
        entered is not None and may_be_none(index, value, entered)
        for value, entered in ((value, context.entering(id(value))) for value in values if value is not None)
    )


def _name_may_be_none(index: Index, name: str, context: Context, level: int) -> bool:
    if level == 0:
        return _assigned_may_be_none(
            index, scope_bindings(context.module.tree).get(name, ()), replace(context, frames=())
        )
    frame: Final = context.frames[level - 1]
    bindings: Final = scope_bindings(frame.node)
    if name not in bindings:
        return _name_may_be_none(index, name, context, level - 1)
    scoped: Final = replace(context, frames=context.frames[:level])
    return (name in _parameters(frame.node) and _parameter_may_be_none(frame.node, name)) or _assigned_may_be_none(
        index, bindings[name], scoped
    )


def _callee(index: Index, call: ast.Call, context: Context) -> FunctionNode | None:
    match call.func:
        case ast.Name(id=name):
            function = find_function(index, context.module, name)
            return None if function is None else function.node
        case ast.Attribute(value=owner, attr=attr):
            receiver = resolve(index, owner, context)
            found = find_method(index, receiver, attr) if isinstance(receiver, Instance) else None
            return None if found is None else found[1]
        case _:
            return None


def _is_mapping_get(call: ast.Call) -> bool:
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "get"
        and 1 <= len(call.args) <= 2
        and not any(isinstance(arg, ast.Starred) for arg in call.args)
    )


def _call_may_be_none(index: Index, call: ast.Call, context: Context) -> bool:
    callee: Final = _callee(index, call, context)
    if callee is not None:
        return _annotation_allows_none(callee.returns)
    if not _is_mapping_get(call):
        return False
    defaults: Final = (*call.args[1:], *(keyword.value for keyword in call.keywords if keyword.arg == "default"))
    return not defaults or any(may_be_none(index, default, context) for default in defaults)


def may_be_none(index: Index, expr: ast.expr, context: Context) -> bool:
    match expr:
        case ast.Constant(value=None):
            return True
        case ast.IfExp(body=body, orelse=orelse):
            return may_be_none(index, body, context) or may_be_none(index, orelse, context)
        case ast.BoolOp(op=ast.Or(), values=[*_, last]):
            return may_be_none(index, last, context)
        case ast.BoolOp(values=values):
            return any(may_be_none(index, value, context) for value in values)
        case ast.NamedExpr(value=value) | ast.Await(value=value):
            return may_be_none(index, value, context)
        case ast.Name(id=name):
            return _name_may_be_none(index, name, context, len(context.frames))
        case ast.Call():
            return _call_may_be_none(index, expr, context)
        case _:
            return False


def _is_equality(value: ast.expr) -> bool:
    match value:
        case ast.Dict(keys=keys):
            return any(isinstance(key, ast.Constant) and key.value in EQUALITY_OPERATORS for key in keys)
        case _:
            return not _is_none(value)


def _key_name(key: ast.expr | None, names: Mapping[str, str]) -> str | None:
    match key:
        case ast.Constant(value=str(name)):
            return name
        case ast.Name(id=parameter):
            return names.get(parameter)
        case _:
            return None


NO_NAMES: Final[Mapping[str, str]] = MappingProxyType({})


def _pair_bounds(
    index: Index, key: ast.expr | None, value: ast.expr, table: Table, context: Context, names: Mapping[str, str]
) -> bool:
    field: Final = _key_name(key, names)
    if field == "AND":
        return isinstance(value, (ast.List, ast.Tuple)) and any(
            where_bounds(index, element, table, context, names) for element in value.elts
        )
    return field in table.fields and _is_equality(value)


def dict_bounds(index: Index, where: ast.Dict, table: Table, context: Context, names: Mapping[str, str]) -> bool:
    return any(_pair_bounds(index, key, value, table, context, names) for key, value in zip(where.keys, where.values))


def _string_of(value: ast.expr, names: Mapping[str, str]) -> str | None:
    match value:
        case ast.Constant(value=str(text)):
            return text
        case ast.Name(id=name):
            return names.get(name)
        case _:
            return None


def _string_arguments(node: FunctionNode, call: ast.Call, names: Mapping[str, str]) -> Mapping[str, str]:
    positional: Final = tuple(arg.arg for arg in (*node.args.posonlyargs, *node.args.args))
    passed: Final = tuple(takewhile(lambda arg: not isinstance(arg, ast.Starred), call.args))
    pairs: Final = (
        *zip(positional, passed),
        *((keyword.arg, keyword.value) for keyword in call.keywords if keyword.arg is not None),
    )
    texts: Final = ((name, _string_of(value, names)) for name, value in pairs)
    return MappingProxyType({name: text for name, text in texts if text is not None})


def _filters_bound(
    index: Index,
    function: FunctionInfo,
    filters: tuple[ast.expr, ...],
    table: Table,
    context: Context,
    names: Mapping[str, str],
) -> bool:
    entered: Final = context.entering(id(function.node))
    if entered is None or not filters:
        return False
    scope: Final = Context(function.module, (Frame(function.node, MappingProxyType({})),), entered.active)
    return all(where_bounds(index, value, table, scope, names) for value in filters)


def _helper_bounds(
    index: Index, call: ast.Call, name: str, table: Table, context: Context, names: Mapping[str, str]
) -> bool:
    function: Final = find_function(index, context.module, name)
    returns: Final = () if function is None else return_values(function.node)
    if function is None or any(value is None for value in returns):
        return False
    filters: Final = tuple(value for value in returns if value is not None)
    return _filters_bound(index, function, filters, table, context, _string_arguments(function.node, call, names))


def _lambda_position(node: ast.Lambda, name: str) -> int | None:
    parameters: Final = tuple(arg.arg for arg in node.args.args)
    return parameters.index(name) if name in parameters else None


def _argument_slot(call: ast.Call, argument: ast.expr) -> int | str | None:
    position: Final = next((at for at, passed in enumerate(call.args) if passed is argument), None)
    keyword: Final = next((keyword.arg for keyword in call.keywords if keyword.value is argument), None)
    return position if position is not None else keyword


def _receiving_parameter(function: FunctionNode, slot: int | str) -> str | None:
    if isinstance(slot, str):
        return slot
    positional: Final = tuple(arg.arg for arg in (*function.args.posonlyargs, *function.args.args))
    return positional[slot] if slot < len(positional) else None


def _invocation_arguments(function: FunctionNode, parameter: str, position: int) -> tuple[ast.expr, ...]:
    calls: Final = tuple(
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == parameter
    )
    passed: Final = tuple(
        call.args[position]
        for call in calls
        if position < len(call.args) and not any(isinstance(arg, ast.Starred) for arg in call.args[: position + 1])
    )
    return passed if len(passed) == len(calls) else ()


def _callback_bounds(index: Index, name: str, table: Table, context: Context, names: Mapping[str, str]) -> bool:
    owner: Final = context.frames[-1].node if context.frames else None
    lambdas: Final = () if owner is None else tuple(node for node in ast.walk(owner) if isinstance(node, ast.Lambda))
    callback: Final = _single(tuple(node for node in lambdas if _lambda_position(node, name) is not None))
    position: Final = None if callback is None else _lambda_position(callback, name)
    calls: Final = () if owner is None else tuple(node for node in ast.walk(owner) if isinstance(node, ast.Call))
    carrier: Final = (
        None if callback is None else _single(tuple(c for c in calls if _argument_slot(c, callback) is not None))
    )
    callee: Final = (
        find_function(index, context.module, carrier.func.id)
        if carrier is not None and isinstance(carrier.func, ast.Name)
        else None
    )
    slot: Final = None if carrier is None or callback is None else _argument_slot(carrier, callback)
    parameter: Final = None if callee is None or slot is None else _receiving_parameter(callee.node, slot)
    if carrier is None or callee is None or parameter is None or position is None:
        return False
    filters: Final = _invocation_arguments(callee.node, parameter, position)
    return _filters_bound(index, callee, filters, table, context, _string_arguments(callee.node, carrier, names))


def where_bounds(
    index: Index, where: ast.expr, table: Table, context: Context, names: Mapping[str, str] = NO_NAMES
) -> bool:
    match where:
        case ast.Dict():
            return dict_bounds(index, where, table, context, names)
        case ast.Name(id=name):
            found: Final = lookup(name, context)
            if not isinstance(found, Bound):
                return found is None and _callback_bounds(index, name, table, context, names)
            entered: Final = found.context.entering(id(found.expr))
            return entered is not None and where_bounds(index, found.expr, table, entered, names)
        case ast.Call(func=ast.Name(id=name)):
            return _helper_bounds(index, where, name, table, context, names)
        case _:
            return False


def _method(call: ast.Call) -> str:
    return call.func.attr if isinstance(call.func, ast.Attribute) else ""


def bounded_or_opaque(index: Index, call: ast.Call, table: Table, context: Context) -> bool:
    if call.args or any(keyword.arg is None for keyword in call.keywords):
        return True
    keywords: Final = {keyword.arg: keyword.value for keyword in call.keywords}
    take: Final = keywords.get("take") if _method(call) in TAKE_BOUNDED else None
    where: Final = keywords.get("where")
    return (take is not None and not may_be_none(index, take, context)) or (
        where is not None and where_bounds(index, where, table, context)
    )


@dataclass(frozen=True, slots=True)
class CallSite:
    function: FunctionNode
    method: bool
    call: ast.Call
    context: Context


def _receiver_parameter(call: ast.Call, context: Context) -> tuple[Frame, str] | None:
    if not context.frames or not isinstance(call.func, ast.Attribute) or not isinstance(call.func.value, ast.Name):
        return None
    frame: Final = context.frames[-1]
    name: Final = call.func.value.id
    rebound: Final = len(scope_bindings(frame.node).get(name, ())) != 1
    if name not in _parameters(frame.node) or name in frame.arguments or rebound:
        return None
    return frame, name


def site_argument(site: CallSite, parameter: str) -> ast.expr | None:
    keyword: Final = next((kw.value for kw in site.call.keywords if kw.arg == parameter), None)
    if keyword is not None:
        return keyword
    positional: Final = tuple(arg.arg for arg in (*site.function.args.posonlyargs, *site.function.args.args))
    names: Final = positional[1:] if site.method and isinstance(site.call.func, ast.Attribute) else positional
    passed: Final = tuple(takewhile(lambda arg: not isinstance(arg, ast.Starred), site.call.args))
    return next((value for name, value in zip(names, passed) if name == parameter), None)


Importable: TypeAlias = FunctionNode | ast.ClassDef


@cache
def _import_pattern(name: str) -> re.Pattern[str]:
    escaped: Final = re.escape(name)
    return re.compile(rf"\bimport\s+(?:\([^)]*?\b{escaped}\b|[^\n(]*?\b{escaped}\b)")


def _reaches(index: Index, module: Module, alias: str, target: Importable) -> bool:
    found: Final = (
        find_class(index, module, alias) if isinstance(target, ast.ClassDef) else find_function(index, module, alias)
    )
    return found is not None and found.node is target


def _aliases(index: Index, module: Module, target: Importable) -> Iterator[tuple[Module, str]]:
    return (
        (module, alias)
        for alias, (_, original) in module_imports(module).items()
        if original == target.name and _reaches(index, module, alias, target)
    )


@cache
def importers(index: Index, defining: Module, target: Importable) -> tuple[tuple[Module, str], ...]:
    pattern: Final = _import_pattern(target.name)
    paths: Final = tuple(
        path
        for path, source in index.sources.items()
        if path != defining.path and target.name in source and pattern.search(source)
    )
    return tuple(chain.from_iterable(_aliases(index, module, target) for module in _loaded(index, paths)))


def _owning_class(module: Module, node: FunctionNode) -> ClassInfo | None:
    return next((info for info in class_at(module).values() if any(child is node for child in info.node.body)), None)


def _sites_in(index: Index, module: Module, called: str, node: FunctionNode, method: bool) -> Iterator[CallSite]:
    return (CallSite(node, method, call, context) for call, context in calls_by_name(index, module).get(called, ()))


def _imported_sites(index: Index, module: Module, node: FunctionNode, method: bool) -> Iterator[CallSite]:
    owner: Final = _owning_class(module, node)
    target: Final = node if owner is None else owner.node
    return chain.from_iterable(
        _sites_in(index, importer, alias if owner is None else node.name, node, method)
        for importer, alias in importers(index, module, target)
    )


def call_sites(index: Index, module: Module, frame: Frame) -> Iterator[CallSite]:
    method: Final = bool(frame.arguments)
    yield from _sites_in(index, module, frame.node.name, frame.node, method)
    yield from _imported_sites(index, module, frame.node, method)


def _site_tables(index: Index, site: CallSite, parameter: str) -> tuple[Table, ...]:
    argument: Final = site_argument(site, parameter)
    return () if argument is None else value_tables(index, resolve(index, argument, site.context))


def _at_site(
    keywords: Mapping[str | None, ast.expr], name: str, context: Context, site: CallSite
) -> tuple[ast.expr, Context] | None:
    value: Final = keywords.get(name)
    if not isinstance(value, ast.Name) or value.id not in _parameters(site.function):
        return None if value is None else (value, context)
    passed: Final = site_argument(site, value.id)
    return None if passed is None else (passed, site.context)


def _site_strings(site: CallSite) -> Mapping[str, str]:
    passed: Final = ((parameter, site_argument(site, parameter)) for parameter in _parameters(site.function))
    texts: Final = ((parameter, None if value is None else _string_of(value, NO_NAMES)) for parameter, value in passed)
    return MappingProxyType({parameter: text for parameter, text in texts if text is not None})


def site_bounds(index: Index, call: ast.Call, table: Table, context: Context, site: CallSite) -> bool:
    if call.args or any(keyword.arg is None for keyword in call.keywords):
        return True
    keywords: Final = MappingProxyType({keyword.arg: keyword.value for keyword in call.keywords})
    take: Final = _at_site(keywords, "take", context, site) if _method(call) in TAKE_BOUNDED else None
    where: Final = _at_site(keywords, "where", context, site)
    names: Final = _site_strings(site)
    return (take is not None and not may_be_none(index, *take)) or (
        where is not None and where_bounds(index, where[0], table, where[1], names if where[1] is context else NO_NAMES)
    )


def _passed_tables(index: Index, module: Module, call: ast.Call, context: Context) -> Iterator[Table]:
    found: Final = _receiver_parameter(call, context)
    if found is None:
        return
    frame, parameter = found
    for site in call_sites(index, module, frame):
        yield from (
            table
            for table in _site_tables(index, site, parameter)
            if table.growing and not site_bounds(index, call, table, context, site)
        )


def unbounded_tables(index: Index, module: Module, call: ast.Call, context: Context) -> tuple[Table, ...]:
    tables: Final = read_tables(index, call, context)
    if not tables:
        return tuple(dict.fromkeys(_passed_tables(index, module, call, context)))
    return tuple(table for table in tables if table.growing and not bounded_or_opaque(index, call, table, context))


def _columns_hint(names: frozenset[str]) -> str:
    return ", ".join(f"`{name}`" for name in sorted(names)) or "none in the schema"


def _prisma_message(method: str, table: Table) -> str:
    paging: Final = "no `take=` and " if method in TAKE_BOUNDED else ""
    fix: Final = "Page it with `take=`, filter" if method in TAKE_BOUNDED else "Filter"
    return (
        f"`{method}` reads `{table.model}`, a table that grows with traffic, with {paging}no equality filter on a "
        f"field unique by itself ({_columns_hint(table.fields)}), so one call reads every matching row. {fix} on "
        f"one of those fields, or record the bound with `# bounded-read-ok: <reason>`"
    )


def prisma_findings(index: Index, module: Module, scope_of: Callable[[int], str]) -> Iterator[Finding]:
    if READ_CALL.search(module.source) is None:
        return
    for call, context in calls_matching(index, module, module.tree, (), None, _is_read_call):
        line = call.func.end_lineno or call.lineno
        method = _method(call)
        for table in unbounded_tables(index, module, call, context):
            yield Finding(
                module.path,
                line,
                "prisma",
                _prisma_message(method, table),
                scope=scope_of(line),
                table=table.model,
                subject=method,
            )


@dataclass(frozen=True, slots=True)
class Reference:
    offset: int
    table: Table
    keyword: str


def _blank(match: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", match.group())


@cache
def equality_pattern(table: Table, alias: str | None, joined: bool) -> re.Pattern[str]:
    qualifier: Final = rf'"?(?:{_alternation((table.sql_name, *((alias,) if alias else ())))})"?\s*\.\s*'
    columns: Final = _alternation(table.columns)
    forward: Final = rf'(?<![\w."])(?:{qualifier})?"?(?:{columns})"?\s*(?:=|\bIN\s*\()'
    lowered: Final = rf'\bLOWER\s*\(\s*(?:{qualifier})?"?(?:{_alternation(table.lowered)})"?\s*\)\s*(?:=|\bIN\s*\()'
    shared: Final = rf'\bUSING\s*\(\s*(?:"?\w+"?\s*,\s*)*"?(?:{columns})"?\s*[,)]'
    reverse: Final = rf'=\s*{qualifier}"?(?:{columns})"?(?![\w"])'
    return re.compile("|".join((forward, lowered, *((shared, reverse) if joined else ()))), re.IGNORECASE)


Parens: TypeAlias = tuple[tuple[int, ...], tuple[tuple[int, int], ...]]


def _paren_step(state: Parens, item: tuple[int, str]) -> Parens:
    stack, pairs = state
    index, char = item
    if char == "(":
        return (*stack, index), pairs
    return (stack[:-1], (*pairs, (stack[-1], index))) if stack else state


@cache
def subquery_spans(statement: str) -> tuple[tuple[int, int], ...]:
    parens: Final = ((index, char) for index, char in enumerate(statement) if char in "()")
    unclosed, pairs = reduce(_paren_step, parens, ((), ()))
    return tuple(
        (start, end)
        for start, end in (*pairs, *((start, len(statement)) for start in unclosed))
        if SQL_SUBQUERY.match(statement, start + 1)
    )


@cache
def own_text(statement: str, start: int, end: int) -> str:
    nested: Final = tuple((inner, close) for inner, close in subquery_spans(statement) if start < inner and close < end)
    return "".join(
        char if start < index < end and not any(inner < index < close for inner, close in nested) else " "
        for index, char in enumerate(statement)
    )


def _limited(levels: Iterable[str]) -> bool:
    for text in levels:
        if SQL_AGGREGATE.search(text):
            return False
        if SQL_LIMIT.search(text):
            return True
    return False


def _top_level(text: str, tokens: re.Pattern[str], start: int = 0) -> tuple[tuple[re.Match[str], int], ...]:
    found: Final = tuple(tokens.finditer(text, start))
    deltas: Final = (1 if token.group() == "(" else -1 if token.group() == ")" else 0 for token in found)
    return tuple(zip(found, accumulate(deltas, initial=0)))


def clause_end(text: str, start: int) -> int:
    return next(
        (
            token.start()
            for token, depth in _top_level(text, SQL_CLAUSE_TOKEN, start)
            if depth == 0 and token.group() != "("
        ),
        len(text),
    )


def _split_top_level(text: str, tokens: re.Pattern[str]) -> tuple[str, ...]:
    cuts: Final = tuple(
        token for token, depth in _top_level(text, tokens) if depth == 0 and token.group() not in PARENS
    )
    starts: Final = (0, *(cut.end() for cut in cuts))
    ends: Final = (*(cut.start() for cut in cuts), len(text))
    return tuple(text[begin:end] for begin, end in zip(starts, ends))


def _unwrapped(text: str) -> str:
    stripped: Final = text.strip()
    if not stripped.startswith("("):
        return stripped
    closing: Final = next(
        (
            token.start()
            for token, depth in _top_level(stripped, SQL_PAREN_TOKEN)
            if token.group() == ")" and depth == 1
        ),
        None,
    )
    return _unwrapped(stripped[1:-1]) if closing == len(stripped) - 1 else stripped


def condition_bounds(condition: str, pattern: re.Pattern[str]) -> bool:
    inner: Final = _unwrapped(condition)
    branches: Final = _split_top_level(inner, SQL_OR_TOKEN)
    if len(branches) > 1:
        return all(condition_bounds(branch, pattern) for branch in branches)
    conjuncts: Final = _split_top_level(inner, SQL_AND_TOKEN)
    if len(conjuncts) > 1:
        return any(condition_bounds(conjunct, pattern) for conjunct in conjuncts)
    return pattern.search(inner) is not None


def _clause_bounds(text: str, start: re.Match[str], pattern: re.Pattern[str]) -> bool:
    end: Final = clause_end(text, start.end())
    if start.group().upper() == "USING":
        return pattern.search(text, start.start(), end) is not None
    return condition_bounds(text[start.end() : end], pattern)


def statement_is_bounded(statement: str, offset: int, table: Table, alias: str | None, joined: bool) -> bool:
    if table.aggregated:
        return False
    enclosing: Final = sorted(
        (span for span in subquery_spans(statement) if span[0] < offset < span[1]), key=lambda span: -span[0]
    )
    levels: Final = (*enclosing, (-1, len(statement)))
    innermost: Final = own_text(statement, *levels[0])
    pattern: Final = equality_pattern(table, alias, joined)
    if any(_clause_bounds(innermost, start, pattern) for start in SQL_FILTER_START.finditer(innermost, offset)):
        return True
    return _limited(own_text(statement, *level) for level in levels)


def unbounded_references(schema: Schema, text: str) -> Iterator[Reference]:
    if not schema.mentioned(text):
        return
    cleaned: Final = SQL_COMMENT.sub(_blank, text)
    for statement in SQL_STATEMENT.finditer(cleaned):
        body = statement.group()
        for match in schema.references.finditer(body):
            table = schema.by_sql_name[(match.group("quoted") or match.group("folded")).lower()]
            keyword = match.group("keyword").upper()
            if not statement_is_bounded(body, match.start(), table, match.group("alias"), keyword == "JOIN"):
                yield Reference(statement.start() + match.start(), table, keyword)


def _view_definition(match: re.Match[str]) -> ViewDefinition:
    quoted: Final = match.group("quoted")
    return ViewDefinition(
        name=quoted if quoted is not None else match.group("plain").lower(),
        body=match.group("body"),
        materialized=match.group("materialized") is not None,
    )


def view_definitions(texts: Iterable[str]) -> tuple[ViewDefinition, ...]:
    cleaned: Final = (SQL_COMMENT.sub(_blank, text) for text in texts)
    return tuple(map(_view_definition, chain.from_iterable(map(VIEW_DEFINITION.finditer, cleaned))))


def _aggregated_at(statement: str, offset: int) -> bool:
    enclosing: Final = (span for span in subquery_spans(statement) if span[0] < offset < span[1])
    return any(SQL_AGGREGATE.search(own_text(statement, *level)) for level in (*enclosing, (-1, len(statement))))


def _shared(sets: Iterable[frozenset[str]]) -> frozenset[str]:
    collected: Final = tuple(sets)
    return reduce(frozenset.intersection, collected) if collected else frozenset()


def _view_table(schema: Schema, definition: ViewDefinition) -> Table | None:
    references: Final = tuple(
        reference
        for reference in unbounded_references(schema, definition.body)
        if reference.table.sql_name != definition.name
    )
    if not references:
        return None
    aggregated: Final = not definition.materialized and any(
        reference.table.aggregated or _aggregated_at(definition.body, reference.offset) for reference in references
    )
    keyed: Final = () if aggregated or definition.materialized else tuple(ref.table for ref in references)
    return Table(
        model=definition.name,
        sql_name=definition.name,
        fields=frozenset(),
        columns=_shared(table.columns for table in keyed),
        lowered=_shared(table.lowered for table in keyed),
        view_of=frozenset(reference.table.sql_name for reference in references),
        aggregated=aggregated,
    )


def _merged_view(tables: tuple[Table, ...]) -> Table:
    aggregated: Final = any(table.aggregated for table in tables)
    return replace(
        tables[0],
        columns=frozenset() if aggregated else _shared(table.columns for table in tables),
        lowered=frozenset() if aggregated else _shared(table.lowered for table in tables),
        view_of=frozenset().union(*(table.view_of for table in tables)),
        aggregated=aggregated,
    )


def _settled_views(
    tables: tuple[Table, ...], definitions: tuple[ViewDefinition, ...], views: tuple[Table, ...], rounds: int
) -> tuple[Table, ...]:
    current: Final = _schema(tables, views, definitions)
    reserved: Final = frozenset(table.sql_name.lower() for table in tables)
    found: Final = (view for view in (_view_table(current, d) for d in definitions) if view is not None)
    grouped: Final = _grouped((view.sql_name, view) for view in found if view.sql_name.lower() not in reserved)
    settled: Final = tuple(map(_merged_view, grouped.values()))
    return settled if settled == views or rounds <= 0 else _settled_views(tables, definitions, settled, rounds - 1)


def with_views(schema: Schema, definitions: Iterable[ViewDefinition]) -> Schema:
    added: Final = tuple(definitions)
    if not added:
        return schema
    known: Final = (*schema.definitions, *added)
    return _schema(schema.tables, _settled_views(schema.tables, known, (), len(known)), known)


def _quoted_names(names: frozenset[str]) -> str:
    return ", ".join(f"`{name}`" for name in sorted(names))


def _raw_sql_message(reference: Reference, marker: str) -> str:
    table: Final = reference.table
    if table.aggregated:
        return (
            f"SQL reads the view `{table.sql_name}` (after `{reference.keyword}`), which aggregates "
            f"{_quoted_names(table.view_of)} on every read, so no `LIMIT` or filter on the outer query bounds the rows "
            f"it reads. Read a table that stores the totals instead, or record the bound with "
            f"`{marker} bounded-read-ok: <reason>`"
        )
    described: Final = (
        f"a view of {_quoted_names(table.view_of)}, which grows with traffic,"
        if table.view_of
        else "a table that grows with traffic,"
    )
    return (
        f"SQL reads `{table.sql_name}` (after `{reference.keyword}`), {described} "
        f"with no `LIMIT` on a non-aggregate statement and no equality on a column unique by itself "
        f"({_columns_hint(table.columns)}), so it reads every matching row. Page it, filter on one of "
        f"those columns, or record the bound with `{marker} bounded-read-ok: <reason>`"
    )


def _fstring_part_ids(tree: ast.AST) -> frozenset[int]:
    return frozenset(
        id(part)
        for node in ast.walk(tree)
        if isinstance(node, ast.JoinedStr)
        for value in node.values
        for part in (
            (value,)
            if isinstance(value, ast.Constant)
            else tuple(ast.walk(value.format_spec))
            if isinstance(value, ast.FormattedValue) and value.format_spec is not None
            else ()
        )
    )


def _docstring_ids(tree: ast.AST) -> frozenset[int]:
    return frozenset(
        id(first.value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body
        for first in (node.body[0],)
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)
    )


def _literal_text(node: ast.AST) -> str | None:
    match node:
        case ast.Constant(value=str(text)):
            return text
        case ast.JoinedStr(values=values):
            return "".join(value.value if isinstance(value, ast.Constant) else SLOT for value in values)
        case _:
            return None


def _added_pieces(node: ast.expr) -> tuple[ast.expr, ...]:
    match node:
        case ast.BinOp(left=left, op=ast.Add(), right=right):
            return (*_added_pieces(left), *_added_pieces(right))
        case _:
            return (node,)


@dataclass(frozen=True, slots=True)
class SqlText:
    node: ast.expr
    text: str
    slots: tuple[ast.expr | None, ...]


def _slot(value: ast.FormattedValue) -> ast.expr | None:
    return value.value if value.conversion == -1 and value.format_spec is None else None


def _slots(node: ast.expr, text: str | None) -> tuple[ast.expr | None, ...]:
    match node:
        case ast.JoinedStr(values=values):
            return tuple(_slot(value) for value in values if isinstance(value, ast.FormattedValue))
        case _:
            return () if text is not None else (node,)


def sql_texts(tree: ast.AST) -> Iterator[SqlText]:
    additions: Final = tuple(
        node for node in ast.walk(tree) if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add)
    )
    operands: Final = frozenset(id(operand) for node in additions for operand in (node.left, node.right))
    chains: Final = tuple(
        (node, pieces)
        for node in additions
        if id(node) not in operands
        for pieces in (tuple((piece, _literal_text(piece)) for piece in _added_pieces(node)),)
        if any(text is not None for _, text in pieces)
    )
    joined: Final = frozenset(id(piece) for _, pieces in chains for piece, text in pieces if text is not None)
    excluded: Final = _fstring_part_ids(tree) | _docstring_ids(tree) | joined
    yield from (
        SqlText(
            node,
            "".join(SLOT if text is None else text for _, text in pieces),
            tuple(chain.from_iterable(_slots(piece, text) for piece, text in pieces)),
        )
        for node, pieces in chains
    )
    yield from (
        SqlText(node, text, _slots(node, text))
        for node in ast.walk(tree)
        if isinstance(node, (ast.Constant, ast.JoinedStr)) and id(node) not in excluded
        for text in (_literal_text(node),)
        if text is not None
    )


Denoted: TypeAlias = tuple[tuple[ast.expr, Context], ...]


def _joined(found: Iterable[Denoted | None]) -> Denoted | None:
    collected: Final = tuple(found)
    if any(item is None for item in collected):
        return None
    return tuple(chain.from_iterable(item for item in collected if item is not None))


def _bound_in_frames(name: str, context: Context) -> bool:
    return any(name in scope_bindings(frame.node) for frame in context.frames)


def _module_named(index: Index, dotted: str) -> Module | None:
    paths: Final = tuple(
        path for path in index.module_files.get(dotted.rsplit(".", 1)[-1], ()) if _defines_module(path, dotted)
    )
    found: Final = _single(paths)
    loaded: Final = None if found is None else index.load(found)
    return loaded if isinstance(loaded, Module) else None


def _imported_value(index: Index, name: str, context: Context) -> Denoted | None:
    imported: Final = module_imports(context.module).get(name)
    single: Final = len(scope_bindings(context.module.tree).get(name, ())) == 1
    if imported is None or not single or _bound_in_frames(name, context):
        return None
    source, original = imported
    target: Final = _module_named(index, source)
    entered: Final = None if target is None else context.entering(hash((str(target.path), original)))
    if target is None or entered is None:
        return None
    return _denoted_name(index, original, Context(target, (), entered.active))


def _denoted_bound(index: Index, bound: Bound) -> Denoted | None:
    entered: Final = bound.context.entering(id(bound.expr))
    return None if entered is None else _denoted(index, bound.expr, entered)


def _denoted_name(index: Index, name: str, context: Context) -> Denoted | None:
    found: Final = lookup(name, context)
    match found:
        case Bound():
            return _denoted_bound(index, found)
        case Rebound(bounds=bounds):
            return _joined(_denoted_bound(index, bound) for bound in bounds)
        case None:
            return _imported_value(index, name, context)
        case _:
            return None


def _assigned_in_class(child: ast.stmt, attr: str) -> ast.expr | None:
    match child:
        case ast.Assign(targets=[ast.Name(id=name)], value=value) if name == attr:
            return value
        case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value) if name == attr:
            return value
        case _:
            return None


@cache
def class_attribute(node: ast.ClassDef, attr: str) -> ast.expr | None:
    found: Final = tuple(
        value for value in (_assigned_in_class(child, attr) for child in node.body) if value is not None
    )
    return found[-1] if found else None


def _annotated_field(child: ast.stmt) -> str | None:
    match child:
        case ast.AnnAssign(target=ast.Name(id=name)):
            return name
        case _:
            return None


def _class_value(index: Index, cls: ClassInfo, attr: str, context: Context) -> Denoted | None:
    owner: Final = next((owner for owner in mro(index, cls) if class_attribute(owner.node, attr) is not None), None)
    value: Final = None if owner is None else class_attribute(owner.node, attr)
    if owner is None or value is None:
        return None
    return _denoted(index, value, Context(owner.module, (), context.active))


@cache
def record_fields(index: Index, cls: ClassInfo) -> tuple[str, ...] | None:
    lineage: Final = tuple(reversed(mro(index, cls)))
    if any(class_function(owner.node, "__init__") is not None for owner in lineage):
        return None
    statements: Final = chain.from_iterable(owner.node.body for owner in lineage)
    return tuple(dict.fromkeys(name for name in map(_annotated_field, statements) if name is not None))


def _field_value(index: Index, cls: ClassInfo, call: ast.Call, attr: str, context: Context) -> Denoted | None:
    fields: Final = record_fields(index, cls)
    opaque: Final = any(isinstance(arg, ast.Starred) for arg in call.args) or any(
        keyword.arg is None for keyword in call.keywords
    )
    if fields is None or opaque:
        return None
    passed: Final = (*zip(fields, call.args), *((keyword.arg, keyword.value) for keyword in call.keywords))
    value: Final = next((value for name, value in passed if name == attr), None)
    return _class_value(index, cls, attr, context) if value is None else _denoted(index, value, context)


def _member(index: Index, node: ast.expr, attr: str, context: Context) -> Denoted | None:
    match node:
        case ast.Call(func=ast.Name(id=name) | ast.Attribute(attr=name)):
            cls: Final = find_class(index, context.module, name)
            return None if cls is None else _field_value(index, cls, node, attr, context)
        case _:
            return None


def _class_of(index: Index, owner: ast.expr, context: Context) -> ClassInfo | None:
    named: Final = (
        find_class(index, context.module, owner.id)
        if isinstance(owner, ast.Name) and not _bound_in_frames(owner.id, context)
        else None
    )
    if named is not None:
        return named
    instance: Final = resolve(index, owner, context)
    return instance.cls if isinstance(instance, Instance) else None


def _denoted_attribute(index: Index, owner: ast.expr, attr: str, context: Context) -> Denoted | None:
    owners: Final = _denoted(index, owner, context)
    if owners is not None:
        return _joined(_member(index, node, attr, at) for node, at in owners)
    cls: Final = _class_of(index, owner, context)
    return None if cls is None else _class_value(index, cls, attr, context)


def _constants(denoted: Denoted | None) -> tuple[object, ...] | None:
    if denoted is None or not all(isinstance(node, ast.Constant) for node, _ in denoted):
        return None
    return tuple(node.value for node, _ in denoted if isinstance(node, ast.Constant))


def _item(index: Index, container: ast.expr, context: Context, keys: tuple[object, ...] | None) -> Denoted | None:
    match container, keys:
        case ast.Tuple(elts=elts) | ast.List(elts=elts), (int(at),) if -len(elts) <= at < len(elts):
            starred: Final = any(isinstance(element, ast.Starred) for element in elts)
            return None if starred else _denoted(index, elts[at], context)
        case ast.Dict(keys=names, values=values), _ if all(name is not None for name in names):
            picked: Final = tuple(
                value
                for name, value in zip(names, values)
                if keys is None or (isinstance(name, ast.Constant) and name.value in keys)
            )
            return _joined(_denoted(index, value, context) for value in picked) if picked else None
        case _:
            return None


def _denoted_subscript(index: Index, inner: ast.expr, key: ast.expr, context: Context) -> Denoted | None:
    containers: Final = _denoted(index, inner, context)
    keys: Final = _constants(_denoted(index, key, context))
    if containers is None:
        return None
    return _joined(_item(index, container, at, keys) for container, at in containers)


def _denoted(index: Index, expr: ast.expr, context: Context) -> Denoted | None:
    match expr:
        case ast.Name(id=name):
            return _denoted_name(index, name, context)
        case ast.Attribute(value=owner, attr=attr):
            return _denoted_attribute(index, owner, attr, context)
        case ast.Subscript(value=inner, slice=key):
            return _denoted_subscript(index, inner, key, context)
        case ast.IfExp(body=body, orelse=orelse):
            return _joined(_denoted(index, branch, context) for branch in (body, orelse))
        case _:
            return ((expr, context),)


def string_values(index: Index, expr: ast.expr | None, context: Context) -> frozenset[str] | None:
    denoted: Final = None if expr is None else _denoted(index, expr, context)
    texts: Final = () if denoted is None else tuple(_literal_text(node) for node, _ in denoted)
    if not texts or any(text is None or SLOT in text for text in texts):
        return None
    return frozenset(text for text in texts if text is not None)


def node_contexts(
    module: Module, node: ast.AST, frames: tuple[Frame, ...], cls: ClassInfo | None, wanted: frozenset[int]
) -> Iterator[tuple[int, Context]]:
    for child in ast.iter_child_nodes(node):
        if id(child) in wanted:
            yield id(child), Context(module, frames)
        match child:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                frame = Frame(child, _default_arguments(child, cls))
                yield from node_contexts(module, child, (*frames, frame), None, wanted)
            case ast.ClassDef():
                yield from node_contexts(module, child, frames, class_at(module).get(id(child)), wanted)
            case _:
                yield from node_contexts(module, child, frames, cls, wanted)


def _substituted(pieces: tuple[str, ...], keys: tuple[str, ...], key: str, value: str) -> str:
    return pieces[0] + "".join((value if slot == key else SLOT) + piece for slot, piece in zip(keys, pieces[1:]))


def sql_variants(index: Index, sql: SqlText, context: Context) -> tuple[str, ...]:
    pieces: Final = tuple(sql.text.split(SLOT))
    if len(pieces) != len(sql.slots) + 1:
        return (sql.text,)
    keys: Final = tuple("" if slot is None else ast.dump(slot) for slot in sql.slots)
    positions: Final = (sql.text.count(SLOT, 0, match.end()) - 1 for match in SQL_TABLE_SLOT.finditer(sql.text))
    named: Final = {keys[at]: sql.slots[at] for at in positions if sql.slots[at] is not None}
    values: Final = ((key, string_values(index, slot, context)) for key, slot in named.items())
    return (
        sql.text,
        *chain.from_iterable(
            (_substituted(pieces, keys, key, value) for value in sorted(found or ())) for key, found in values
        ),
    )


def _keyed(references: Iterable[Reference]) -> Iterator[tuple[tuple[str, str, int], Reference]]:
    ordered: Final = tuple(references)
    pairs: Final = tuple((reference.table.model, reference.keyword) for reference in ordered)
    return (((*pair, pairs[:at].count(pair)), reference) for at, (pair, reference) in enumerate(zip(pairs, ordered)))


def distinct_references(schema: Schema, variants: tuple[str, ...]) -> tuple[Reference, ...]:
    keyed: Final = chain.from_iterable(_keyed(unbounded_references(schema, text)) for text in variants)
    return tuple(dict(keyed).values())


def _text_references(index: Index, sql: SqlText, context: Context | None) -> Iterator[tuple[ast.expr, Reference]]:
    variants: Final = (sql.text,) if context is None else sql_variants(index, sql, context)
    return ((sql.node, reference) for reference in distinct_references(index.schema, variants))


def _sql_references(index: Index, module: Module) -> Iterator[tuple[ast.expr, Reference]]:
    texts: Final = tuple(sql_texts(module.tree))
    slotted: Final = frozenset(id(sql.node) for sql in texts if SQL_TABLE_SLOT.search(sql.text))
    contexts: Final = MappingProxyType(dict(node_contexts(module, module.tree, (), None, slotted) if slotted else ()))
    return chain.from_iterable(_text_references(index, sql, contexts.get(id(sql.node))) for sql in texts)


def raw_sql_findings(index: Index, module: Module, scope_of: Callable[[int], str]) -> Iterator[Finding]:
    if not (index.schema.mentioned(module.source) or LOWERED_TABLE_SLOT.search(module.source.lower())):
        return
    for node, reference in _sql_references(index, module):
        yield Finding(
            module.path,
            node.lineno,
            "raw-sql",
            _raw_sql_message(reference, "#"),
            scope=scope_of(node.lineno),
            table=reference.table.model,
            subject=reference.keyword,
        )


def marker_findings(path: Path, markers: Markers, scope_of: Callable[[int], str]) -> Iterator[Finding]:
    for line, marker in sorted(markers.by_line.items()):
        if not marker.valid:
            yield Finding(
                path,
                line,
                "marker",
                "`# bounded-read-ok` needs a reason naming the bound: `# bounded-read-ok: <reason>`",
                scope=scope_of(line),
                subject="bounded-read-ok",
            )


def check_module(index: Index, module: Module) -> tuple[Finding, ...]:
    markers: Final = read_markers(module.source)
    scope_of: Final = scope_finder(module.tree)
    return (
        *marker_findings(module.path, markers, scope_of),
        *(
            finding
            for finding in (*prisma_findings(index, module, scope_of), *raw_sql_findings(index, module, scope_of))
            if not markers.exempt(finding.line)
        ),
    )


def _line_at(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def check_sql_file(schema: Schema, path: Path) -> tuple[Finding, ...]:
    try:
        text: Final = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return (Finding(path, 0, "unreadable", str(exc)),)
    markers: Final = tuple(SQL_MARKER.finditer(text))
    invalid: Final = tuple(
        Finding(
            path,
            _line_at(text, marker.start()),
            "marker",
            "`-- bounded-read-ok` needs a reason naming the bound: `-- bounded-read-ok: <reason>`",
            scope=SQL_FILE_SCOPE,
            subject="bounded-read-ok",
        )
        for marker in markers
        if len((marker.group("reason") or "").strip()) < MIN_REASON_LEN
    )
    if len(invalid) < len(markers):
        return invalid
    return (
        *invalid,
        *(
            Finding(
                path,
                _line_at(text, reference.offset),
                "raw-sql",
                _raw_sql_message(reference, "--"),
                scope=SQL_FILE_SCOPE,
                table=reference.table.model,
                subject=reference.keyword,
            )
            for reference in unbounded_references(schema, text)
        ),
    )


@dataclass(frozen=True, slots=True)
class RustToken:
    kind: str
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True, eq=False)
class RustSource:
    text: str
    tokens: tuple[RustToken, ...]
    comments: tuple[RustToken, ...]
    depths: tuple[int, ...]
    closes: Mapping[int, int]


@dataclass(frozen=True, slots=True)
class RustItem:
    start: int
    end: int
    name: str


def _rust_unescape(match: re.Match[str]) -> str:
    code: Final = match.group("byte") or match.group("code")
    if code is not None:
        return chr(int(code, 16))
    char: Final = match.group("char")
    return "" if char is None else RUST_ESCAPES.get(char, char)


def _rust_token(match: re.Match[str]) -> RustToken:
    raw: Final = match.group("raw_text")
    plain: Final = match.group("text")
    if raw is not None:
        return RustToken("string", match.start(), match.end(), raw)
    if plain is not None:
        return RustToken("string", match.start(), match.end(), RUST_ESCAPE.sub(_rust_unescape, plain))
    return RustToken(match.lastgroup or "punct", match.start(), match.end(), match.group())


def _bracket_delta(token: RustToken) -> int:
    if token.kind != "punct":
        return 0
    return 1 if token.text in OPENERS else -1 if token.text in CLOSERS else 0


def _bracket_pairs(tokens: tuple[RustToken, ...], depths: tuple[int, ...]) -> Mapping[int, int]:
    brackets: Final = sorted(
        (depths[at] if token.text in OPENERS else depths[at + 1], at)
        for at, token in enumerate(tokens)
        if _bracket_delta(token)
    )
    return MappingProxyType(
        {
            opener: closer
            for (level, opener), (next_level, closer) in zip(brackets, brackets[1:])
            if level == next_level and tokens[opener].text in OPENERS and tokens[closer].text in CLOSERS
        }
    )


def parse_rust(text: str) -> RustSource:
    scanned: Final = tuple(map(_rust_token, RUST_TOKEN.finditer(text)))
    tokens: Final = tuple(token for token in scanned if token.kind != "comment")
    depths: Final = tuple(accumulate(map(_bracket_delta, tokens), initial=0))
    return RustSource(
        text=text,
        tokens=tokens,
        comments=tuple(token for token in scanned if token.kind == "comment"),
        depths=depths,
        closes=_bracket_pairs(tokens, depths),
    )


def _item_terminator(source: RustSource, start: int) -> int | None:
    level: Final = source.depths[start]
    within: Final = takewhile(lambda at: source.depths[at] >= level, range(start, len(source.tokens)))
    return next((at for at in within if source.depths[at] == level and source.tokens[at].text in ("{", ";")), None)


def _without_generics(header: tuple[RustToken, ...]) -> tuple[RustToken, ...]:
    if not header or header[0].text != "<":
        return header
    arrows: Final = frozenset(
        at
        for at, (before, token) in enumerate(zip(header, header[1:]), 1)
        if before.text == "-" and token.text == ">" and before.end == token.start
    )
    depths: Final = tuple(
        accumulate(
            1 if token.text == "<" else -1 if token.text == ">" and at not in arrows else 0
            for at, token in enumerate(header)
        )
    )
    end: Final = next((at for at, depth in enumerate(depths) if depth == 0), len(header) - 1)
    return header[end + 1 :]


def _impl_name(header: tuple[RustToken, ...]) -> str | None:
    words: Final = tuple(token.text for token in _without_generics(header))
    clause: Final = words[: words.index("where")] if "where" in words else words
    target: Final = clause[len(clause) - clause[::-1].index("for") :] if "for" in clause else clause
    path: Final = tuple(
        word for word in takewhile(lambda text: text != "<", target) if word[0].isalpha() or word[0] == "_"
    )
    return path[-1] if path else None


def _rust_item(source: RustSource, at: int) -> RustItem | None:
    terminator: Final = _item_terminator(source, at)
    end: Final = None if terminator is None else source.closes.get(terminator)
    if terminator is None or end is None:
        return None
    following: Final = source.tokens[at + 1]
    name: Final = (
        _impl_name(source.tokens[at + 1 : terminator])
        if source.tokens[at].text == "impl"
        else following.text
        if following.kind == "word"
        else None
    )
    return None if name is None else RustItem(source.tokens[at].start, source.tokens[end].end, name)


def _starts_item(source: RustSource, at: int) -> bool:
    token: Final = source.tokens[at]
    if token.kind != "word" or token.text not in RUST_SCOPED_ITEMS:
        return False
    previous: Final = source.tokens[at - 1].text if at else "}"
    return token.text != "impl" or previous in RUST_ITEM_BOUNDARIES


def rust_items(source: RustSource) -> tuple[RustItem, ...]:
    starts: Final = (at for at in range(len(source.tokens) - 1) if _starts_item(source, at))
    return tuple(item for item in (_rust_item(source, at) for at in starts) if item is not None)


def rust_scope_finder(items: tuple[RustItem, ...]) -> Callable[[int], str]:
    def scope_at(offset: int) -> str:
        enclosing: Final = sorted((item for item in items if item.start <= offset < item.end), key=lambda i: i.start)
        return ".".join(item.name for item in enclosing) or MODULE_SCOPE

    return scope_at


def _test_region(source: RustSource, at: int) -> tuple[int, int] | None:
    terminator: Final = _item_terminator(source, at + len(RUST_TEST_ATTRIBUTE))
    if terminator is None:
        return None
    return source.tokens[at].start, source.tokens[source.closes.get(terminator, terminator)].end


def rust_test_regions(source: RustSource) -> tuple[tuple[int, int], ...]:
    texts: Final = tuple(token.text for token in source.tokens)
    width: Final = len(RUST_TEST_ATTRIBUTE)
    attributes: Final = tuple(at for at, text in enumerate(texts) if text == "#")
    if any(source.depths[at] == 0 and texts[at : at + width + 1] == RUST_TEST_INNER_ATTRIBUTE for at in attributes):
        return ((0, len(source.text)),)
    starts: Final = (at for at in attributes if texts[at : at + width] == RUST_TEST_ATTRIBUTE)
    return tuple(region for region in (_test_region(source, at) for at in starts) if region is not None)


def _concat_piece(source: RustSource, begin: int, end: int) -> str:
    first: Final = source.tokens[begin]
    if end - begin == 1 and first.kind == "string":
        return first.text
    if first.text == "concat!" and source.closes.get(begin + 1) == end - 1:
        return _concat_text(source, begin)
    return SLOT


def _concat_text(source: RustSource, at: int) -> str:
    opener: Final = at + 1
    closer: Final = source.closes[opener]
    level: Final = source.depths[opener] + 1
    commas: Final = tuple(
        comma
        for comma in range(opener + 1, closer)
        if source.depths[comma] == level and source.tokens[comma].text == ","
    )
    pieces: Final = zip((opener + 1, *(comma + 1 for comma in commas)), (*commas, closer))
    return "".join(_concat_piece(source, begin, end) for begin, end in pieces if begin < end)


def rust_sql_texts(source: RustSource) -> Iterator[tuple[int, str]]:
    regions: Final = rust_test_regions(source)
    concats: Final = tuple(
        (at, source.closes[at + 1])
        for at, token in enumerate(source.tokens[:-1])
        if token.text == "concat!" and at + 1 in source.closes
    )
    outermost: Final = tuple(
        (at, closer) for at, closer in concats if not any(o < at and closer <= c for o, c in concats)
    )
    joined: Final = frozenset(chain.from_iterable(range(at, closer + 1) for at, closer in outermost))

    def live(offset: int) -> bool:
        return not any(start <= offset < end for start, end in regions)

    yield from (
        (source.tokens[at].start, _concat_text(source, at)) for at, _ in outermost if live(source.tokens[at].start)
    )
    yield from (
        (token.start, token.text)
        for at, token in enumerate(source.tokens)
        if token.kind == "string" and at not in joined and live(token.start)
    )


def _rust_markers(text: str, comments: tuple[RustToken, ...]) -> tuple[tuple[RustToken, Marker], ...]:
    found: Final = ((comment, RUST_MARKER.search(comment.text)) for comment in comments)
    return tuple(
        (
            comment,
            Marker(
                reason=(match.group("reason") or "").strip(),
                standalone=not text[text.rfind("\n", 0, comment.start) + 1 : comment.start].strip(),
            ),
        )
        for comment, match in found
        if match is not None and comment.text.startswith("//")
    )


def _rust_references(schema: Schema, source: RustSource) -> Iterator[tuple[int, Reference]]:
    for offset, sql in rust_sql_texts(source):
        yield from ((offset, reference) for reference in unbounded_references(schema, sql))


def check_rust_file(schema: Schema, path: Path, text: str) -> tuple[Finding, ...]:
    if not schema.mentioned(text) and "bounded-read-ok" not in text:
        return ()
    source: Final = parse_rust(text)
    scope_at: Final = rust_scope_finder(rust_items(source))
    markers: Final = _rust_markers(text, source.comments)
    exempt: Final = Markers(MappingProxyType({_line_at(text, comment.start): marker for comment, marker in markers}))
    return (
        *(
            Finding(
                path,
                _line_at(text, comment.start),
                "marker",
                "`// bounded-read-ok` needs a reason naming the bound: `// bounded-read-ok: <reason>`",
                scope=scope_at(comment.start),
                subject="bounded-read-ok",
            )
            for comment, marker in markers
            if not marker.valid
        ),
        *(
            Finding(
                path,
                line,
                "raw-sql",
                _raw_sql_message(reference, "//"),
                scope=scope_at(offset),
                table=reference.table.model,
                subject=reference.keyword,
            )
            for offset, reference, line in (
                (offset, reference, _line_at(text, offset)) for offset, reference in _rust_references(schema, source)
            )
            if not exempt.exempt(line)
        ),
    )


def _declared_test_modules(path: Path, text: str) -> Iterator[Path]:
    base: Final = path.parent if path.name in RUST_MODULE_ROOTS else path.parent / path.stem
    for match in RUST_TEST_MODULE.finditer(text):
        yield from ((base / f"{match.group(1)}.rs").resolve(), (base / match.group(1)).resolve())


def rust_test_files(sources: Mapping[Path, str]) -> Callable[[Path], bool]:
    declared: Final = frozenset(chain.from_iterable(_declared_test_modules(p, text) for p, text in sources.items()))

    def test_only(path: Path) -> bool:
        resolved: Final = path.resolve()
        return any(candidate in declared for candidate in (resolved, *resolved.parents))

    return test_only


def read_source(path: Path) -> str | Finding:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return Finding(path, 0, "unreadable", str(exc))


def repo_relative(path: Path) -> str:
    resolved: Final = path.resolve()
    return resolved.relative_to(REPO_ROOT).as_posix() if resolved.is_relative_to(REPO_ROOT) else resolved.as_posix()


def _in_sql_root(path: Path) -> bool:
    relative: Final = repo_relative(path)
    return any(relative.startswith(f"{root}/") for root in SQL_ROOTS)


def is_rust_source(path: Path) -> bool:
    return _in_sql_root(path) and not RUST_SKIPPED_DIRECTORIES & frozenset(Path(repo_relative(path)).parts)


def collect_paths(raw: Iterable[str]) -> Iterator[Path]:
    for item in raw:
        path = Path(item)
        if path.is_dir():
            yield from sorted(path.rglob("*.py"))
            yield from sorted(sql for sql in path.rglob("*.sql") if _in_sql_root(sql))
            yield from sorted(rust for rust in path.rglob("*.rs") if is_rust_source(rust))
        elif path.suffix in (".py", ".sql", ".rs"):
            yield path


def _defined_views(index: Index, sql_files: tuple[Path, ...]) -> tuple[ViewDefinition, ...]:
    defining: Final = tuple(
        path for path, source in index.sources.items() if LOWERED_VIEW_STATEMENT.search(source.lower())
    )
    python: Final = (sql.text for sql in chain.from_iterable(sql_texts(m.tree) for m in _loaded(index, defining)))
    files: Final = (text for text in map(read_source, sql_files) if isinstance(text, str))
    return view_definitions(chain(python, files))


def _worth_loading(schema: Schema, source: str) -> bool:
    return bool(
        READ_CALL.search(source)
        or schema.mentioned(source)
        or LOWERED_TABLE_SLOT.search(source.lower())
        or "bounded-read-ok" in source
    )


def scan(paths: Iterable[Path], schema: Schema) -> tuple[Finding, ...]:
    chosen: Final = tuple(dict.fromkeys(paths))
    read: Final = tuple((path, read_source(path)) for path in chosen if path.suffix == ".py")
    sources: Final = MappingProxyType({path: source for path, source in read if isinstance(source, str)})
    unviewed: Final = build_index(schema, sources)
    viewed: Final = with_views(schema, _defined_views(unviewed, tuple(p for p in chosen if p.suffix == ".sql")))
    index: Final = replace(unviewed, schema=viewed)
    loaded: Final = tuple(index.load(path) for path, source in sources.items() if _worth_loading(viewed, source))
    modules: Final = tuple(module for module in loaded if isinstance(module, Module))
    rust: Final = tuple((path, read_source(path)) for path in chosen if path.suffix == ".rs")
    rust_sources: Final = MappingProxyType({path: source for path, source in rust if isinstance(source, str)})
    test_only: Final = rust_test_files(rust_sources)
    return tuple(
        sorted(
            (
                *(finding for _, finding in (*read, *rust) if isinstance(finding, Finding)),
                *(finding for finding in loaded if isinstance(finding, Finding)),
                *(finding for module in modules for finding in check_module(index, module)),
                *(finding for path in chosen if path.suffix == ".sql" for finding in check_sql_file(viewed, path)),
                *chain.from_iterable(
                    check_rust_file(viewed, path, source)
                    for path, source in rust_sources.items()
                    if not test_only(path)
                ),
            ),
            key=lambda f: (str(f.path), f.line, f.kind),
        )
    )


def identify(findings: tuple[Finding, ...]) -> Mapping[str, Finding]:
    ordered: Final = sorted(findings, key=lambda f: (str(f.path), f.line))
    keys: Final = tuple(
        f"{repo_relative(f.path)} {f.scope} {f.kind} {f.table or '-'} {f.subject or '-'}" for f in ordered
    )
    return {f"{key} {keys[:index].count(key)}": finding for index, (key, finding) in enumerate(zip(keys, ordered))}


def sibling_note(key: str, current: Mapping[str, Finding]) -> str:
    group: Final = key.rsplit(" ", 1)[0]
    lines: Final = sorted(finding.line for other, finding in current.items() if other.rsplit(" ", 1)[0] == group)
    if len(lines) < 2:
        return ""
    return (
        f"  The baseline numbers this scope's {len(lines)} matching reads in order (lines "
        f"{', '.join(str(line) for line in lines)}), so the new unbounded read can be any of them\n"
    )


def read_baseline(path: Path) -> frozenset[str]:
    if not path.exists():
        return frozenset()
    return frozenset(
        stripped
        for line in path.read_text(encoding="utf-8").splitlines()
        for stripped in (line.strip(),)
        if stripped and not stripped.startswith("#")
    )


def covered_by(targets: tuple[str, ...]) -> Callable[[str], bool]:
    roots: Final = tuple(repo_relative(Path(target)) for target in targets)

    def covers(entry: str) -> bool:
        entry_path: Final = entry.split(" ", 1)[0]
        return any(entry_path == root or entry_path.startswith(f"{root}/") for root in roots)

    return covers


@dataclass(frozen=True, slots=True)
class Options:
    targets: tuple[str, ...]
    baseline: Path
    schema: Path
    migrations: Path
    update_baseline: bool


def parse_options(argv: Iterable[str]) -> Options:
    parser: Final = argparse.ArgumentParser(description="Fail on unbounded reads of tables that grow with traffic.")
    parser.add_argument("targets", nargs="*", default=list(DEFAULT_TARGETS))
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument("--schema", default=str(DEFAULT_SCHEMA))
    parser.add_argument("--migrations", default=str(DEFAULT_MIGRATIONS))
    parser.add_argument("--update-baseline", action="store_true")
    namespace: Final = parser.parse_args(list(argv))
    return Options(
        targets=tuple(str(target) for target in namespace.targets),
        baseline=Path(str(namespace.baseline)),
        schema=Path(str(namespace.schema)),
        migrations=Path(str(namespace.migrations)),
        update_baseline=bool(namespace.update_baseline),
    )


def load_schema(path: Path, migrations: Path) -> Schema | str:
    if not path.is_file():
        return f"Prisma schema {path} is missing: the check reads its keys and indexes"
    migrated: Final = read_migrations(migrations) if migrations.is_dir() else ()
    schema: Final = parse_schema(path.read_text(encoding="utf-8"), lower_indexes(migrated))
    if not any(table.growing for table in schema.by_accessor.values()):
        return f"Prisma schema {path} declares none of the growing tables the check guards"
    return with_views(schema, view_definitions(migrated))


def main(argv: Iterable[str]) -> int:
    options: Final = parse_options(argv)
    schema: Final = load_schema(options.schema, options.migrations)
    if isinstance(schema, str):
        sys.stderr.write(f"{schema}\n")
        return 2
    findings: Final = scan(collect_paths(options.targets), schema)
    current: Final = identify(findings)
    baseline: Final = read_baseline(options.baseline)
    covers: Final = covered_by(options.targets)
    if options.update_baseline:
        entries: Final = sorted({*(entry for entry in baseline if not covers(entry)), *current})
        options.baseline.write_text(BASELINE_HEADER + "".join(f"{entry}\n" for entry in entries), encoding="utf-8")
        sys.stdout.write(f"Wrote {len(entries)} baseline entries to {options.baseline}\n")
        return 0
    new: Final = tuple(key for key in current if key not in baseline)
    stale: Final = sorted(entry for entry in baseline if covers(entry) and entry not in current)
    sys.stdout.writelines(f"{current[key].render()}\n{sibling_note(key, current)}" for key in new)
    sys.stdout.writelines(
        f"{options.baseline}: stale entry `{entry}`: no finding matches it any more, delete the line\n"
        for entry in stale
    )
    counts: Final = {
        kind: sum(1 for f in findings if f.kind == kind) for kind in ("prisma", "raw-sql", "marker", "unreadable")
    }
    summary: Final = ", ".join(f"{count} {kind}" for kind, count in counts.items() if count)
    if new and stale:
        sys.stdout.write(
            "If you renamed or moved a function that holds a baselined read, move its baseline line to the new "
            "path or scope instead of changing the read: entries are keyed by path, scope, kind, table, and subject\n"
        )
    sys.stdout.write(
        f"\n{len(findings)} unbounded read(s) of growing tables ({summary or 'none'}): "
        f"{len(findings) - len(new)} baselined, {len(new)} new, {len(stale)} stale baseline entries.\n"
    )
    return 1 if new or stale else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
