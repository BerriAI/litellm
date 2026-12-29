"""Diff the registry (denominator) against the @pytest.mark.covers markers on the
live tests (numerator) and report coverage per module.

Coverage here is static: a cell is covered when a test declaring it exists in the
source tree. Whether that test is deselected on this run, sits behind a missing
optional dependency, or currently passes is a runtime concern and must not move
the number, so the markers are read straight off the source with `ast` rather
than off whatever pytest happened to keep after collection. A collect-only pytest
pass still runs alongside it, for three things the source text cannot give:
markers built at import time (`pytest.mark.covers(*fn(...))` inside
`pytest.param`, or an id held in a constant), the nodeids that failed to import,
whose cells are genuinely unknowable, and which tests carry a `skip` or a true
`skipif`. That pass reads the tests before any conftest deselects them, so an
import-time marker on a deselected test counts too. The one marker neither source
can read is an import-time one in a module that never imports.

The TypeScript Playwright suite under `tests/e2e/ui/` emits no pytest markers, so
it declares the cells it covers in `tests/e2e/ui/coverage.yaml` instead. Each row
names the spec and the test title that prove it, and both are resolved against
the tree, so deleting or renaming that Playwright test drops the cell out of the
numerator and fails `--strict` the same way an unknown cell id does.

A test marked `skip` or `skipif` asserts nothing, so its markers do not count: a
cell claimed only through skipped tests is taken back out of the numerator, even
though the source scan saw it. Skip state is read with
pytest's own evaluator, so `skip` and `skipif` are resolved exactly as the e2e
run resolves them in this environment. The one skip the collector cannot see is
`pytest.skip()` called from inside a test body, which does not exist until the
test runs. Deselection and `pytest.importorskip` are not skip marks: a deselected
test that is not itself marked to skip keeps its cell covered, and so does a
module that never imports, whose skip marks nobody can read.

    cd tests/e2e && PYTHONPATH=. python -m coverage_registry.collector
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import re
import sys
from argparse import ArgumentParser
from collections.abc import Generator, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
import yaml
from _pytest.skipping import evaluate_skip_marks
from pydantic import BaseModel, ConfigDict

from .registry import load_registry
from .schema import MODULE_ORDER, Cell, Tier, dashboard_module, loki_module_label

E2E_DIR = Path(__file__).resolve().parent.parent
UI_DECLARATION_FILE = E2E_DIR / "ui" / "coverage.yaml"

_UNSCANNED_DIRS: frozenset[str] = frozenset({"__pycache__", ".git", ".venv", "node_modules", "site-packages", "venv"})


def _is_covers_call(func: ast.expr) -> bool:
    """True for `<anything>.mark.covers` and the `from pytest import mark` spelling."""
    if not isinstance(func, ast.Attribute) or func.attr != "covers":
        return False
    owner = func.value
    if isinstance(owner, ast.Attribute):
        return owner.attr == "mark"
    return isinstance(owner, ast.Name) and owner.id == "mark"


def _covers_ids_in_source(source: str) -> frozenset[str]:
    tree = ast.parse(source)
    return frozenset(
        arg.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _is_covers_call(node.func)
        for arg in node.args
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
    )


def _scannable(path: Path) -> bool:
    return not _UNSCANNED_DIRS.intersection(path.parts)


def _read_covers_ids(path: Path) -> frozenset[str] | None:
    """The file's declared cell ids, or None when it cannot be parsed."""
    try:
        return _covers_ids_in_source(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None


def _scan_sources(e2e_dir: Path) -> tuple[tuple[Path, frozenset[str] | None], ...]:
    """Every scannable source file with the cell ids it declares, None when the
    file cannot be parsed."""
    return tuple((path, _read_covers_ids(path)) for path in sorted(e2e_dir.rglob("*.py")) if _scannable(path))


def scan_covers_markers(
    e2e_dir: Path = E2E_DIR,
) -> tuple[frozenset[str], tuple[str, ...]]:
    """Return (cell ids declared by a `covers` marker anywhere in the source tree,
    paths that could not be parsed). Independent of deselection, of env-gated
    opt-ins, and of optional dependencies, because nothing is imported."""
    parsed = _scan_sources(e2e_dir)
    return (
        frozenset(cell_id for _, ids in parsed if ids is not None for cell_id in ids),
        tuple(str(path) for path, ids in parsed if ids is None),
    )


class _UiCoveredCell(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    spec: str
    test: str


class _UiDeclaration(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    covers: tuple[_UiCoveredCell, ...] = ()


@dataclass(frozen=True, slots=True)
class UiDeclarations:
    """Cells the Playwright suite claims, split by whether the claim still holds."""

    ids: frozenset[str]
    unresolved: tuple[str, ...]


_TITLED_CALL = re.compile(r"\btest(?:\.(?:describe|only|skip|fixme|serial|parallel|step))*\s*\(")
_TITLE_LITERAL = re.compile(r"\s*(['\"`])((?:\\.|(?!\1).)*?)\1\s*[,)]", re.DOTALL)
_INTERPOLATION = re.compile(r"\$\{[^{}]*\}")

_SPEC_TOKEN = re.compile(
    r"""
      (?P<string> '(?:\\.|[^'\\\n])*'
                | "(?:\\.|[^"\\\n])*"
                | `(?:\\.|[^`\\])*` )
    | (?P<comment> //[^\n]* | /\*.*?\*/ )
    | (?P<word> [A-Za-z_$][\w$]* )
    | (?P<number> \.?\d[\w.]* )
    | (?P<space> \s+ )
    | (?P<punct> => | \+\+ | -- | . )
    """,
    re.VERBOSE | re.DOTALL,
)
_REGEX_LITERAL = re.compile(r"/(?![/*])(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\n\[])+/[A-Za-z]*", re.DOTALL)
_NOT_NEWLINE = re.compile(r"[^\n]")

# Keywords an expression can follow, so a `/` after one opens a regex rather than dividing.
_EXPRESSION_KEYWORDS = frozenset(
    {
        "await",
        "break",
        "case",
        "continue",
        "default",
        "delete",
        "do",
        "else",
        "extends",
        "in",
        "instanceof",
        "new",
        "of",
        "return",
        "throw",
        "typeof",
        "void",
        "yield",
    }
)
# Keywords whose parenthesised head is followed by a statement, not by an operator.
_HEAD_KEYWORDS = frozenset({"if", "while", "for", "with"})
_LITERAL_KINDS = frozenset({"string", "regex"})


def _blank(text: str) -> str:
    """Same length and same line breaks, nothing else, so offsets keep their meaning."""
    return _NOT_NEWLINE.sub(" ", text)


def _spec_tokens(source: str, *, brace_ends_block: bool = True) -> Iterator[tuple[str, str]]:
    """The spec as `(kind, text)` tokens that join back to the source unchanged.

    A `/` is a regex literal wherever an expression may start and a division
    otherwise, which is decided by the token before it and not by a list of lead
    characters: after an operator, an opening bracket, a keyword such as `return`
    or `typeof`, the head of an `if`/`while`/`for`, a closing brace, or at the
    start of the file it opens a regex; after a name, a number, a literal, `]` or
    any other `)` it divides.

    Getting it wrong in either direction is unsafe, since a division read as a
    regex can swallow the opener of a comment or a string and leave its text
    scanned as code, so the operators that can be both are told apart the way
    the language does it: `++`, `--` and TypeScript's `!` assertion are postfix
    after a value on the same line and prefix anywhere else.

    A `}` cannot be told apart without parsing: after a block a regex may open
    the next statement, after an object literal a `/` divides. The caller picks
    the reading with `brace_ends_block` and `_spec_titles` trusts neither alone."""
    position = 0
    previous = ""
    regex_may_start = True
    same_line = False
    heads: list[bool] = []
    while position < len(source):
        regex = _REGEX_LITERAL.match(source, position) if regex_may_start else None
        match = regex or _SPEC_TOKEN.match(source, position)
        if match is None:  # unreachable: the last alternative matches any character
            return
        kind = "regex" if regex is not None else (match.lastgroup or "punct")
        text = match.group(0)
        position = match.end()
        yield kind, text
        if kind in ("space", "comment"):
            same_line = same_line and "\n" not in text
            continue
        follows_value = not regex_may_start
        if kind == "word":
            text = "" if previous.endswith(".") else text
            regex_may_start = text in _EXPRESSION_KEYWORDS
        elif text == "(":
            heads.append(previous in _HEAD_KEYWORDS)
            regex_may_start = True
        elif text == ")":
            regex_may_start = heads.pop() if heads else False
        elif text in ("++", "--") or (text == "!" and not source.startswith("=", position)):
            regex_may_start = not (follows_value and same_line)
        else:
            regex_may_start = kind == "punct" and text != "]" and (text != "}" or brace_ends_block)
        previous = text
        same_line = True


def _masked(source: str, kinds: frozenset[str], *, brace_ends_block: bool = True) -> str:
    """The source with every token of the given kinds blanked, offsets preserved."""
    tokens = _spec_tokens(source, brace_ends_block=brace_ends_block)
    return "".join(_blank(text) if kind in kinds else text for kind, text in tokens)


def _without_comments(source: str) -> str:
    """The source with its comments blanked out, so a commented-out test cannot
    back a declaration. String and regex literals are tokens of their own and kept
    intact, so a `//` inside a title (a URL, say) is never mistaken for a comment
    opener; a false negative there would be worse than the staleness this catches.
    Every offset is preserved."""
    return _masked(source, frozenset({"comment"}))


def _code_only(source: str, *, brace_ends_block: bool) -> str:
    """The source with comments and string, template and regex literals blanked
    out, offsets preserved. What is left is code, so text that merely looks like
    `test("title", ...)` inside a literal is not a call."""
    return _masked(source, _LITERAL_KINDS | {"comment"}, brace_ends_block=brace_ends_block)


def _titled_call_ends(source: str, *, brace_ends_block: bool) -> frozenset[int]:
    code = _code_only(source, brace_ends_block=brace_ends_block)
    return frozenset(call.end() for call in _TITLED_CALL.finditer(code))


@dataclass(frozen=True, slots=True)
class _SpecTitles:
    """What a spec's test titles can be matched against: the ones written out in
    full, and a pattern per interpolated title covering the titles it can produce."""

    literal: frozenset[str]
    patterns: tuple[re.Pattern[str], ...]

    def covers(self, title: str) -> bool:
        return title in self.literal or any(pattern.fullmatch(title) for pattern in self.patterns)


def _title_pattern(template: str) -> re.Pattern[str] | None:
    """A pattern for the titles an interpolated title can produce, or None when it
    is all interpolation and would therefore match anything."""
    segments = tuple(_INTERPOLATION.split(template))
    if not any(segment.strip() for segment in segments):
        return None
    return re.compile(".*".join(re.escape(segment) for segment in segments), re.DOTALL)


@dataclass(frozen=True, slots=True)
class _SpecReading:
    """A spec's titles split by whether both readings of a `/` after a `}` see
    their call as code, or only one of them does."""

    confirmed: _SpecTitles
    disputed: _SpecTitles


def _titles_at(source: str, call_ends: frozenset[int]) -> _SpecTitles:
    titles = tuple(
        (literal.group(1), literal.group(2))
        for end in sorted(call_ends)
        if (literal := _TITLE_LITERAL.match(source, end)) is not None
    )
    return _SpecTitles(
        literal=frozenset(text for quote, text in titles if not (quote == "`" and "${" in text)),
        patterns=tuple(
            pattern
            for quote, text in titles
            if quote == "`" and "${" in text
            if (pattern := _title_pattern(text)) is not None
        ),
    )


def _spec_titles(spec_source: str) -> _SpecReading:
    """Every test title the spec can produce, read from the whole `test` family.

    A first argument that is not a string literal contributes nothing: that covers
    `test.skip(condition, reason)`, which shares its name with the titled form, and
    a title assembled from variables, which cannot be matched by text at all. A
    declaration naming one of those fails loudly rather than being waved through.

    Calls are located in the code alone and their titles then read from the same
    offsets in the comment-free source, so `test("title", ...)` written inside a
    string, a template or a regex backs nothing. A call is confirmed only when it
    is code under both readings of a `/` after a `}`, so neither a regex after a
    block nor a comment after a divided object literal can expose one. A call only
    one reading sees is disputed, and reported as such instead of as missing."""
    source = _without_comments(spec_source)
    as_block = _titled_call_ends(spec_source, brace_ends_block=True)
    as_object = _titled_call_ends(spec_source, brace_ends_block=False)
    return _SpecReading(
        confirmed=_titles_at(source, as_block & as_object),
        disputed=_titles_at(source, as_block ^ as_object),
    )


def _unresolved_reason(cell: _UiCoveredCell, ui_dir: Path) -> str | None:
    """Why this row no longer resolves against the suite, or None when it holds.

    The check is per declaration, never per file: an interpolated title elsewhere
    in the spec is irrelevant unless it could itself have produced this title, so
    renaming a literal test still fails even when a dynamic sibling sits beside
    it."""
    spec = ui_dir / cell.spec
    if not spec.is_file():
        return f"{cell.id}: spec {cell.spec} does not exist"
    reading = _spec_titles(spec.read_text(encoding="utf-8"))
    if reading.confirmed.covers(cell.test):
        return None
    if reading.disputed.covers(cell.test):
        return (
            f"{cell.id}: {cell.spec} has a `/` right after a `}}` that reads as either a regex or a division, "
            f"so the test titled {cell.test!r} cannot be confirmed (wrap that regex or object literal in parentheses)"
        )
    return f"{cell.id}: {cell.spec} has no test titled {cell.test!r}"


def load_ui_declarations(path: Path = UI_DECLARATION_FILE) -> UiDeclarations:
    """Cells the TypeScript Playwright suite declares it covers, each checked
    against the spec and test title it names. A row whose spec or title no longer
    exists is dropped from the numerator and reported, so renaming or deleting a
    UI test cannot leave a cell counted forever. An id that resolves but is not in
    the registry lands in the covered set and surfaces as an orphan marker,
    exactly like a typo in a pytest marker."""
    if not path.is_file():
        return UiDeclarations(frozenset(), ())
    declaration = _UiDeclaration.model_validate(yaml.safe_load(path.read_text()) or {})
    checked = tuple((cell, _unresolved_reason(cell, path.parent)) for cell in declaration.covers)
    return UiDeclarations(
        ids=frozenset(cell.id for cell, reason in checked if reason is None),
        unresolved=tuple(reason for _, reason in checked if reason is not None),
    )


@dataclass(frozen=True, slots=True)
class CollectedMarkers:
    """What a collect-only pass saw: cell ids declared by tests that would run,
    cell ids only ever declared by skipped tests, nodes that failed to import, and
    the files that produced at least one test."""

    covered: frozenset[str]
    skipped_only: frozenset[str]
    collection_errors: tuple[str, ...]
    collected_paths: frozenset[Path] = frozenset()


def _is_skipped(item: pytest.Item) -> bool:
    """True when pytest would skip this test instead of running it.

    A marker pytest cannot evaluate (for example a bare boolean `skipif` with no
    reason) turns into a setup failure at run time, so the test asserts nothing
    either way and is treated the same as a skip.
    """
    try:
        return evaluate_skip_marks(item) is not None
    except (pytest.fail.Exception, TypeError):
        return True


class _CoversSink:
    """Pytest plugin: capture every cell id declared via @pytest.mark.covers(...)
    split by whether its test would run, plus any nodes that failed to import.

    The items are read in a wrapper around `pytest_collection_modifyitems`, which
    runs before any conftest hook can deselect them. A deselected test is therefore
    still seen here, with its markers resolved by the import, so a marker whose id
    is a name or an f-string counts whether or not the opt-in that selects its test
    is set."""

    def __init__(self) -> None:
        self.covered_ids: frozenset[str] = frozenset()
        self.skipped_only_ids: frozenset[str] = frozenset()
        self.collected_paths: frozenset[Path] = frozenset()
        self.collection_errors: tuple[str, ...] = ()

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_collection_modifyitems(self, items: Sequence[pytest.Item]) -> Generator[None]:
        marker_args: tuple[tuple[bool, tuple[object, ...]], ...] = tuple(
            (skipped, marker.args)
            for item, skipped in ((i, _is_skipped(i)) for i in items)
            for marker in item.iter_markers(name="covers")
        )
        declared = tuple((skipped, arg) for skipped, args in marker_args for arg in args if isinstance(arg, str))
        self.covered_ids = frozenset(cell_id for skipped, cell_id in declared if not skipped)
        self.skipped_only_ids = frozenset(cell_id for skipped, cell_id in declared if skipped) - self.covered_ids
        self.collected_paths = frozenset(item.path.resolve() for item in items)
        return (yield)

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.failed:
            self.collection_errors = (*self.collection_errors, report.nodeid)


def collect_markers(e2e_dir: Path = E2E_DIR) -> CollectedMarkers:
    """Read every @pytest.mark.covers marker in `e2e_dir` via a collect-only pass."""
    sink = _CoversSink()
    with contextlib.redirect_stdout(io.StringIO()):
        outcome = pytest.main(
            [
                "--collect-only",
                "-qq",
                "--continue-on-collection-errors",
                "-p",
                "no:cacheprovider",
                "-p",
                "no:pytest-retry",
                str(e2e_dir),
            ],
            plugins=[sink],
        )
    return CollectedMarkers(
        covered=sink.covered_ids,
        skipped_only=sink.skipped_only_ids,
        collection_errors=(*sink.collection_errors, *_aborted(e2e_dir, outcome)),
        collected_paths=sink.collected_paths,
    )


def _aborted(e2e_dir: Path, outcome: int | pytest.ExitCode) -> tuple[str, ...]:
    """A collection error when pytest gave up before collecting, for example on a
    conftest that fails to import. No item is reported then, so no skip mark can be
    read and the source scan would count every skipped test's cell unnoticed."""
    if outcome in (pytest.ExitCode.INTERNAL_ERROR, pytest.ExitCode.USAGE_ERROR):
        return (f"{e2e_dir}: pytest collection did not run (exit code {int(outcome)})",)
    return ()


@dataclass(frozen=True, slots=True)
class CoveredIds:
    ids: frozenset[str]
    skipped_only: frozenset[str]
    collection_errors: tuple[str, ...]
    stale_ui_declarations: tuple[str, ...]


def covered_ids(
    e2e_dir: Path = E2E_DIR,
    ui_declaration: Path = UI_DECLARATION_FILE,
) -> CoveredIds:
    """The numerator and everything that undermines it: every cell id declared in
    the source, plus the ones only a live import can resolve, minus the ones claimed
    only through skipped tests, plus the TypeScript suite's still-resolving
    declarations; the cells given back because only skipped tests claim them; every
    node that failed to parse or to import; and every UI declaration that no longer
    points at a real test.

    A skipped test takes a cell back only when nothing else claims it. A file that
    produced no test (a module behind `pytest.importorskip`, or one that failed to
    import) has skip state nobody can read, so the cells it declares stay covered,
    and a UI declaration is a test of its own."""
    parsed = _scan_sources(e2e_dir)
    markers = collect_markers(e2e_dir)
    ui = load_ui_declarations(ui_declaration)
    scanned = frozenset(cell_id for _, ids in parsed if ids is not None for cell_id in ids)
    uncollected = frozenset(
        cell_id
        for path, ids in parsed
        if ids is not None and path.resolve() not in markers.collected_paths
        for cell_id in ids
    )
    live = markers.covered | uncollected | ui.ids
    return CoveredIds(
        ids=(scanned - markers.skipped_only) | live,
        skipped_only=markers.skipped_only - live,
        collection_errors=(
            *(str(path) for path, ids in parsed if ids is None),
            *markers.collection_errors,
        ),
        stale_ui_declarations=ui.unresolved,
    )


@dataclass(frozen=True, slots=True)
class ModuleCoverage:
    module: str
    total: int
    covered: int
    p0_total: int
    p0_covered: int

    @property
    def coverage_percent(self) -> float:
        return _percent(self.covered, self.total)


@dataclass(frozen=True, slots=True)
class CoverageReport:
    modules: tuple[ModuleCoverage, ...]
    total: int
    covered: int
    p0_total: int
    p0_covered: int
    p0_gaps: tuple[str, ...]
    orphan_markers: tuple[str, ...]
    skipped_markers: tuple[str, ...]
    collection_errors: tuple[str, ...]
    stale_ui_declarations: tuple[str, ...] = ()

    @property
    def coverage_percent(self) -> float:
        return _percent(self.covered, self.total)


def _percent(covered: int, total: int) -> float:
    return (100.0 * covered / total) if total else 0.0


def _module_coverage(module: str, cells: tuple[Cell, ...], covered: frozenset[str]) -> ModuleCoverage:
    in_module = tuple(c for c in cells if dashboard_module(c) == module)
    p0 = tuple(c for c in in_module if c.tier is Tier.P0)
    return ModuleCoverage(
        module=module,
        total=len(in_module),
        covered=sum(1 for c in in_module if c.id in covered),
        p0_total=len(p0),
        p0_covered=sum(1 for c in p0 if c.id in covered),
    )


def compute_coverage(
    cells: tuple[Cell, ...],
    covered: frozenset[str],
    collection_errors: tuple[str, ...] = (),
    skipped_only: frozenset[str] = frozenset(),
    stale_ui_declarations: tuple[str, ...] = (),
) -> CoverageReport:
    p0_cells = tuple(c for c in cells if c.tier is Tier.P0)
    registry_ids = frozenset(c.id for c in cells)
    return CoverageReport(
        modules=tuple(_module_coverage(m, cells, covered) for m in MODULE_ORDER),
        total=len(cells),
        covered=sum(1 for c in cells if c.id in covered),
        p0_total=len(p0_cells),
        p0_covered=sum(1 for c in p0_cells if c.id in covered),
        p0_gaps=tuple(sorted(c.id for c in p0_cells if c.id not in covered)),
        orphan_markers=tuple(sorted((covered | skipped_only) - registry_ids)),
        skipped_markers=tuple(sorted(skipped_only & registry_ids)),
        collection_errors=collection_errors,
        stale_ui_declarations=stale_ui_declarations,
    )


def _row(label: str, covered: int, total: int) -> str:
    frac = f"{covered}/{total}"
    return f"{label:30}{frac:>12}{_percent(covered, total):>11.1f}%"


def render(report: CoverageReport) -> str:
    rows = tuple(_row(m.module, m.covered, m.total) for m in report.modules)
    lines = (
        f"{'MODULE':30}{'COVERED':>12}{'COVERAGE':>12}",
        *rows,
        "-" * 54,
        _row("ALL", report.covered, report.total),
        "",
        f"Headline coverage: {report.covered}/{report.total}  ({report.coverage_percent:.1f}%)",
    )
    orphans = (
        (
            f"\n{len(report.orphan_markers)} marker(s) point at ids not in the registry "
            f"(reconcile: fix the marker or add the cell):\n  " + "\n  ".join(report.orphan_markers),
        )
        if report.orphan_markers
        else ()
    )
    stale = (
        (
            f"\n{len(report.stale_ui_declarations)} UI declaration(s) no longer point at a "
            f"real test and are not counted (reconcile tests/e2e/ui/coverage.yaml):\n  "
            + "\n  ".join(report.stale_ui_declarations),
        )
        if report.stale_ui_declarations
        else ()
    )
    skipped = (
        (
            f"\n{len(report.skipped_markers)} cell(s) are claimed only by skipped tests, "
            f"so they count as uncovered (unskip the test or drop the marker):\n  "
            + "\n  ".join(report.skipped_markers),
        )
        if report.skipped_markers
        else ()
    )
    warning = (
        (
            f"\nWARNING: {len(report.collection_errors)} node(s) failed to parse or import, "
            f"so coverage may undercount:\n  " + "\n  ".join(report.collection_errors),
        )
        if report.collection_errors
        else ()
    )
    return "\n".join((*lines, *orphans, *stale, *skipped, *warning))


def _report_dict(report: CoverageReport) -> dict[str, object]:
    return {
        "covered": report.covered,
        "total": report.total,
        "coverage_percent": report.coverage_percent,
        "modules": [
            {
                "module": m.module,
                "covered": m.covered,
                "total": m.total,
                "coverage_percent": m.coverage_percent,
                "p0_covered": m.p0_covered,
                "p0_total": m.p0_total,
            }
            for m in report.modules
        ],
        "orphan_markers": list(report.orphan_markers),
        "skipped_markers": list(report.skipped_markers),
        "collection_errors": list(report.collection_errors),
        "stale_ui_declarations": list(report.stale_ui_declarations),
    }


def render_json(report: CoverageReport) -> str:
    return json.dumps(_report_dict(report), indent=2, sort_keys=True)


def _label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def render_prometheus(report: CoverageReport) -> str:
    lines = [
        "# HELP litellm_e2e_coverage_cells E2E coverage registry cells by module and state.",
        "# TYPE litellm_e2e_coverage_cells gauge",
    ]
    for module in report.modules:
        label = _label_value(module.module)
        lines.append(f'litellm_e2e_coverage_cells{{module="{label}",state="covered"}} {module.covered}')
        lines.append(f'litellm_e2e_coverage_cells{{module="{label}",state="total"}} {module.total}')
    lines.extend(
        [
            f'litellm_e2e_coverage_cells{{module="ALL",state="covered"}} {report.covered}',
            f'litellm_e2e_coverage_cells{{module="ALL",state="total"}} {report.total}',
            "# HELP litellm_e2e_coverage_percent E2E coverage percent by module.",
            "# TYPE litellm_e2e_coverage_percent gauge",
        ]
    )
    for module in report.modules:
        label = _label_value(module.module)
        lines.append(f'litellm_e2e_coverage_percent{{module="{label}"}} {module.coverage_percent:.6f}')
    lines.extend(
        [
            f'litellm_e2e_coverage_percent{{module="ALL"}} {report.coverage_percent:.6f}',
            "# HELP litellm_e2e_coverage_orphan_markers Coverage markers not found in the registry.",
            "# TYPE litellm_e2e_coverage_orphan_markers gauge",
            f"litellm_e2e_coverage_orphan_markers {len(report.orphan_markers)}",
            "# HELP litellm_e2e_coverage_skipped_markers Registry cells claimed only by skipped tests.",
            "# TYPE litellm_e2e_coverage_skipped_markers gauge",
            f"litellm_e2e_coverage_skipped_markers {len(report.skipped_markers)}",
            "# HELP litellm_e2e_coverage_collection_errors Pytest nodes that failed during collection.",
            "# TYPE litellm_e2e_coverage_collection_errors gauge",
            f"litellm_e2e_coverage_collection_errors {len(report.collection_errors)}",
            "# HELP litellm_e2e_coverage_stale_ui_declarations UI coverage declarations whose spec or test title no longer exists.",
            "# TYPE litellm_e2e_coverage_stale_ui_declarations gauge",
            f"litellm_e2e_coverage_stale_ui_declarations {len(report.stale_ui_declarations)}",
        ]
    )
    return "\n".join(lines)


def render_loki(report: CoverageReport) -> str:
    lines = [(f"COVERAGE_TOTAL percent={report.coverage_percent:.1f} covered={report.covered} total={report.total}")]
    lines.extend(
        (
            f"COVERAGE_MODULE module={loki_module_label(module.module)} "
            f"percent={module.coverage_percent:.1f} "
            f"covered={module.covered} total={module.total}"
        )
        for module in report.modules
    )
    return "\n".join(lines)


class CliArgs(BaseModel):
    format: Literal["text", "json", "prometheus", "loki"]
    strict: bool
    fail_on_collection_errors: bool


def exit_code(report: CoverageReport, args: CliArgs) -> int:
    """Non-zero when the run found something the operator asked to fail on: a claim
    the tree does not support (an unknown cell id or a dead UI declaration) under
    --strict, or a node whose cells could not be read under
    --fail-on-collection-errors."""
    if args.strict and (report.orphan_markers or report.stale_ui_declarations):
        return 1
    if args.fail_on_collection_errors and report.collection_errors:
        return 1
    return 0


def main() -> int:
    parser = ArgumentParser()
    parser.add_argument(
        "--format",
        choices=("text", "json", "prometheus", "loki"),
        default="text",
        help="Output format. Use loki for structured stdout lines in the e2e job.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Exit non-zero if markers outside the registry are found, or if a UI "
            "coverage declaration no longer points at a real Playwright test."
        ),
    )
    parser.add_argument(
        "--fail-on-collection-errors",
        action="store_true",
        help="Exit non-zero if pytest collection errors are found.",
    )
    args = CliArgs.model_validate(vars(parser.parse_args()))
    cells = load_registry()
    covered = covered_ids()
    report = compute_coverage(
        cells,
        covered.ids,
        covered.collection_errors,
        covered.skipped_only,
        covered.stale_ui_declarations,
    )
    output = {
        "text": render,
        "json": render_json,
        "prometheus": render_prometheus,
        "loki": render_loki,
    }[args.format](report)
    print(output)  # noqa: T201  # CLI entrypoint output
    return exit_code(report, args)


if __name__ == "__main__":
    sys.exit(main())
