from __future__ import annotations

import ast
import itertools
import re
from pathlib import Path
from typing import Final

import pytest

_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
_SCHEMA_PATHS: Final[tuple[Path, ...]] = (
    _REPO_ROOT / "litellm/schema.prisma",
    _REPO_ROOT / "litellm/proxy/schema.prisma",
    _REPO_ROOT / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma",
)
_SOURCE_ROOTS: Final[tuple[Path, ...]] = (
    _REPO_ROOT / "litellm",
    _REPO_ROOT / "enterprise",
)
_SOURCE_SUFFIXES: Final[frozenset[str]] = frozenset({".py", ".rs", ".sql", ".ts", ".tsx", ".js"})
_PRISMA_WRITE_METHODS: Final[frozenset[str]] = frozenset({"create", "update", "upsert", "create_many", "update_many"})
_PRISMA_WRITE_PAYLOAD_KEYS: Final[frozenset[str]] = frozenset({"data", "create", "update"})
_SQL_MUTATION_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"""\bUPDATE\s+(?:ONLY\s+)?(?:["']?\w+["']?\.)?["']?LiteLLM_TeamTable["']?"""
        r"""(?:(?!\bWHERE\b|\bRETURNING\b|;).)*\bSET\b"""
        r"""(?:(?!\bWHERE\b|\bRETURNING\b|;).)*"""
        r"""(?:["']?team_generation["']?\s*=|\([^)]*["']?team_generation["']?[^)]*\)\s*=)""",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"""\bINSERT\s+INTO\s+(?:["']?\w+["']?\.)?["']?LiteLLM_TeamTable["']?\s*\([^)]*["']?team_generation["']?[^)]*\)""",
        re.IGNORECASE | re.DOTALL,
    ),
)


def _matches_for_pattern(pattern: re.Pattern[str], source: str) -> tuple[str, ...]:
    return tuple(match.group(0) for match in pattern.finditer(source))


def _is_team_table_write_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return False
    if node.func.attr not in _PRISMA_WRITE_METHODS:
        return False
    receiver: Final = node.func.value
    if isinstance(receiver, ast.Attribute):
        return receiver.attr.lower() == "litellm_teamtable"
    if isinstance(receiver, ast.Name):
        return receiver.id.lower() == "litellm_teamtable"
    return False


def _expr_mentions_team_generation(expr: ast.AST) -> bool:
    return any(isinstance(child, ast.Constant) and child.value == "team_generation" for child in ast.walk(expr))


def _call_sets_team_generation(call: ast.Call) -> bool:
    if any(kw.arg == "team_generation" for kw in call.keywords):
        return True
    payload_exprs: Final = tuple(call.args) + tuple(
        kw.value for kw in call.keywords if kw.arg in _PRISMA_WRITE_PAYLOAD_KEYS
    )
    return any(_expr_mentions_team_generation(expr) for expr in payload_exprs)


def _find_prisma_team_generation_writes(source: str) -> tuple[str, ...]:
    try:
        tree: Final = ast.parse(source)
    except SyntaxError:
        return ()
    return tuple(
        ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _is_team_table_write_call(node) and _call_sets_team_generation(node)
    )


def _find_team_generation_writes(source: str) -> tuple[str, ...]:
    sql_hits: Final = tuple(
        itertools.chain.from_iterable(_matches_for_pattern(pattern, source) for pattern in _SQL_MUTATION_PATTERNS)
    )
    return sql_hits + _find_prisma_team_generation_writes(source)


def _source_files_under(root: Path) -> tuple[Path, ...]:
    if not root.is_dir():
        return ()
    return tuple(
        path
        for path in sorted(root.rglob("*"))
        if path.suffix in _SOURCE_SUFFIXES and path.is_file() and "migrations" not in path.parts
    )


def _scan_file(path: Path) -> tuple[str, ...]:
    text: Final = path.read_text(encoding="utf-8", errors="ignore")
    if "team_generation" not in text:
        return ()
    found: Final = _find_team_generation_writes(text)
    if not found:
        return ()
    return (f"{path.relative_to(_REPO_ROOT)}: {found[0][:120]}",)


def test_schema_copies_are_byte_identical() -> None:
    canonical: Final = _SCHEMA_PATHS[0].read_bytes()
    for path in _SCHEMA_PATHS[1:]:
        assert path.read_bytes() == canonical, f"{path.relative_to(_REPO_ROOT)} drifted from litellm/schema.prisma"


def test_team_generation_is_omitted_from_generated_prisma_team_types() -> None:
    from prisma.models import LiteLLM_TeamTable
    from prisma.types import LiteLLM_TeamTableCreateInput, LiteLLM_TeamTableUpdateInput

    assert "team_generation" not in LiteLLM_TeamTable.model_fields
    assert "team_generation" not in LiteLLM_TeamTableCreateInput.__annotations__
    assert "team_generation" not in LiteLLM_TeamTableUpdateInput.__annotations__


@pytest.mark.parametrize(
    "sample",
    [
        'UPDATE "LiteLLM_TeamTable" SET team_alias = $1, "team_generation" = $2 WHERE team_id = $3;',
        'UPDATE public."LiteLLM_TeamTable" SET team_generation = 1;',
        'UPDATE "LiteLLM_TeamTable" SET (team_alias, team_generation) = ($1, $2);',
        'INSERT INTO "LiteLLM_TeamTable" (team_id, team_generation) VALUES ($1, $2);',
        'INSERT INTO public."LiteLLM_TeamTable" (team_id, team_generation) VALUES ($1, $2);',
        'prisma.litellm_teamtable.update(where={"team_id": tid}, data={"team_generation": 9})',
        'prisma.litellm_teamtable.update(where={"team_id": str(tid)}, data={"team_generation": 9})',
    ],
)
def test_team_generation_write_detector_catches_mutations(sample: str) -> None:
    assert _find_team_generation_writes(sample), f"detector missed mutation sample: {sample}"


@pytest.mark.parametrize(
    "sample",
    [
        'UPDATE "LiteLLM_TeamTable" SET team_alias = $1 WHERE team_id = $2 AND team_generation = $3;',
        'prisma.litellm_teamtable.update(where={"team_id": tid, "team_generation": gen}, data={"team_alias": "x"})',
    ],
)
def test_team_generation_write_detector_ignores_where_predicates(sample: str) -> None:
    assert _find_team_generation_writes(sample) == (), f"detector falsely flagged WHERE predicate: {sample}"


def test_zero_repo_sql_or_prisma_writes_mutate_team_generation() -> None:
    files: Final = tuple(itertools.chain.from_iterable(_source_files_under(root) for root in _SOURCE_ROOTS))
    violations: Final = tuple(itertools.chain.from_iterable(_scan_file(path) for path in files))
    assert violations == (), f"repo code writes to LiteLLM_TeamTable.team_generation: {violations}"
