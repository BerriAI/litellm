"""The cost parity suites, their registry rows, their nodeid map and the baseline
tests they mirror must stay one set: a scenario without a row is uncounted, a row
without a scenario is a phantom denominator entry, a nodeid the map does not list
leaves a status result unjoinable, and a source that no longer names a baseline
test, or names one that drives another model, claims parity it does not have."""

from __future__ import annotations

import ast
import contextlib
import io
from dataclasses import dataclass
from collections.abc import Iterator, Mapping
from itertools import chain, product
from pathlib import Path
from typing import Final, Literal

import pytest
from coverage_registry.registry import REGISTRY_DIR, load_registry
from coverage_registry.schema import LlmCell
from junit_properties import covers_from_item
from llm_translation import test_cost_parity_chat_completions_e2e as chat_suite
from llm_translation import test_cost_parity_messages_e2e as messages_suite
from llm_translation import test_cost_parity_responses_e2e as responses_suite
from llm_translation.cost_parity import CHECKS, PRICINGS, Check, Scenario
from pydantic import BaseModel, ConfigDict

E2E_DIR: Final = Path(__file__).resolve().parents[2] / "e2e"
SCENARIOS: Final[tuple[Scenario, ...]] = tuple(
    chain.from_iterable((chat_suite.SCENARIOS, messages_suite.SCENARIOS, responses_suite.SCENARIOS))
)
CELLS: Final[tuple[tuple[Scenario, Check], ...]] = tuple(product(SCENARIOS, CHECKS))

NODES_FILE: Final = REGISTRY_DIR / "llm_cost_parity_nodes.json"

CellView = tuple[tuple[str, ...], str, str, str, str, str, str | None, str | None]


def _cost_rows() -> dict[str, LlmCell]:
    return {
        cell.id: cell
        for cell in load_registry()
        if isinstance(cell, LlmCell) and frozenset(cell.assertions) <= frozenset(CHECKS)
    }


def _row_view(cell: LlmCell) -> CellView:
    return (
        cell.assertions,
        cell.subject_endpoint,
        cell.route,
        cell.capability,
        cell.streaming,
        cell.source,
        cell.cost_check,
        cell.pricing,
    )


def _scenario_view(scenario: Scenario, check: Check) -> CellView:
    return (
        (check,),
        scenario.endpoint,
        scenario.deployment.route,
        scenario.capability,
        scenario.streaming,
        "; ".join(scenario.sources),
        check,
        scenario.pricing,
    )


def test_registry_holds_exactly_the_cells_the_suites_parametrize() -> None:
    parametrized: Final = sorted(scenario.cell_id(check) for scenario, check in CELLS)

    assert len(parametrized) == len(frozenset(parametrized)), "two scenarios claim the same registry cell"
    assert sorted(_cost_rows()) == parametrized


def test_each_registry_row_describes_its_scenario_and_check() -> None:
    rows: Final = _cost_rows()

    wrong: Final = {
        scenario.cell_id(check): (_row_view(rows[scenario.cell_id(check)]), _scenario_view(scenario, check))
        for scenario, check in CELLS
        if _row_view(rows[scenario.cell_id(check)]) != _scenario_view(scenario, check)
    }

    assert not wrong, f"registry rows (stored, scenario) that disagree: {wrong}"


def _methods(cls: ast.ClassDef) -> Iterator[str]:
    return (f"{cls.name}::{node.name}" for node in cls.body if isinstance(node, ast.FunctionDef))


def _defined_tests(path: Path) -> frozenset[str]:
    tree: Final = ast.parse(path.read_text())
    functions: Final = (node.name for node in tree.body if isinstance(node, ast.FunctionDef))
    classes: Final = (node for node in tree.body if isinstance(node, ast.ClassDef))
    return frozenset(chain(functions, chain.from_iterable(_methods(cls) for cls in classes)))


def _names_a_defined_test(source: str) -> bool:
    path, _, test = source.partition("::")
    return test.split("[", 1)[0] in _defined_tests(E2E_DIR / path)


def test_every_source_names_a_baseline_test_that_exists() -> None:
    sources: Final = frozenset(chain.from_iterable(scenario.sources for scenario in SCENARIOS))

    missing: Final = sorted(source for source in sources if not _names_a_defined_test(source))

    assert not missing, f"scenario sources that name no test in their baseline file: {missing}"


def _shape(scenario: Scenario) -> tuple[str, str, str, str, str]:
    return (scenario.endpoint, scenario.deployment.route, scenario.capability, scenario.streaming, scenario.variant)


def _pricings_for(scenario: Scenario) -> tuple[str, ...]:
    """A gateway-config deployment keeps the config's pricing, so only its default
    rates are a scenario. Every deployment the test registers runs at both."""
    return ("default",) if scenario.deployment.preconfigured_name else PRICINGS


def test_every_registered_scenario_runs_at_default_and_custom_rates() -> None:
    expected: Final = frozenset(
        chain.from_iterable(product((_shape(scenario),), _pricings_for(scenario)) for scenario in SCENARIOS)
    )

    priced: Final = frozenset((_shape(scenario), scenario.pricing) for scenario in SCENARIOS)

    assert priced == expected


class NodeCell(BaseModel):
    model_config = ConfigDict(frozen=True)

    nodeid: str
    cell: str


class NodeMap(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: Literal[1]
    nodes: tuple[NodeCell, ...]


class _CollectedCostNodes:
    """Pytest plugin: every collected node with the registry cells it declares."""

    def __init__(self) -> None:
        self.nodes: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.nodes = tuple((item.nodeid, covers_from_item(item)) for item in session.items)


def _collected(paths: frozenset[str]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    sink: Final = _CollectedCostNodes()
    with contextlib.redirect_stdout(io.StringIO()):
        exit_code: Final = pytest.main(
            ["--collect-only", "-qq", "-p", "no:cacheprovider", "-p", "no:pytest-retry", *sorted(paths)],
            plugins=[sink],
        )
    assert exit_code == pytest.ExitCode.OK, f"collecting the cost parity suites exited {exit_code}"
    return sink.nodes


def test_nodeid_map_matches_what_pytest_collects() -> None:
    mapped: Final = NodeMap.model_validate_json(NODES_FILE.read_text()).nodes
    files: Final = frozenset(str(E2E_DIR / node.nodeid.split("::", 1)[0]) for node in mapped)

    collected: Final = _collected(files)

    assert all(len(cells) == 1 for _, cells in collected), "every cost parity node must cover exactly one cell"
    assert sorted((nodeid, cells[0]) for nodeid, cells in collected) == sorted(
        (node.nodeid, node.cell) for node in mapped
    )
    assert sorted(node.cell for node in mapped) == sorted(scenario.cell_id(check) for scenario, check in CELLS)


def _module_strings(tree: ast.Module) -> dict[str, str]:
    assigned: Final = (
        (node.targets[0] if isinstance(node, ast.Assign) else node.target, node.value)
        for node in tree.body
        if isinstance(node, ast.Assign | ast.AnnAssign)
    )
    return {
        target.id: value.value
        for target, value in assigned
        if isinstance(target, ast.Name) and isinstance(value, ast.Constant) and isinstance(value.value, str)
    }


def _strings_from(path: Path, names: frozenset[str]) -> dict[str, str]:
    if not path.is_file():
        return {}
    return {name: value for name, value in _module_strings(ast.parse(path.read_text())).items() if name in names}


def _imported_strings(tree: ast.Module, folder: Path) -> dict[str, str]:
    """String constants a baseline file imports by name from a sibling helper module."""
    imports: Final = tuple(node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module)
    found: Final = (
        _strings_from(
            folder / f"{(node.module or '').rsplit('.', 1)[-1]}.py", frozenset(alias.name for alias in node.names)
        )
        for node in imports
    )
    return dict(chain.from_iterable(strings.items() for strings in found))


def _assigned(body: list[ast.stmt]) -> dict[str, ast.expr]:
    pairs: Final = (
        (node.targets[0] if isinstance(node, ast.Assign) else node.target, node.value)
        for node in body
        if isinstance(node, ast.Assign | ast.AnnAssign)
    )
    return {target.id: value for target, value in pairs if isinstance(target, ast.Name) and value is not None}


def _part(part: ast.expr, strings: Mapping[str, str]) -> str | None:
    if isinstance(part, ast.Constant) and isinstance(part.value, str):
        return part.value
    if isinstance(part, ast.FormattedValue) and isinstance(part.value, ast.Name):
        return strings.get(part.value.id)
    return None


def _rendered(node: ast.JoinedStr, strings: Mapping[str, str]) -> str | None:
    parts: Final = tuple(_part(part, strings) for part in node.values)
    return None if None in parts else "".join(part for part in parts if part is not None)


@dataclass(frozen=True, slots=True)
class _Scope:
    strings: Mapping[str, str]
    values: Mapping[str, ast.expr]
    helpers: Mapping[str, ast.FunctionDef]


def _referenced_strings(path: Path, test: str) -> frozenset[str]:
    """String literals, f-strings over known constants, and module or class constants
    the baseline test reaches through its body and decorators, the module-level
    values it names (param tuples) and the module-level helpers it calls."""
    tree: Final = ast.parse(path.read_text())
    owner, _, method = test.partition("::")
    container: Final = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.name == owner
    )
    start: Final = (
        next(node for node in ast.walk(container) if isinstance(node, ast.FunctionDef) and node.name == method)
        if method
        else container
    )
    class_body: Final = container.body if method else []
    scope: Final = _Scope(
        strings={
            **_imported_strings(tree, path.parent),
            **_module_strings(tree),
            **_module_strings(ast.Module(body=class_body, type_ignores=[])),
        },
        values={**_assigned(tree.body), **_assigned(class_body)},
        helpers={node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)},
    )
    return frozenset(_reach(start, scope, frozenset()))


def _reach(node: ast.AST, scope: _Scope, seen: frozenset[str]) -> Iterator[str]:
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            yield child.value
        if isinstance(child, ast.JoinedStr) and (text := _rendered(child, scope.strings)) is not None:
            yield text
        if isinstance(child, ast.Name) and child.id in scope.strings:
            yield scope.strings[child.id]
        if isinstance(child, ast.Name) and child.id not in seen and child.id in scope.values:
            yield from _reach(scope.values[child.id], scope, seen | {child.id})
        if isinstance(child, ast.Name) and child.id not in seen and child.id in scope.helpers:
            yield from _reach(scope.helpers[child.id], scope, seen | {child.id})


def _drives_the_scenario_model(scenario: Scenario, source: str) -> bool:
    path, _, test = source.partition("::")
    name, _, param = test.partition("[")
    identity: Final = scenario.deployment.preconfigured_name or scenario.deployment.backend
    return identity in param or identity in _referenced_strings(E2E_DIR / path, name)


def test_every_source_drives_the_model_its_scenario_registers() -> None:
    pairs: Final = tuple(
        chain.from_iterable(((scenario, source) for source in scenario.sources) for scenario in SCENARIOS)
    )

    wrong: Final = sorted(
        (scenario.id, source) for scenario, source in pairs if not _drives_the_scenario_model(scenario, source)
    )

    assert not wrong, f"scenarios whose baseline source drives a different model: {wrong}"
