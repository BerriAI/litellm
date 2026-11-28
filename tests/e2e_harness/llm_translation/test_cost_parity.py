"""The cost parity suites, their registry rows and the baseline tests they mirror
must stay one set: a scenario without a row is uncounted, a row without a scenario
is a phantom denominator entry, and a source that no longer names a baseline test
claims parity with a translation scenario that is gone."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from itertools import chain, product
from pathlib import Path
from typing import Final

from coverage_registry.registry import load_registry
from coverage_registry.schema import LlmCell
from llm_translation import test_cost_parity_chat_completions_e2e as chat_suite
from llm_translation.cost_parity import CHECKS, PRICINGS, Check, Scenario

E2E_DIR: Final = Path(__file__).resolve().parents[2] / "e2e"
SCENARIOS: Final[tuple[Scenario, ...]] = tuple(chain.from_iterable((chat_suite.SCENARIOS,)))
CELLS: Final[tuple[tuple[Scenario, Check], ...]] = tuple(product(SCENARIOS, CHECKS))

CellView = tuple[tuple[str, ...], str, str, str, str, str]


def _cost_rows() -> dict[str, LlmCell]:
    return {
        cell.id: cell
        for cell in load_registry()
        if isinstance(cell, LlmCell) and frozenset(cell.assertions) <= frozenset(CHECKS)
    }


def _row_view(cell: LlmCell) -> CellView:
    return (cell.assertions, cell.subject_endpoint, cell.route, cell.capability, cell.streaming, cell.source)


def _scenario_view(scenario: Scenario, check: Check) -> CellView:
    return (
        (check,),
        scenario.endpoint,
        scenario.deployment.route,
        scenario.capability,
        scenario.streaming,
        "; ".join(scenario.sources),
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


def test_every_scenario_runs_at_default_and_custom_rates() -> None:
    shapes: Final = frozenset(_shape(scenario) for scenario in SCENARIOS)

    priced: Final = frozenset((_shape(scenario), scenario.pricing) for scenario in SCENARIOS)

    assert priced == frozenset(product(shapes, PRICINGS))
