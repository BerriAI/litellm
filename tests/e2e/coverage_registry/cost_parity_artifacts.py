"""Regenerates and checks the cost parity artifacts the status join reads:
llm_cost_parity.yaml (one registry row per scenario, pricing and check),
llm_cost_parity_nodes.json (the exact pytest nodeid of every cost check),
llm_cost_parity_sources.json (every in-scope baseline node with its disposition) and
llm_translation/COST_PARITY_COVERAGE.md (the same inventory for readers).

The scenarios in the cost parity suites are the source of truth for the registry and
the node map; the committed source inventory owns each unmapped node's disposition and
reason, and every mapped node's cells are recomputed from the scenarios that cite it.
Run from tests/e2e, where `e2e_config` needs any LITELLM_MASTER_KEY:

    LITELLM_MASTER_KEY=sk-harness python -m coverage_registry.cost_parity_artifacts --write

Without --write it exits non-zero when a committed artifact disagrees with the suites.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest
from coverage_registry.registry import load_registry
from coverage_registry.schema import (
    CostParityNode,
    CostParityNodeMap,
    CostParitySource,
    CostParitySources,
    LlmCell,
)
from e2e_config import PROVIDER_EDGE_HOST_OPT_IN_ENV
from junit_properties import covers_from_item
from llm_translation import test_cost_parity_chat_completions_e2e as chat_suite
from llm_translation import test_cost_parity_google_e2e as google_suite
from llm_translation import test_cost_parity_messages_e2e as messages_suite
from llm_translation import test_cost_parity_native_e2e as native_suite
from llm_translation import test_cost_parity_realtime_e2e as realtime_suite
from llm_translation import test_cost_parity_redacted_thinking_e2e as redacted_thinking_suite
from llm_translation import test_cost_parity_responses_e2e as responses_suite
from llm_translation import test_cost_parity_units_e2e as units_suite
from llm_translation.cost_parity import CHECKS, Check, Scenario

REGISTRY_DIR: Final = Path(__file__).resolve().parent
E2E_DIR: Final = REGISTRY_DIR.parent
REGISTRY_FILE: Final = REGISTRY_DIR / "llm_cost_parity.yaml"
NODES_FILE: Final = REGISTRY_DIR / "llm_cost_parity_nodes.json"
SOURCES_FILE: Final = REGISTRY_DIR / "llm_cost_parity_sources.json"
COVERAGE_DOC: Final = E2E_DIR / "llm_translation" / "COST_PARITY_COVERAGE.md"
SUITES: Final = (
    chat_suite,
    responses_suite,
    messages_suite,
    native_suite,
    google_suite,
    units_suite,
    realtime_suite,
    redacted_thinking_suite,
)
SCENARIOS: Final[tuple[Scenario, ...]] = (
    *chat_suite.SCENARIOS,
    *responses_suite.SCENARIOS,
    *messages_suite.SCENARIOS,
    *native_suite.SCENARIOS,
    *google_suite.SCENARIOS,
    *units_suite.SCENARIOS,
    *realtime_suite.SCENARIOS,
    *redacted_thinking_suite.SCENARIOS,
)
SUITE_FILES: Final = tuple(str(Path(suite.__file__ or "").resolve()) for suite in SUITES)
REGISTRY_HEADER: Final = (
    "# Cost parity cells for the existing Gemini, Vertex Gemini, Bedrock and Azure translation scenarios.\n"
    "# One row per (scenario, pricing, check). `source` names the baseline translation test(s) mirrored.\n"
)
RATIONALES: Final = MappingProxyType(
    {
        "calculation": "Spend row and cost header equal an independent price of the caller's usage at {} rates",
        "attribution": (
            "Exactly one spend row per turn joined to the scenario key, team, user, alias and deployment ({} rates)"
        ),
        "reconciliation": (
            "Key, team, user and usage export spend equal the sum of the scenario's spend rows ({} rates)"
        ),
    }
)


def _cells() -> tuple[tuple[Scenario, Check], ...]:
    return tuple((scenario, check) for scenario in SCENARIOS for check in CHECKS)


def _registry_row(scenario: Scenario, check: Check) -> str:
    return (
        f"- {{id: {scenario.cell_id(check)}, module: llm, tier: P1, subject_endpoint: {scenario.endpoint}, "
        f"route: {scenario.deployment.route}, capability: {scenario.capability}, streaming: {scenario.streaming}, "
        f"assertions: [{check}], cost_check: {check}, pricing: {scenario.pricing}, "
        f"source: {json.dumps('; '.join(scenario.sources))}, "
        f"rationale: {json.dumps(RATIONALES[check].format(scenario.pricing))}}}"
    )


def registry_text() -> str:
    return REGISTRY_HEADER + "\n".join(_registry_row(scenario, check) for scenario, check in _cells()) + "\n"


@dataclass(frozen=True, slots=True)
class CollectedNode:
    """A collected test node, the cells it covers, and whether the suite conftest
    deselected it because an opt-in it needs (provider_edge_host) is unset."""

    nodeid: str
    cells: tuple[str, ...]
    deselected: bool


class _CollectedNodes:
    """Pytest plugin over a --collect-only run: the selected nodes, and the nodes the
    conftest deselects for an unset opt-in, since the node map is the static
    denominator whichever opt-ins this process happens to have."""

    def __init__(self) -> None:
        self.deselected: tuple[CollectedNode, ...] = ()
        self.selected: tuple[CollectedNode, ...] = ()

    def pytest_deselected(self, items: Sequence[pytest.Item]) -> None:
        self.deselected = (
            *self.deselected,
            *(CollectedNode(item.nodeid, covers_from_item(item), deselected=True) for item in items),
        )

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.selected = tuple(
            CollectedNode(item.nodeid, covers_from_item(item), deselected=False) for item in session.items
        )


def collected_nodes() -> tuple[CollectedNode, ...]:
    """Collects the suites without running a test: --collect-only never calls a test or fixture."""
    sink: Final = _CollectedNodes()
    with contextlib.redirect_stdout(io.StringIO()):
        exit_code: Final = pytest.main(
            ["--collect-only", "-qq", "-p", "no:cacheprovider", "-p", "no:pytest-retry", *SUITE_FILES],
            plugins=[sink],
        )
    assert exit_code == pytest.ExitCode.OK, f"collecting the cost parity suites exited {exit_code}"
    return (*sink.selected, *sink.deselected)


def edge_host_opted_in() -> bool:
    return bool(os.environ.get(PROVIDER_EDGE_HOST_OPT_IN_ENV))


def node_map(collected: Sequence[CollectedNode], *, edge_opt_in: bool) -> CostParityNodeMap:
    """Every cost check node in registry order, read off a real collection, so a node the
    suites do not collect, or a cell no node covers, fails here instead of in status.
    Without the edge opt-in the conftest deselects exactly the edge scenarios' nodes,
    and with it none, so the map is the same either way."""
    nodeids: Final = tuple(node.nodeid for node in collected)
    repeated: Final = sorted(nodeid for nodeid, count in Counter(nodeids).items() if count > 1)
    assert not repeated, f"nodes collected more than once: {repeated}"
    single: Final = tuple((node.nodeid, node.cells) for node in collected if len(node.cells) != 1)
    assert not single, f"cost parity nodes covering other than one cell: {single}"
    edge_cells: Final = frozenset(scenario.cell_id(check) for scenario, check in _cells() if scenario.edge_host)
    deselected: Final = frozenset(node.cells[0] for node in collected if node.deselected)
    expected_deselected: Final[frozenset[str]] = frozenset() if edge_opt_in else edge_cells
    assert deselected == expected_deselected, (
        f"deselected cells {sorted(deselected ^ expected_deselected)} differ from the edge opt-in "
        f"({'set' if edge_opt_in else 'unset'})"
    )
    nodes_by_cell: Final = {node.cells[0]: node.nodeid for node in collected}
    assert len(nodes_by_cell) == len(collected), "two collected nodes cover the same cell"
    wanted: Final = tuple(scenario.cell_id(check) for scenario, check in _cells())
    missing: Final = sorted(frozenset(wanted) ^ frozenset(nodes_by_cell))
    assert not missing, f"cells the scenarios and the collection disagree on: {missing}"
    return CostParityNodeMap(
        schema_version=2,
        nodes=tuple(_node(nodes_by_cell[scenario.cell_id(check)], scenario, check) for scenario, check in _cells()),
    )


def _node(nodeid: str, scenario: Scenario, check: Check) -> CostParityNode:
    return CostParityNode(
        nodeid=nodeid,
        cell=scenario.cell_id(check),
        execution=f"{nodeid.split('::', 1)[0]}[{scenario.id}]",
        deferred_reason=scenario.calculation_deferred_reason if check == "calculation" else None,
        blocked_reason=scenario.calculation_blocked_reason if check == "calculation" else None,
    )


def _cited_cells() -> MappingProxyType[str, tuple[str, ...]]:
    cited: Final = tuple(
        chain.from_iterable(
            ((source, scenario.cell_id(check)) for source in scenario.sources) for scenario, check in _cells()
        )
    )
    return MappingProxyType(
        {source: tuple(sorted(cell for cited_source, cell in cited if cited_source == source)) for source, _ in cited}
    )


def _resolved(entry: CostParitySource, cells: tuple[str, ...]) -> CostParitySource:
    if cells:
        assert entry.reason is None, f"{entry.nodeid} is mapped yet still carries a reason: {entry.reason}"
        return entry.model_copy(update={"disposition": "mapped", "cells": cells})
    assert entry.disposition != "mapped", f"{entry.nodeid} is marked mapped but no scenario cites it"
    assert entry.reason, f"{entry.nodeid} is {entry.disposition} without a reason"
    return entry.model_copy(update={"cells": ()})


def sources(committed: CostParitySources) -> CostParitySources:
    """The committed inventory with every node's cells recomputed from the scenarios."""
    nodeids: Final = tuple(entry.nodeid for entry in committed.sources)
    repeated: Final = sorted(nodeid for nodeid, count in Counter(nodeids).items() if count > 1)
    assert not repeated, f"source nodes listed more than once: {repeated}"
    cited: Final = _cited_cells()
    uninventoried: Final = sorted(frozenset(cited) - frozenset(nodeids))
    assert not uninventoried, f"scenario sources missing from the source inventory: {uninventoried}"
    deferred: Final = frozenset(
        chain.from_iterable(
            scenario.sources
            for scenario in SCENARIOS
            if scenario.calculation_deferred_reason or scenario.calculation_blocked_reason
        )
    )
    unflagged: Final = sorted(
        entry.nodeid for entry in committed.sources if entry.nodeid in deferred and not entry.verification_gap
    )
    assert not unflagged, f"sources with a deferred or blocked check but no verification_gap: {unflagged}"
    return committed.model_copy(
        update={"sources": tuple(_resolved(entry, cited.get(entry.nodeid, ())) for entry in committed.sources)}
    )


def _shown_cells(entry: CostParitySource) -> str:
    scenarios: Final = "; ".join(sorted(frozenset(cell.rsplit(".", 1)[0] for cell in entry.cells)))
    return scenarios + (f" (verification gap: {entry.verification_gap})" if entry.verification_gap else "")


def coverage_doc(inventory: CostParitySources) -> str:
    counts: Final = Counter(entry.disposition for entry in inventory.sources)
    rows: Final = tuple(
        f"| {entry.nodeid} | {entry.family} | {entry.flag} | {entry.disposition} | "
        f"{_shown_cells(entry) if entry.disposition == 'mapped' else entry.reason} |"
        for entry in inventory.sources
    )
    return (
        "# Cost parity coverage of the llm_translation baseline\n\n"
        "Every in-scope baseline node (Gemini, Vertex Gemini, Bedrock Converse / Invoke / Mantle / unprefixed, "
        f"Azure OpenAI, Azure AI Foundry), as collected at {inventory.baseline_sha}, and what covers its cost. "
        "Generated from coverage_registry/llm_cost_parity_sources.json by "
        "`python -m coverage_registry.cost_parity_artifacts --write`.\n\n"
        "Disposition `mapped` names the cost scenarios in coverage_registry/llm_cost_parity.yaml that mirror the "
        "node, each running the calculation, attribution and reconciliation checks at the pricing variants the "
        "registry lists. It records that the cells are implemented and says nothing about whether they pass, which "
        "only a live run of the cost suites shows. `not_billable` bills nothing, `deferred` is a gap the user "
        "accepted, and `blocked` has no independent price under the current contract, for the reason given.\n\n"
        "Family is the backend the node reaches: `G` Gemini, `V` Vertex AI Gemini, `BC` Bedrock Converse, `BI` "
        "Bedrock Invoke, `BM` Bedrock Mantle, `BU` unprefixed Bedrock, `AZ` Azure OpenAI and `AF` Azure AI Foundry. "
        "Flag `!S` is a baseline skip mark the cost cells copy, `!C` a baseline skipif condition, and `!D` an "
        "opt-in deselected by default.\n\n"
        f"Counts: {json.dumps(dict(sorted(counts.items())))}\n\n"
        "| Node | Family | Flag | Disposition | Cost scenarios or reason |\n"
        "|---|---|---|---|---|\n" + "\n".join(rows) + "\n"
    )


def _committed_sources() -> CostParitySources:
    return CostParitySources.model_validate_json(SOURCES_FILE.read_text())


def _registry_drift() -> tuple[str, ...]:
    committed: Final = {cell.id: cell for cell in load_registry() if isinstance(cell, LlmCell) and cell.cost_check}
    wanted: Final = tuple(scenario.cell_id(check) for scenario, check in _cells())
    return tuple(sorted(frozenset(committed) ^ frozenset(wanted)))


def drift() -> tuple[str, ...]:
    """What a regeneration would change, empty when every committed artifact is current."""
    inventory: Final = sources(_committed_sources())
    registry: Final = _registry_drift()
    nodes: Final = CostParityNodeMap.model_validate_json(NODES_FILE.read_text()) != node_map(
        collected_nodes(), edge_opt_in=edge_host_opted_in()
    )
    return tuple(
        problem
        for problem, stale in (
            (f"registry cells differ: {registry}", bool(registry)),
            ("llm_cost_parity.yaml rows differ from the scenarios", REGISTRY_FILE.read_text() != registry_text()),
            ("llm_cost_parity_nodes.json differs from the collection", nodes),
            ("llm_cost_parity_sources.json cells differ from the scenarios", inventory != _committed_sources()),
            ("COST_PARITY_COVERAGE.md differs from the inventory", COVERAGE_DOC.read_text() != coverage_doc(inventory)),
        )
        if stale
    )


def write() -> None:
    inventory: Final = sources(_committed_sources())
    REGISTRY_FILE.write_text(registry_text())
    NODES_FILE.write_text(
        node_map(collected_nodes(), edge_opt_in=edge_host_opted_in()).model_dump_json(indent=1, exclude_none=True)
        + "\n"
    )
    SOURCES_FILE.write_text(inventory.model_dump_json(indent=1, exclude_defaults=True) + "\n")
    COVERAGE_DOC.write_text(coverage_doc(inventory))


def main(argv: Sequence[str]) -> int:
    assert tuple(argv) in ((), ("--write",)), "usage: python -m coverage_registry.cost_parity_artifacts [--write]"
    if argv:
        write()
        return 0
    problems: Final = drift()
    sys.stdout.write("".join(f"{problem}\n" for problem in problems))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
