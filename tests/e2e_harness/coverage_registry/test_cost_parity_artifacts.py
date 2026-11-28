from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest
from coverage_registry.cost_parity_artifacts import E2E_DIR, SOURCES_FILE, drift, sources
from coverage_registry.schema import CostParitySource, CostParitySources

COMMITTED: Final = CostParitySources.model_validate_json(SOURCES_FILE.read_text())
MAPPED: Final = next(entry for entry in COMMITTED.sources if entry.disposition == "mapped")
UNMAPPED: Final = next(entry for entry in COMMITTED.sources if entry.disposition != "mapped")


def _with(*replaced: CostParitySource) -> CostParitySources:
    by_node: Final = {entry.nodeid: entry for entry in replaced}
    return COMMITTED.model_copy(
        update={"sources": tuple(by_node.get(entry.nodeid, entry) for entry in COMMITTED.sources)}
    )


def test_every_committed_cost_parity_artifact_matches_what_the_suites_produce() -> None:
    assert drift() == ()


def test_a_mapped_node_takes_its_cells_from_the_scenarios_that_cite_it() -> None:
    stale: Final = MAPPED.model_copy(update={"cells": ("llm.stale.cell",)})

    regenerated: Final = sources(_with(stale))

    assert regenerated == COMMITTED


@pytest.mark.parametrize(
    ("inventory", "failure"),
    [
        pytest.param(
            _with(UNMAPPED.model_copy(update={"reason": None})), "without a reason", id="unmapped_without_reason"
        ),
        pytest.param(
            _with(UNMAPPED.model_copy(update={"disposition": "mapped", "reason": None})),
            "no scenario cites it",
            id="mapped_without_a_scenario",
        ),
        pytest.param(
            _with(MAPPED.model_copy(update={"reason": "stale"})), "still carries a reason", id="mapped_with_a_reason"
        ),
        pytest.param(
            COMMITTED.model_copy(update={"sources": (*COMMITTED.sources, UNMAPPED)}),
            "more than once",
            id="listed_twice",
        ),
        pytest.param(
            COMMITTED.model_copy(
                update={"sources": tuple(entry for entry in COMMITTED.sources if entry.nodeid != MAPPED.nodeid)}
            ),
            "missing from the source inventory",
            id="scenario_source_left_out",
        ),
    ],
)
def test_an_inventory_that_hides_or_misstates_a_source_is_rejected(inventory: CostParitySources, failure: str) -> None:
    with pytest.raises(AssertionError, match=failure):
        sources(inventory)


def _defines_test(nodeid: str) -> bool:
    path, _, test = nodeid.partition("::")
    name: Final = test.split("[", 1)[0].rsplit("::", 1)[-1]
    source: Final = E2E_DIR / path
    return Path(source).is_file() and f"def {name}(" in source.read_text()


def test_every_inventoried_source_names_a_baseline_test_that_exists() -> None:
    missing: Final = sorted(entry.nodeid for entry in COMMITTED.sources if not _defines_test(entry.nodeid))

    assert not missing, f"source inventory nodes that name no test in their file: {missing}"
