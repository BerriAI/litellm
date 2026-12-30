from pathlib import Path
from typing import Final

import pytest

from tests.integration.run import GROUPS, _schema_template, copies_schema_template, select, uncollected, worker_settings

_GROUP: Final = (
    "tests/integration/cost_calculation/test_cost_tracking.py",
    "tests/integration/cost_calculation/test_rollups.py",
)
_CELL: Final = (
    "tests/integration/cost_calculation/test_cost_tracking.py"
    "::test_case_bills_expected_cost[perplexity/pplx-decider-v1-27b-decisions]"
)


def test_a_node_id_inside_a_group_file_is_selected_as_written() -> None:
    selection: Final = select((_CELL,), _GROUP)
    assert selection.nodes == (_CELL,)
    assert selection.foreign == ()


def test_a_node_id_outside_the_group_is_foreign_by_its_file() -> None:
    foreign: Final = "tests/integration/providers/test_decisions_wire.py::test_key_checks_match_chat"
    assert select((foreign, _CELL), _GROUP).foreign == (foreign,)


def test_no_request_selects_every_group_file() -> None:
    assert select((), _GROUP).nodes == _GROUP


def test_a_node_id_whose_file_collected_tests_is_not_empty() -> None:
    collected: Final = frozenset({_CELL, "tests/integration/cost_calculation/test_cost_tracking.py::test_other"})
    assert uncollected((_CELL,), collected) == ()


def test_a_selected_file_that_collected_nothing_is_reported() -> None:
    assert uncollected(_GROUP, frozenset({_CELL})) == ("tests/integration/cost_calculation/test_rollups.py",)


@pytest.mark.parametrize("group", tuple(GROUPS))
def test_every_group_run_by_several_workers_gives_each_worker_its_own_stack(group: str) -> None:
    assert worker_settings(group, 2)["INTEGRATION_WORKER_ISOLATION"] == "1"


@pytest.mark.parametrize("group", tuple(GROUPS))
def test_a_single_worker_run_keeps_the_supplied_deployment(group: str) -> None:
    assert worker_settings(group, 1) == {}


def test_a_schema_template_is_pushed_only_for_a_group_whose_owned_proxies_can_copy_it() -> None:
    database: Final = {"DATABASE_URL": "postgresql://localhost/integration"}
    replica: Final = {**database, "INTEGRATION_PROXY_READ_REPLICA_URL": "postgresql://localhost/replica"}
    assert {
        "providers": copies_schema_template("providers", database),
        "sdk": copies_schema_template("sdk", database),
        "replica": copies_schema_template("providers", replica),
        "no database": copies_schema_template("providers", {}),
    } == {"providers": True, "sdk": False, "replica": False, "no database": False}


def test_a_run_started_inside_another_run_reuses_its_schema_template_instead_of_pushing_one() -> None:
    root: Final = Path(__file__).resolve().parents[2]
    inherited: Final = {
        "DATABASE_URL": "postgresql://nobody:nothing@127.0.0.1:1/unreachable",
        "INTEGRATION_SCHEMA_TEMPLATE": "template_of_the_outer_run",
    }
    with _schema_template("database", root, root, inherited) as added:
        assert added == {}
