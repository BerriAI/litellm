"""Tests for the budget and OVER_BUDGET rules in .github/scripts/ci/sql_work_budget.py.

Each case hands the rules measured numbers for a path at the two table sizes, so the verdict is checked without a
database.
"""

import importlib.util
import sys
from pathlib import Path
from typing import Final

import pytest

SCRIPT_PATH: Final = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "ci" / "sql_work_budget.py"
_spec: Final = importlib.util.spec_from_file_location("sql_work_budget", SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
budget: Final = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = budget
_spec.loader.exec_module(budget)

PATH: Final = "GET /probe"
OTHER_PATH: Final = "GET /other"
GROWING_QUERY: Final = 'SELECT * FROM "LiteLLM_SpendLogs" WHERE team_id = $1'
STEADY_QUERY: Final = 'SELECT * FROM "LiteLLM_TeamTable" WHERE team_id = $1'
SMALL_ROWS: Final = 1_000
SMALL_BUFFERS: Final = 100


def _work(rows_read: int, growing_buffers: int) -> object:
    return budget.Work(
        rows_read=rows_read,
        buffers=growing_buffers + 10,
        statements=(
            budget.Statement(query=GROWING_QUERY, calls=1, rows=50, buffers=growing_buffers),
            budget.Statement(query=STEADY_QUERY, calls=1, rows=1, buffers=10),
        ),
    )


SMALL: Final = _work(SMALL_ROWS, SMALL_BUFFERS)
AT_BUDGET: Final = _work(SMALL_ROWS + budget.ROW_GROWTH_BUDGET, SMALL_BUFFERS + budget.BUFFER_GROWTH_BUDGET)
ROWS_OVER: Final = _work(SMALL_ROWS + budget.ROW_GROWTH_BUDGET + 1, SMALL_BUFFERS)
BUFFERS_OVER: Final = _work(SMALL_ROWS, SMALL_BUFFERS + budget.BUFFER_GROWTH_BUDGET + 1)
ALLOWED_BUFFERS: Final = budget.BUFFER_GROWTH_BUDGET * 10
ALLOWANCE: Final = budget.Allowance("LIT-1", budget.ROW_GROWTH_BUDGET, ALLOWED_BUFFERS)
AT_ALLOWANCE: Final = _work(SMALL_ROWS, SMALL_BUFFERS + ALLOWED_BUFFERS)
PAST_ALLOWANCE: Final = _work(SMALL_ROWS, SMALL_BUFFERS + ALLOWED_BUFFERS + 1)


def test_a_path_that_grows_by_exactly_the_budget_passes() -> None:
    passed, text = budget.verdict({PATH: SMALL}, {PATH: AT_BUDGET}, {})

    assert passed, text
    assert "grew past the budget" not in text


@pytest.mark.parametrize("large", [ROWS_OVER, BUFFERS_OVER], ids=["rows_read", "shared_buffers"])
def test_a_path_over_either_budget_fails(large: object) -> None:
    passed, text = budget.verdict({PATH: SMALL}, {PATH: large}, {})

    assert not passed, text
    assert "grew past the budget" in text


def test_a_failing_path_fails_the_run_even_when_the_others_pass() -> None:
    passed, text = budget.verdict({OTHER_PATH: SMALL, PATH: SMALL}, {OTHER_PATH: SMALL, PATH: BUFFERS_OVER}, {})

    assert not passed, text


def test_an_over_budget_path_names_the_statement_that_grew() -> None:
    _, text = budget.verdict({PATH: SMALL}, {PATH: BUFFERS_OVER}, {})

    assert f"+{budget.BUFFER_GROWTH_BUDGET + 1} buffers: {GROWING_QUERY}" in text
    assert STEADY_QUERY not in text


@pytest.mark.parametrize("large", [BUFFERS_OVER, AT_ALLOWANCE], ids=["just_over_budget", "at_allowance"])
def test_an_allowlisted_path_over_budget_but_within_its_allowance_passes(large: object) -> None:
    passed, text = budget.verdict({PATH: SMALL}, {PATH: large}, {PATH: ALLOWANCE})

    assert passed, text
    assert "over budget, allowed until LIT-1 is fixed" in text
    assert GROWING_QUERY in text


@pytest.mark.parametrize(
    "large",
    [PAST_ALLOWANCE, _work(SMALL_ROWS + budget.ROW_GROWTH_BUDGET + 1, SMALL_BUFFERS + ALLOWED_BUFFERS)],
    ids=["shared_buffers", "rows_read"],
)
def test_an_allowlisted_path_that_grows_past_its_allowance_fails(large: object) -> None:
    passed, text = budget.verdict({PATH: SMALL}, {PATH: large}, {PATH: ALLOWANCE})

    assert not passed, text
    assert "grew past its OVER_BUDGET allowance" in text
    assert GROWING_QUERY in text


def test_an_allowlisted_path_that_fits_again_fails_and_asks_for_the_entry_to_be_deleted() -> None:
    passed, text = budget.verdict({PATH: SMALL}, {PATH: AT_BUDGET}, {PATH: ALLOWANCE})

    assert not passed, text
    assert "fits the budget now, so delete its OVER_BUDGET entry (LIT-1)" in text


def test_an_allowlist_entry_for_a_path_the_job_does_not_measure_fails() -> None:
    problem: Final = budget.unknown_allowlist_entries({PATH: ALLOWANCE, "GET /gone": ALLOWANCE}, (PATH,))

    assert problem == "OVER_BUDGET names paths this job does not measure: GET /gone"


def test_an_allowlist_that_names_only_measured_paths_passes() -> None:
    assert budget.unknown_allowlist_entries({PATH: ALLOWANCE}, (PATH, OTHER_PATH)) is None


def test_the_committed_allowlist_names_only_paths_the_job_measures() -> None:
    assert budget.unknown_allowlist_entries(budget.OVER_BUDGET, budget.PATHS) is None
