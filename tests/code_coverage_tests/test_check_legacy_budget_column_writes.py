"""Tests for check_legacy_budget_column_writes.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Final

import pytest

SCRIPT_PATH: Final = Path(__file__).with_name("check_legacy_budget_column_writes.py")
_SPEC: Final = importlib.util.spec_from_file_location("check_legacy_budget_column_writes", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
checks: Final = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = checks
_SPEC.loader.exec_module(checks)

SCHEMA: Final = """
model LiteLLM_UserTable {
    user_id String @id
    max_budget Float? // applied-budgets-legacy
    spend Float @default(0.0) // applied-budgets-legacy
    total_spend Float @default(0.0)
}

model LiteLLM_DailyUserSpend {
    id String @id
    spend Float @default(0.0)
}
"""
LEGACY: Final = checks.legacy_columns(SCHEMA)


def test_only_the_marked_columns_of_a_model_are_legacy() -> None:
    assert dict(LEGACY) == {"LiteLLM_UserTable": frozenset({"max_budget", "spend"})}


@pytest.mark.parametrize(
    ("source", "written"),
    [
        ('db.litellm_usertable.update(where={"user_id": u}, data={"max_budget": 1})', ["max_budget"]),
        ('db.litellm_usertable.upsert(where=w, data={"create": {"spend": 0}, "update": {}})', ["spend"]),
        ('self.table.update_many(where=w, data={"spend": 0})', ["spend"]),
        (
            "SQL = 'UPDATE \"LiteLLM_UserTable\" SET updated_at = NOW(), spend = spend + $1 WHERE user_id = $2'",
            ["spend"],
        ),
        ("SQL = 'INSERT INTO \"LiteLLM_UserTable\" (user_id, max_budget) VALUES ($1, $2)'", ["max_budget"]),
        ('SQL = f\'UPDATE "{table}" SET "spend" = 0 WHERE {key} = $1\'', ["spend"]),
        ('SQL = " SET spend = 0, updated_at = NOW()"', ["spend"]),
    ],
)
def test_a_write_of_a_legacy_column_is_a_site(source: str, written: list[str]) -> None:
    assert [site.column for site in checks.python_sites("litellm/x.py", source, LEGACY)] == written


@pytest.mark.parametrize(
    "source",
    [
        'db.litellm_usertable.update(where={"user_id": u}, data={"total_spend": 1})',
        'db.litellm_dailyuserspend.update(where=w, data={"spend": 1})',
        'db.litellm_usertable.find_many(where={"spend": {"gt": 0}})',
        'row = {"spend": 0, "max_budget": 1}',
        "SQL = 'UPDATE \"LiteLLM_UserTable\" SET total_spend = $1 WHERE spend > 0 AND max_budget = 1'",
        "SQL = 'UPDATE \"LiteLLM_DailyUserSpend\" SET spend = spend + $1'",
        "SQL = 'SELECT spend, max_budget FROM \"LiteLLM_UserTable\" WHERE user_id = $1'",
    ],
)
def test_reads_and_other_columns_are_not_sites(source: str) -> None:
    assert checks.python_sites("litellm/x.py", source, LEGACY) == ()


def test_a_sql_file_is_checked_as_one_statement_list() -> None:
    sql: Final = 'UPDATE "LiteLLM_UserTable" SET spend = 0;\nUPDATE "LiteLLM_UserTable" SET max_budget = NULL;'
    assert [site.column for site in checks.sites_in("litellm/x.sql", sql, LEGACY)] == ["spend", "max_budget"]
