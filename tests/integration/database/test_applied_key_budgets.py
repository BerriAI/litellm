import subprocess
import sys
from collections.abc import AsyncIterator, Iterator, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import psycopg
import pytest
import pytest_asyncio
from psycopg.rows import dict_row

from litellm.proxy import proxy_server
from litellm.proxy._types import DBSpendUpdateTransactions, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.applied_budget_writer import KEY_BUDGET_ID_PREFIX
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.list_api.list_framework import QueryPlan
from litellm.proxy.management_endpoints.budget_management_endpoints import list_budget
from litellm.proxy.management_endpoints.management_v1.budgets import BUDGETS_LIST_SPEC, PrismaBudgetListExecutor
from litellm.proxy.utils import PrismaClient, ProxyLogging
from tests.integration._support.database import scratch_database

_ROOT: Final = Path(__file__).resolve().parents[3]
_RESET_AT: Final = datetime(2031, 1, 1)
_TIER_RESET_AT: Final = datetime(2032, 1, 1)
_SEED: Final = (
    'INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, soft_budget, rpm_limit, budget_duration, '
    f"budget_reset_at, created_by, updated_by) VALUES ('tier', 50, 40, 7, '30d', '{_TIER_RESET_AT}', 't', 't')",
    'INSERT INTO "LiteLLM_VerificationToken" (token, spend, max_budget, tpm_limit, budget_duration, budget_reset_at) '
    f"VALUES ('own', 2, 10, 100, '1d', '{_RESET_AT}')",
    "INSERT INTO \"LiteLLM_VerificationToken\" (token, spend, budget_id) VALUES ('linked', 3, 'tier')",
    "INSERT INTO \"LiteLLM_VerificationToken\" (token, spend, budget_id, max_budget) VALUES ('both', 4, 'tier', 90)",
    "INSERT INTO \"LiteLLM_VerificationToken\" (token, spend) VALUES ('unlimited', 5)",
)


@pytest.fixture(scope="module")
def schema_sql() -> str:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "prisma",
            "migrate",
            "diff",
            "--from-empty",
            "--to-schema-datamodel",
            str(_ROOT / "litellm/schema.prisma"),
            "--script",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=_ROOT,
    ).stdout


@pytest.fixture
def database(schema_sql: str) -> Iterator[str]:
    with scratch_database("applied_key_budgets") as url, psycopg.connect(url, autocommit=True) as connection:
        connection.execute(schema_sql)
        for statement in _SEED:
            connection.execute(statement)
        yield url


@pytest_asyncio.fixture(loop_scope="function")
async def client(database: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[PrismaClient]:
    from prisma import Prisma

    monkeypatch.setitem(proxy_server.general_settings, "applied_budgets_mode", "copy")
    prisma: Final = PrismaClient(database_url=database, proxy_logging_obj=ProxyLogging(UserApiKeyCache()))
    prisma.db = Prisma(datasource={"url": database})
    await prisma.db.connect()
    try:
        yield prisma
    finally:
        await prisma.db.disconnect()


def _charges(charges: Mapping[str, float]) -> DBSpendUpdateTransactions:
    return DBSpendUpdateTransactions(
        user_list_transactions={},
        end_user_list_transactions={},
        key_list_transactions=dict(charges),
        team_list_transactions={},
        team_member_list_transactions={},
        org_list_transactions={},
        org_member_list_transactions={},
        project_list_transactions={},
        tag_list_transactions={},
        agent_list_transactions={},
        model_access_group_list_transactions={},
        customer_org_list_transactions=None,
        customer_team_list_transactions=None,
        customer_member_list_transactions=None,
    )


async def _charge(client: PrismaClient, **charges: float) -> None:
    await DBSpendUpdateWriter()._commit_spend_updates_to_db(
        prisma_client=client,
        n_retry_times=0,
        proxy_logging_obj=ProxyLogging(UserApiKeyCache()),
        db_spend_update_transactions=_charges(charges),
    )


def _run(url: str, statement: str) -> None:
    with psycopg.connect(url, autocommit=True) as connection:
        connection.execute(statement)


def _rows(url: str, query: str) -> list[dict[str, object]]:
    with psycopg.connect(url, row_factory=dict_row) as connection:
        return connection.execute(query).fetchall()


def _applied(url: str) -> dict[object, tuple[object, ...]]:
    rows: Final = _rows(url, "SELECT * FROM \"LiteLLM_AppliedBudget\" WHERE entity_type = 'key'")
    assert len({row["entity_id"] for row in rows}) == len(rows)
    return {row["entity_id"]: (row["budget_id"], row["spend"], row["budget_reset_at"]) for row in rows}


def _own_budget(url: str, token: str) -> dict[str, object]:
    (row,) = _rows(url, f"SELECT * FROM \"LiteLLM_BudgetTable\" WHERE budget_id = '{KEY_BUDGET_ID_PREFIX}{token}'")
    return row


def _key_spend(url: str, token: str) -> object:
    return _rows(url, f"SELECT spend FROM \"LiteLLM_VerificationToken\" WHERE token = '{token}'")[0]["spend"]


@pytest.mark.asyncio
async def test_each_charged_key_gets_one_row_for_the_budget_it_is_held_to(database: str, client: PrismaClient) -> None:
    await _charge(client, own=1.0, linked=1.0, both=1.0, unlimited=1.0)

    assert _applied(database) == {
        "own": (f"{KEY_BUDGET_ID_PREFIX}own", 3.0, _RESET_AT),
        "linked": ("tier", 4.0, _TIER_RESET_AT),
        "both": (f"{KEY_BUDGET_ID_PREFIX}both", 5.0, _TIER_RESET_AT),
    }
    own: Final = _own_budget(database, "own")
    assert (own["max_budget"], own["tpm_limit"], own["budget_duration"]) == (10.0, 100, "1d")
    both: Final = _own_budget(database, "both")
    assert (both["max_budget"], both["soft_budget"], both["rpm_limit"], both["budget_duration"]) == (
        90.0,
        40.0,
        7,
        "30d",
    )


@pytest.mark.asyncio
async def test_an_uncharged_key_is_not_copied(database: str, client: PrismaClient) -> None:
    await _charge(client, own=1.0)

    assert set(_applied(database)) == {"own"}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [None, "off"])
async def test_nothing_is_copied_unless_copying_is_on(
    database: str, client: PrismaClient, monkeypatch: pytest.MonkeyPatch, mode: str | None
) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "applied_budgets_mode", mode)

    await _charge(client, own=1.0, linked=1.0)

    assert _key_spend(database, "own") == 3.0
    assert _applied(database) == {}
    assert len(_rows(database, 'SELECT budget_id FROM "LiteLLM_BudgetTable"')) == 1


@pytest.mark.asyncio
async def test_a_missed_spend_reset_and_limit_edit_are_corrected_by_the_next_charge(
    database: str, client: PrismaClient
) -> None:
    await _charge(client, own=1.0)
    _run(
        database,
        "UPDATE \"LiteLLM_VerificationToken\" SET spend = 0, max_budget = 20, tpm_limit = NULL WHERE token = 'own'",
    )

    await _charge(client, own=0.5)

    assert _applied(database)["own"] == (f"{KEY_BUDGET_ID_PREFIX}own", 0.5, _RESET_AT)
    budget: Final = _own_budget(database, "own")
    assert (budget["max_budget"], budget["tpm_limit"]) == (20.0, None)


@pytest.mark.asyncio
async def test_a_key_moved_to_another_budget_keeps_only_that_one(database: str, client: PrismaClient) -> None:
    await _charge(client, linked=1.0, both=1.0)
    _run(database, "UPDATE \"LiteLLM_VerificationToken\" SET max_budget = 5 WHERE token = 'linked'")
    _run(database, "UPDATE \"LiteLLM_VerificationToken\" SET max_budget = NULL, budget_id = NULL WHERE token = 'both'")

    await _charge(client, linked=1.0, both=1.0)

    assert _applied(database) == {"linked": (f"{KEY_BUDGET_ID_PREFIX}linked", 5.0, _TIER_RESET_AT)}


@pytest.mark.asyncio
async def test_a_failed_copy_still_saves_the_charge(database: str, client: PrismaClient) -> None:
    _run(database, 'DROP TABLE "LiteLLM_AppliedBudget"')

    await _charge(client, own=1.0)

    assert _key_spend(database, "own") == 3.0


@pytest.mark.asyncio
async def test_a_failed_copy_still_saves_a_charge_applied_from_the_ledger(database: str, client: PrismaClient) -> None:
    _run(database, 'DROP TABLE "LiteLLM_AppliedBudget"')

    async with client.db.tx() as transaction:
        await DBSpendUpdateWriter().apply_accounting_entities(
            client, ProxyLogging(UserApiKeyCache()), transaction, _charges({"own": 1.0})
        )

    assert _key_spend(database, "own") == 3.0


@pytest.mark.asyncio
async def test_copied_key_limits_stay_out_of_budget_lists_and_the_reset_job(
    database: str, client: PrismaClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(
        database,
        'INSERT INTO "LiteLLM_BudgetTable" (budget_id, budget_duration, created_by, updated_by) '
        f"VALUES ('{KEY_BUDGET_ID_PREFIX}mine', '1d', 'admin', 'admin')",
    )
    visible: Final = {"tier", f"{KEY_BUDGET_ID_PREFIX}mine"}
    await _charge(client, own=1.0, both=1.0)
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    admin: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    listed: Final = await list_budget(user_api_key_dict=admin)
    executor: Final = PrismaBudgetListExecutor(prisma_client=client)
    paged: Final = await executor.find_many(QueryPlan(where=(), order=BUDGETS_LIST_SPEC.default_sort, take=50, skip=0))
    due: Final = await client.get_data(
        table_name="budget", query_type="find_all", reset_at=datetime(2040, 1, 1, tzinfo=timezone.utc)
    )

    assert {row["budget_id"] if isinstance(row, dict) else row.budget_id for row in listed} == visible
    assert {row.budget_id for row in paged} == visible
    assert await executor.count(()) == 2
    assert {row.budget_id for row in due} == visible
