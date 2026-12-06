import asyncio
import math
import random
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Final
from unittest.mock import MagicMock

import psycopg
import pytest
import pytest_asyncio
from prisma import Prisma

from litellm.proxy._types import DBSpendUpdateTransactions
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from tests.integration._support.database import scratch_database

_ROOT: Final = Path(__file__).resolve().parents[3]
_SENTINEL_TS: Final = datetime(2025, 1, 2, 3, 4, 5)


def _empty_transactions(**overrides: dict[str, float]) -> DBSpendUpdateTransactions:
    return DBSpendUpdateTransactions(
        user_list_transactions=overrides.get("user_list_transactions", {}),
        end_user_list_transactions=overrides.get("end_user_list_transactions", {}),
        key_list_transactions=overrides.get("key_list_transactions", {}),
        team_list_transactions=overrides.get("team_list_transactions", {}),
        team_member_list_transactions=overrides.get("team_member_list_transactions", {}),
        org_list_transactions=overrides.get("org_list_transactions", {}),
        org_member_list_transactions=overrides.get("org_member_list_transactions", {}),
        project_list_transactions=overrides.get("project_list_transactions", {}),
        tag_list_transactions=overrides.get("tag_list_transactions", {}),
        model_access_group_list_transactions=overrides.get("model_access_group_list_transactions", {}),
        agent_list_transactions=overrides.get("agent_list_transactions", {}),
        app_group_list_transactions=overrides.get("app_group_list_transactions", {}),
        app_group_customer_org_list_transactions=overrides.get("app_group_customer_org_list_transactions", {}),
        app_list_transactions=overrides.get("app_list_transactions", {}),
        app_customer_org_list_transactions=overrides.get("app_customer_org_list_transactions", {}),
        app_customer_member_list_transactions=overrides.get("app_customer_member_list_transactions", {}),
        customer_org_list_transactions=overrides.get("customer_org_list_transactions", {}),
        customer_team_list_transactions=overrides.get("customer_team_list_transactions", {}),
        customer_member_list_transactions=overrides.get("customer_member_list_transactions", {}),
    )


def _seed_all_entity_tables(connection: psycopg.Connection[tuple[object, ...]]) -> None:
    connection.execute(
        "INSERT INTO \"LiteLLM_BudgetTable\" (budget_id, created_by, updated_by) VALUES ('b1', 't', 't')"
    )
    connection.execute(
        'INSERT INTO "LiteLLM_OrganizationTable" '
        "(organization_id, organization_alias, budget_id, spend, created_by, updated_by, updated_at) "
        "VALUES ('org-1', 'o1', 'b1', 1.0, 't', 't', %s), ('org-2', 'o2', 'b1', 2.0, 't', 't', %s)",
        (_SENTINEL_TS, _SENTINEL_TS),
    )
    connection.execute(
        "INSERT INTO \"LiteLLM_UserTable\" (user_id, spend, updated_at) VALUES ('u-1', 1.0, %s), ('u-2', 2.0, %s)",
        (_SENTINEL_TS, _SENTINEL_TS),
    )
    connection.execute(
        'INSERT INTO "LiteLLM_OrganizationMembership" (organization_id, user_id, spend, updated_at) '
        "VALUES ('org-1', 'u-1', NULL, %s), ('org-2', 'u-2', 5.0, %s)",
        (_SENTINEL_TS, _SENTINEL_TS),
    )
    connection.execute(
        "INSERT INTO \"LiteLLM_TeamTable\" (team_id, spend, updated_at) VALUES ('t-1', 1.0, %s), ('t-2', 2.0, %s)",
        (_SENTINEL_TS, _SENTINEL_TS),
    )
    connection.execute(
        "INSERT INTO \"LiteLLM_EndUserTable\" (user_id, spend, blocked) VALUES ('eu-existing', 3.0, TRUE)"
    )
    connection.execute(
        'INSERT INTO "LiteLLM_VerificationToken" (token, spend, total_spend, updated_at, settings_updated_at) '
        "VALUES ('tok-1', 1.0, 10.0, %s, %s), ('tok-2', 2.0, 20.0, %s, NULL)",
        (_SENTINEL_TS, _SENTINEL_TS, _SENTINEL_TS),
    )
    connection.execute(
        'INSERT INTO "LiteLLM_ProjectTable" (project_id, budget_id, spend, created_by, updated_by, updated_at) '
        "VALUES ('p-1', 'b1', 1.0, 't', 't', %s)",
        (_SENTINEL_TS,),
    )
    connection.execute(
        "INSERT INTO \"LiteLLM_TagTable\" (tag_name, budget_id, spend, updated_at) VALUES ('tag-1', 'b1', 1.0, %s)",
        (_SENTINEL_TS,),
    )
    connection.execute(
        'INSERT INTO "LiteLLM_ModelAccessGroupBudgetTable" (access_group_name, budget_id, spend, updated_at) '
        "VALUES ('mag-1', 'b1', 1.0, %s)",
        (_SENTINEL_TS,),
    )
    connection.execute(
        'INSERT INTO "LiteLLM_AgentsTable" '
        "(agent_id, agent_name, agent_card_params, spend, created_by, updated_by, updated_at) "
        "VALUES ('ag-1', 'agent1', '{}', 1.0, 't', 't', %s)",
        (_SENTINEL_TS,),
    )
    connection.execute(
        'INSERT INTO "LiteLLM_CustomerOrganizationTable" (customer_org_id, spend, created_by, updated_by, updated_at) '
        "VALUES ('corg-1', 1.0, 't', 't', %s)",
        (_SENTINEL_TS,),
    )
    connection.execute(
        'INSERT INTO "LiteLLM_CustomerTeamTable" '
        "(customer_team_id, parent_org_id, spend, created_by, updated_by, updated_at) "
        "VALUES ('cteam-1', 'corg-1', 1.0, 't', 't', %s)",
        (_SENTINEL_TS,),
    )
    connection.execute(
        'INSERT INTO "LiteLLM_CustomerMemberTable" '
        "(customer_member_id, parent_org_id, spend, created_by, updated_by, updated_at) "
        "VALUES ('cmem:local', 'corg-1', 1.0, 't', 't', %s)",
        (_SENTINEL_TS,),
    )
    connection.execute(
        'INSERT INTO "LiteLLM_AppGroupTable" (app_group_id, name, spend, created_by, updated_by, updated_at) '
        "VALUES ('agp-1', 'appgroup1', 1.0, 't', 't', %s)",
        (_SENTINEL_TS,),
    )
    connection.execute(
        'INSERT INTO "LiteLLM_AppGroupCustomerOrgTable" (app_group_id, customer_org_id, spend) '
        "VALUES ('agp-1', 'corg-1', 1.0)"
    )
    connection.execute(
        'INSERT INTO "LiteLLM_AppTable" (app_id, app_group_id, alias, spend, created_by, updated_by, updated_at) '
        "VALUES ('app-1', 'agp-1', 'app1', 1.0, 't', 't', %s)",
        (_SENTINEL_TS,),
    )
    connection.execute(
        "INSERT INTO \"LiteLLM_AppCustomerOrgTable\" (app_id, customer_org_id, spend) VALUES ('app-1', 'corg-1', 1.0)"
    )
    connection.execute(
        'INSERT INTO "LiteLLM_AppCustomerMemberTable" (app_id, customer_member_id, spend) '
        "VALUES ('app-1', 'cmem:local', 1.0)"
    )


async def _wait_for_blocked_by(url: str, blocker_pid: int) -> None:
    with psycopg.connect(url, autocommit=True) as observer:
        for _ in range(200):
            if observer.execute(
                "SELECT 1 FROM pg_stat_activity WHERE datname = current_database() AND %s = ANY(pg_blocking_pids(pid))",
                (blocker_pid,),
            ).fetchone():
                return
            await asyncio.sleep(0.05)
    raise AssertionError("bulk spend update never blocked on the competing writer's row lock")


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
    with scratch_database("entity_spend_bulk") as url, psycopg.connect(url, autocommit=True) as connection:
        connection.execute(schema_sql)
        _seed_all_entity_tables(connection)
        yield url


@pytest_asyncio.fixture(loop_scope="function")
async def prisma_db(database: str) -> AsyncIterator[Prisma]:
    separator: Final = "&" if "?" in database else "?"
    client: Final = Prisma(datasource={"url": f"{database}{separator}connection_limit=1"})
    await client.connect()
    try:
        yield client
    finally:
        await client.disconnect()


@pytest.mark.asyncio(loop_scope="function")
async def test_bulk_entity_spend_updates_persist_all_tables_and_edge_cases(database: str, prisma_db: Prisma) -> None:
    """Every bulk SQL statement persists exact spend through Prisma, survives a zero-integer batch
    followed by a fractional batch on the same connection, handles missing rows and nullable
    membership spend, preserves existing end-user blocked flags, and leaves settings_updated_at alone."""
    writer: Final = DBSpendUpdateWriter()
    prisma_client: Final = SimpleNamespace(db=prisma_db)
    proxy_logging: Final = MagicMock(call_details={})

    # All-$0 integer batch first, exercising Prisma raw-parameter type caching on the same connection.
    await writer._commit_spend_updates_to_db(
        prisma_client=prisma_client,
        n_retry_times=0,
        proxy_logging_obj=proxy_logging,
        db_spend_update_transactions=_empty_transactions(
            org_list_transactions={"org-1": 0},
            org_member_list_transactions={"organization_id::org-2::user_id::u-2": 0},
            team_list_transactions={"t-1": 0},
            user_list_transactions={"u-1": 0},
            end_user_list_transactions={"eu-existing": 0},
            key_list_transactions={"tok-1": 0},
        ),
    )

    before_utc: Final = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=1)
    await writer._commit_spend_updates_to_db(
        prisma_client=prisma_client,
        n_retry_times=0,
        proxy_logging_obj=proxy_logging,
        db_spend_update_transactions=_empty_transactions(
            org_list_transactions={"org-2": 0.5, "org-1": 0.25, "org-missing": 9.0},
            org_member_list_transactions={
                "organization_id::org-1::user_id::u-1": 0.4,
                "organization_id::org-1::user_id::u%2D1": 0.1,
                "organization_id::org-2::user_id::u-2": 1.5,
                "organization_id::org-x::user_id::u-x": 9.0,
            },
            team_list_transactions={"t-1": 0.25, "t-2": 0.0, "t-missing": 1.0},
            user_list_transactions={"u-2": 0.75, "u-1": 0.25},
            end_user_list_transactions={"eu-new": 0.5, "eu-existing": 1.25},
            key_list_transactions={"tok-2": 0.0, "tok-1": 0.75, "tok-missing": 99.0},
            project_list_transactions={"p-1": 0.5},
            tag_list_transactions={"tag-1": 0.5},
            model_access_group_list_transactions={"mag-1": 0.5},
            agent_list_transactions={"ag-1": 0.5},
            app_group_list_transactions={"agp-1": 0.5},
            app_group_customer_org_list_transactions={"agp-1:corg-1": 0.5},
            app_list_transactions={"app-1": 0.5},
            app_customer_org_list_transactions={"app-1:corg-1": 0.5},
            app_customer_member_list_transactions={"app-1:cmem:local": 0.5},
            customer_org_list_transactions={"corg-1": 0.5},
            customer_team_list_transactions={"cteam-1": 0.5},
            customer_member_list_transactions={"cmem:local": 0.5},
        ),
    )
    after_utc: Final = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(seconds=1)

    with psycopg.connect(database) as conn:
        assert conn.execute(
            'SELECT organization_id, spend, updated_at > %s FROM "LiteLLM_OrganizationTable" ORDER BY organization_id',
            (_SENTINEL_TS,),
        ).fetchall() == [("org-1", 1.25, True), ("org-2", 2.5, True)]
        assert conn.execute(
            "SELECT organization_id, user_id, spend, updated_at > %s "
            'FROM "LiteLLM_OrganizationMembership" ORDER BY organization_id',
            (_SENTINEL_TS,),
        ).fetchall() == [("org-1", "u-1", pytest.approx(0.5), True), ("org-2", "u-2", 6.5, True)]
        assert conn.execute(
            'SELECT team_id, spend, updated_at > %s FROM "LiteLLM_TeamTable" ORDER BY team_id',
            (_SENTINEL_TS,),
        ).fetchall() == [("t-1", 1.25, True), ("t-2", 2.0, True)]
        assert conn.execute(
            'SELECT user_id, spend, updated_at > %s FROM "LiteLLM_UserTable" ORDER BY user_id',
            (_SENTINEL_TS,),
        ).fetchall() == [("u-1", 1.25, True), ("u-2", 2.75, True)]
        assert conn.execute(
            'SELECT user_id, spend, blocked FROM "LiteLLM_EndUserTable" ORDER BY user_id'
        ).fetchall() == [("eu-existing", 4.25, True), ("eu-new", 0.5, False)]

        tok_rows: Final = conn.execute(
            "SELECT token, spend, total_spend, last_active, updated_at > %s, settings_updated_at "
            'FROM "LiteLLM_VerificationToken" ORDER BY token',
            (_SENTINEL_TS,),
        ).fetchall()
        assert len(tok_rows) == 2
        assert tok_rows[0][:3] == ("tok-1", 1.75, 10.75)
        assert tok_rows[0][4:] == (True, _SENTINEL_TS)
        assert tok_rows[1][:3] == ("tok-2", 2.0, 20.0)
        assert tok_rows[1][4:] == (True, None)
        for row in tok_rows:
            last_active = row[3]
            assert isinstance(last_active, datetime)
            assert before_utc <= last_active <= after_utc

        for table in (
            "LiteLLM_ProjectTable",
            "LiteLLM_TagTable",
            "LiteLLM_ModelAccessGroupBudgetTable",
            "LiteLLM_AgentsTable",
            "LiteLLM_AppGroupTable",
            "LiteLLM_AppTable",
            "LiteLLM_CustomerOrganizationTable",
            "LiteLLM_CustomerTeamTable",
            "LiteLLM_CustomerMemberTable",
        ):
            assert conn.execute(f'SELECT spend, updated_at > %s FROM "{table}"', (_SENTINEL_TS,)).fetchone() == (
                1.5,
                True,
            )

        for table in (
            "LiteLLM_AppGroupCustomerOrgTable",
            "LiteLLM_AppCustomerOrgTable",
            "LiteLLM_AppCustomerMemberTable",
        ):
            assert conn.execute(f'SELECT spend FROM "{table}"').fetchone() == (1.5,)


@pytest.mark.asyncio(loop_scope="function")
async def test_bulk_entity_spend_update_preserves_concurrent_increment_after_lock_wait(
    database: str, prisma_db: Prisma
) -> None:
    """Under READ COMMITTED, when a bulk update waits on a row locked by another writer, it must
    apply its delta on top of the committed balance rather than overwriting it."""
    writer: Final = DBSpendUpdateWriter()
    prisma_client: Final = SimpleNamespace(db=prisma_db)
    proxy_logging: Final = MagicMock(call_details={})

    with psycopg.connect(database) as competitor:
        competitor.execute(
            'UPDATE "LiteLLM_VerificationToken" SET spend = spend + 1.25, total_spend = total_spend + 1.25 '
            "WHERE token = 'tok-1'"
        )
        bulk_task: Final = asyncio.create_task(
            writer._commit_spend_updates_to_db(
                prisma_client=prisma_client,
                n_retry_times=0,
                proxy_logging_obj=proxy_logging,
                db_spend_update_transactions=_empty_transactions(key_list_transactions={"tok-1": 2.5}),
            )
        )
        await _wait_for_blocked_by(database, competitor.info.backend_pid)
        competitor.commit()

    await asyncio.wait_for(bulk_task, timeout=20)

    with psycopg.connect(database) as conn:
        row: Final = conn.execute(
            "SELECT spend, total_spend FROM \"LiteLLM_VerificationToken\" WHERE token = 'tok-1'"
        ).fetchone()
        assert row is not None
        assert math.isclose(float(row[0]), 4.75, abs_tol=1e-9)
        assert math.isclose(float(row[1]), 13.75, abs_tol=1e-9)


@pytest.mark.asyncio(loop_scope="function")
async def test_competing_multi_row_batches_finish_without_deadlocks_and_sum_exactly(
    database: str,
) -> None:
    """Concurrent multi-row batches touching overlapping keys, end-users, and org memberships in
    shuffled orders acquire locks in deterministic COLLATE \"C\" order with zero deadlocks."""
    row_count: Final = 20
    worker_count: Final = 6
    rounds_per_worker: Final = 8
    batch_size: Final = 12

    with psycopg.connect(database, autocommit=True) as conn:
        for idx in range(row_count):
            conn.execute(
                'INSERT INTO "LiteLLM_VerificationToken" (token, spend, total_spend) VALUES (%s, 0.0, 0.0)',
                (f"c-key-{idx:02d}",),
            )
            conn.execute(
                'INSERT INTO "LiteLLM_UserTable" (user_id, spend) VALUES (%s, 0.0)',
                (f"c-user-{idx:02d}",),
            )
            conn.execute(
                'INSERT INTO "LiteLLM_OrganizationMembership" (organization_id, user_id, spend) '
                "VALUES ('org-1', %s, 0.0)",
                (f"c-user-{idx:02d}",),
            )

    clients: Final = tuple(Prisma(datasource={"url": database}) for _ in range(worker_count))
    for client in clients:
        await client.connect()
    try:

        async def run_worker(worker_id: int) -> None:
            rng: Final = random.Random(worker_id * 101 + 7)
            writer: Final = DBSpendUpdateWriter()
            prisma_client: Final = SimpleNamespace(db=clients[worker_id])
            proxy_logging: Final = MagicMock(call_details={})
            for _ in range(rounds_per_worker):
                indices = rng.sample(range(row_count), batch_size)
                await writer._commit_spend_updates_to_db(
                    prisma_client=prisma_client,
                    n_retry_times=0,
                    proxy_logging_obj=proxy_logging,
                    db_spend_update_transactions=_empty_transactions(
                        key_list_transactions={f"c-key-{i:02d}": 0.1 for i in indices},
                        end_user_list_transactions={f"c-eu-{i:02d}": 0.2 for i in indices},
                        org_member_list_transactions={
                            f"organization_id::org-1::user_id::c-user-{i:02d}": 0.3 for i in indices
                        },
                    ),
                )

        await asyncio.gather(*(run_worker(worker_id) for worker_id in range(worker_count)))
    finally:
        for client in clients:
            await client.disconnect()

    total_increments: Final = worker_count * rounds_per_worker * batch_size
    with psycopg.connect(database) as conn:
        key_spend, key_total = conn.execute(
            "SELECT SUM(spend), SUM(total_spend) FROM \"LiteLLM_VerificationToken\" WHERE token LIKE 'c-key-%'"
        ).fetchone() or (0.0, 0.0)
        eu_spend = (
            conn.execute("SELECT SUM(spend) FROM \"LiteLLM_EndUserTable\" WHERE user_id LIKE 'c-eu-%'").fetchone()
            or (0.0,)
        )[0]
        om_spend = (
            conn.execute(
                "SELECT SUM(spend) FROM \"LiteLLM_OrganizationMembership\" WHERE user_id LIKE 'c-user-%'"
            ).fetchone()
            or (0.0,)
        )[0]

    assert math.isclose(float(key_spend), total_increments * 0.1, rel_tol=1e-9, abs_tol=1e-6)
    assert math.isclose(float(key_total), total_increments * 0.1, rel_tol=1e-9, abs_tol=1e-6)
    assert math.isclose(float(eu_spend), total_increments * 0.2, rel_tol=1e-9, abs_tol=1e-6)
    assert math.isclose(float(om_spend), total_increments * 0.3, rel_tol=1e-9, abs_tol=1e-6)


@pytest.mark.asyncio(loop_scope="function")
async def test_apply_accounting_entities_persists_inside_outer_transaction(database: str, prisma_db: Prisma) -> None:
    """The accounting worker path shares one outer Prisma transaction across all entity updates."""
    writer: Final = DBSpendUpdateWriter()
    prisma_client: Final = SimpleNamespace(db=prisma_db)
    proxy_logging: Final = MagicMock(call_details={})

    async with prisma_db.tx() as outer_tx:
        await writer.apply_accounting_entities(
            prisma_client,
            proxy_logging,
            outer_tx,
            _empty_transactions(
                org_list_transactions={"org-1": 0.5},
                team_list_transactions={"t-1": 0.5},
                user_list_transactions={"u-1": 0.5},
                end_user_list_transactions={"eu-outer": 0.5},
                key_list_transactions={"tok-1": 0.5},
            ),
        )

    with psycopg.connect(database) as conn:
        assert conn.execute(
            "SELECT (SELECT spend FROM \"LiteLLM_OrganizationTable\" WHERE organization_id = 'org-1'), "
            "(SELECT spend FROM \"LiteLLM_TeamTable\" WHERE team_id = 't-1'), "
            "(SELECT spend FROM \"LiteLLM_UserTable\" WHERE user_id = 'u-1'), "
            "(SELECT spend FROM \"LiteLLM_EndUserTable\" WHERE user_id = 'eu-outer'), "
            "(SELECT spend FROM \"LiteLLM_VerificationToken\" WHERE token = 'tok-1'), "
            "(SELECT total_spend FROM \"LiteLLM_VerificationToken\" WHERE token = 'tok-1')"
        ).fetchone() == (1.5, 1.5, 1.5, 0.5, 1.5, 10.5)
