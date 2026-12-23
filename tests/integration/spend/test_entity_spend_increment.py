"""One spend flush adds every row's cost to its key, user, team, organization, project, tag, agent, and access group."""

import asyncio
import json
import os
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Final, LiteralString

import psycopg
import pytest
from integration._support.database import read_rows, write_rows
from integration._support.prisma_clients import connected_proxy_prisma
from pydantic import JsonValue

from litellm.proxy._types import DBSpendUpdateTransactions
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.utils import PrismaClient, ProxyLogging

_STALE: Final = "2020-01-01 00:00:00"
_FLUSHERS: Final = 6
_ROUNDS: Final = 10
_CONTENDED_KEYS: Final = 200


@dataclass(frozen=True, slots=True)
class _Entity:
    bucket: str
    seed: LiteralString
    read: LiteralString
    remove: LiteralString


_ENTITIES: Final = (
    _Entity(
        "key_list_transactions",
        'INSERT INTO "LiteLLM_VerificationToken" (token, spend, total_spend, updated_at, settings_updated_at) '
        "VALUES (%s, 1, 5, %s, '2020-01-01 00:00:00')",
        'SELECT spend, updated_at::text FROM "LiteLLM_VerificationToken" WHERE token = %s',
        'DELETE FROM "LiteLLM_VerificationToken" WHERE token LIKE %s',
    ),
    _Entity(
        "user_list_transactions",
        'INSERT INTO "LiteLLM_UserTable" (user_id, spend, updated_at) VALUES (%s, 1, %s)',
        'SELECT spend, updated_at::text FROM "LiteLLM_UserTable" WHERE user_id = %s',
        'DELETE FROM "LiteLLM_UserTable" WHERE user_id LIKE %s',
    ),
    _Entity(
        "team_list_transactions",
        'INSERT INTO "LiteLLM_TeamTable" (team_id, spend, updated_at) VALUES (%s, 1, %s)',
        'SELECT spend, updated_at::text FROM "LiteLLM_TeamTable" WHERE team_id = %s',
        'DELETE FROM "LiteLLM_TeamTable" WHERE team_id LIKE %s',
    ),
    _Entity(
        "org_list_transactions",
        "WITH budget AS (INSERT INTO \"LiteLLM_BudgetTable\" (budget_id, created_by, updated_by, updated_at) "
        "VALUES (%s, 'test', 'test', %s) RETURNING budget_id, updated_at) "
        'INSERT INTO "LiteLLM_OrganizationTable" '
        "(organization_id, organization_alias, budget_id, created_by, updated_by, spend, updated_at) "
        "SELECT budget_id, budget_id, budget_id, 'test', 'test', 1, updated_at FROM budget",
        'SELECT spend, updated_at::text FROM "LiteLLM_OrganizationTable" WHERE organization_id = %s',
        'WITH gone AS (DELETE FROM "LiteLLM_OrganizationTable" WHERE organization_id LIKE %s RETURNING budget_id) '
        'DELETE FROM "LiteLLM_BudgetTable" WHERE budget_id IN (SELECT budget_id FROM gone)',
    ),
    _Entity(
        "project_list_transactions",
        'INSERT INTO "LiteLLM_ProjectTable" (project_id, created_by, updated_by, spend, updated_at) '
        "VALUES (%s, 'test', 'test', 1, %s)",
        'SELECT spend, updated_at::text FROM "LiteLLM_ProjectTable" WHERE project_id = %s',
        'DELETE FROM "LiteLLM_ProjectTable" WHERE project_id LIKE %s',
    ),
    _Entity(
        "tag_list_transactions",
        'INSERT INTO "LiteLLM_TagTable" (tag_name, spend, updated_at) VALUES (%s, 1, %s)',
        'SELECT spend, updated_at::text FROM "LiteLLM_TagTable" WHERE tag_name = %s',
        'DELETE FROM "LiteLLM_TagTable" WHERE tag_name LIKE %s',
    ),
    _Entity(
        "agent_list_transactions",
        'WITH seed(id, stamp) AS (VALUES (%s::text, %s::timestamp)) INSERT INTO "LiteLLM_AgentsTable" '
        "(agent_id, agent_name, agent_card_params, created_by, updated_by, spend, updated_at) "
        "SELECT id, id, '{}'::jsonb, 'test', 'test', 1, stamp FROM seed",
        'SELECT spend, updated_at::text FROM "LiteLLM_AgentsTable" WHERE agent_id = %s',
        'DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id LIKE %s',
    ),
    _Entity(
        "model_access_group_list_transactions",
        'INSERT INTO "LiteLLM_ModelAccessGroupBudgetTable" (access_group_name, spend, updated_at) VALUES (%s, 1, %s)',
        'SELECT spend, updated_at::text FROM "LiteLLM_ModelAccessGroupBudgetTable" WHERE access_group_name = %s',
        'DELETE FROM "LiteLLM_ModelAccessGroupBudgetTable" WHERE access_group_name LIKE %s',
    ),
)
_KEYS: Final = _ENTITIES[0]


@pytest.fixture
def prefix() -> Iterator[str]:
    value: Final = f"spend-increment-{uuid.uuid4().hex}"
    yield value
    write_rows('DELETE FROM "LiteLLM_TeamMembership" WHERE user_id LIKE %s', (f"{value}%",))
    for entity in _ENTITIES:
        write_rows(entity.remove, (f"{value}%",))


async def _flush(client: PrismaClient, bucket: str, costs: Mapping[str, float]) -> None:
    await DBSpendUpdateWriter()._commit_spend_updates_to_db(
        prisma_client=client,
        n_retry_times=0,
        proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        db_spend_update_transactions=DBSpendUpdateTransactions(
            **{**dict.fromkeys(DBSpendUpdateTransactions.__annotations__), bucket: dict(costs)}
        ),
    )


def _is_recent(stamp: JsonValue) -> bool:
    now: Final = datetime.now(timezone.utc).replace(tzinfo=None)
    return abs(datetime.fromisoformat(str(stamp)) - now) < timedelta(minutes=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("entity", _ENTITIES, ids=lambda entity: entity.bucket.removesuffix("_list_transactions"))
async def test_a_flush_adds_each_rows_own_cost_and_skips_rows_that_no_longer_exist(
    entity: _Entity, prefix: str
) -> None:
    charged, also_charged, idle, deleted = (f"{prefix}-{name}" for name in ("Charged", "also", "idle", "deleted"))
    for identity in (charged, also_charged, idle):
        write_rows(entity.seed, (identity, _STALE))

    async with connected_proxy_prisma() as client:
        await _flush(client, entity.bucket, {charged: 0.25, also_charged: 2, deleted: 9.0})

    for identity, spend in ((charged, 1.25), (also_charged, 3.0)):
        row = read_rows(entity.read, (identity,))[0]
        assert row["spend"] == pytest.approx(spend)
        assert _is_recent(row["updated_at"])
    assert read_rows(entity.read, (idle,)) == [{"spend": 1.0, "updated_at": _STALE}]
    assert read_rows(entity.read, (deleted,)) == []


@pytest.mark.asyncio
async def test_a_flush_adds_to_a_keys_lifetime_spend_and_marks_it_used_without_touching_its_settings_time(
    prefix: str,
) -> None:
    write_rows(_KEYS.seed, (prefix, _STALE))

    async with connected_proxy_prisma() as client:
        await _flush(client, _KEYS.bucket, {prefix: 0.25})

    row: Final = read_rows(
        "SELECT spend, total_spend, last_active::text, settings_updated_at::text "
        'FROM "LiteLLM_VerificationToken" WHERE token = %s',
        (prefix,),
    )[0]
    assert (row["spend"], row["total_spend"]) == (pytest.approx(1.25), pytest.approx(5.25))
    assert _is_recent(row["last_active"])
    assert row["settings_updated_at"] == _STALE


@pytest.mark.asyncio
async def test_pods_flushing_the_same_keys_in_different_orders_never_deadlock_or_lose_spend(prefix: str) -> None:
    tokens: Final = tuple(f"{prefix}-{'aB_-'[index % 4]}{index}" for index in range(_CONTENDED_KEYS))
    for token in tokens:
        write_rows(_KEYS.seed, (token, _STALE))

    async with connected_proxy_prisma() as client:

        async def pod(number: int) -> None:
            ordered: Final = tokens if number % 2 else tokens[::-1]
            for _ in range(_ROUNDS):
                await _flush(client, _KEYS.bucket, dict.fromkeys(ordered, 0.5))

        await asyncio.gather(*(pod(number) for number in range(_FLUSHERS)))

    spends: Final = read_rows(
        'SELECT DISTINCT spend FROM "LiteLLM_VerificationToken" WHERE token LIKE %s', (f"{prefix}%",)
    )
    assert spends == [{"spend": pytest.approx(1 + _FLUSHERS * _ROUNDS * 0.5)}]


@pytest.mark.asyncio
async def test_a_member_spend_flush_waits_for_every_teams_roster_change_and_never_recreates_a_removed_member(
    prefix: str,
) -> None:
    teams: Final = tuple(f"{prefix}-{index}" for index in range(3))
    member: Final = f"{prefix}-member"
    roster: Final = json.dumps([{"user_id": member, "role": "user"}])
    for team in teams:
        write_rows(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, members_with_roles) VALUES (%s, %s::jsonb)', (team, roster)
        )

    async with connected_proxy_prisma() as client:
        await _flush(client, "team_member_list_transactions", {f"team_id::{teams[0]}::user_id::{member}": 0.5})
        with psycopg.connect(os.environ["DATABASE_URL"]) as roster_change:
            roster_change.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (teams[-1],))
            flush: Final = asyncio.create_task(
                _flush(
                    client,
                    "team_member_list_transactions",
                    {f"team_id::{team}::user_id::{member}": 0.5 for team in teams},
                )
            )
            _ = await asyncio.wait((flush,), timeout=0.5)
            assert not flush.done()
            roster_change.execute(
                "UPDATE \"LiteLLM_TeamTable\" SET members_with_roles = '[]' WHERE team_id = %s", (teams[-1],)
            )
        await flush

    assert read_rows(
        'SELECT team_id, spend FROM "LiteLLM_TeamMembership" WHERE user_id = %s ORDER BY team_id', (member,)
    ) == [{"team_id": teams[0], "spend": 1.0}, {"team_id": teams[1], "spend": 0.5}]
