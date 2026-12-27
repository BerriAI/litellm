import asyncio
import json
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.proxy.common_utils.periodic_reload_schedule import (
    claim_shared_run,
    clear_reload_interval,
    read_reload_schedule,
    write_reload_interval,
)
from litellm.proxy.mcp_server.db import (
    create_mcp_server_oauth_client_credentials_if_absent,
    get_mcp_server_oauth_client_credentials,
)
from litellm.proxy.mcp_server.toolset_db import get_mcp_toolset, get_mcp_toolset_by_name
from litellm.proxy.moyai_endpoints import _MOYAI_NONCE_CONFIG_PREFIX, _claim_connect_nonce
from litellm.proxy.proxy_server import TUNING_BASELINE_PARAM_NAME, ProxyStartupEvent
from litellm.repositories import transactions
from litellm.repositories.rows import ConfigRowsRepository, McpServerOauthClientRowsRepository
from litellm.repositories.strict_cache_refill import release_strict_cache_refill, require_strict_cache_refill
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.prisma_clients import connected_proxy_database


@pytest.fixture(scope="module")
def writer() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture(scope="module")
def replica() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.mark.asyncio
async def test_only_the_first_nonce_claim_succeeds_and_a_replay_cannot_extend_its_expiry(writer: str) -> None:
    nonce: Final = uuid.uuid4().hex
    async with connected_proxy_database(writer) as client:
        await _claim_connect_nonce(client, nonce, 47)
        with pytest.raises(HTTPException) as rejected:
            await _claim_connect_nonce(client, nonce, 49)
    assert (rejected.value.status_code, rejected.value.detail) == (400, "Invalid Moyai connect code")
    assert read_rows(
        'SELECT param_value FROM "LiteLLM_Config" WHERE param_name = %s',
        (_MOYAI_NONCE_CONFIG_PREFIX + nonce,),
        database_url=writer,
    ) == [{"param_value": {"exp": 47}}]


@pytest.mark.asyncio
async def test_a_competing_oauth_registration_leaves_the_winning_client_intact(writer: str) -> None:
    server: Final = uuid.uuid4().hex
    register: Final = create_mcp_server_oauth_client_credentials_if_absent
    async with connected_proxy_database(writer) as client:
        assert await register(client, server, {"dcr_issuer": "first"})
        assert not await register(client, server, {"dcr_issuer": "second"})
        assert await get_mcp_server_oauth_client_credentials(client, server, use_writer=True) == {"dcr_issuer": "first"}


@pytest.mark.asyncio
async def test_startup_adopts_the_winning_baseline_before_it_reaches_the_replica(writer: str, replica: str) -> None:
    winner: Final = {"deployment": uuid.uuid4().hex}
    write_rows(
        'INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES (%s, %s::jsonb)',
        (TUNING_BASELINE_PARAM_NAME, json.dumps(winner)),
        database_url=writer,
    )
    async with connected_proxy_database(writer, replica) as client:
        assert await ProxyStartupEvent._load_heuristic_v1_tuning_baselines(client, []) == winner


@pytest.mark.asyncio
async def test_strict_toolset_reads_use_the_writer_only_during_refill(writer: str, replica: str) -> None:
    key: Final = uuid.uuid4().hex
    for url, origin in ((writer, "current"), (replica, "stale")):
        write_rows(
            'INSERT INTO "LiteLLM_MCPToolsetTable" (toolset_id, toolset_name, description) VALUES (%s, %s, %s)',
            (key, key, origin),
            database_url=url,
        )
    async with connected_proxy_database(writer, replica) as client:
        for lookup in (get_mcp_toolset, get_mcp_toolset_by_name):
            before: Final = await lookup(client, key)
            token: Final = require_strict_cache_refill()
            try:
                during: Final = await lookup(client, key)
            finally:
                release_strict_cache_refill(token)
            after: Final = await lookup(client, key)
            assert before and during and after
            assert (before.description, during.description, after.description) == ("stale", "current", "stale")


@pytest.mark.asyncio
async def test_one_pod_claims_a_reload_and_stale_snapshots_cannot_overwrite_admin_changes(writer: str) -> None:
    key: Final = uuid.uuid4().hex
    now: Final = datetime(2026, 1, 1, 1, 2, 3, 456789, tzinfo=timezone.utc)
    async with connected_proxy_database(writer) as client:
        await write_reload_interval(client, key, 4)
        initial: Final = await read_reload_schedule(client, key)
        assert initial is not None
        claims: Final = await asyncio.gather(*(claim_shared_run(client, key, initial, now) for _ in range(5)))
        assert sum(claims) == 1
        claimed: Final = await read_reload_schedule(client, key)
        assert claimed and claimed.last_run_at == now.replace(microsecond=456000)
        await write_reload_interval(client, key, 7)
        assert not await claim_shared_run(client, key, claimed, now + timedelta(hours=8))
        changed: Final = await read_reload_schedule(client, key)
        assert changed and changed.interval_hours == 7 and changed.last_run_at == claimed.last_run_at
        await clear_reload_interval(client, key)
        assert not await claim_shared_run(client, key, changed, now + timedelta(hours=10))


@pytest.mark.asyncio
async def test_cross_repository_writes_roll_back_together_and_only_a_successful_exit_commits(writer: str) -> None:
    name: Final = uuid.uuid4().hex
    async with connected_proxy_database(writer) as client:
        async with transactions.transaction(client) as tx:
            await ConfigRowsRepository(tx).upsert_setting(name, "1")
            assert await ConfigRowsRepository(client).record_by_param_name(name) is None
        observer: Final = ConfigRowsRepository(client)
        committed: Final = await observer.record_by_param_name(name)
        assert committed and committed.param_value == 1
        legacy: Final = await client.db.litellm_config.find_unique(where={"param_name": name})
        assert legacy and legacy.param_value == committed.param_value

        async def abort_changes() -> None:
            async with transactions.transaction(client) as pending:
                await ConfigRowsRepository(pending).upsert_setting(name, "2")
                clients: Final = McpServerOauthClientRowsRepository(pending)
                assert await clients.insert_if_absent(name, "{}")
                assert await clients.record_by_server_id(name)
                raise RuntimeError("abort both changes")

        with pytest.raises(RuntimeError, match="abort both changes"):
            await abort_changes()
        assert await observer.record_by_param_name(name) == committed
        assert await McpServerOauthClientRowsRepository(client).record_by_server_id(name) is None
        with pytest.raises(transactions.QueryFailure):
            await ConfigRowsRepository(tx).record_by_param_name(name)


@pytest.mark.asyncio
async def test_read_only_snapshot_keeps_the_first_version_and_refuses_a_write(writer: str) -> None:
    key: Final = uuid.uuid4().hex
    async with connected_proxy_database(writer) as client:
        changes: Final = ConfigRowsRepository(client)
        original: Final = await changes.upsert_setting(key, "false")

        async def attempt_snapshot_write() -> None:
            async with transactions.transaction(client, mode="snapshot") as snapshot:
                reads: Final = ConfigRowsRepository(snapshot)
                assert await reads.record_by_param_name(key) == original
                await changes.upsert_setting(key, "true")
                assert await reads.record_by_param_name(key) == original
                await reads.delete_by_param_name(key)

        with pytest.raises(transactions.QueryFailure) as denied:
            await attempt_snapshot_write()
        assert denied.value.sqlstate == "25006"
        restored: Final = await changes.record_by_param_name(key)
        assert restored and restored.param_value is True


@pytest.mark.asyncio
async def test_an_expired_transaction_cannot_commit_even_when_no_query_is_in_flight(writer: str) -> None:
    key: Final = uuid.uuid4().hex
    async with connected_proxy_database(writer) as client:

        async def hold_until_released() -> None:
            async with transactions.transaction(client, timeout_ms=150) as tx:
                await ConfigRowsRepository(tx).upsert_setting(key, "1")
                competing: Final = await asyncio.wait_for(ConfigRowsRepository(client).insert_if_absent(key, "2"), 5)
                assert competing and competing.param_value == 2

        with pytest.raises(transactions.QueryFailure) as expired:
            await hold_until_released()
        assert expired.value.transaction_expired
        current: Final = await ConfigRowsRepository(client).record_by_param_name(key)
        assert current and current.param_value == 2


@pytest.mark.asyncio
async def test_a_late_constraint_error_keeps_the_original_sqlstate_and_rolls_back_earlier_writes(writer: str) -> None:
    key: Final = uuid.uuid4().hex
    write_rows(
        """ALTER TABLE "LiteLLM_MCPServerOAuthClient"
           ADD CONSTRAINT reject_invalid_client CHECK (credentials <> 'false'::jsonb)""",
        (),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:

        async def violate_constraint() -> None:
            async with transactions.transaction(client) as tx:
                await ConfigRowsRepository(tx).upsert_setting(key, "1")
                await McpServerOauthClientRowsRepository(tx).insert_if_absent(key, "false")

        with pytest.raises(transactions.QueryFailure) as failure:
            await violate_constraint()
        assert failure.value.sqlstate == "23514"
        assert await ConfigRowsRepository(client).record_by_param_name(key) is None
        assert await McpServerOauthClientRowsRepository(client).record_by_server_id(key) is None


@pytest.mark.asyncio
async def test_cancelling_the_owner_releases_its_uncommitted_key(writer: str) -> None:
    key: Final = uuid.uuid4().hex
    held: Final = asyncio.Event()
    async with connected_proxy_database(writer) as client:

        async def owner() -> None:
            async with transactions.transaction(client) as tx:
                await ConfigRowsRepository(tx).upsert_setting(key, "false")
                held.set()
                await asyncio.Event().wait()

        task: Final = asyncio.create_task(owner())
        try:
            await asyncio.wait_for(held.wait(), 5)
        finally:
            task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        replacement: Final = await asyncio.wait_for(ConfigRowsRepository(client).insert_if_absent(key, "true"), 3)
        assert replacement and replacement.param_value is True


@pytest.mark.asyncio
async def test_concurrent_subject_enrollment_keeps_the_first_binding_and_accepts_only_its_replays(
    writer: str, replica: str
) -> None:
    from litellm.proxy.agent_endpoints.identity_store import AgentIdentityStore
    from litellm.types.proxy.agent_identity import MicrosoftInteractiveSubject

    users: Final = (uuid.uuid4().hex, uuid.uuid4().hex)
    subject: Final = MicrosoftInteractiveSubject(issuer="issuer", tenant_id=uuid.uuid4().hex, oid=uuid.uuid4().hex)
    write_rows('INSERT INTO "LiteLLM_UserTable" (user_id) VALUES (%s), (%s)', users, database_url=writer)
    async with connected_proxy_database(writer, replica) as client:
        store: Final = AgentIdentityStore.from_client(client)
        results: Final = await asyncio.gather(*(store.enroll_interactive_human(subject, user) for user in users))
        assert sum(result is None for result in results) == 1
        winner: Final = users[results.index(None)]
        loser: Final = next(result for result in results if result is not None)
        assert loser.code == "identity_denied"
        assert await store.enroll_interactive_human(subject, winner) is None
    assert read_rows(
        'SELECT user_id, kind, verified_via FROM "LiteLLM_VerifiedSubject" '
        "WHERE issuer = %s AND tenant_id = %s AND oid = %s",
        (subject.issuer, subject.tenant_id, subject.oid),
        database_url=writer,
    ) == [{"user_id": winner, "kind": "human", "verified_via": "sso_interactive"}]


@pytest.mark.asyncio
async def test_backfill_skips_only_sentinels_inside_the_inclusive_deployment_window(writer: str) -> None:
    from datetime import date

    from litellm.proxy.spend_tracking.ptu_flat_cost_rollup import PTU_SENTINEL_API_KEY, _existing_sentinel_keys

    deployment: Final = uuid.uuid4().hex
    write_rows(
        'INSERT INTO "LiteLLM_DailyTeamSpend" (id, date, api_key, model, updated_at) '
        "SELECT gen_random_uuid()::text, day, %s, %s, now() FROM "
        "(VALUES ('2026-02-28'), ('2026-03-01'), ('2026-03-02'), ('2026-03-03')) days(day) "
        "UNION ALL SELECT gen_random_uuid()::text, '2026-03-01', %s, %s, now()",
        (PTU_SENTINEL_API_KEY, deployment, uuid.uuid4().hex, uuid.uuid4().hex),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        priced: Final = await _existing_sentinel_keys(client, start=date(2026, 3, 1), end=date(2026, 3, 2))
    assert priced == {(deployment, "2026-03-01"), (deployment, "2026-03-02")}


@pytest.mark.asyncio
async def test_org_search_never_widens_an_empty_or_excluded_membership(
    writer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import list_organization

    user, budget, allowed, excluded = (uuid.uuid4().hex for _ in range(4))
    write_rows('INSERT INTO "LiteLLM_UserTable" (user_id) VALUES (%s)', (user,), database_url=writer)
    write_rows(
        'INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by) VALUES (%s, %s, %s)',
        (budget, user, user),
        database_url=writer,
    )
    for org_id in (allowed, excluded):
        write_rows(
            'INSERT INTO "LiteLLM_OrganizationTable" '
            "(organization_id, organization_alias, budget_id, created_by, updated_by, models) "
            "VALUES (%s, %s, %s, %s, %s, ARRAY[]::text[])",
            (org_id, f"Workspace {org_id}", budget, user, user),
            database_url=writer,
        )
    caller: Final = UserAPIKeyAuth(user_id=user, user_role=LitellmUserRoles.INTERNAL_USER)
    async with connected_proxy_database(writer) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        assert await list_organization(None, None, caller) == []
        write_rows(
            'INSERT INTO "LiteLLM_OrganizationMembership" (user_id, organization_id) VALUES (%s, %s)',
            (user, allowed),
            database_url=writer,
        )
        assert await list_organization(excluded, None, caller) == []
        assert await list_organization(allowed, "outside", caller) == []
        visible: Final = await list_organization(None, "WORKSPACE", caller)
        assert [row.organization_id for row in visible] == [allowed]
        assert [member.user_id for member in visible[0].members] == [user]
        assert visible[0].litellm_budget_table.budget_id == budget
