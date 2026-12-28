import asyncio
import json
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Final

import pytest
from fastapi import HTTPException
from psycopg import sql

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
from tests.integration._support.database import private_schema, read_rows, write_rows
from tests.integration._support.database_relay import held_statement_relay, plaintext_database_url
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
async def test_credential_reload_uses_the_latest_writer_row_while_ordinary_reads_still_use_the_replica(
    writer: str, replica: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
    from litellm.proxy.proxy_server import ProxyConfig
    from litellm.repositories.credentials_repository import CredentialsRepository

    name: Final = uuid.uuid4().hex
    monkeypatch.setattr(litellm, "credential_list", [])
    for url, display in ((writer, "current"), (replica, "previous")):
        write_rows(
            """INSERT INTO "LiteLLM_CredentialsTable"
               (credential_id,credential_name,display_name,credential_values,created_by,updated_by)
               VALUES (%s,%s,%s,'{}','owner','owner')""",
            (name, name, display),
            database_url=url,
        )
    async with connected_proxy_database(writer, replica) as client:
        config: Final = ProxyConfig()
        stored: Final = CredentialsRepository()
        previous: Final = await stored.find_by_name(name)
        assert previous is not None and previous.display_name == "previous"
        await config.get_credentials(client)
        current: Final = CredentialAccessor.find_credential(name)
        assert current is not None and current.display_name == "current"
        write_rows('DELETE FROM "LiteLLM_CredentialsTable" WHERE credential_name = %s', (name,), database_url=writer)
        await config.get_credentials(client)
        assert CredentialAccessor.find_credential(name) is None
        stale: Final = await stored.find_by_name(name)
        assert stale is not None and stale.display_name == "previous"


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
                assert await clients.insert(name, "{}")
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
                competing: Final = await asyncio.wait_for(ConfigRowsRepository(client).insert(key, "2"), 5)
                assert competing and competing.param_value == 2

        with pytest.raises(transactions.QueryFailure) as expired:
            await hold_until_released()
        assert expired.value.transaction_expired
        current: Final = await ConfigRowsRepository(client).record_by_param_name(key)
        assert current and current.param_value == 2


@pytest.mark.asyncio
async def test_a_duplicate_and_a_missing_parent_remain_distinct_after_rollback() -> None:
    key: Final = uuid.uuid4().hex
    with private_schema("LiteLLM_Config", "LiteLLM_MCPServerOAuthClient") as (observer, schema, url):
        configs: Final = sql.Identifier(schema, "LiteLLM_Config")
        clients: Final = sql.Identifier(schema, "LiteLLM_MCPServerOAuthClient")
        observer.execute(
            sql.SQL(
                "ALTER TABLE {} ADD CONSTRAINT client_parent FOREIGN KEY (server_id) REFERENCES {} (param_name)"
            ).format(clients, configs)
        )
        async with connected_proxy_database(url) as client:
            with pytest.raises(transactions.ForeignKeyViolation) as missing:
                await McpServerOauthClientRowsRepository(client).insert(key, "{}")
            assert (missing.value.sqlstate, missing.value.constraint) == ("23503", "client_parent")
            await ConfigRowsRepository(client).insert(key, "1")

            async def write_twice() -> None:
                async with transactions.transaction(client) as tx:
                    await McpServerOauthClientRowsRepository(tx).insert(key, "{}")
                    await ConfigRowsRepository(tx).insert(key, "2")

            with pytest.raises(transactions.UniqueViolation) as duplicate:
                await write_twice()
            assert (duplicate.value.sqlstate, duplicate.value.constraint) == ("23505", "LiteLLM_Config_pkey")
            for error in (missing.value, duplicate.value):
                assert isinstance(error, transactions.QueryFailure)
                assert not error.unavailable and not error.requeue_safe
            assert observer.execute(sql.SQL("SELECT param_value FROM {}").format(configs)).fetchall() == [(1,)]
            assert observer.execute(sql.SQL("SELECT server_id FROM {}").format(clients)).fetchall() == []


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
                await McpServerOauthClientRowsRepository(tx).insert(key, "false")

        with pytest.raises(transactions.QueryFailure) as failure:
            await violate_constraint()
        assert failure.value.sqlstate == "23514"
        assert not isinstance(failure.value, (transactions.UniqueViolation, transactions.ForeignKeyViolation))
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
        replacement: Final = await asyncio.wait_for(ConfigRowsRepository(client).insert(key, "true"), 3)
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


@pytest.mark.asyncio
async def test_assigning_a_role_retires_an_invitation_and_rejects_conflicting_changes(
    writer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.models.role import RoleAssignment, StoredRole
    from litellm.proxy import proxy_server
    from litellm.proxy._types import InvitationNew, UserAPIKeyAuth
    from litellm.proxy.management_helpers.user_invitation import create_invitation_for_user
    from litellm.repositories.role_repository import AssignOutcome, RoleRepository, RoleWriteRefusal

    inviter, invitee, missing = (uuid.uuid4().hex for _ in range(3))
    write_rows('INSERT INTO "LiteLLM_UserTable" (user_id) VALUES (%s), (%s)', (inviter, invitee), database_url=writer)
    async with connected_proxy_database(writer) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        request: Final = InvitationNew(user_id=invitee)
        maker: Final = UserAPIKeyAuth(user_id=inviter)
        with pytest.raises(HTTPException) as missing_inviter:
            await create_invitation_for_user(request, UserAPIKeyAuth(user_id=missing))
        with pytest.raises(HTTPException) as missing_invitee:
            await create_invitation_for_user(InvitationNew(user_id=missing), maker)
        assert missing_inviter.value.status_code == missing_invitee.value.status_code == 400
        assert missing in missing_inviter.value.detail["error"]
        assert "User id does not exist" in missing_invitee.value.detail["error"]
        invitation: Final = await create_invitation_for_user(request, maker)
        assert invitation.id == (await create_invitation_for_user(request, maker, reuses_newest=True)).id
        roles: Final = RoleRepository(client)
        name: Final = uuid.uuid4().hex
        role: Final = await roles.create(name, "First", ["guardrail.read"], inviter)
        assert isinstance(role, StoredRole)
        assert await roles.create(name, "Other", [], inviter) is RoleWriteRefusal.NAME_TAKEN
        updated: Final = await roles.update(role.role_id, role.version, name, "Second", ["guardrail.test"], inviter)
        assert isinstance(updated, StoredRole)
        assert updated.version > role.version
        assert (
            await roles.update(role.role_id, role.version, name, "Stale", [], inviter) is RoleWriteRefusal.STALE_VERSION
        )
        assert await roles.assign(missing, role.role_id, inviter, ()) is AssignOutcome.USER_NOT_FOUND
        assignment: Final = await roles.assign(invitee, role.role_id, inviter, ())
        assert isinstance(assignment, RoleAssignment)
        assert await roles.assign(invitee, role.role_id, inviter, ()) is AssignOutcome.ALREADY_ASSIGNED
        assert await roles.assignments(invitee) == (assignment,)
        held: Final = await roles.held_roles((invitee, missing), timedelta(seconds=2))
        assert held[missing] == ()
        assert held[invitee][0].permissions == updated.permissions
        assert await roles.delete(role.role_id) is RoleWriteRefusal.IN_USE
        assert await roles.unassign(invitee, role.role_id) == assignment
        assert await roles.delete(role.role_id) == updated
        assert await roles.assign(invitee, role.role_id, inviter, ()) is AssignOutcome.ROLE_NOT_FOUND
    assert read_rows(
        'SELECT is_accepted AND expires_at < CURRENT_TIMESTAMP AS expired FROM "LiteLLM_InvitationLink" WHERE id = %s',
        (invitation.id,),
        database_url=writer,
    ) == [{"expired": True}]


@pytest.mark.asyncio
async def test_guardrail_overview_and_detail_keep_run_counts_before_latency_and_usage_migrations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.guardrails.usage_endpoints import guardrails_usage_detail, guardrails_usage_overview
    from litellm.proxy.guardrails.usage_tracking import PendingRollups, process_spend_logs_guardrail_usage

    with migrated_database() as url:
        write_rows(
            'ALTER TABLE "LiteLLM_DailyGuardrailMetrics" DROP COLUMN total_latency_ms, DROP COLUMN latency_count',
            (),
            database_url=url,
        )
        write_rows('DROP TABLE "LiteLLM_DailyGuardrailUsageUnits"', (), database_url=url)
        write_rows(
            """INSERT INTO "LiteLLM_GuardrailsTable" (guardrail_id, guardrail_name, litellm_params, updated_at)
               VALUES ('word-filter', 'words', '{}', NOW())""",
            (),
            database_url=url,
        )
        write_rows(
            """INSERT INTO "LiteLLM_DailyGuardrailMetrics"
               (guardrail_id, date, requests_evaluated, passed_count, blocked_count, updated_at)
               VALUES ('words', '2026-04-24', 4, 3, 1, NOW()), ('other', '2026-04-24', 9, 9, 0, NOW()),
                      ('words', '2026-04-25', 5, 5, 0, NOW())""",
            (),
            database_url=url,
        )
        async with connected_proxy_database(url) as client:
            monkeypatch.setattr(proxy_server, "prisma_client", client)
            admin: Final = UserAPIKeyAuth(user_role="proxy_admin")
            date: Final = "2026-04-24"
            await process_spend_logs_guardrail_usage(
                client,
                [
                    {
                        "request_id": uuid.uuid4().hex,
                        "startTime": date + "T11:00:00Z",
                        "metadata": {"guardrail_information": [{"guardrail_name": "words", "duration": 0.1}]},
                    }
                ],
                pending=PendingRollups(),
            )
            overview: Final = await guardrails_usage_overview(date, date, admin)
            detail: Final = await guardrails_usage_detail("word-filter", date, date, admin)
            assert [(r.requestsEvaluated, r.avgLatency) for r in overview.rows if r.id == "word-filter"] == [(5, None)]
            assert (detail.requestsEvaluated, detail.avgLatency, detail.usage_units) == (5, None, {})


@pytest.mark.asyncio
async def test_one_poller_can_take_an_expired_lease_one_microsecond_after_its_deadline(writer: str) -> None:
    from litellm.repositories.rows import (
        BackgroundInteractionSettlementRowsRepository,
        BackgroundResponseCreatorRowsRepository,
    )

    owner: Final = uuid.uuid4().hex
    deadline: Final = datetime(2025, 2, 3, 4, 5, 6, 120000, tzinfo=timezone.utc)
    expired: Final = deadline + timedelta(microseconds=1)
    renewal: Final = deadline + timedelta(minutes=1)
    async with connected_proxy_database(writer) as client:
        creators: Final = BackgroundResponseCreatorRowsRepository(client)
        await creators.register_creator(owner, "https://example.invalid", "{}", deadline)
        creator: Final = await creators.response_creator(owner)
        assert creator is not None
        start: Final = creator.created_at - timedelta(seconds=1)
        assert owner not in {r.response_id for r in await creators.unleased_creators(start, deadline)}
        assert await creators.take_lease(owner, deadline, renewal) == 0
        assert owner in {r.response_id for r in await creators.unleased_creators(start, expired)}
        assert await creators.take_lease(owner, expired, renewal) == 1
        assert await creators.take_lease(owner, expired, renewal) == 0
        assert owner not in {r.response_id for r in await creators.unleased_creators(start, expired)}

        settlements: Final = BackgroundInteractionSettlementRowsRepository(client)
        await settlements.register_interaction(owner, "test", "{}", deadline)
        assert await settlements.claim_interaction(owner, "first", deadline, None) == 1
        assert await settlements.claim_interaction(owner, "second", renewal, deadline) == 0
        assert await settlements.claim_interaction(owner, "second", renewal, expired) == 1
        assert await settlements.claim_interaction(owner, "third", renewal, expired) == 0


@pytest.mark.asyncio
async def test_a_failed_window_advance_rolls_back_linked_spend_but_replaying_a_paid_page_preserves_new_spend(
    writer: str,
) -> None:
    from litellm.repositories.unit_of_work import budget_cascade_unit_of_work, enduser_spend_reset_unit_of_work

    budget: Final = uuid.uuid4().hex
    team: Final = uuid.uuid4().hex
    user: Final = uuid.uuid4().hex
    closed: Final = f"{budget}:1"
    next_reset: Final = datetime.now(timezone.utc) + timedelta(days=1)
    write_rows(
        'INSERT INTO "LiteLLM_BudgetTable" (budget_id,created_by,updated_by,budget_reset_count) '
        "VALUES (%s, %s, %s, 2147483647)",
        (budget, user, user),
        database_url=writer,
    )
    write_rows(
        'INSERT INTO "LiteLLM_TeamMembership" (user_id,team_id,budget_id,spend,total_spend) VALUES (%s,%s,%s,15,3)',
        (user, team, budget),
        database_url=writer,
    )
    write_rows(
        'INSERT INTO "LiteLLM_EndUserTable" (user_id,budget_id,spend) VALUES (%s,%s,15)',
        (user, budget),
        database_url=writer,
    )
    membership: Final = 'SELECT spend,total_spend FROM "LiteLLM_TeamMembership" WHERE user_id=%s AND team_id=%s'
    async with connected_proxy_database(writer) as client:

        async def reset() -> None:
            async with enduser_spend_reset_unit_of_work(client) as page:
                page.queue_page((user,), 10, closed)
            async with budget_cascade_unit_of_work(client, (budget,)) as batch:
                batch.team_memberships.queue_resets((budget,), {budget: 10})
                batch.budgets.queue_window_advance(budget, next_reset)
                batch.budgets.queue_window_advance(uuid.uuid4().hex, next_reset)

        with pytest.raises(transactions.QueryFailure) as failure:
            await reset()
        assert failure.value.sqlstate == "22003"
        assert read_rows(membership, (user, team), database_url=writer) == [{"spend": 15, "total_spend": 3}]
        write_rows('UPDATE "LiteLLM_EndUserTable" SET spend=spend+11 WHERE user_id=%s', (user,), database_url=writer)
        write_rows(
            'UPDATE "LiteLLM_BudgetTable" SET budget_reset_count=0 WHERE budget_id=%s', (budget,), database_url=writer
        )
        await reset()
    assert read_rows(membership, (user, team), database_url=writer) == [{"spend": 5, "total_spend": 15}]
    assert read_rows(
        'SELECT budget_reset_count FROM "LiteLLM_BudgetTable" WHERE budget_id=%s', (budget,), database_url=writer
    ) == [{"budget_reset_count": 1}]
    assert read_rows(
        'SELECT spend,spend_reset_window FROM "LiteLLM_EndUserTable" WHERE user_id=%s', (user,), database_url=writer
    ) == [{"spend": 16, "spend_reset_window": closed}]


@pytest.mark.asyncio
async def test_customer_spend_uses_the_active_override_clock_and_skips_already_closed_pages(writer: str) -> None:
    from litellm.repositories.rows import CustomerTeamRowsRepository
    from litellm.repositories.unit_of_work import customer_spend_reset_unit_of_work

    template: Final = uuid.uuid4().hex
    override: Final = uuid.uuid4().hex
    parent: Final = uuid.uuid4().hex
    for budget in (template, override):
        write_rows(
            'INSERT INTO "LiteLLM_BudgetTable" (budget_id,created_by,updated_by,budget_duration,max_budget) '
            "VALUES (%s,%s,%s,'1d',10)",
            (budget, parent, parent),
            database_url=writer,
        )
    write_rows(
        'INSERT INTO "LiteLLM_CustomerOrganizationTable" (customer_org_id,created_by,updated_by) VALUES (%s,%s,%s)',
        (parent, parent, parent),
        database_url=writer,
    )
    for identity, expires in (("active", "2030-02-02"), ("expired", "2030-01-01")):
        write_rows(
            'INSERT INTO "LiteLLM_CustomerTeamTable" (customer_team_id,parent_org_id,created_by,updated_by,budget_id,budget_override_id,budget_override_expires_at,spend) VALUES (%s,%s,%s,%s,%s,%s,%s::timestamp,17)',
            (identity + parent, parent, parent, parent, template, override, expires),
            database_url=writer,
        )
    now: Final = datetime(2030, 1, 1, tzinfo=timezone.utc)
    async with connected_proxy_database(writer) as client:
        teams: Final = CustomerTeamRowsRepository(client)
        due: Final = await teams.customer_reset_page((template,), now, "", 10)
        assert [r.customer_team_id for r in due] == ["expired" + parent]
        assert due[0].budget is not None and due[0].budget.max_budget == 10
        own: Final = await teams.customer_reset_page((override,), now, "", 10)
        assert [r.customer_team_id for r in own] == ["active" + parent]
        assert not await teams.customer_reset_page((override,), now, own[0].customer_team_id, 10)
        for _ in range(2):
            async with customer_spend_reset_unit_of_work(client, "litellm_customerteamtable") as page:
                page.queue_page((own[0].customer_team_id,), 10, override)
    assert read_rows(
        'SELECT spend FROM "LiteLLM_CustomerTeamTable" WHERE parent_org_id=%s ORDER BY customer_team_id',
        (parent,),
        database_url=writer,
    ) == [{"spend": 7}, {"spend": 17}]


@pytest.mark.asyncio
async def test_tracking_a_background_response_rejects_duplicates_on_either_identifier(writer: str) -> None:
    from litellm_enterprise.proxy.hooks.managed_files import PROXY_LiteLLMManagedFiles

    from litellm.caching.caching import DualCache
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import InternalUsageCache
    from litellm.repositories.rows import ManagedObjectRowsRepository
    from litellm.responses.utils import ResponsesAPIRequestUtils
    from litellm.types.llms.openai import ResponsesAPIResponse

    first, second, third = (
        ResponsesAPIRequestUtils._build_responses_api_response_id("openai", uuid.uuid4().hex, uuid.uuid4().hex)
        for _ in range(3)
    )
    owner: Final = UserAPIKeyAuth(user_id=uuid.uuid4().hex)
    async with connected_proxy_database(writer) as client:
        hook: Final = PROXY_LiteLLMManagedFiles(InternalUsageCache(DualCache()), client)
        objects: Final = ManagedObjectRowsRepository(client)

        async def track(identity: str) -> bool:
            response: Final = ResponsesAPIResponse(id=identity, created_at=1, output=[], status="queued")
            return await hook.track_untracked_background_response(identity, response, owner, ["original"])

        assert await track(first)
        assert not await track(first)
        original: Final = await objects.first_record_by_unified_object_id(first)
        assert original is not None
        assert await objects.update_rows_model_object_id_by_id(original.id, second) == 1
        assert not await track(first)
        assert not await track(second)
        assert await track(third)
        saved: Final = await objects.first_record_by_unified_object_id(first)
        assert saved is not None and saved.model_object_id == second
        assert saved.request_tags == ["original"] and saved.created_by == owner.user_id
        assert await objects.first_record_by_unified_object_id(second) is None


@pytest.mark.asyncio
async def test_managed_file_visibility_checks_ownership_and_model_on_both_sides_of_a_cursor(writer: str) -> None:
    from litellm.repositories.rows import ManagedFileRowsRepository

    owner, team, other = (uuid.uuid4().hex for _ in range(3))
    async with connected_proxy_database(writer) as client:
        files: Final = ManagedFileRowsRepository(client)

        async def store(suffix: str, creator: str, team_id: str | None, model: str, storage: str | None = None) -> str:
            identifier: Final = owner + suffix
            changes: Final = {"model_mappings": {model: suffix}, "flat_model_file_ids": [identifier]}
            result: Final = await files.store_file(
                {
                    "unified_file_id": identifier,
                    "created_by": creator,
                    "team_id": team_id,
                    "storage_backend": storage,
                    **changes,
                },
                changes,
            )
            return result.unified_file_id

        first: Final = await store("1", owner, None, "allowed")
        await store("2", owner, None, "unavailable")
        stored: Final = await store("3", other, team, "unavailable", "storage")
        forbidden: Final = await store("4", other, None, "allowed")
        last: Final = await store("5", other, team, "allowed")
        await store("1", other, None, "allowed")
        write_rows(
            'UPDATE "LiteLLM_ManagedFileTable" SET created_at=statement_timestamp() WHERE starts_with(unified_file_id,%s)',
            (owner,),
            database_url=writer,
        )
        assert await files.file_cursor(False, owner, team, forbidden) is None
        assert await files.visible_file_page(False, None, None, None, None, False, 20) == []
        assert [
            row.unified_file_id
            for row in await files.visible_file_page(False, owner, team, ["allowed"], None, False, 2)
        ] == [last, stored]
        assert [
            row.unified_file_id
            for row in await files.visible_file_page(False, owner, team, ["allowed"], stored, False, 2)
        ] == [first]
        assert [
            row.unified_file_id
            for row in await files.visible_file_page(False, owner, team, ["allowed"], stored, True, 2)
        ] == [last]
        assert [
            row.unified_file_id for row in await files.owned_provider_files(False, owner, None, [first, forbidden])
        ] == [first]


@pytest.mark.asyncio
async def test_batch_polling_respects_the_window_and_never_finalizes_a_lost_claim(writer: str) -> None:
    from litellm.repositories.rows import ManagedObjectRowsRepository

    prefix: Final = uuid.uuid4().hex
    async with connected_proxy_database(writer) as client:
        jobs: Final = ManagedObjectRowsRepository(client)
        first: Final = await jobs.store_object(
            {
                "file_purpose": "batch",
                "unified_object_id": prefix,
                "model_object_id": uuid.uuid4().hex,
                "status": "running",
                "file_object": {},
            },
            {},
        )
        assert [
            row.id for row in await jobs.polling_batches(["cancelled"], prefix, first.created_at, None, None, None, 2)
        ] == [first.id]
        assert not await jobs.polling_batches([], prefix, first.created_at, first.created_at, None, None, 2)
        assert not await jobs.polling_batches([], prefix, first.created_at, None, first.created_at, first.id, 2)
        assert await jobs.legacy_retire_batch(first.id, first.updated_at - timedelta(seconds=1)) == 0
        assert await jobs.expire_unfinished_batch(first.id, ["running"]) == 0
        assert await jobs.finalize_unbilled_batch(first.id, "completed", json.dumps({"finished": True})) == 1
        assert await jobs.finalize_unbilled_batch(first.id, "cancelled", "{}") == 0
        assert not await jobs.polling_batches([], prefix, first.created_at, None, None, None, 2)
        current: Final = await jobs.first_record_by_unified_object_id(prefix)
        assert current is not None and current.status == "completed" and current.file_object == {"finished": True}


@pytest.mark.asyncio
async def test_skill_file_content_round_trips_binary_data_across_owner_scopes(writer: str) -> None:
    from litellm.llms.litellm_proxy.skills.handler import _prisma_skill_to_litellm
    from litellm.repositories.rows import SkillsRowsRepository

    owner: Final = uuid.uuid4().hex
    payload: Final = bytes(range(256))
    async with connected_proxy_database(writer) as client:
        skills: Final = SkillsRowsRepository(client)
        saved: Final = await skills.create_skill(
            {"skill_id": uuid.uuid4().hex, "source": "custom", "created_by": owner, "metadata": {"content": "binary"}},
            payload,
        )
        assert _prisma_skill_to_litellm(saved).file_content == payload
        assert not await skills.skills_by_creators([], 0, 10)
        (listed,) = await skills.skills_by_creators([owner], 0, 10)
        assert listed.skill_id == saved.skill_id and _prisma_skill_to_litellm(listed).file_content == payload


@pytest.mark.asyncio
async def test_attempt_totals_only_count_the_requested_jobs(writer: str) -> None:
    from litellm.repositories.rows import ShadowEvalAttemptRowsRepository

    job: Final = uuid.uuid4().hex
    async with connected_proxy_database(writer) as client:
        attempts: Final = ShadowEvalAttemptRowsRepository(client)
        identities: Final = {
            (
                await attempts.record_attempt(
                    {
                        "job_id": identity,
                        "request_id": uuid.uuid4().hex,
                        "outcome": "tie",
                        "judge_cost": price,
                        "shadow_classifier_cost": price * 2,
                    }
                )
            ).id
            for identity, price in ((job, 1), (job, 2), (uuid.uuid4().hex, 9))
        }
        assert len(identities) == 3
        (summary,) = await attempts.attempts_by_job([job])
        assert summary == {
            "job_id": job,
            "_count": {"_all": 2},
            "_sum": {"judge_cost": 3, "shadow_classifier_cost": 6, "shadow_cost": 0},
        }


@pytest.mark.asyncio
async def test_a_batch_without_the_processed_column_uses_the_original_timestamp_guard() -> None:
    from litellm.repositories.rows import ManagedObjectRowsRepository

    prefix: Final = uuid.uuid4().hex
    with migrated_database() as legacy:
        write_rows(
            'ALTER TABLE "LiteLLM_ManagedObjectTable" RENAME COLUMN batch_processed TO unused_flag',
            (),
            database_url=legacy,
        )
        write_rows(
            'INSERT INTO "LiteLLM_ManagedObjectTable" '
            "(id, model_object_id, unified_object_id, file_object, status, file_purpose, created_at, updated_at) "
            "VALUES (%s, %s, %s, '{}', 'running', 'batch', now() AT TIME ZONE 'UTC', "
            "(now() AT TIME ZONE 'UTC') - interval '1 day')",
            (uuid.uuid4().hex, uuid.uuid4().hex, prefix),
            database_url=legacy,
        )
        async with connected_proxy_database(legacy) as client:
            jobs: Final = ManagedObjectRowsRepository(client)
            with pytest.raises(transactions.QueryFailure) as missing:
                await jobs.first_record_by_file_purpose_and_batch_processed("batch", False)
            assert missing.value.sqlstate == "42703"
            through: Final = datetime.now(timezone.utc) + timedelta(hours=1)
            (job,) = await jobs.legacy_polling_batches(["completed"], prefix, through, None, None, None, 5)
            assert not job.batch_processed
            assert await jobs.legacy_finalize_unbilled_batch(job.id, job.updated_at, "completed", "{}") == 1
            assert await jobs.legacy_retire_batch(job.id, job.updated_at) == 0
            assert not await jobs.legacy_polling_batches(["completed"], prefix, through, None, None, None, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize(("literal", "neighbor"), [("_", "X"), ("%", "other"), ("\\", "")])
async def test_expiring_a_receipt_keeps_other_config_names_and_newer_rows(
    writer: str, literal: str, neighbor: str
) -> None:
    from litellm.repositories.config_repository import ConfigRepository

    group: Final = uuid.uuid4().hex
    prefix: Final = f"{group}{literal}email:"
    unrelated: Final = f"{group}{neighbor}email:other"
    stamp: Final = datetime(2025, 2, 3, 4, 5, 6, 120000)
    write_rows(
        'INSERT INTO "LiteLLM_Config" (param_name, last_run_at) VALUES (%s,%s),(%s,%s),(%s,%s),(%s,NULL)',
        (
            prefix + "old",
            stamp.isoformat(),
            prefix + "recent",
            (stamp + timedelta(milliseconds=1)).isoformat(),
            unrelated,
            stamp.isoformat(),
            prefix + "undated",
        ),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        repo: Final = ConfigRepository(client, use_writer=True)
        assert await repo.delete_params_older_than(prefix, stamp) == 0
        assert await repo.delete_params_older_than(prefix, stamp + timedelta(microseconds=1)) == 1
        assert await repo.delete_params_older_than(prefix, stamp + timedelta(milliseconds=1)) == 0
    remaining: Final = read_rows(
        'SELECT param_name FROM "LiteLLM_Config" WHERE starts_with(param_name, %s)', (group,), database_url=writer
    )
    assert {row["param_name"] for row in remaining} == {unrelated, prefix + "recent", prefix + "undated"}


@pytest.mark.asyncio
async def test_only_one_alert_claim_advances_a_revision_and_concurrent_edits_keep_both_changes(writer: str) -> None:
    from litellm.repositories.config_repository import ConfigRepository

    receipt: Final = uuid.uuid4().hex
    counter: Final = uuid.uuid4().hex

    def increment(current: object) -> tuple[int, int]:
        value: Final = current if isinstance(current, int) else 0
        return value + 1, value + 1

    async with connected_proxy_database(writer) as client:
        repo: Final = ConfigRepository(client, use_writer=True)
        assert not await repo.set_param_if_revision(receipt, {"revision": 9}, 8)
        first: Final = await asyncio.gather(
            *(repo.set_param_if_revision(receipt, {"revision": 1}, 0) for _ in range(2))
        )
        assert sum(first) == 1
        claims: Final = await asyncio.gather(
            *(repo.set_param_if_revision(receipt, {"revision": 2, "sender": index}, 1) for index in range(2))
        )
        assert sum(claims) == 1
        saved: Final = await repo.get_param(receipt)
        assert saved is not None and saved.param_value == {"revision": 2, "sender": claims.index(True)}
        assert sorted(await asyncio.gather(*(repo.edit_param(counter, increment) for _ in range(3)))) == [1, 2, 3]
        assert await repo.edit_param(counter, lambda current: (None, current)) == 3
        assert await repo.delete_params_older_than(receipt, datetime.now(timezone.utc) - timedelta(days=1)) == 0
        assert await repo.delete_params_older_than(receipt, datetime.now(timezone.utc) + timedelta(days=1)) == 1
        assert await repo.get_param(receipt) is None
        assert await repo.get_param(counter) is not None


@pytest.mark.asyncio
async def test_competing_lens_model_keys_keep_the_original_budget_and_reject_a_reused_alias(writer: str) -> None:
    from litellm.integrations.lens.proxy.model_gateway import _persist_model_key
    from litellm.proxy.management_endpoints.key_management_endpoints import KeyPersistenceError

    budget, token, alias = (uuid.uuid4().hex for _ in range(3))
    write_rows(
        'INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by) VALUES (%s, %s, %s)',
        (budget, "creator", "editor"),
        database_url=writer,
    )
    data: Final = {"token": token, "key_alias": alias, "budget_id": budget}
    async with connected_proxy_database(writer) as client:
        results: Final = await asyncio.gather(
            *(_persist_model_key(client, data) for _ in range(2)), return_exceptions=True
        )
        rejected: Final = tuple(item for item in results if isinstance(item, KeyPersistenceError))
        assert len(rejected) == 1 and rejected[0].status_code == 409
        (saved,) = (item for item in results if not isinstance(item, BaseException))
        assert saved.token == token
        assert saved.litellm_budget_table is not None and saved.litellm_budget_table.budget_id == budget
        with pytest.raises(KeyPersistenceError) as conflict:
            await _persist_model_key(client, {**data, "token": uuid.uuid4().hex})
        assert conflict.value.status_code == 409


@pytest.mark.asyncio
async def test_onboarding_claim_rejects_stale_expiry_and_a_failed_password_change_releases_the_link(
    writer: str,
) -> None:
    from litellm.repositories.rows import InvitationLinkRowsRepository, UserRowsRepository

    user: Final = uuid.uuid4().hex
    when: Final = datetime.now(timezone.utc)
    write_rows(
        'INSERT INTO "LiteLLM_UserTable" (user_id, password_reset_required) VALUES (%s, true)',
        (user,),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        links: Final = InvitationLinkRowsRepository(client)
        invitation: Final = await links.insert_invitation(
            {
                "user_id": user,
                "created_by": user,
                "updated_by": user,
                "created_at": when,
                "updated_at": when,
                "expires_at": when + timedelta(hours=1),
            }
        )
        assert not await links.claim_onboarding_link(
            invitation.id, invitation.expires_at - timedelta(milliseconds=1), when, user
        )

        async def interrupted_claim() -> None:
            async with transactions.transaction(client) as tx:
                assert await InvitationLinkRowsRepository(tx).claim_onboarding_link(
                    invitation.id, invitation.expires_at, when, user
                )
                assert await UserRowsRepository(tx).set_onboarding_password(user, uuid.uuid4().hex)
                raise HTTPException(401)

        with pytest.raises(HTTPException):
            await interrupted_claim()
        original: Final = await UserRowsRepository(client).record_by_user_id(user, use_writer=True)
        assert original is not None and original.password is None and original.password_reset_required
        attempts: Final = await asyncio.gather(
            *(links.claim_onboarding_link(invitation.id, invitation.expires_at, when, user) for _ in range(2))
        )
        assert sorted(attempts) == [0, 1]
        claimed: Final = await links.complete_onboarding(invitation.id, when, user)
        assert claimed is not None and claimed.is_accepted and claimed.accepted_at is not None
        assert await links.release_onboarding_claim(invitation.id, when, user)
        assert not await links.release_onboarding_claim(invitation.id, when, user)
        released: Final = await links.record_by_id(invitation.id, use_writer=True)
        assert released is not None and not released.is_accepted and released.accepted_at is None


@pytest.mark.asyncio
async def test_competing_subscription_creates_keep_the_winning_fee_and_distinguish_a_cleared_label(writer: str) -> None:
    from litellm.repositories.subscription_account_repository import (
        DuplicateSubscriptionAccount,
        SetLabel,
        SubscriptionAccountFeeChanges,
        SubscriptionAccountFeeFields,
        SubscriptionAccountRepository,
    )

    account, editor = uuid.uuid4().hex, uuid.uuid4().hex
    async with connected_proxy_database(writer) as client:
        accounts: Final = SubscriptionAccountRepository(client)
        results: Final = await asyncio.gather(
            *(
                accounts.create_account(
                    "provider", account, SubscriptionAccountFeeFields(fee, "USD", "2025-02-01", "first"), editor
                )
                for fee in (10.0, 20.0)
            )
        )
        assert results.count(DuplicateSubscriptionAccount("provider", account)) == 1
        (winner,) = (r for r in results if not isinstance(r, DuplicateSubscriptionAccount))
        saved: Final = await accounts.find_by_id(winner.subscription_account_id)
        assert saved is not None and saved.monthly_fee == winner.monthly_fee
        changed: Final = await accounts.update_fee(
            winner.subscription_account_id, SubscriptionAccountFeeChanges(monthly_fee=0), editor
        )
        assert changed is not None and changed.monthly_fee == 0 and changed.label == "first"
        cleared: Final = await accounts.update_fee(
            winner.subscription_account_id, SubscriptionAccountFeeChanges(label=SetLabel(None)), editor
        )
        assert cleared is not None and cleared.monthly_fee == 0 and cleared.label is None
        assert await accounts.delete_account(winner.subscription_account_id) == cleared
        assert await accounts.delete_account(winner.subscription_account_id) is None
        assert (
            await accounts.update_fee(
                winner.subscription_account_id, SubscriptionAccountFeeChanges(monthly_fee=3), editor
            )
            is None
        )


@pytest.mark.asyncio
async def test_deleting_a_team_archives_the_members_that_were_actually_deleted_once(writer: str) -> None:
    from litellm.repositories.team_repository import TeamRepository

    team, member, editor = (uuid.uuid4().hex for _ in range(3))
    write_rows(
        'INSERT INTO "LiteLLM_TeamTable" (team_id, members) VALUES (%s, ARRAY[]::text[])', (team,), database_url=writer
    )
    async with connected_proxy_database(writer) as client:
        teams: Final = TeamRepository(client, use_writer=True)
        added: Final = await teams.add_member(team, member)
        assert added is not None and added.members == [member]
        write_rows(
            """ALTER TABLE "LiteLLM_DeletedTeamTable" ADD CONSTRAINT reject_archive
               CHECK (deleted_by <> 'reject') NOT VALID""",
            (),
            database_url=writer,
        )
        try:
            with pytest.raises(transactions.QueryFailure) as failed:
                await teams.delete_team(team, deleted_by="reject")
            assert failed.value.sqlstate == "23514"
            assert await teams.find_by_id(team) == added
        finally:
            write_rows('ALTER TABLE "LiteLLM_DeletedTeamTable" DROP CONSTRAINT reject_archive', (), database_url=writer)
        removed: Final = await asyncio.gather(*(teams.delete_team(team, deleted_by=editor) for _ in range(2)))
        assert removed.count(None) == 1
        assert await teams.add_member(team, member) is None
        assert await teams.find_by_id(team) is None
    assert read_rows(
        'SELECT members, deleted_by FROM "LiteLLM_DeletedTeamTable" WHERE team_id=%s', (team,), database_url=writer
    ) == [{"members": [member], "deleted_by": editor}]


@pytest.mark.asyncio
async def test_deployment_edits_preserve_encrypted_params_and_model_metadata(
    writer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.repositories.model_repository import ModelRepository

    monkeypatch.setenv("LITELLM_SALT_KEY", uuid.uuid4().hex)
    alias, editor, value = (uuid.uuid4().hex for _ in range(3))
    async with connected_proxy_database(writer) as client:
        models: Final = ModelRepository(client)
        params: Final = {"api_base": value, "timeout": 4}
        created: Final = await models.create_model(alias, params, editor, model_info={"access_groups": ["first"]})
        assert created.litellm_params == params
        updated: Final = await models.update_model(created.model_id, editor, blocked=True)
        assert updated is not None and updated.blocked and updated.litellm_params == params
        assert updated.model_info == created.model_info
        assert value not in json.dumps(
            read_rows(
                'SELECT litellm_params FROM "LiteLLM_ProxyModelTable" WHERE model_id=%s',
                (created.model_id,),
                database_url=writer,
            )
        )
        assert await models.find_by_id(created.model_id) == updated
        assert await models.delete_model(created.model_id) == updated
        assert await models.update_model(created.model_id, editor, blocked=False) is None


@pytest.mark.asyncio
async def test_file_replacements_and_batch_state_changes_reject_stale_snapshots(writer: str) -> None:
    from litellm.repositories.rows import ManagedFileRowsRepository, ManagedObjectRowsRepository

    file_id, batch_id = uuid.uuid4().hex, uuid.uuid4().hex
    async with connected_proxy_database(writer) as client:
        files: Final = ManagedFileRowsRepository(client)
        original: Final = {"bytes": 1, "name": "first"}
        await files.store_file({"unified_file_id": file_id, "model_mappings": {}, "file_object": original}, {})
        winners: Final = await asyncio.gather(
            *(
                files.replace_contents_if_unchanged(
                    file_id, json.dumps(original, sort_keys=True), json.dumps({"bytes": size})
                )
                for size in (2, 3)
            )
        )
        assert sorted(winners) == [0, 1]
        stored: Final = await files.first_record_by_unified_file_id(file_id, use_writer=True)
        assert stored is not None and stored.file_object == {"bytes": 2 + winners.index(1)}
        batches: Final = ManagedObjectRowsRepository(client)
        first: Final = await batches.store_object(
            {
                "file_purpose": "batch",
                "unified_object_id": batch_id,
                "model_object_id": uuid.uuid4().hex,
                "file_object": {},
                "status": "running",
            },
            {},
        )
        assert not await batches.advance_batch_if_unchanged(batch_id, "running", first.updated_at, "{}", "failed", None)
        assert await batches.advance_batch_if_unchanged(
            batch_id, "running", first.updated_at + timedelta(seconds=1), '{"done":true}', "completed", file_id
        )
        assert not await batches.advance_batch_if_unchanged(batch_id, "running", None, "{}", "failed", None)
        final: Final = await batches.first_record_by_unified_object_id(batch_id, use_writer=True)
        assert (
            final is not None
            and final.status == "completed"
            and final.updated_by == file_id
            and final.file_object == {"done": True}
        )


@pytest.mark.asyncio
async def test_only_one_sso_claim_takes_the_last_seat_and_existing_users_can_sign_in() -> None:
    from litellm.repositories.user_repository import UserRepository, free_sso_user_creation

    with migrated_database() as isolated:
        async with connected_proxy_database(isolated) as client:
            users: Final = UserRepository(client, use_writer=True)
            for flag in (None, True, "false", False):
                await users.upsert_user({"user_id": uuid.uuid4().hex, "metadata": {"scim_active": flag}})
            active: Final = uuid.uuid4().hex
            await users.upsert_user({"user_id": active, "user_alias": "first"})
            assert await users.count_billable_users() == 4

            async def admit(identity: str) -> str | None:
                with free_sso_user_creation(identity):
                    row: Final = await users.upsert_user({"user_id": identity, "user_alias": "replacement"})
                    return row.user_id if row else None

            attempts: Final = await asyncio.gather(*(admit(uuid.uuid4().hex) for _ in range(4)))
            assert attempts.count(None) == 3
            assert await admit(active) == active
            unchanged: Final = await users.find_by_id(active)
            assert unchanged is not None and unchanged.user_alias == "first"
            assert await users.count_billable_users() == 5


@pytest.mark.asyncio
async def test_adding_an_inactive_user_during_sign_in_does_not_free_a_seat() -> None:
    from litellm.repositories.user_repository import UserRepository, free_sso_user_creation

    with migrated_database() as isolated:
        write_rows(
            'INSERT INTO "LiteLLM_UserTable" (user_id) SELECT id::text FROM generate_series(1, 5) AS id',
            (),
            database_url=isolated,
        )
        with held_statement_relay(plaintext_database_url(isolated), b"scim_active", armed=False) as (relay, url):
            async with connected_proxy_database(url) as client:
                users: Final = UserRepository(client, use_writer=True)
                identity: Final = uuid.uuid4().hex

                async def admit() -> bool:
                    with free_sso_user_creation(identity):
                        return await users.upsert_user({"user_id": identity}) is not None

                relay.arm()
                claim: Final = asyncio.create_task(admit())
                try:
                    assert await asyncio.to_thread(relay.held.wait, 10)
                    write_rows(
                        'INSERT INTO "LiteLLM_UserTable" (user_id, metadata) VALUES (%s, %s::jsonb)',
                        (uuid.uuid4().hex, json.dumps({"scim_active": False})),
                        database_url=isolated,
                    )
                finally:
                    relay.release()
                    admitted: Final = await claim
                assert not admitted
                assert await users.find_by_id(identity) is None
                assert await users.count_billable_users() == 5


@pytest.mark.asyncio
async def test_user_conflicts_keep_the_id_and_sso_messages_distinct_and_do_not_mutate_the_winner(writer: str) -> None:
    from litellm.repositories.user_repository import UserRepository

    owner, external, other = (uuid.uuid4().hex for _ in range(3))
    async with connected_proxy_database(writer) as client:
        request: Final = {"user_id": owner, "sso_user_id": external, "user_email": owner + "_A@example.invalid"}
        await client.insert_data(request, "user", allow_existing_user=False)
        await client.insert_data({"user_id": owner, "user_email": "different@example.invalid"}, "user")
        with pytest.raises(HTTPException) as repeated:
            await client.insert_data(request, "user", allow_existing_user=False)
        with pytest.raises(HTTPException) as conflict:
            await client.insert_data({**request, "user_id": other}, "user", allow_existing_user=False)
        assert repeated.value.status_code == conflict.value.status_code == 409
        assert repeated.value.detail == {"error": f"User with id {owner} already exists"}
        assert conflict.value.detail == {"error": "User with this sso_user_id already exists"}
        users: Final = UserRepository(client, use_writer=True)
        assert await users.find_by_id(other) is None
        (found,) = await users.find_by_emails([request["user_email"].lower()])
        assert found.user_id == owner
        assert await users.find_by_id(external, "sso_user_id") == found
        assert not await users.find_by_emails([owner + "%a@example.invalid"])


@pytest.mark.asyncio
async def test_a_response_branch_excludes_siblings_and_other_owners_even_when_named_in_the_path(
    writer: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.responses.litellm_completion_transformation.session_handler import (
        PREVIOUS_RESPONSE_IDS_METADATA_KEY,
        ResponsesSessionHandler,
    )

    session, owner, other, root, branch, sibling, foreign = (uuid.uuid4().hex for _ in range(7))
    for position, (request, actor, history) in enumerate(
        ((root, owner, []), (sibling, owner, []), (foreign, other, []), (branch, owner, [root, foreign]))
    ):
        write_rows(
            """INSERT INTO "LiteLLM_SpendLogs" (request_id, session_id, "user", metadata, call_type,"startTime","endTime")
            VALUES (%s,%s,%s,%s::jsonb,'responses', now(), now() + %s::int*interval '1 second')""",
            (request, session, actor, json.dumps({PREVIOUS_RESPONSE_IDS_METADATA_KEY: history}), str(position)),
            database_url=writer,
        )
    async with connected_proxy_database(writer) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        turns: Final = await ResponsesSessionHandler.get_all_spend_logs_for_previous_response_id(branch)
        assert [turn["request_id"] for turn in turns] == [root, branch]
        write_rows(
            "UPDATE \"LiteLLM_SpendLogs\" SET metadata='{}'::jsonb WHERE request_id=%s", (branch,), database_url=writer
        )
        legacy: Final = await ResponsesSessionHandler.get_all_spend_logs_for_previous_response_id(branch)
        assert [turn["request_id"] for turn in legacy] == [root, sibling, branch]


@pytest.mark.asyncio
async def test_adaptive_router_sums_worker_deltas_and_keeps_only_the_latest_session_snapshot(writer: str) -> None:
    from litellm.router_strategy.adaptive_router.update_queue import AdaptiveRouterUpdateQueue

    router, session, model = (uuid.uuid4().hex for _ in range(3))
    async with connected_proxy_database(writer) as client:

        async def flush(weight: float) -> None:
            queue: Final = AdaptiveRouterUpdateQueue()
            await queue.add_state_delta(router, "request", model, weight, 0.5)
            await queue.add_state_delta(router, "request", model, weight, 0.25)
            await queue.flush_state_to_db(client)

        await asyncio.gather(flush(1), flush(2))
        sessions: Final = AdaptiveRouterUpdateQueue()
        for count in (3, 1):
            await sessions.add_session_state(
                session, router, model, {"classified_type": "request", "failure_count": count}
            )
            await sessions.flush_session_to_db(client)
    assert read_rows(
        'SELECT alpha, beta, total_samples FROM "LiteLLM_AdaptiveRouterState" WHERE router_name=%s',
        (router,),
        database_url=writer,
    ) == [{"alpha": 6.0, "beta": 1.5, "total_samples": 4}]
    assert read_rows(
        'SELECT failure_count FROM "LiteLLM_AdaptiveRouterSession" WHERE session_id=%s', (session,), database_url=writer
    ) == [{"failure_count": 1}]


@pytest.mark.asyncio
async def test_shared_managed_resources_combine_user_and_team_scope_without_widening_access(writer: str) -> None:
    from litellm.repositories.rows import ManagedVectorStoreRowsRepository

    owner, other, team = (uuid.uuid4().hex for _ in range(3))
    async with connected_proxy_database(writer) as client:
        stores: Final = ManagedVectorStoreRowsRepository(client)
        for identifier, creator, group in (("mine", owner, None), ("shared", other, team), ("hidden", other, None)):
            await stores.store_resource(
                {
                    "unified_resource_id": owner + identifier,
                    "model_mappings": {"deployment": identifier},
                    "created_by": creator,
                    "team_id": group,
                    "resource_object": {"name": identifier},
                }
            )
        visible: Final = await stores.visible_resources(False, owner, team, None, None, 20)
        assert {store.unified_resource_id for store in visible} == {owner + "mine", owner + "shared"}
        assert not await stores.visible_resources(False, None, None, None, None, 20)
        assert not await stores.visible_resources(
            False, owner, team, None, json.dumps({"unified_resource_id": owner + "hidden"}), 20
        )
        assert await stores.delete_by_unified_resource_id(owner + "shared")
        assert await stores.first_record_by_unified_resource_id(owner + "shared", use_writer=True) is None


@pytest.mark.asyncio
async def test_mcp_list_keeps_legacy_servers_and_separates_drafts(writer: str) -> None:
    from litellm.proxy.mcp_server.db import get_all_mcp_servers

    legacy, live, draft = (uuid.uuid4().hex for _ in range(3))
    for server, status in ((legacy, ""), (live, "active"), (draft, "draft")):
        write_rows(
            'INSERT INTO "LiteLLM_MCPServerTable" (server_id, approval_status, mcp_access_groups) '
            "VALUES (%s, NULLIF(%s, ''), '{}')",
            (server, status),
            database_url=writer,
        )
    async with connected_proxy_database(writer) as client:
        visible: Final = {row.server_id for row in await get_all_mcp_servers(client)}
        drafts: Final = {row.server_id for row in await get_all_mcp_servers(client, approval_status="draft")}
    assert visible & {legacy, live, draft} == {legacy, live}
    assert drafts & {legacy, live, draft} == {draft}


@pytest.mark.asyncio
async def test_mcp_simultaneous_alias_and_name_claims_have_one_winner(writer: str) -> None:
    from litellm.models.mcp_server import LiteLLM_MCPServerTable
    from litellm.proxy._types import NewMCPServerRequest
    from litellm.proxy.mcp_server.db import McpIdentifierConflict, create_mcp_server_if_identifier_free

    name: Final = f"server-{uuid.uuid4().hex}"
    async with connected_proxy_database(writer) as client:
        attempts: Final = await asyncio.gather(
            create_mcp_server_if_identifier_free(
                client, NewMCPServerRequest(server_name=name, url="https://first.example/mcp"), "first"
            ),
            create_mcp_server_if_identifier_free(
                client,
                NewMCPServerRequest(server_name=uuid.uuid4().hex, alias=name.upper(), url="https://second.example/mcp"),
                "second",
            ),
        )
    (winner,) = (result for result in attempts if isinstance(result, LiteLLM_MCPServerTable))
    (conflict,) = (result for result in attempts if isinstance(result, McpIdentifierConflict))
    assert conflict.server_id == winner.server_id
    assert read_rows(
        'SELECT server_id FROM "LiteLLM_MCPServerTable" WHERE lower(server_name) = %s OR lower(alias) = %s',
        (name, name),
        database_url=writer,
    ) == [{"server_id": winner.server_id}]


@pytest.mark.asyncio
async def test_shadow_slots_keep_type_and_direction_and_a_failed_batch_claims_nothing(writer: str) -> None:
    from litellm.repositories.rows import ShadowEvalJobRowsRepository

    target, free, group, leg = (uuid.uuid4().hex for _ in range(4))
    now: Final = datetime.now(timezone.utc)
    request: Final = {
        "group_id": group,
        "id": leg,
        "target_type": "key",
        "target_id": target,
        "direction": "forward",
        "router_name": "router",
        "router_names": ["router"],
        "models": [],
        "judge_model": "judge",
        "shadow_percentage": 0.3,
        "max_turns": 8,
        "skip_same_model": False,
        "created_at": now,
        "ends_at": now + timedelta(days=1),
    }
    async with connected_proxy_database(writer) as client:
        jobs: Final = ShadowEvalJobRowsRepository(client)
        assert await jobs.claim_legs([request]) == 1
        with pytest.raises(transactions.QueryFailure) as conflict:
            await jobs.claim_legs(
                [{**request, "id": uuid.uuid4().hex, "target_id": free}, {**request, "id": uuid.uuid4().hex}]
            )
        assert conflict.value.sqlstate == "23505"
        assert not await jobs.active_claims("forward", [free], [target], [target])
        other, reverse = uuid.uuid4().hex, uuid.uuid4().hex
        assert (
            await jobs.claim_legs(
                [
                    {**request, "target_type": "team", "id": other},
                    {**request, "direction": "reverse", "group_id": reverse, "id": uuid.uuid4().hex},
                ]
            )
            == 2
        )
        assert {row.id for row in await jobs.active_claims("forward", [target], [target], [])} == {leg, other}
        listed: Final = await jobs.jobs_by_target(1, "team", target)
        assert {row["id"] for row in listed} == {leg, other}
        assert await jobs.seed_funnel([leg, other]) == 2
        assert await jobs.seed_funnel([leg, other]) == 0
        assert (await jobs.funnel_totals([leg, other]))[0]["legs_with_rows"] == 2
        early: Final = now - timedelta(seconds=10)
        write_rows(
            'UPDATE "LiteLLM_ShadowEvalJob" SET stopped_at = %s WHERE id = %s',
            (early.replace(tzinfo=None), leg),
            database_url=writer,
        )
        assert await jobs.stop_job(group, "operator", now) == 2
        stopped: Final = {row.id: row.stopped_at for row in await jobs.records_by_group_id(group)}
        assert abs(stopped[leg] - early) < timedelta(milliseconds=1)
        assert abs(stopped[other] - now) < timedelta(milliseconds=1)
        assert await jobs.stop_job(group, "different-operator", now) == 0
        assert not await jobs.active_claims("forward", [target], [target], [])
        assert [row.group_id for row in await jobs.active_claims("reverse", [target], [], [])] == [reverse]


@pytest.mark.asyncio
async def test_shadow_sweep_releases_only_elapsed_or_exhausted_slots_and_reports_per_arm(writer: str) -> None:
    from litellm.repositories.rows import ShadowEvalAttemptRowsRepository, ShadowEvalJobRowsRepository

    group, expired, capped, spent, running = (uuid.uuid4().hex for _ in range(5))
    now: Final = datetime.now(timezone.utc)

    def entry(target: str, **limits: object) -> dict[str, object]:
        return {
            "id": target,
            "target_type": "key",
            "target_id": target,
            "direction": "forward",
            "group_id": group,
            "router_name": "router",
            "router_names": ["router"],
            "models": [],
            "judge_model": "judge",
            "shadow_percentage": 1.0,
            "max_turns": 3,
            "created_at": now - timedelta(days=1),
            "ends_at": now + timedelta(days=1),
            "skip_same_model": False,
            **limits,
        }

    async with connected_proxy_database(writer) as client:
        jobs: Final = ShadowEvalJobRowsRepository(client)
        attempts: Final = ShadowEvalAttemptRowsRepository(client)
        assert (
            await jobs.claim_legs(
                [
                    entry(expired, ends_at=now - timedelta(minutes=1)),
                    entry(capped, max_turns=1),
                    entry(spent, max_budget=1.5),
                    entry(running),
                ]
            )
            == 4
        )
        for target in (capped, spent, running):
            await attempts.record_attempt(
                {
                    "job_id": target,
                    "request_id": target,
                    "outcome": "shadow",
                    "judge_cost": 0.25,
                    "shadow_cost": 1.0,
                    "shadow_classifier_cost": 0.25,
                    "real_grade": 1,
                    "shadow_grade": 2,
                }
            )
        ids: Final = (expired, capped, spent, running)
        assert await jobs.release_expired_claims(ids, "team") == 0
        assert await jobs.release_expired_claims(ids, "key") == 3
        assert [job.id for job in await jobs.active_claims("forward", ids, [], [])] == [running]
        assert [row["spend"] for row in await attempts.attempt_counts(ids)] == [1.5] * 3
        assert (await attempts.attempt_totals(ids))[0]["judged_count"] == 3
        assert (await attempts.rubric_grade_counts(ids))[0]["turn_count"] == 3
        assert (await attempts.attempts_by_router(ids))[0]["grp"] == "router"
        assert {row["grp"] for row in await attempts.attempts_by_leg(ids)} == {capped, spent, running}
        assert (await attempts.attempts_by_model(ids))[0]["shadow_wins"] == 3
        assert (await attempts.attempts_by_tier(ids))[0]["shadow_wins"] == 3


@pytest.mark.asyncio
async def test_an_sso_subject_claim_cannot_replace_a_winner_or_clear_a_pending_password_reset(writer: str) -> None:
    from litellm.repositories.rows import UserRowsRepository

    user, first, second = (uuid.uuid4().hex for _ in range(3))
    address: Final = user + "A@example.invalid"
    checked: Final = datetime.now(timezone.utc)
    async with connected_proxy_database(writer) as client:
        users: Final = UserRowsRepository(client)
        await users.create_user_record({"user_id": user, "user_email": address})
        original: Final = await users.login_by_email(address.lower())
        assert original is not None and original.user_id == user
        await users.note_breach_check(user, {"password_reset_required": True, "last_breach_check_at": checked})
        await users.note_breach_check(user, {"last_breach_check_at": checked + timedelta(seconds=1)})
        claims: Final = await asyncio.gather(
            *(
                users.refresh_if_subject_matches(user, {"sso_user_id": subject, "user_alias": subject}, None)
                for subject in (first, second)
            )
        )
        assert sorted(claims) == [0, 1]
        winner: Final = (first, second)[claims.index(1)]
        assert await users.refresh_if_subject_matches(user, {"user_email": None}, winner) == 1
        saved: Final = await users.record_by_user_id(user)
        assert saved is not None and saved.user_email is None and saved.sso_user_id == saved.user_alias == winner
        assert saved.password_reset_required and saved.last_breach_check_at is not None
        replacement: Final = uuid.uuid4().hex
        updated: Final = await users.replace_password(
            user, {"password": replacement, "password_reset_required": False, "last_breach_check_at": None}
        )
        assert updated is not None and updated.password == replacement and updated.sso_user_id == winner
        assert updated.password_reset_required is False and updated.last_breach_check_at is None


@pytest.mark.asyncio
async def test_rotating_a_search_tool_checks_stored_json_and_preserves_a_simultaneous_edit(writer: str) -> None:
    from litellm.repositories.rows import SearchToolsRowsRepository

    now: Final = datetime.now(timezone.utc)
    original: Final = {"provider": "local", "limit": 2}
    replacement: Final = {"provider": "local", "limit": 3}
    async with connected_proxy_database(writer) as client:
        tools: Final = SearchToolsRowsRepository(client)
        row: Final = await tools.insert_record(uuid.uuid4().hex, json.dumps(original), None, now, now)
        assert (
            await tools.replace_stored_params(
                row.search_tool_id, json.dumps(original, sort_keys=True), json.dumps(replacement)
            )
            == 1
        )
        assert await tools.replace_stored_params(row.search_tool_id, json.dumps(original), "{}") == 0
        current: Final = await tools.record_by_search_tool_id(row.search_tool_id)
        assert current is not None and current.litellm_params == replacement


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True])
async def test_batch_accounting_owner_controls_retirement_and_preserves_the_file_snapshot(legacy: bool) -> None:
    import logging

    from litellm.proxy.openai_files_endpoints.common_utils import update_batch_in_database
    from litellm.types.utils import LiteLLMBatch

    batch_id: Final = uuid.uuid4().hex
    response: Final = LiteLLMBatch(
        id=batch_id,
        completion_window="24h",
        created_at=1234567890,
        endpoint="/v1/chat/completions",
        input_file_id="file-in",
        object="batch",
        status="completed",
        output_file_id="file-out",
    )
    with migrated_database() as url:
        if legacy:
            write_rows(
                'ALTER TABLE "LiteLLM_ManagedObjectTable" RENAME COLUMN batch_processed TO unused_flag',
                (),
                database_url=url,
            )
        write_rows(
            'INSERT INTO "LiteLLM_ManagedObjectTable" '
            "(id, model_object_id, unified_object_id, file_object, status, file_purpose, created_at, updated_at) "
            "VALUES (%s, %s, %s, '{}', 'running', 'batch', now(), now())",
            (uuid.uuid4().hex, uuid.uuid4().hex, batch_id),
            database_url=url,
        )
        async with connected_proxy_database(url) as client:
            for batch, poller, status in (
                (response.model_copy(update={"status": "failed"}), True, "running"),
                (response, True, "complete"),
                (response, False, "complete"),
            ):
                await update_batch_in_database(
                    batch_id=batch_id,
                    unified_batch_id=batch_id,
                    response=batch,
                    managed_files_obj=object(),
                    prisma_client=client,
                    verbose_proxy_logger=logging.getLogger(__name__),
                    poller_owns_accounting=poller,
                )
                (stored,) = read_rows(
                    """SELECT status, file_object->>'id' AS snapshot, to_jsonb(m)->'batch_processed' AS retired
                       FROM "LiteLLM_ManagedObjectTable" m WHERE unified_object_id = %s""",
                    (batch_id,),
                    database_url=url,
                )
                assert stored == {"status": status, "snapshot": batch_id, "retired": None if legacy else not poller}


@pytest.mark.asyncio
async def test_authenticated_team_join_only_creates_a_budget_with_its_membership(writer: str) -> None:
    from litellm.proxy.auth.host.steps.team_member_add import add_team_member
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    team, user, admin = (uuid.uuid4().hex for _ in range(3))
    write_rows(
        """INSERT INTO "LiteLLM_TeamTable" (team_id, members_with_roles, default_team_member_models)
           VALUES (%s, '[]', ARRAY['restricted'])""",
        (team,),
        database_url=writer,
    )
    cache: Final = UserApiKeyCache()
    logging: Final = ProxyLogging(user_api_key_cache=cache)
    async with connected_proxy_database(writer) as client:
        with pytest.raises(HTTPException) as missing:
            await add_team_member(client, cache, logging, admin, user, team)
        assert missing.value.status_code == 404
        assert (
            read_rows(
                'SELECT budget_id FROM "LiteLLM_BudgetTable" WHERE created_by = %s', (admin,), database_url=writer
            )
            == []
        )
        write_rows('INSERT INTO "LiteLLM_UserTable" (user_id) VALUES (%s)', (user,), database_url=writer)
        await add_team_member(client, cache, logging, admin, user, team)
        await add_team_member(client, cache, logging, admin, user, team)
    assert read_rows(
        """SELECT allowed_models, team_id, user_id FROM "LiteLLM_BudgetTable"
           LEFT JOIN "LiteLLM_TeamMembership" USING (budget_id) WHERE created_by = %s""",
        (admin,),
        database_url=writer,
    ) == [{"allowed_models": ["restricted"], "team_id": team, "user_id": user}]


@pytest.mark.asyncio
async def test_managed_file_delete_is_idempotent_and_keeps_neighboring_bytes(writer: str) -> None:
    from litellm.llms.base_llm.files.litellm_db_storage_backend import LiteLLMDbStorageBackend

    binary: Final = bytes(range(256)) * 4096 + b"\x00\xff\n"
    async with connected_proxy_database(writer) as client:
        backend: Final = LiteLLMDbStorageBackend(client)
        first: Final = await backend.upload_file(binary, "one.bin", "application/octet-stream")
        second: Final = await backend.upload_file(binary[::-1], "two.bin", "application/octet-stream")
        empty: Final = await backend.upload_file(b"", "empty.bin", "application/octet-stream")
        downloaded: Final = await backend.download_file(first)
        assert isinstance(downloaded, bytes)
        assert downloaded == binary
        assert await backend.download_file(empty) == b""
        await backend.delete_file(first)
        await backend.delete_file(first)
        with pytest.raises(ValueError, match="No stored file content"):
            await backend.download_file(first)
        assert await backend.download_file(second) == binary[::-1]
