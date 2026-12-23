"""Unit tests for Option B bounded fleet fetch-state tracking and GET /agent_policies/fleet."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_policies import endpoints, fleet


def _make_fake_prisma(
    *,
    policies: list[SimpleNamespace] | None = None,
    fetch_states: list[SimpleNamespace] | None = None,
    tokens: list[SimpleNamespace] | None = None,
    teams: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    policy_table = SimpleNamespace(find_many=AsyncMock(return_value=policies or []))
    fetch_table = SimpleNamespace(
        find_many=AsyncMock(return_value=fetch_states or []),
        upsert=AsyncMock(return_value=SimpleNamespace()),
    )
    token_table = SimpleNamespace(find_many=AsyncMock(return_value=tokens or []))
    team_table = SimpleNamespace(find_many=AsyncMock(return_value=teams or []))
    db = SimpleNamespace(
        litellm_agentpolicytable=policy_table,
        litellm_agentpolicyfetchstate=fetch_table,
        litellm_verificationtoken=token_table,
        litellm_teamtable=team_table,
    )
    return SimpleNamespace(db=db, writer_db=db, reader_db=db)


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    fleet.reset_fetch_state_cache()


@pytest.mark.asyncio
async def test_record_fetch_state_upserts_on_200_and_debounces_unchanged_304() -> None:
    prisma = _make_fake_prisma()
    key_hash = "a" * 64
    checksum_v1 = "sha256:" + "1" * 64
    checksum_v2 = "sha256:" + "2" * 64

    wrote_200 = await fleet.record_fetch_state(
        prisma,
        key_hash=key_hash,
        harness="claude_code",
        policy_checksum=checksum_v1,
        layers_applied=("global", "team:eng"),
        status_code=200,
        key_alias="alice-dev",
        user_id="u-alice",
        team_id="eng",
    )
    assert wrote_200 is True
    assert prisma.db.litellm_agentpolicyfetchstate.upsert.await_count == 1

    # Immediate unchanged 304 is debounced (0 additional DB writes)
    wrote_304_same = await fleet.record_fetch_state(
        prisma,
        key_hash=key_hash,
        harness="claude_code",
        policy_checksum=checksum_v1,
        layers_applied=("global", "team:eng"),
        status_code=304,
        team_id="eng",
    )
    assert wrote_304_same is False
    assert prisma.db.litellm_agentpolicyfetchstate.upsert.await_count == 1

    # Changed checksum writes immediately even on 304
    wrote_changed = await fleet.record_fetch_state(
        prisma,
        key_hash=key_hash,
        harness="claude_code",
        policy_checksum=checksum_v2,
        layers_applied=("global", "team:eng"),
        status_code=304,
        team_id="eng",
    )
    assert wrote_changed is True
    assert prisma.db.litellm_agentpolicyfetchstate.upsert.await_count == 2


def test_should_skip_fetch_state_write_expires_after_15_minutes() -> None:
    key_hash = "b" * 64
    checksum = "sha256:" + "3" * 64
    fleet._mark_fetch_state_written(
        key_hash=key_hash,
        harness="claude_code",
        policy_checksum=checksum,
        now_monotonic=1000.0,
    )
    assert (
        fleet.should_skip_fetch_state_write(
            key_hash=key_hash,
            harness="claude_code",
            policy_checksum=checksum,
            status_code=304,
            now_monotonic=1500.0,
        )
        is True
    )
    assert (
        fleet.should_skip_fetch_state_write(
            key_hash=key_hash,
            harness="claude_code",
            policy_checksum=checksum,
            status_code=304,
            now_monotonic=1901.0,
        )
        is False
    )


@pytest.mark.asyncio
async def test_record_fetch_state_swallows_db_errors() -> None:
    prisma = _make_fake_prisma()
    prisma.db.litellm_agentpolicyfetchstate.upsert.side_effect = RuntimeError("db unavailable")

    wrote = await fleet.record_fetch_state(
        prisma,
        key_hash="c" * 64,
        harness="claude_code",
        policy_checksum="sha256:" + "4" * 64,
        layers_applied=("global",),
        status_code=200,
    )
    assert wrote is False


@pytest.mark.asyncio
async def test_get_fleet_status_classifies_on_latest_stale_and_never_fetched() -> None:
    team_policy_config = {"claude_code": {"allowManagedMcpServersOnly": True}}
    expected_checksum = fleet.compute_harness_checksum({"allowManagedMcpServersOnly": True})
    stale_checksum = fleet.compute_harness_checksum({"allowManagedMcpServersOnly": False})

    policies = [
        SimpleNamespace(
            policy_id="pol-1",
            scope_type="team",
            scope_id="eng",
            config=team_policy_config,
            locked_keys=["claude_code.allowManagedMcpServersOnly"],
        )
    ]
    tokens = [
        SimpleNamespace(token="hash-latest", key_alias="alice", user_id="u1", team_id="eng", organization_id=None),
        SimpleNamespace(token="hash-stale", key_alias="bob", user_id="u2", team_id="eng", organization_id=None),
        SimpleNamespace(token="hash-never", key_alias="carol", user_id="u3", team_id="eng", organization_id=None),
    ]
    now = datetime.now(timezone.utc)
    fetch_states = [
        SimpleNamespace(
            key_hash=fleet.fetch_state_key_hash("hash-latest"),
            harness="claude_code",
            key_alias="alice",
            user_id="u1",
            team_id="eng",
            org_id=None,
            policy_checksum=expected_checksum,
            layers_applied=["team:eng"],
            last_status_code=200,
            last_fetched_at=now,
        ),
        SimpleNamespace(
            key_hash=fleet.fetch_state_key_hash("hash-stale"),
            harness="claude_code",
            key_alias="bob",
            user_id="u2",
            team_id="eng",
            org_id=None,
            policy_checksum=stale_checksum,
            layers_applied=["team:eng"],
            last_status_code=304,
            last_fetched_at=now,
        ),
    ]
    prisma = _make_fake_prisma(policies=policies, fetch_states=fetch_states, tokens=tokens)

    result = await fleet.get_fleet_status(
        prisma,
        general_settings={},
        scope_type="team",
        scope_id="eng",
        harness="claude_code",
    )

    assert result.targeted == 3
    assert result.on_latest == 1
    assert result.stale == 1
    assert result.never_fetched == 1
    assert result.current_checksum == expected_checksum
    by_hash = {item.key_hash: item for item in result.items}
    assert by_hash[fleet.fetch_state_key_hash("hash-latest")].status == "on_latest"
    assert by_hash[fleet.fetch_state_key_hash("hash-stale")].status == "stale"
    assert by_hash[fleet.fetch_state_key_hash("hash-never")].status == "never_fetched"


@pytest.mark.asyncio
async def test_fleet_endpoint_requires_proxy_admin_read() -> None:
    non_admin = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER)
    with pytest.raises(HTTPException) as exc_info:
        await endpoints.get_agent_policy_fleet_status(user_api_key_dict=non_admin)
    assert exc_info.value.status_code == 403

    viewer = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
    prisma = _make_fake_prisma()
    with (
        patch("litellm.proxy.agent_policies.endpoints._require_db", return_value=prisma),
        patch("litellm.proxy.agent_policies.endpoints._general_settings", return_value={}),
    ):
        resp = await endpoints.get_agent_policy_fleet_status(
            user_api_key_dict=viewer,
            scope_type="global",
            scope_id="",
            harness="claude_code",
        )
    assert resp.targeted == 0
    assert resp.on_latest == 0


@pytest.mark.asyncio
async def test_get_fleet_status_excludes_deleted_blocked_and_expired_keys_and_joins_by_selected_hashes() -> None:
    expected_checksum = fleet.compute_harness_checksum({"allowManagedMcpServersOnly": True})
    fixed_now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    policies = [
        SimpleNamespace(
            policy_id="pol-1",
            scope_type="global",
            scope_id="",
            config={"claude_code": {"allowManagedMcpServersOnly": True}},
            locked_keys=[],
        )
    ]
    tokens = [
        SimpleNamespace(
            token="hash-active",
            key_alias="active",
            user_id="u1",
            team_id=None,
            organization_id=None,
            blocked=False,
            expires=datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc),
        ),
        SimpleNamespace(
            token="hash-blocked",
            key_alias="blocked",
            user_id="u2",
            team_id=None,
            organization_id=None,
            blocked=True,
            expires=None,
        ),
        SimpleNamespace(
            token="hash-expired",
            key_alias="expired",
            user_id="u3",
            team_id=None,
            organization_id=None,
            blocked=False,
            expires=datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc),
        ),
    ]
    fetch_states = [
        SimpleNamespace(
            key_hash=fleet.fetch_state_key_hash("hash-active"),
            harness="claude_code",
            key_alias="active",
            user_id="u1",
            team_id=None,
            org_id=None,
            policy_checksum=expected_checksum,
            layers_applied=["global"],
            last_status_code=200,
            last_fetched_at=fixed_now,
        ),
        SimpleNamespace(
            key_hash=fleet.fetch_state_key_hash("hash-deleted"),
            harness="claude_code",
            key_alias="deleted",
            user_id="u4",
            team_id=None,
            org_id=None,
            policy_checksum=expected_checksum,
            layers_applied=["global"],
            last_status_code=200,
            last_fetched_at=fixed_now,
        ),
    ]
    prisma = _make_fake_prisma(policies=policies, fetch_states=fetch_states, tokens=tokens)

    result = await fleet.get_fleet_status(
        prisma,
        general_settings={},
        scope_type="global",
        scope_id="",
        harness="claude_code",
        limit=10,
        now_utc=fixed_now,
    )

    expected_active_hash = fleet.fetch_state_key_hash("hash-active")
    assert result.targeted == 1
    assert result.on_latest == 1
    assert [item.key_hash for item in result.items] == [expected_active_hash]
    fetch_call_kwargs = prisma.db.litellm_agentpolicyfetchstate.find_many.await_args.kwargs
    assert fetch_call_kwargs == {"where": {"harness": "claude_code", "key_hash": {"in": [expected_active_hash]}}}


@pytest.mark.asyncio
async def test_get_fleet_status_resolves_inherited_team_organization_policy() -> None:
    merged_expected = fleet.compute_harness_checksum(
        {"allowManagedMcpServersOnly": True, "permissions": {"deny": ["Bash(rm -rf *)"]}}
    )
    fixed_now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    policies = [
        SimpleNamespace(
            policy_id="pol-org",
            scope_type="org",
            scope_id="org-acme",
            config={"claude_code": {"allowManagedMcpServersOnly": True}},
            locked_keys=[],
        ),
        SimpleNamespace(
            policy_id="pol-team",
            scope_type="team",
            scope_id="eng",
            config={"claude_code": {"permissions": {"deny": ["Bash(rm -rf *)"]}}},
            locked_keys=[],
        ),
    ]
    teams = [SimpleNamespace(team_id="eng", organization_id="org-acme")]
    tokens = [
        SimpleNamespace(
            token="hash-team-key",
            key_alias="eng-key",
            user_id="u1",
            team_id="eng",
            organization_id=None,
            blocked=False,
            expires=None,
        )
    ]
    fetch_states = [
        SimpleNamespace(
            key_hash=fleet.fetch_state_key_hash("hash-team-key"),
            harness="claude_code",
            key_alias="eng-key",
            user_id="u1",
            team_id="eng",
            org_id="org-acme",
            policy_checksum=merged_expected,
            layers_applied=["org:org-acme", "team:eng"],
            last_status_code=200,
            last_fetched_at=fixed_now,
        )
    ]
    prisma = _make_fake_prisma(policies=policies, fetch_states=fetch_states, tokens=tokens, teams=teams)

    result = await fleet.get_fleet_status(
        prisma,
        general_settings={},
        scope_type="team",
        scope_id="eng",
        harness="claude_code",
        now_utc=fixed_now,
    )

    assert result.current_checksum == merged_expected
    assert result.targeted == 1
    assert result.on_latest == 1
    assert result.stale == 0
    assert result.items[0].org_id == "org-acme"
    assert result.items[0].status == "on_latest"


@pytest.mark.asyncio
async def test_get_fleet_status_handles_null_blocked_org_scope_and_detached_team() -> None:
    org_checksum = fleet.compute_harness_checksum({"allowManagedMcpServersOnly": True})
    fixed_now = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    policies = [
        SimpleNamespace(
            policy_id="pol-org",
            scope_type="org",
            scope_id="org-old",
            config={"claude_code": {"allowManagedMcpServersOnly": True}},
            locked_keys=[],
        )
    ]
    # Team was detached from org-old (no team row with organization_id); key has blocked=None
    tokens = [
        SimpleNamespace(
            token="hash-detached",
            key_alias="detached-key",
            user_id="u1",
            team_id="eng",
            organization_id=None,
            blocked=None,
            expires=None,
        )
    ]
    fetch_states = [
        SimpleNamespace(
            key_hash=fleet.fetch_state_key_hash("hash-detached"),
            harness="claude_code",
            key_alias="detached-key",
            user_id="u1",
            team_id="eng",
            org_id="org-old",
            policy_checksum=org_checksum,
            layers_applied=["org:org-old"],
            last_status_code=200,
            last_fetched_at=fixed_now,
        )
    ]
    prisma = _make_fake_prisma(policies=policies, fetch_states=fetch_states, tokens=tokens, teams=[])

    result = await fleet.get_fleet_status(
        prisma,
        general_settings={},
        scope_type="team",
        scope_id="eng",
        harness="claude_code",
        now_utc=fixed_now,
    )

    assert result.targeted == 1
    assert result.stale == 1
    assert result.on_latest == 0
    assert result.items[0].org_id is None
    assert result.items[0].expected_checksum is None
    token_where = prisma.db.litellm_verificationtoken.find_many.await_args.kwargs["where"]
    assert {"OR": [{"blocked": None}, {"blocked": False}]} in token_where["AND"]

    # Org scope query only inherits team org for keys with organization_id=None
    prisma_org = _make_fake_prisma(
        teams=[SimpleNamespace(team_id="eng", organization_id="org-new")],
    )
    await fleet.get_fleet_status(
        prisma_org,
        general_settings={},
        scope_type="org",
        scope_id="org-new",
        harness="claude_code",
        now_utc=fixed_now,
    )
    org_where = prisma_org.db.litellm_verificationtoken.find_many.await_args.kwargs["where"]
    assert {
        "OR": [
            {"organization_id": "org-new"},
            {"organization_id": None, "team_id": {"in": ["eng"]}},
        ]
    } in org_where["AND"]
