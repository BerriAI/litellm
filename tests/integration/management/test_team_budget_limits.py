"""Phase 4 F3 — payload-level pins for team budget & rate-limit enforcement.

Pins the five helpers
  * _check_team_model_specific_limits     (team_endpoints.py:442)
  * _check_team_rpm_tpm_limits            (team_endpoints.py:527)
  * check_org_team_model_specific_limits  (team_endpoints.py:569)
  * check_org_team_rpm_tpm_limits         (team_endpoints.py:603)
  * _check_org_team_limits                (team_endpoints.py:628)
  * _check_user_team_limits               (team_endpoints.py:734)

Driven through /team/new + /team/update.

Structural finding, updated: /team/new and /team/update both load the org
via `get_org_object` WITH `include_budget_table=True`, so the org max_budget /
org tpm / org rpm guards inside `_check_org_team_limits` are live on both and
are pinned as enforced below. The `models` subset guard reads
`org_table.models` directly. The
`_check_user_team_limits` guards reach all branches through
`user_api_key_dict`, no relation include needed.
"""

import asyncio
import uuid
from datetime import timedelta
from typing import Any, Dict, Final, Optional

import pytest

from litellm.proxy.utils import hash_token

from tests.integration._support.actors import Actor, ActorSet, GatewayClient, ManagementDatabase, ScratchResources
from tests.integration._support.actors import create_scratch_org, create_scratch_team, create_scratch_user

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def _seed_scratch_actor_with_caps(
    db,
    scratch_prefix: str,
    *,
    user_role: str = "internal_user",
    models: Optional[list] = None,
    max_budget: Optional[float] = None,
    tpm_limit: Optional[int] = None,
    rpm_limit: Optional[int] = None,
) -> str:
    """Raw-seed a resources actor + verification token, with the token carrying
    explicit caps that flow into `user_api_key_dict` at request time.

    Returns cleartext key. Used by F3 user-team-limit scenarios where the
    caller's caps drive the rejection. Uses 'internal_user' role plus a
    token-level `allowed_routes` whitelist of /team/new + /team/update —
    that whitelist is the only way past the admin-only role gate in
    `RouteChecks.non_proxy_admin_allowed_routes_check`; without it the
    non-admin caller would 401 before `_check_user_team_limits` ever fires.
    """
    user_id = f"{scratch_prefix}-team-creator"
    cleartext = "sk-" + uuid.uuid4().hex
    await db.db.litellm_usertable.create(
        data={
            "user_id": user_id,
            "user_role": user_role,
            "max_budget": max_budget,
        }
    )
    token_data: Dict[str, Any] = {
        "token": hash_token(cleartext),
        "key_name": f"{scratch_prefix}-team-creator-key",
        "key_alias": f"{scratch_prefix}-team-creator-alias",
        "user_id": user_id,
        "models": models if models is not None else [],
        "allowed_routes": ["/team/new", "/team/update"],
    }
    if tpm_limit is not None:
        token_data["tpm_limit"] = tpm_limit
    if rpm_limit is not None:
        token_data["rpm_limit"] = rpm_limit
    await db.db.litellm_verificationtoken.create(data=token_data)
    return cleartext


# ---------------------------------------------------------------------------
# _check_org_team_limits — models subset guard (the one path that reaches)
# ---------------------------------------------------------------------------

_ORG_MODEL_SCENARIOS = [
    (
        "org_models/team_subset_accepted",
        ["allowed-model"],
        {"models": ["allowed-model"]},
        200,
    ),
    (
        "org_models/team_extra_model_rejected",
        ["allowed-model"],
        {"models": ["forbidden-model"]},
        400,
    ),
    (
        "org_models/all_proxy_models_skips_check",
        ["all-proxy-models"],
        {"models": ["any-model-at-all"]},
        200,
    ),
    (
        "org_models/no_default_models_accepted",
        ["allowed-model"],
        {"models": ["no-default-models"]},
        200,
    ),
    (
        "org_models/no_default_models_does_not_excuse_other_models",
        ["allowed-model"],
        {"models": ["no-default-models", "forbidden-model"]},
        400,
    ),
]


@pytest.mark.parametrize(
    "org_models,body_extras,expected_status",
    [(b, c, d) for (_id, b, c, d) in _ORG_MODEL_SCENARIOS],
    ids=[s[0] for s in _ORG_MODEL_SCENARIOS],
)
async def test_check_org_team_limits_models_subset(
    org_models,
    body_extras: Dict[str, Any],
    expected_status: int,
    gateway_client,
    db,
    resources,
    actors,
):
    org_id = await create_scratch_org(db, resources.prefix, models=org_models)
    seeder = actors.keys[Actor.PROXY_ADMIN].cleartext
    team_id = resources.tag("team")
    body: Dict[str, Any] = {
        "team_id": team_id,
        "team_alias": resources.prefix,
        "organization_id": org_id,
        **body_extras,
    }
    resp = await gateway_client.post(
        "/team/new",
        headers={"Authorization": f"Bearer {seeder}"},
        json=body,
    )
    assert resp.status_code == expected_status, f"{body!r} → {resp.status_code}: {resp.text}"

    rows = await db.db.litellm_teamtable.find_many(where={"team_id": team_id})
    assert len(rows) == (1 if expected_status == 200 else 0)


@pytest.mark.parametrize(
    "team_models,update_status,move_status",
    [
        (["no-default-models"], 200, 200),
        (["no-default-models", "forbidden-model"], 400, 403),
    ],
)
async def test_no_default_models_passes_org_check_on_update_and_move(
    team_models: list[str],
    update_status: int,
    move_status: int,
    gateway_client: GatewayClient,
    db: ManagementDatabase,
    resources: ScratchResources,
    actors: ActorSet,
) -> None:
    org_id: Final = await create_scratch_org(db, resources.prefix, models=["allowed-model"])
    org_team: Final = await create_scratch_team(
        db, resources.tag("org-team"), organization_id=org_id, models=["allowed-model"]
    )
    outside_team: Final = await create_scratch_team(db, resources.tag("outside-team"), models=team_models)
    headers: Final = {"Authorization": f"Bearer {actors.keys[Actor.PROXY_ADMIN].cleartext}"}

    updated: Final = await gateway_client.post(
        "/team/update", headers=headers, json={"team_id": org_team, "models": team_models}
    )
    moved: Final = await gateway_client.post(
        "/team/update", headers=headers, json={"team_id": outside_team, "organization_id": org_id}
    )

    assert (updated.status_code, moved.status_code) == (update_status, move_status), (updated.text, moved.text)
    updated_row: Final = await db.db.litellm_teamtable.find_unique(where={"team_id": org_team})
    moved_row: Final = await db.db.litellm_teamtable.find_unique(where={"team_id": outside_team})
    assert updated_row.models == (team_models if update_status == 200 else ["allowed-model"])
    assert moved_row.organization_id == (org_id if move_status == 200 else None)


@pytest.mark.parametrize("requested_model,status", [("allowed-model", 200), ("forbidden-model", 400)])
async def test_only_an_accepted_team_move_adds_members_to_the_org(
    requested_model: str,
    status: int,
    gateway_client: GatewayClient,
    db: ManagementDatabase,
    resources: ScratchResources,
    actors: ActorSet,
) -> None:
    org_id: Final = await create_scratch_org(db, resources.prefix, models=["allowed-model"])
    member_id: Final = await create_scratch_user(db, resources.prefix, suffix="member")
    team_id: Final = await create_scratch_team(
        db, resources.tag("team"), models=["no-default-models"], member_user_ids=[member_id]
    )

    moved: Final = await gateway_client.post(
        "/team/update",
        headers={"Authorization": f"Bearer {actors.keys[Actor.PROXY_ADMIN].cleartext}"},
        json={"team_id": team_id, "organization_id": org_id, "models": [requested_model]},
    )

    assert moved.status_code == status, moved.text
    memberships: Final = await db.db.litellm_organizationmembership.find_many(where={"organization_id": org_id})
    team_row: Final = await db.db.litellm_teamtable.find_unique(where={"team_id": team_id})
    accepted: Final = status == 200
    assert [m.user_id for m in memberships] == ([member_id] if accepted else [])
    assert team_row.organization_id == (org_id if accepted else None)


# ---------------------------------------------------------------------------
# _check_org_team_limits — budget / tpm / rpm live on /team/new and
# /team/update since both get_org_object calls pass include_budget_table=True.
# ---------------------------------------------------------------------------

_ORG_BUDGET_ENFORCED_SCENARIOS = [
    (
        "org_budget/over_max_budget_rejected",
        {"max_budget": 100, "tpm_limit": None, "rpm_limit": None},
        {"max_budget": 999_999},
        400,
    ),
    (
        "org_budget/within_max_budget_accepted",
        {"max_budget": 100, "tpm_limit": None, "rpm_limit": None},
        {"max_budget": 50},
        200,
    ),
    (
        "org_tpm/over_rejected",
        {"max_budget": None, "tpm_limit": 100, "rpm_limit": None},
        {"tpm_limit": 999_999},
        400,
    ),
    (
        "org_tpm/within_accepted",
        {"max_budget": None, "tpm_limit": 100, "rpm_limit": None},
        {"tpm_limit": 50},
        200,
    ),
    (
        "org_rpm/over_rejected",
        {"max_budget": None, "tpm_limit": None, "rpm_limit": 100},
        {"rpm_limit": 999_999},
        400,
    ),
    (
        "org_rpm/within_accepted",
        {"max_budget": None, "tpm_limit": None, "rpm_limit": 100},
        {"rpm_limit": 50},
        200,
    ),
]


@pytest.mark.parametrize(
    "org_budget,body_extras,expected_status",
    [(b, c, d) for (_id, b, c, d) in _ORG_BUDGET_ENFORCED_SCENARIOS],
    ids=[s[0] for s in _ORG_BUDGET_ENFORCED_SCENARIOS],
)
async def test_check_org_team_limits_budget_enforced(
    org_budget,
    body_extras: Dict[str, Any],
    expected_status: int,
    gateway_client,
    db,
    resources,
    actors,
):
    org_id = await create_scratch_org(db, resources.prefix, **org_budget)
    seeder = actors.keys[Actor.PROXY_ADMIN].cleartext
    team_id = resources.tag("team")
    resp = await gateway_client.post(
        "/team/new",
        headers={"Authorization": f"Bearer {seeder}"},
        json={
            "team_id": team_id,
            "team_alias": resources.prefix,
            "organization_id": org_id,
            **body_extras,
        },
    )
    assert resp.status_code == expected_status, f"{body_extras!r} → {resp.status_code}: {resp.text}"
    rows = await db.db.litellm_teamtable.find_many(where={"team_id": team_id})
    assert len(rows) == (1 if expected_status == 200 else 0)


@pytest.mark.parametrize(
    "org_budget,body_extras,expected_status",
    [(b, c, d) for (_id, b, c, d) in _ORG_BUDGET_ENFORCED_SCENARIOS],
    ids=[s[0] for s in _ORG_BUDGET_ENFORCED_SCENARIOS],
)
async def test_check_org_team_limits_budget_enforced_on_update(
    org_budget,
    body_extras: Dict[str, Any],
    expected_status: int,
    gateway_client,
    db,
    resources,
    actors,
):
    org_id = await create_scratch_org(db, resources.prefix, **org_budget)
    team_id = await create_scratch_team(db, resources.tag("team"), organization_id=org_id)
    seeder = actors.keys[Actor.PROXY_ADMIN].cleartext
    resp = await gateway_client.post(
        "/team/update",
        headers={"Authorization": f"Bearer {seeder}"},
        json={"team_id": team_id, **body_extras},
    )
    assert resp.status_code == expected_status, f"{body_extras!r} → {resp.status_code}: {resp.text}"
    row = await db.db.litellm_teamtable.find_unique(where={"team_id": team_id})
    assert row is not None
    persisted = {field: getattr(row, field) for field in body_extras}
    assert (persisted == body_extras) == (expected_status == 200)


# ---------------------------------------------------------------------------
# _check_user_team_limits — fires for standalone (no-org) teams created by
# a non-admin caller. Each guard reads from user_api_key_dict / user_obj.
# ---------------------------------------------------------------------------

_USER_LIMIT_SCENARIOS = [
    (
        "user_max_budget/within",
        {"max_budget": 100.0, "models": [], "tpm_limit": None, "rpm_limit": None},
        {"max_budget": 50.0},
        200,
    ),
    (
        "user_max_budget/over",
        {"max_budget": 100.0, "models": [], "tpm_limit": None, "rpm_limit": None},
        {"max_budget": 1000.0},
        400,
    ),
    (
        "user_models/subset",
        {"max_budget": None, "models": ["m-a"], "tpm_limit": None, "rpm_limit": None},
        {"models": ["m-a"]},
        200,
    ),
    (
        "user_models/superset_rejected",
        {"max_budget": None, "models": ["m-a"], "tpm_limit": None, "rpm_limit": None},
        {"models": ["m-a", "m-b"]},
        400,
    ),
    (
        "user_tpm/within",
        {"max_budget": None, "models": [], "tpm_limit": 1000, "rpm_limit": None},
        {"tpm_limit": 500},
        200,
    ),
    (
        "user_tpm/over",
        {"max_budget": None, "models": [], "tpm_limit": 1000, "rpm_limit": None},
        {"tpm_limit": 2000},
        400,
    ),
    (
        "user_rpm/within",
        {"max_budget": None, "models": [], "tpm_limit": None, "rpm_limit": 100},
        {"rpm_limit": 50},
        200,
    ),
    (
        "user_rpm/over",
        {"max_budget": None, "models": [], "tpm_limit": None, "rpm_limit": 100},
        {"rpm_limit": 250},
        400,
    ),
]


@pytest.mark.parametrize(
    "actor_caps,body_extras,expected_status",
    [(b, c, d) for (_id, b, c, d) in _USER_LIMIT_SCENARIOS],
    ids=[s[0] for s in _USER_LIMIT_SCENARIOS],
)
async def test_check_user_team_limits(
    actor_caps,
    body_extras: Dict[str, Any],
    expected_status: int,
    gateway_client,
    db,
    resources,
):
    caller = await _seed_scratch_actor_with_caps(db, resources.prefix, **actor_caps)
    team_id = resources.tag("team")
    resp = await gateway_client.post(
        "/team/new",
        headers={"Authorization": f"Bearer {caller}"},
        json={
            "team_id": team_id,
            "team_alias": resources.prefix,
            # Standalone team — no organization_id, so user-limit guard fires.
            **body_extras,
        },
    )
    assert resp.status_code == expected_status, (
        f"caps={actor_caps} body={body_extras} → {resp.status_code}: {resp.text}"
    )

    rows = await db.db.litellm_teamtable.find_many(where={"team_id": team_id})
    assert len(rows) == (1 if expected_status == 200 else 0)


# ---------------------------------------------------------------------------
# /team/update path — budget authority.
#
# The caller's PERSONAL limits are never applied on update (that compared the
# wrong thing). Raising a team's spend ceiling is reserved for proxy admins.
# max_budget is not on the team-admin allow-list yet (LIT-5722), so a team
# admin is refused in either direction; the raise-only guard underneath the
# allow-list is pinned in the unit tests. _check_user_team_limits() only runs
# on /team/new.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "personal_budget,requested_budget",
    [(100000.0, 999.0), (10.0, 300.0)],
    ids=["raise_with_generous_personal_budget", "lower_with_tiny_personal_budget"],
)
async def test_team_admin_cannot_change_budget_while_max_budget_is_not_editable(
    gateway_client, db, resources, personal_budget: float, requested_budget: float
):
    caller_cleartext = await _seed_scratch_actor_with_caps(db, resources.prefix, max_budget=personal_budget)
    team_id = await create_scratch_team(
        db,
        team_id=resources.tag("team"),
        admin_user_ids=[f"{resources.prefix}-team-creator"],
        max_budget=500.0,
    )
    resp = await gateway_client.post(
        "/team/update",
        headers={"Authorization": f"Bearer {caller_cleartext}"},
        json={"team_id": team_id, "max_budget": requested_budget},
    )
    assert resp.status_code == 403, resp.text
    assert "Team admin editable fields" in resp.text, resp.text

    row = await db.db.litellm_teamtable.find_unique(where={"team_id": team_id})
    assert row is not None
    assert row.max_budget == 500.0, "a refused update must leave the team budget unchanged"


async def test_proxy_admin_raise_budget_allowed(gateway_client, db, resources):
    """A proxy admin may raise a team's budget."""
    team_id = await create_scratch_team(
        db,
        team_id=resources.tag("team"),
        admin_user_ids=[f"{resources.prefix}-team-creator"],
        max_budget=50.0,
    )
    # MASTER_KEY acts as proxy admin.
    resp = await gateway_client.post(
        "/team/update",
        headers={"Authorization": f"Bearer {gateway_client.gateway.key}"},
        json={"team_id": team_id, "max_budget": 999.0},
    )
    assert resp.status_code == 200, resp.text

    row = await db.db.litellm_teamtable.find_unique(where={"team_id": team_id})
    assert row is not None
    assert row.max_budget == 999.0, "proxy admin should be able to raise the budget"


async def test_team_admin_remove_budget_cap_blocked(gateway_client, db, resources):
    """A team admin cannot strip the team's cap (max_budget=null); removing the
    ceiling is the strongest possible raise -> proxy-admin only."""
    caller_cleartext = await _seed_scratch_actor_with_caps(db, resources.prefix, max_budget=100000.0)
    team_id = await create_scratch_team(
        db,
        team_id=resources.tag("team"),
        admin_user_ids=[f"{resources.prefix}-team-creator"],
        max_budget=50.0,
    )
    resp = await gateway_client.post(
        "/team/update",
        headers={"Authorization": f"Bearer {caller_cleartext}"},
        json={"team_id": team_id, "max_budget": None},
    )
    assert resp.status_code == 403, resp.text

    row = await db.db.litellm_teamtable.find_unique(where={"team_id": team_id})
    assert row is not None
    assert row.max_budget == 50.0, "team budget cap must not be removed by a team admin"


async def test_proxy_admin_remove_budget_cap_allowed(gateway_client, db, resources):
    """A proxy admin may remove a team's cap (max_budget=null)."""
    team_id = await create_scratch_team(
        db,
        team_id=resources.tag("team"),
        admin_user_ids=[f"{resources.prefix}-team-creator"],
        max_budget=50.0,
    )
    resp = await gateway_client.post(
        "/team/update",
        headers={"Authorization": f"Bearer {gateway_client.gateway.key}"},
        json={"team_id": team_id, "max_budget": None},
    )
    assert resp.status_code == 200, resp.text

    row = await db.db.litellm_teamtable.find_unique(where={"team_id": team_id})
    assert row is not None
    assert row.max_budget is None, "proxy admin should be able to remove the cap"


_WAITERS_BEHIND: Final = (
    "WITH RECURSIVE wait_chain(pid) AS (VALUES ($1::int) UNION "
    "SELECT a.pid FROM wait_chain JOIN pg_stat_activity a ON wait_chain.pid = ANY(pg_blocking_pids(a.pid))) "
    "SELECT (count(*) - 1)::int AS n FROM wait_chain"
)


async def _until_queued_behind(db, holder_pid: int, waiters: int, or_done: "asyncio.Task[Any] | None" = None) -> None:
    deadline: Final = asyncio.get_running_loop().time() + 30
    while asyncio.get_running_loop().time() < deadline:
        (row,) = await db.db.query_raw(_WAITERS_BEHIND, holder_pid)
        if row["n"] >= waiters or (or_done is not None and or_done.done()):
            return
        await asyncio.sleep(0.05)
    pytest.fail(f"{waiters} team update(s) never queued behind the held team row")


async def test_overlapping_updates_cannot_overallocate_org_guaranteed_tpm(db, resources, actors):
    """Org guarantees 1000 TPM, teams hold 600 and 300. Raising them to 690 and 400 asks for 1090. The first
    update is held at its write while the second one is sent, so both read the totals before either stores."""
    headers = {"Authorization": f"Bearer {actors.keys[Actor.PROXY_ADMIN].cleartext}"}
    guaranteed = {"tpm_limit_type": "guaranteed_throughput"}
    org_id = await create_scratch_org(db, resources.prefix, tpm_limit=1000, suffix="overlap-org")
    first_team, second_team = resources.tag("overlap-a"), resources.tag("overlap-b")
    await create_scratch_team(db, first_team, organization_id=org_id, tpm_limit=600, metadata=guaranteed)
    await create_scratch_team(db, second_team, organization_id=org_id, tpm_limit=300, metadata=guaranteed)

    def raise_limit(team_id: str, tpm_limit: int) -> "asyncio.Task[Any]":
        return asyncio.create_task(
            asyncio.to_thread(
                db.gateway.request,
                "POST",
                "/team/update",
                {"team_id": team_id, "tpm_limit": tpm_limit, "metadata": guaranteed},
                headers=headers,
            )
        )

    async with db.db.tx(timeout=timedelta(seconds=60)) as held:
        (holder,) = await held.query_raw(
            'SELECT pg_backend_pid() AS pid FROM "LiteLLM_TeamTable" WHERE team_id = $1 FOR UPDATE', first_team
        )
        first = raise_limit(first_team, 690)
        await _until_queued_behind(db, holder["pid"], 1)
        second = raise_limit(second_team, 400)
        await _until_queued_behind(db, holder["pid"], 2, or_done=second)

    responses = await asyncio.gather(first, second)
    rows = await db.db.litellm_teamtable.find_many(where={"organization_id": org_id})
    stored = {row.team_id: row.tpm_limit for row in rows}
    assert [response.status_code for response in responses] == [200, 400], [response.text for response in responses]
    assert "greater than organization TPM limit=1000" in responses[1].text
    assert stored == {first_team: 690, second_team: 300}, f"stored {stored} against the org's 1000"


async def test_move_that_loses_the_org_throughput_adds_no_members(
    db: ManagementDatabase, resources: ScratchResources, actors: ActorSet
) -> None:
    """Two moves of 600 TPM into an org that guarantees 1000. Both pass the first check, the second one
    is refused at its write, so only the first team's member may join the org."""
    headers: Final = {"Authorization": f"Bearer {actors.keys[Actor.PROXY_ADMIN].cleartext}"}
    org_id: Final = await create_scratch_org(db, resources.prefix, tpm_limit=1000, models=["allowed-model"])
    winner: Final = await create_scratch_user(db, resources.prefix, suffix="winner")
    loser: Final = await create_scratch_user(db, resources.prefix, suffix="loser")
    models: Final = ["no-default-models"]
    first_team: Final = await create_scratch_team(db, resources.tag("a"), models=models, member_user_ids=[winner])
    second_team: Final = await create_scratch_team(db, resources.tag("b"), models=models, member_user_ids=[loser])

    def move(team_id: str) -> "asyncio.Task[Any]":
        body: Final = {
            "team_id": team_id,
            "organization_id": org_id,
            "tpm_limit": 600,
            "metadata": {"tpm_limit_type": "guaranteed_throughput"},
        }
        return asyncio.create_task(asyncio.to_thread(db.gateway.request, "POST", "/team/update", body, headers=headers))

    async with db.db.tx(timeout=timedelta(seconds=60)) as held:
        (holder,) = await held.query_raw(
            'SELECT pg_backend_pid() AS pid FROM "LiteLLM_TeamTable" WHERE team_id = $1 FOR UPDATE', first_team
        )
        first: Final = move(first_team)
        await _until_queued_behind(db, holder["pid"], 1)
        second: Final = move(second_team)
        await _until_queued_behind(db, holder["pid"], 2, or_done=second)

    responses: Final = await asyncio.gather(first, second)
    assert [response.status_code for response in responses] == [200, 400], [response.text for response in responses]
    memberships: Final = await db.db.litellm_organizationmembership.find_many(where={"organization_id": org_id})
    assert [m.user_id for m in memberships] == [winner]
