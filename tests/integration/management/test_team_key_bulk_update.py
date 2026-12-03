import uuid

import pytest

from litellm.proxy._types import KeyManagementRoutes
from litellm.proxy.utils import hash_token

from tests.integration._support.actors import Actor
from tests.integration._support.actors import create_scratch_key, create_scratch_team

pytestmark = pytest.mark.asyncio(loop_scope="session")

_MARKER_BUDGET = 42.0
_KEY_UPDATE = KeyManagementRoutes.KEY_UPDATE.value


# POST /team/key/bulk_update — PROXY_ADMIN bypasses; otherwise
# can_team_member_execute_key_management_endpoint runs with route=KEY_UPDATE.
# A team admin always passes; a "user"-role member gets past the route gate only
# when the team's team_member_permissions grants /key/update, and each key then
# runs the /key/update checks, which refuse another member's key and report it
# under failed_updates with HTTP 200; a non-member is 401. ORG_ADMIN is
# stopped 401 at the management-route gate before the handler (the body has a
# team_id but no organization_id, so the org-admin route branch never matches).
_MATRIX = [
    ("admin/proxy_admin", Actor.PROXY_ADMIN, "admin", 200, True),
    ("admin/internal_user", Actor.INTERNAL_USER, "admin", 200, True),
    ("member_allowed/internal_user", Actor.INTERNAL_USER, "member_allowed", 200, False),
    ("member_denied/internal_user", Actor.INTERNAL_USER, "member_denied", 401, False),
    ("nonmember/internal_user", Actor.INTERNAL_USER, "nonmember", 401, False),
    ("nonmember/org_admin", Actor.ORG_ADMIN, "nonmember", 401, False),
    ("nonmember/proxy_admin", Actor.PROXY_ADMIN, "nonmember", 200, True),
]


async def _seed_team_key(db, gateway_client, prefix: str, actors, shape: str) -> str:
    """Raw-seed the resources team for `shape`, return a team key's cleartext."""
    internal = actors.keys[Actor.INTERNAL_USER].user_id
    owner = actors.keys[Actor.OWNER].user_id
    if shape == "admin":
        await create_scratch_team(
            db, prefix, organization_id=actors.org_a_id, admin_user_ids=[internal]
        )
        key_owner = internal
    elif shape == "member_allowed":
        await create_scratch_team(
            db,
            prefix,
            organization_id=actors.org_a_id,
            admin_user_ids=[owner],
            member_user_ids=[internal],
            team_member_permissions=[_KEY_UPDATE],
        )
        key_owner = owner
    elif shape == "member_denied":
        await create_scratch_team(
            db,
            prefix,
            organization_id=actors.org_a_id,
            admin_user_ids=[owner],
            member_user_ids=[internal],
            team_member_permissions=[],
        )
        key_owner = owner
    elif shape == "nonmember":
        await create_scratch_team(
            db, prefix, organization_id=actors.org_a_id, admin_user_ids=[owner]
        )
        key_owner = owner
    else:
        pytest.fail(f"unknown shape={shape}")  # pragma: no cover
    return await create_scratch_key(
        gateway_client,
        actors.keys[Actor.PROXY_ADMIN].cleartext,
        prefix,
        user_id=key_owner,
        team_id=prefix,
    )


@pytest.mark.parametrize(
    "actor,shape,expected_status,expected_updated",
    [(a, sh, s, u) for (_id, a, sh, s, u) in _MATRIX],
    ids=[s[0] for s in _MATRIX],
)
async def test_team_key_bulk_update_authz_matrix(
    actor: Actor,
    shape: str,
    expected_status: int,
    expected_updated: bool,
    gateway_client,
    db,
    resources,
    actors,
):
    key = await _seed_team_key(db, gateway_client, resources.prefix, actors, shape)
    hashed = hash_token(key)
    caller = actors.keys[actor]

    resp = await gateway_client.post(
        "/team/key/bulk_update",
        headers={"Authorization": f"Bearer {caller.cleartext}"},
        json={
            "team_id": resources.prefix,
            "key_ids": [key],
            "update_fields": {"max_budget": _MARKER_BUDGET},
        },
    )
    assert (
        resp.status_code == expected_status
    ), f"{actor.value} {shape}: {resp.status_code} {resp.text}"

    row = await db.db.litellm_verificationtoken.find_unique(where={"token": hashed})
    assert row is not None
    if expected_updated:
        assert len(resp.json()["successful_updates"]) == 1
        assert row.max_budget == _MARKER_BUDGET
    else:
        assert row.max_budget != _MARKER_BUDGET, "denied but key mutated"
    if expected_status == 200 and not expected_updated:
        body = resp.json()
        assert body["successful_updates"] == [], resp.text
        assert [failed["key"] for failed in body["failed_updates"]] == [key], resp.text


async def test_team_key_bulk_update_requires_team_id(
    gateway_client, db, resources, actors
):
    """An empty team_id is rejected 400."""
    resp = await gateway_client.post(
        "/team/key/bulk_update",
        headers={"Authorization": f"Bearer {actors.keys[Actor.PROXY_ADMIN].cleartext}"},
        json={
            "team_id": "",
            "key_ids": ["sk-" + uuid.uuid4().hex],
            "update_fields": {"max_budget": _MARKER_BUDGET},
        },
    )
    assert resp.status_code == 400, resp.text


async def test_team_key_bulk_update_all_keys_in_team(
    gateway_client, db, resources, actors
):
    """all_keys_in_team=True broadcasts the update to every key in the team."""
    admin = actors.keys[Actor.PROXY_ADMIN].cleartext
    await create_scratch_team(db, resources.prefix, organization_id=actors.org_a_id)
    keys = [
        await create_scratch_key(
            gateway_client,
            admin,
            resources.prefix,
            user_id=actors.keys[Actor.OWNER].user_id,
            team_id=resources.prefix,
            key_alias=f"{resources.prefix}-k{i}",
        )
        for i in range(2)
    ]

    resp = await gateway_client.post(
        "/team/key/bulk_update",
        headers={"Authorization": f"Bearer {admin}"},
        json={
            "team_id": resources.prefix,
            "all_keys_in_team": True,
            "update_fields": {"max_budget": _MARKER_BUDGET},
        },
    )
    assert resp.status_code == 200, resp.text
    assert len(resp.json()["successful_updates"]) == 2
    for key in keys:
        row = await db.db.litellm_verificationtoken.find_unique(
            where={"token": hash_token(key)}
        )
        assert row is not None and row.max_budget == _MARKER_BUDGET


async def test_team_key_bulk_update_no_keys_found_is_404(
    gateway_client, db, resources, actors
):
    """all_keys_in_team=True on a team with no keys is a top-level 404."""
    await create_scratch_team(db, resources.prefix, organization_id=actors.org_a_id)
    resp = await gateway_client.post(
        "/team/key/bulk_update",
        headers={"Authorization": f"Bearer {actors.keys[Actor.PROXY_ADMIN].cleartext}"},
        json={
            "team_id": resources.prefix,
            "all_keys_in_team": True,
            "update_fields": {"max_budget": _MARKER_BUDGET},
        },
    )
    assert resp.status_code == 404, resp.text


async def test_team_key_bulk_update_missing_key_is_isolated(
    gateway_client, db, resources, actors
):
    """A key_id absent from the team lands in failed_updates; the batch still
    returns 200 and the real key is updated."""
    admin = actors.keys[Actor.PROXY_ADMIN].cleartext
    real = await _seed_team_key(
        db, gateway_client, resources.prefix, actors, "nonmember"
    )
    missing = "sk-" + uuid.uuid4().hex

    resp = await gateway_client.post(
        "/team/key/bulk_update",
        headers={"Authorization": f"Bearer {admin}"},
        json={
            "team_id": resources.prefix,
            "key_ids": [real, missing],
            "update_fields": {"max_budget": _MARKER_BUDGET},
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["total_requested"] == 2
    assert len(body["successful_updates"]) == 1
    assert len(body["failed_updates"]) == 1

    row = await db.db.litellm_verificationtoken.find_unique(
        where={"token": hash_token(real)}
    )
    assert row is not None and row.max_budget == _MARKER_BUDGET
