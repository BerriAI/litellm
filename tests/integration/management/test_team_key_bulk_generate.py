from datetime import datetime, timedelta, timezone

import pytest
from prisma import Json

from litellm.proxy.utils import hash_token

from tests.integration._support.actors import Actor
from tests.integration._support.actors import create_scratch_key, create_scratch_team
from tests.integration._support.client import team_admin_permissions

pytestmark = pytest.mark.asyncio(loop_scope="session")

_EMAIL_NOT_CONFIGURED = "Email is not configured on this proxy"


def _as(actors, actor: Actor) -> dict[str, str]:
    return {"Authorization": f"Bearer {actors.keys[actor].cleartext}"}


async def _team_key_owners(db, team_id: str) -> list[str | None]:
    rows = await db.db.litellm_verificationtoken.find_many(where={"team_id": team_id})
    return sorted(row.user_id for row in rows)


async def test_bulk_generate_gives_every_member_without_a_key_their_own_key(gateway_client, db, resources, actors):
    team_id = resources.prefix
    owner = actors.keys[Actor.OWNER].user_id
    internal = actors.keys[Actor.INTERNAL_USER].user_id
    await create_scratch_team(db, team_id, organization_id=actors.org_a_id, member_user_ids=[owner, internal])

    resp = await gateway_client.post(
        "/team/key/bulk_generate",
        headers=_as(actors, Actor.PROXY_ADMIN),
        json={
            "team_id": team_id,
            "all_members_without_key": True,
            "key_fields": {"rpm_limit": 7, "duration": "30d"},
            "key_alias_template": "{team_id}-key-{user_id}",
        },
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["total_requested"] == 2, resp.text
    assert body["skipped_members"] == [] and body["failed_members"] == [], resp.text
    assert body["members_remaining"] == 0, resp.text
    assert sorted(created["user_id"] for created in body["created_keys"]) == sorted([owner, internal]), resp.text
    for created in body["created_keys"]:
        row = await db.db.litellm_verificationtoken.find_unique(where={"token": hash_token(created["key"])})
        assert row is not None, f"returned key for {created['user_id']} is not the stored one"
        assert (row.user_id, row.team_id, row.rpm_limit, row.key_alias) == (
            created["user_id"],
            team_id,
            7,
            f"{team_id}-key-{created['user_id']}",
        )
        assert row.expires is not None and row.expires > datetime.now(timezone.utc) + timedelta(days=29)
        assert created["email_status"] == "not_requested" and created["email_not_sent_reason"] is None


async def test_bulk_generate_rerun_skips_members_who_already_have_an_active_key(gateway_client, db, resources, actors):
    team_id = resources.prefix
    owner = actors.keys[Actor.OWNER].user_id
    internal = actors.keys[Actor.INTERNAL_USER].user_id
    await create_scratch_team(db, team_id, organization_id=actors.org_a_id, member_user_ids=[owner, internal])
    request = {"team_id": team_id, "all_members_without_key": True}

    first = await gateway_client.post("/team/key/bulk_generate", headers=_as(actors, Actor.PROXY_ADMIN), json=request)
    assert first.status_code == 200 and len(first.json()["created_keys"]) == 2, first.text
    second = await gateway_client.post("/team/key/bulk_generate", headers=_as(actors, Actor.PROXY_ADMIN), json=request)

    assert second.status_code == 200, second.text
    assert second.json()["created_keys"] == [], second.text
    assert sorted(skipped["user_id"] for skipped in second.json()["skipped_members"]) == sorted([owner, internal])
    assert await _team_key_owners(db, team_id) == sorted([owner, internal])


@pytest.mark.parametrize(
    "dead_key_fields",
    [{"blocked": True}, {"expires": datetime(2020, 1, 1, tzinfo=timezone.utc)}],
    ids=["blocked", "expired"],
)
async def test_bulk_generate_replaces_a_blocked_or_expired_key(dead_key_fields, gateway_client, db, resources, actors):
    team_id = resources.prefix
    owner = actors.keys[Actor.OWNER].user_id
    admin = actors.keys[Actor.PROXY_ADMIN].cleartext
    await create_scratch_team(db, team_id, organization_id=actors.org_a_id, member_user_ids=[owner])
    alias = f"{team_id}-{owner}"
    dead_key = await create_scratch_key(
        gateway_client, admin, team_id, user_id=owner, team_id=team_id, key_alias=alias
    )
    await db.db.litellm_verificationtoken.update(where={"token": hash_token(dead_key)}, data=dead_key_fields)

    resp = await gateway_client.post(
        "/team/key/bulk_generate",
        headers=_as(actors, Actor.PROXY_ADMIN),
        json={"team_id": team_id, "user_ids": [owner], "key_alias_template": f"{team_id}-{{user_id}}"},
    )

    assert resp.status_code == 200, resp.text
    assert resp.json()["failed_members"] == [], resp.text
    assert [(created["user_id"], created["key_alias"]) for created in resp.json()["created_keys"]] == [
        (owner, alias)
    ], resp.text
    assert resp.json()["skipped_members"] == [], resp.text
    dead_row = await db.db.litellm_verificationtoken.find_unique(where={"token": hash_token(dead_key)})
    assert dead_row is not None, "the replaced key must stay in the database"
    assert dead_row.key_alias != alias, "the replaced key must give up the alias its replacement now carries"


async def test_bulk_generate_treats_an_empty_user_ids_as_every_member_without_a_key(
    gateway_client, db, resources, actors
):
    team_id = resources.prefix
    owner = actors.keys[Actor.OWNER].user_id
    await create_scratch_team(db, team_id, organization_id=actors.org_a_id, member_user_ids=[owner])

    resp = await gateway_client.post(
        "/team/key/bulk_generate",
        headers=_as(actors, Actor.PROXY_ADMIN),
        json={"team_id": team_id, "all_members_without_key": True, "user_ids": []},
    )

    assert resp.status_code == 200, resp.text
    assert [created["user_id"] for created in resp.json()["created_keys"]] == [owner], resp.text
    assert await _team_key_owners(db, team_id) == [owner]


async def test_bulk_generate_reports_a_member_who_has_no_user_id(gateway_client, db, resources, actors):
    team_id = resources.prefix
    owner = actors.keys[Actor.OWNER].user_id
    email_only = f"{team_id}@example.com"
    await create_scratch_team(db, team_id, organization_id=actors.org_a_id, member_user_ids=[owner])
    await db.db.litellm_teamtable.update(
        where={"team_id": team_id},
        data={
            "members_with_roles": Json(
                [{"user_id": owner, "role": "user"}, {"user_email": email_only, "role": "user"}]
            )
        },
    )

    resp = await gateway_client.post(
        "/team/key/bulk_generate",
        headers=_as(actors, Actor.PROXY_ADMIN),
        json={"team_id": team_id, "all_members_without_key": True},
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["total_requested"] == 2, resp.text
    assert [created["user_id"] for created in body["created_keys"]] == [owner], resp.text
    assert [(failed["user_id"], failed["user_email"]) for failed in body["failed_members"]] == [
        (None, email_only)
    ], resp.text


async def test_bulk_generate_reports_a_non_member_and_still_serves_the_members(gateway_client, db, resources, actors):
    team_id = resources.prefix
    owner = actors.keys[Actor.OWNER].user_id
    outsider = actors.keys[Actor.CROSS_ORG_USER].user_id
    await create_scratch_team(db, team_id, organization_id=actors.org_a_id, member_user_ids=[owner])

    resp = await gateway_client.post(
        "/team/key/bulk_generate",
        headers=_as(actors, Actor.PROXY_ADMIN),
        json={"team_id": team_id, "user_ids": [outsider, owner, owner]},
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["total_requested"] == 2, resp.text
    assert [created["user_id"] for created in body["created_keys"]] == [owner], resp.text
    assert body["failed_members"] == [
        {"user_id": outsider, "user_email": None, "failed_reason": f"User is not a member of team {team_id}"}
    ], resp.text
    assert await _team_key_owners(db, team_id) == [owner]


async def test_bulk_generate_one_member_failing_does_not_stop_the_rest(gateway_client, db, resources, actors):
    """The first member's alias is already taken by another key, so only that member fails."""
    team_id = resources.prefix
    owner = actors.keys[Actor.OWNER].user_id
    internal = actors.keys[Actor.INTERNAL_USER].user_id
    admin = actors.keys[Actor.PROXY_ADMIN].cleartext
    await create_scratch_team(db, team_id, organization_id=actors.org_a_id, member_user_ids=[owner, internal])
    await create_scratch_key(
        gateway_client, admin, team_id, user_id=actors.keys[Actor.PROXY_ADMIN].user_id, key_alias=f"{team_id}-{owner}"
    )

    resp = await gateway_client.post(
        "/team/key/bulk_generate",
        headers=_as(actors, Actor.PROXY_ADMIN),
        json={"team_id": team_id, "user_ids": [owner, internal], "key_alias_template": team_id + "-{user_id}"},
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert [failed["user_id"] for failed in body["failed_members"]] == [owner], resp.text
    assert [created["user_id"] for created in body["created_keys"]] == [internal], resp.text
    assert await _team_key_owners(db, team_id) == [internal]


async def test_bulk_generate_without_email_configured_still_returns_every_key(gateway_client, db, resources, actors):
    team_id = resources.prefix
    owner = actors.keys[Actor.OWNER].user_id
    await create_scratch_team(db, team_id, organization_id=actors.org_a_id, member_user_ids=[owner])

    resp = await gateway_client.post(
        "/team/key/bulk_generate",
        headers=_as(actors, Actor.PROXY_ADMIN),
        json={"team_id": team_id, "user_ids": [owner], "send_invite_email": True},
    )

    assert resp.status_code == 200, resp.text
    (created,) = resp.json()["created_keys"]
    assert (created["email_status"], created["email_not_sent_reason"]) == ("not_sent", _EMAIL_NOT_CONFIGURED)
    row = await db.db.litellm_verificationtoken.find_unique(where={"token": hash_token(created["key"])})
    assert row is not None and row.user_id == owner


@pytest.mark.parametrize(
    "actor,team_role",
    [
        (Actor.INTERNAL_USER, "member"),
        (Actor.INTERNAL_USER, "nonmember"),
        (Actor.ORG_ADMIN, "nonmember"),
    ],
    ids=["team_member", "non_member", "org_admin_non_member"],
)
async def test_bulk_generate_denies_callers_who_do_not_administer_the_team(
    actor, team_role, gateway_client, db, resources, actors
):
    team_id = resources.prefix
    owner = actors.keys[Actor.OWNER].user_id
    members = [owner, actors.keys[actor].user_id] if team_role == "member" else [owner]
    await create_scratch_team(db, team_id, organization_id=actors.org_a_id, member_user_ids=members)

    resp = await gateway_client.post(
        "/team/key/bulk_generate",
        headers=_as(actors, actor),
        json={"team_id": team_id, "all_members_without_key": True},
    )

    assert resp.status_code in (401, 403), resp.text
    assert "sk-" not in resp.text, "a denied caller received key material"
    assert await _team_key_owners(db, team_id) == []


async def test_bulk_generate_team_admin_without_create_member_keys_only_gets_their_own_key(
    gateway_client, db, resources, actors
):
    """`create_member_keys` is off by default, so /key/generate's own rule refuses the other member's key."""
    team_id = resources.prefix
    team_admin = actors.keys[Actor.INTERNAL_USER].user_id
    owner = actors.keys[Actor.OWNER].user_id
    await create_scratch_team(
        db, team_id, organization_id=actors.org_a_id, admin_user_ids=[team_admin], member_user_ids=[owner]
    )

    resp = await gateway_client.post(
        "/team/key/bulk_generate",
        headers=_as(actors, Actor.INTERNAL_USER),
        json={"team_id": team_id, "all_members_without_key": True},
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert [created["user_id"] for created in body["created_keys"]] == [team_admin], resp.text
    assert [failed["user_id"] for failed in body["failed_members"]] == [owner], resp.text
    assert await _team_key_owners(db, team_id) == [team_admin]


async def test_bulk_generate_team_admin_without_create_member_keys_cannot_take_a_members_alias(
    gateway_client, db, resources, actors
):
    team_id = resources.prefix
    team_admin = actors.keys[Actor.INTERNAL_USER].user_id
    owner = actors.keys[Actor.OWNER].user_id
    admin = actors.keys[Actor.PROXY_ADMIN].cleartext
    await create_scratch_team(
        db, team_id, organization_id=actors.org_a_id, admin_user_ids=[team_admin], member_user_ids=[owner]
    )
    alias = f"{team_id}-{owner}"
    blocked_key = await create_scratch_key(
        gateway_client, admin, team_id, user_id=owner, team_id=team_id, key_alias=alias
    )
    await db.db.litellm_verificationtoken.update(where={"token": hash_token(blocked_key)}, data={"blocked": True})

    resp = await gateway_client.post(
        "/team/key/bulk_generate",
        headers=_as(actors, Actor.INTERNAL_USER),
        json={"team_id": team_id, "user_ids": [owner], "key_alias_template": f"{team_id}-{{user_id}}"},
    )

    assert resp.status_code == 200, resp.text
    assert [failed["user_id"] for failed in resp.json()["failed_members"]] == [owner], resp.text
    blocked_row = await db.db.litellm_verificationtoken.find_unique(where={"token": hash_token(blocked_key)})
    assert blocked_row is not None, "the member's blocked key must stay in the database"
    assert blocked_row.key_alias == alias, "a refused caller must not change the alias on another member's key"


async def test_bulk_generate_team_admin_with_create_member_keys_gets_a_key_for_every_member(
    gateway_client, db, resources, actors
):
    team_id = resources.prefix
    team_admin = actors.keys[Actor.INTERNAL_USER].user_id
    owner = actors.keys[Actor.OWNER].user_id
    await create_scratch_team(
        db, team_id, organization_id=actors.org_a_id, admin_user_ids=[team_admin], member_user_ids=[owner]
    )

    with team_admin_permissions(db.gateway, ("create_member_keys",)):
        resp = await gateway_client.post(
            "/team/key/bulk_generate",
            headers=_as(actors, Actor.INTERNAL_USER),
            json={"team_id": team_id, "all_members_without_key": True},
        )

    assert resp.status_code == 200, resp.text
    assert resp.json()["failed_members"] == [], resp.text
    assert await _team_key_owners(db, team_id) == sorted([team_admin, owner])


@pytest.mark.parametrize(
    "body",
    [
        {"all_members_without_key": True, "key_fields": {"user_id": "someone-else"}},
        {"all_members_without_key": True, "key_alias_template": "same-alias-for-everyone"},
        {"all_members_without_key": True, "user_ids": ["u1"]},
        {},
        {"user_ids": [f"u{i}" for i in range(501)]},
    ],
    ids=["ownership_field_in_key_fields", "alias_without_user_id", "both_selectors", "no_selector", "over_500"],
)
async def test_bulk_generate_rejects_an_invalid_request_before_creating_keys(
    body, gateway_client, db, resources, actors
):
    team_id = resources.prefix
    await create_scratch_team(
        db, team_id, organization_id=actors.org_a_id, member_user_ids=[actors.keys[Actor.OWNER].user_id]
    )

    resp = await gateway_client.post(
        "/team/key/bulk_generate", headers=_as(actors, Actor.PROXY_ADMIN), json={"team_id": team_id, **body}
    )

    assert resp.status_code in (400, 422), resp.text
    assert await _team_key_owners(db, team_id) == []
