import os
from datetime import datetime, timedelta, timezone
from itertools import chain
from pathlib import Path
from typing import Final

import pytest

from litellm.proxy.utils import hash_token
from litellm.repositories.table_repositories import DeletedVerificationTokenRepository
from litellm.repositories.verification_token_repository import VerificationTokenRepository
from tests.integration._support.actors import (
    Actor,
    ManagementDatabase,
    ScratchResources,
    create_scratch_key,
)
from tests.integration._support.client import Gateway, Scenario, list_value, object_value, string_value
from tests.integration._support.database_relay import execution_counting_relay
from tests.integration._support.process import owned_proxy, proxy_database_environment

pytestmark = pytest.mark.asyncio(loop_scope="session")


# Pinned default visibility for /key/list (no filter params): each actor's
# expected set of seeded actor keys.
_VISIBILITY = {
    Actor.PROXY_ADMIN: frozenset(Actor),
    Actor.ORG_ADMIN: frozenset({Actor.ORG_ADMIN}),
    Actor.TEAM_ADMIN: frozenset({Actor.TEAM_ADMIN}),
    Actor.INTERNAL_USER: frozenset({Actor.INTERNAL_USER}),
    Actor.OWNER: frozenset({Actor.OWNER}),
    Actor.UNRELATED_SAME_ORG: frozenset({Actor.UNRELATED_SAME_ORG}),
    Actor.CROSS_ORG_USER: frozenset({Actor.CROSS_ORG_USER}),
    Actor.SERVICE_ACCOUNT: frozenset({Actor.SERVICE_ACCOUNT}),
}


async def _all_visible_hashes(gateway_client, caller_cleartext) -> set:
    """Walk every /key/list page — size is capped at 100 by the endpoint, so a
    single request can truncate PROXY_ADMIN's view on a non-fresh DB."""
    hashes: set = set()
    page = 1
    while True:
        resp = await gateway_client.get(
            f"/key/list?page={page}&size=100",
            headers={"Authorization": f"Bearer {caller_cleartext}"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        for entry in body.get("keys", []):
            tok = entry.get("token") if isinstance(entry, dict) else entry
            if tok:
                hashes.add(tok)
        if page >= (body.get("total_pages") or 1):
            return hashes
        page += 1


@pytest.mark.parametrize(
    "actor,expected_visible",
    list(_VISIBILITY.items()),
    ids=[a.value for a in _VISIBILITY],
)
async def test_key_list_visibility(actor: Actor, expected_visible: frozenset[Actor], gateway_client, actors):
    caller = actors.keys[actor]
    hashed_to_actor = {actors.keys[a].hashed: a for a in Actor}

    returned_hashes = await _all_visible_hashes(gateway_client, caller.cleartext)
    visible_seeded = {hashed_to_actor[h] for h in returned_hashes if h in hashed_to_actor}
    assert visible_seeded == set(expected_visible), (
        f"{actor.value}: expected {sorted(a.value for a in expected_visible)}, "
        f"got {sorted(a.value for a in visible_seeded)}"
    )


async def _list_hashes(gateway_client, caller_cleartext: str, query: str) -> set:
    resp = await gateway_client.get(
        f"/key/list?{query}&size=100",
        headers={"Authorization": f"Bearer {caller_cleartext}"},
    )
    assert resp.status_code == 200, resp.text
    hashes: set = set()
    for entry in resp.json().get("keys", []):
        tok = entry.get("token") if isinstance(entry, dict) else entry
        if tok:
            hashes.add(tok)
    return hashes


async def test_key_list_reads_permissions_in_bulk_and_keeps_each_keys_restrictions(
    gateway: Gateway, scenario: Scenario, tmp_path: Path
) -> None:
    team: Final = scenario.team()
    restricted: Final = {
        hash_token(scenario.key(team_id=team, object_permission={"blocked_tools": [tool]})): [tool]
        for tool in ("lookup", "report", "upload", "edit", "archive")
    }
    expected: Final = {**restricted, hash_token(scenario.key(team_id=team)): []}
    ids: Final = gateway.rows(
        'SELECT object_permission_id FROM "LiteLLM_VerificationToken" '
        "WHERE team_id = %s AND object_permission_id IS NOT NULL",
        (team,),
    )
    markers: Final = (team.encode(), *(string_value(row["object_permission_id"]).encode() for row in ids))
    database: Final = proxy_database_environment().get("DATABASE_URL", os.environ["DATABASE_URL"])
    with (
        execution_counting_relay(database, markers, include_parameters=True) as (relay, url),
        owned_proxy(
            gateway,
            tmp_path,
            {"DATABASE_URL": url},
            remove_environment=("DATABASE_URL_READ_REPLICA",),
            database_setup=(),
        ) as proxy,
    ):
        params: Final = {"team_id": team, "return_full_object": "true"}
        before: Final = relay.executions
        first: Final = proxy.get("/key/list", {**params, "size": "1"})
        middle: Final = relay.executions
        page: Final = proxy.get("/key/list", {**params, "size": str(len(expected))})
        after: Final = relay.executions
        entries: Final = tuple(object_value(row) for row in list_value(page["keys"]))
        assert first["total_count"] == page["total_count"] == len(expected)
        assert list_value(first["keys"]) == list_value(page["keys"])[:1]
        assert {
            string_value(row["token"]): object_value(row["object_permission"] or {}).get("blocked_tools") or []
            for row in entries
        } == expected
        assert middle > before
        assert 0 < after - middle <= middle - before + 1


async def test_key_list_admin_key_alias_substring_match(gateway_client, resources, actors):
    """A PROXY_ADMIN's key_alias filter is a case-insensitive substring match
    when substring_matching=true is requested (the dashboard search box); a
    narrower fragment selects the subset whose alias contains it. Substring
    matching is opt-in: without the flag the filter is exact (see
    test_key_list_admin_key_alias_exact_without_substring_flag)."""
    admin = actors.keys[Actor.PROXY_ADMIN]
    a = await create_scratch_key(
        gateway_client,
        admin.cleartext,
        resources.prefix,
        user_id=admin.user_id,
        key_alias=f"{resources.prefix}-sub-a",
    )
    b = await create_scratch_key(
        gateway_client,
        admin.cleartext,
        resources.prefix,
        user_id=admin.user_id,
        key_alias=f"{resources.prefix}-sub-b",
    )
    seeded = {hash_token(a), hash_token(b)}

    broad = await _list_hashes(
        gateway_client,
        admin.cleartext,
        f"key_alias={resources.prefix}-sub&substring_matching=true",
    )
    assert broad & seeded == seeded

    narrow = await _list_hashes(
        gateway_client,
        admin.cleartext,
        f"key_alias={resources.prefix}-sub-a&substring_matching=true",
    )
    assert narrow & seeded == {hash_token(a)}


async def test_key_list_admin_key_alias_exact_without_substring_flag(gateway_client, resources, actors):
    """Regression guard for the prior exact-match contract: without
    substring_matching, even a PROXY_ADMIN's key_alias filter is exact, so a
    fragment of a seeded alias does not select it."""
    admin = actors.keys[Actor.PROXY_ADMIN]
    full_alias = f"{resources.prefix}-exactflag"
    key = await create_scratch_key(
        gateway_client,
        admin.cleartext,
        resources.prefix,
        user_id=admin.user_id,
        key_alias=full_alias,
    )
    key_hash = hash_token(key)

    exact = await _list_hashes(gateway_client, admin.cleartext, f"key_alias={full_alias}")
    assert key_hash in exact

    fragment = await _list_hashes(gateway_client, admin.cleartext, f"key_alias={resources.prefix}-exactfla")
    assert key_hash not in fragment


async def test_key_list_non_admin_key_alias_is_exact_match(gateway_client, resources, actors):
    """A non-admin's key_alias filter is exact-match only — substring filtering
    is restricted to admins. The full alias matches; a fragment does not."""
    caller = actors.keys[Actor.INTERNAL_USER]
    alias = f"{resources.prefix}-exact"
    key = await create_scratch_key(
        gateway_client,
        actors.keys[Actor.PROXY_ADMIN].cleartext,
        resources.prefix,
        user_id=caller.user_id,
        key_alias=alias,
    )
    key_hash = hash_token(key)

    exact = await _list_hashes(gateway_client, caller.cleartext, f"key_alias={alias}")
    assert key_hash in exact

    fragment = await _list_hashes(gateway_client, caller.cleartext, f"key_alias={resources.prefix}-exac")
    assert key_hash not in fragment


async def test_key_list_team_id_filter(gateway_client, resources, actors):
    """A team_id filter narrows the listing to keys of that team."""
    admin = actors.keys[Actor.PROXY_ADMIN]
    team_key = await create_scratch_key(
        gateway_client,
        admin.cleartext,
        resources.prefix,
        user_id=actors.keys[Actor.OWNER].user_id,
        team_id=actors.team_alpha_id,
        key_alias=f"{resources.prefix}-team",
    )
    no_team_key = await create_scratch_key(
        gateway_client,
        admin.cleartext,
        resources.prefix,
        user_id=admin.user_id,
        key_alias=f"{resources.prefix}-noteam",
    )

    hashes = await _list_hashes(gateway_client, admin.cleartext, f"team_id={actors.team_alpha_id}")
    assert hash_token(team_key) in hashes
    assert hash_token(no_team_key) not in hashes


async def test_key_list_non_admin_cannot_filter_other_team(gateway_client, actors):
    """A non-admin filtering by a team it does not belong to is rejected 403."""
    resp = await gateway_client.get(
        f"/key/list?team_id={actors.team_beta_id}",
        headers={"Authorization": f"Bearer {actors.keys[Actor.INTERNAL_USER].cleartext}"},
    )
    assert resp.status_code == 403, resp.text


@pytest.mark.parametrize(
    "field", ("expires", "last_active", "budget_reset_at", "total_spend", "tpm_limit", "rpm_limit")
)
@pytest.mark.parametrize("direction", ("asc", "desc"))
@pytest.mark.parametrize("deleted", (False, True), ids=("live", "deleted"))
async def test_key_list_sorts_across_pages_with_nulls_last(
    field: str,
    direction: str,
    deleted: bool,
    gateway: Gateway,
    scenario: Scenario,
    db: ManagementDatabase,
    resources: ScratchResources,
) -> None:
    team_admin: Final = scenario.user(user_role="internal_user")
    owner: Final = scenario.user(user_role="internal_user")
    team_id: Final = scenario.team(
        members_with_roles=[{"user_id": team_admin, "role": "admin"}, {"user_id": owner, "role": "user"}]
    )
    team_admin_key: Final = scenario.key(user_id=team_admin)
    table: Final = (
        DeletedVerificationTokenRepository(db.prisma).table if deleted else VerificationTokenRepository(db.prisma).table
    )
    values: Final = (20, 3, 3, 100, 0 if field == "total_spend" else None)
    tokens: Final = tuple(hash_token(f"{resources.prefix}-{index}") for index in range(len(values)))
    rows: Final = [
        {
            "token": token,
            "key_alias": resources.prefix,
            "team_id": team_id,
            "user_id": owner,
            field: (
                datetime(2030, 1, 1, tzinfo=timezone.utc) + timedelta(days=value)
                if field in ("expires", "last_active", "budget_reset_at") and value is not None
                else value
            ),
        }
        for token, value in zip(tokens, values, strict=True)
    ]
    await table.create_many(rows)
    try:
        valued: Final = tuple((value, token) for value, token in zip(values, tokens, strict=True) if value is not None)
        expected: Final = [
            token
            for _, token in sorted(valued, key=lambda item: (item[0] if direction == "asc" else -item[0], item[1]))
        ] + [token for value, token in zip(values, tokens, strict=True) if value is None]
        for caller in (gateway.key, team_admin_key):
            pages: Final = [
                gateway.client.get(
                    "/key/list",
                    headers={"Authorization": f"Bearer {caller}"},
                    params={
                        "key_alias": resources.prefix,
                        "team_id": team_id,
                        "include_team_keys": "true",
                        "sort_by": field,
                        "sort_order": direction,
                        "size": "2",
                        "page": str(page),
                        **({"status": "deleted"} if deleted else {}),
                    },
                )
                for page in (1, 2, 3)
            ]
            assert all(page.status_code == 200 for page in pages), [page.text for page in pages]
            assert all(page.json()["total_count"] == len(tokens) for page in pages)
            assert list(chain.from_iterable(page.json()["keys"] for page in pages)) == expected
    finally:
        await table.delete_many(where={"token": {"in": tokens}})


@pytest.mark.parametrize("field", ("spend", "max_budget", "created_at", "updated_at", "key_alias"))
@pytest.mark.parametrize("direction", ("asc", "desc"))
@pytest.mark.parametrize("deleted", (False, True), ids=("live", "deleted"))
async def test_key_list_returns_each_tied_key_once_across_pages(
    field: str,
    direction: str,
    deleted: bool,
    gateway: Gateway,
    db: ManagementDatabase,
    resources: ScratchResources,
) -> None:
    table: Final = (
        DeletedVerificationTokenRepository(db.prisma).table if deleted else VerificationTokenRepository(db.prisma).table
    )
    tokens: Final = sorted(hash_token(f"{resources.prefix}-{index}") for index in range(6))
    tied_time: Final = datetime(2030, 1, 1, tzinfo=timezone.utc)
    await table.create_many(
        [
            {
                "token": token,
                "key_alias": resources.prefix,
                "spend": 0,
                "max_budget": 10,
                "created_at": tied_time,
                "updated_at": tied_time,
            }
            for token in reversed(tokens)
        ]
    )
    try:
        pages: Final = [
            gateway.client.get(
                "/key/list",
                headers={"Authorization": f"Bearer {gateway.key}"},
                params={
                    "key_alias": resources.prefix,
                    "sort_by": field,
                    "sort_order": direction,
                    "size": "2",
                    "page": str(page),
                    **({"status": "deleted"} if deleted else {}),
                },
            )
            for page in (1, 2, 3)
        ]
        assert all(page.status_code == 200 for page in pages), [page.text for page in pages]
        assert list(chain.from_iterable(page.json()["keys"] for page in pages)) == tokens
    finally:
        await table.delete_many(where={"token": {"in": tokens}})


@pytest.mark.parametrize("field", ("spend", "user_id"))
async def test_key_list_returns_each_archive_of_one_token_once_across_pages(
    field: str, gateway: Gateway, db: ManagementDatabase, resources: ScratchResources
) -> None:
    table: Final = DeletedVerificationTokenRepository(db.prisma).table
    token: Final = hash_token(resources.prefix)
    ids: Final = sorted(f"{resources.prefix}-{index}" for index in range(6))
    await table.create_many(
        [{"id": row_id, "token": token, "key_alias": resources.prefix, "spend": 0} for row_id in reversed(ids)]
    )
    try:
        pages: Final = [
            gateway.client.get(
                "/key/list",
                headers={"Authorization": f"Bearer {gateway.key}"},
                params={
                    "key_alias": resources.prefix,
                    "status": "deleted",
                    "sort_by": field,
                    "return_full_object": "true",
                    "size": "2",
                    "page": str(page),
                },
            )
            for page in (1, 2, 3)
        ]
        assert all(page.status_code == 200 for page in pages), [page.text for page in pages]
        keys: Final = chain.from_iterable(page.json()["keys"] for page in pages)
        assert [key["id"] for key in keys] == ids
    finally:
        await table.delete_many(where={"token": token})


@pytest.mark.parametrize(("direction", "owned"), (("asc", ("amy", "zoe")), ("desc", ("zoe", "amy"))))
@pytest.mark.parametrize("deleted", (False, True), ids=("live", "deleted"))
async def test_key_list_sorts_empty_and_null_owners_last(
    direction: str,
    owned: tuple[str, str],
    deleted: bool,
    gateway: Gateway,
    db: ManagementDatabase,
    resources: ScratchResources,
) -> None:
    table: Final = (
        DeletedVerificationTokenRepository(db.prisma).table if deleted else VerificationTokenRepository(db.prisma).table
    )
    owners: Final = {
        hash_token(f"{resources.prefix}-{index}"): owner
        for index, owner in enumerate(("zoe", "", None, "amy", "", None, ""))
    }
    await table.create_many(
        [{"token": token, "key_alias": resources.prefix, "user_id": owner} for token, owner in owners.items()]
    )
    try:
        expected: Final = [
            *sorted((token for token, owner in owners.items() if owner), key=lambda token: owned.index(owners[token])),
            *sorted(token for token, owner in owners.items() if not owner),
        ]
        for size in (1, 2, 3, 100):
            pages: Final = [
                gateway.client.get(
                    "/key/list",
                    headers={"Authorization": f"Bearer {gateway.key}"},
                    params={
                        "key_alias": resources.prefix,
                        "sort_by": "user_id",
                        "sort_order": direction,
                        "size": str(size),
                        "page": str(page),
                        **({"status": "deleted"} if deleted else {}),
                    },
                )
                for page in range(1, len(owners) // size + 2)
            ]
            assert all(page.status_code == 200 for page in pages), [page.text for page in pages]
            assert all(page.json()["total_count"] == len(owners) for page in pages)
            assert list(chain.from_iterable(page.json()["keys"] for page in pages)) == expected
    finally:
        await table.delete_many(where={"token": {"in": list(owners)}})
