import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from typing import Final, LiteralString

import httpx
import pytest
from integration._support.client import (
    Gateway,
    Scenario,
    delete_key_if_present,
    object_value,
    string_value,
)
from integration._support.database import read_rows, write_rows
from integration._support.mcp import peer_of, register_mcp
from integration._support.mcp_grants import create_toolset
from pydantic import BaseModel, JsonValue

PERMISSION_ERROR: Final = "team_member_permission_error"


class _ObservedRequest(BaseModel):
    body: dict[str, JsonValue]


class _Observations(BaseModel):
    requests: list[_ObservedRequest]


class _TeamPermissions(BaseModel):
    team_id: str
    team_member_permissions: list[str] | None = None


class _PermissionsList(BaseModel):
    team_id: str
    team_member_permissions: list[str]


class _TeamPermissionRow(BaseModel):
    team_id: str
    team_member_permissions: list[str] | None = None


class _BulkPermissionsUpdate(BaseModel):
    message: str
    teams_updated: int
    permissions_appended: list[str] | None = None


class _GeneratedKey(BaseModel):
    key: str


class _Error(BaseModel):
    type: str


class _ErrorResponse(BaseModel):
    error: _Error


class _HTTPErrorDetail(BaseModel):
    error: str


class _HTTPErrorResponse(BaseModel):
    detail: _HTTPErrorDetail


@pytest.fixture
def upstream(gateway: Gateway) -> Iterator[httpx.Client]:
    with httpx.Client(base_url=gateway.upstream_url, timeout=15, trust_env=False) as client:
        response: Final = client.delete("/__observations")
        assert response.status_code == 204, response.text
        yield client


@dataclass(frozen=True, slots=True)
class Member:
    team_id: str
    team_key: str
    member_key: str


def _member(scenario: Scenario, permissions: list[JsonValue] | None) -> Member:
    team_id: Final = scenario.team() if permissions is None else scenario.team(team_member_permissions=permissions)
    team_key: Final = scenario.key(team_id=team_id, metadata={"owner": "team"})
    member: Final = scenario.member(team_id)
    return Member(team_id, team_key, scenario.key(user_id=member))


def _team_key_row(key: str) -> list[dict[str, JsonValue]]:
    return read_rows(
        'SELECT team_id, metadata FROM "LiteLLM_VerificationToken" WHERE token = %s',
        (sha256(key.encode()).hexdigest(),),
    )


def _update_team_key(proxy: Gateway, member: Member, owner: str) -> httpx.Response:
    return proxy.request(
        "POST",
        "/key/update",
        {"key": member.team_key, "team_id": member.team_id, "metadata": {"owner": owner}},
        key=member.member_key,
    )


def _team_key_count(team_id: str) -> int:
    return len(read_rows('SELECT token FROM "LiteLLM_VerificationToken" WHERE team_id = %s', (team_id,)))


def _refused(response: httpx.Response, status: int, error_type: str | None = None) -> None:
    assert response.status_code == status, response.text
    if error_type is not None:
        assert object_value(response.json()["error"])["type"] == error_type, response.text


def _observed_models(upstream: httpx.Client) -> tuple[str, ...]:
    response: Final = upstream.get("/__observations")
    assert response.status_code == 200, response.text
    observations: Final = _Observations.model_validate_json(response.text)
    return tuple(string_value(request.body["model"]) for request in observations.requests)


def _permissions(gateway: Gateway, team_id: str) -> _PermissionsList:
    response: Final = gateway.request("GET", "/team/permissions_list", params={"team_id": team_id})
    assert response.status_code == 200, response.text
    return _PermissionsList.model_validate_json(response.text)


def _team_permission_rows(team_ids: tuple[str, ...]) -> tuple[_TeamPermissionRow, ...]:
    return tuple(
        _TeamPermissionRow.model_validate(row)
        for row in read_rows(
            'SELECT team_id, team_member_permissions FROM "LiteLLM_TeamTable" WHERE team_id = ANY(%s) ORDER BY team_id',
            (list(team_ids),),
        )
    )


def _restore_team_permissions(team_id: str, permissions: list[str] | None) -> None:
    if permissions is None:
        write_rows(
            'UPDATE "LiteLLM_TeamTable" SET team_member_permissions = NULL WHERE team_id = %s',
            (team_id,),
        )
        return
    write_rows(
        'UPDATE "LiteLLM_TeamTable" SET team_member_permissions = ARRAY(SELECT jsonb_array_elements_text(%s::jsonb)) WHERE team_id = %s',
        (json.dumps(permissions), team_id),
    )


def test_permissions_update_persists_requested_member_permissions(gateway: Gateway, upstream: httpx.Client) -> None:
    with gateway.scenario() as scenario:
        team: Final = scenario.team()
        requested: Final = ["/key/generate", "/key/info"]
        updated: Final = gateway.request(
            "POST",
            "/team/permissions_update",
            {"team_id": team, "team_member_permissions": requested},
        )
        assert updated.status_code == 200, updated.text
        response: Final = _TeamPermissions.model_validate_json(updated.text)
        assert response.team_id == team, updated.text
        assert response.team_member_permissions == requested, updated.text
        readback: Final = _permissions(gateway, team)
        assert readback.team_member_permissions == requested, repr(readback)
        assert read_rows(
            'SELECT team_member_permissions FROM "LiteLLM_TeamTable" WHERE team_id = %s',
            (team,),
        ) == [{"team_member_permissions": requested}], updated.text
        observed: Final = _observed_models(upstream)
        assert observed == (), repr(observed)


def test_permissions_update_grants_and_revokes_key_generate_and_key_update_for_a_warmed_member_on_both_proxies(
    gateway: Gateway, peer: Gateway, upstream: httpx.Client
) -> None:
    with gateway.scenario() as scenario:
        team: Final = scenario.team()
        member: Final = scenario.member(team)
        member_key: Final = scenario.key(user_id=member)
        team_key: Final = scenario.key(team_id=team, metadata={"owner": "team"})
        holder: Final = Member(team, team_key, member_key)
        denied_gateway: Final = gateway.request("POST", "/key/generate", {"team_id": team}, key=member_key)
        _refused(denied_gateway, 401, PERMISSION_ERROR)
        denied_peer: Final = peer.request("POST", "/key/generate", {"team_id": team}, key=member_key)
        _refused(denied_peer, 401, PERMISSION_ERROR)
        _refused(_update_team_key(gateway, holder, "member before grant"), 401, PERMISSION_ERROR)
        _refused(_update_team_key(peer, holder, "member before grant"), 401, PERMISSION_ERROR)
        assert _team_key_row(team_key) == [{"team_id": team, "metadata": {"owner": "team"}}]

        granted_permissions: Final = ["/key/generate", "/key/info", "/key/update"]
        granted: Final = gateway.request(
            "POST",
            "/team/permissions_update",
            {"team_id": team, "team_member_permissions": granted_permissions},
        )
        assert granted.status_code == 200, granted.text
        added: Final = _permissions(gateway, team)
        assert added.team_member_permissions == granted_permissions, repr(added)
        assert read_rows(
            'SELECT team_member_permissions FROM "LiteLLM_TeamTable" WHERE team_id = %s',
            (team,),
        ) == [{"team_member_permissions": granted_permissions}], granted.text
        generated_gateway: Final = gateway.request("POST", "/key/generate", {"team_id": team}, key=member_key)
        assert generated_gateway.status_code == 200, generated_gateway.text
        gateway_key: Final = _GeneratedKey.model_validate_json(generated_gateway.text).key
        scenario.cleanups.callback(delete_key_if_present, gateway, gateway_key)
        generated_peer: Final = peer.request("POST", "/key/generate", {"team_id": team}, key=member_key)
        assert generated_peer.status_code == 200, generated_peer.text
        peer_key: Final = _GeneratedKey.model_validate_json(generated_peer.text).key
        scenario.cleanups.callback(delete_key_if_present, gateway, peer_key)
        updated_gateway: Final = _update_team_key(gateway, holder, "member via gateway")
        assert updated_gateway.status_code == 200, updated_gateway.text
        assert _team_key_row(team_key) == [{"team_id": team, "metadata": {"owner": "member via gateway"}}]
        updated_peer: Final = _update_team_key(peer, holder, "member via peer")
        assert updated_peer.status_code == 200, updated_peer.text
        assert _team_key_row(team_key) == [{"team_id": team, "metadata": {"owner": "member via peer"}}]

        revoked_permissions: Final = ["/key/info"]
        revoked: Final = gateway.request(
            "POST",
            "/team/permissions_update",
            {"team_id": team, "team_member_permissions": revoked_permissions},
        )
        assert revoked.status_code == 200, revoked.text
        revoked_readback: Final = _permissions(gateway, team)
        assert revoked_readback.team_member_permissions == revoked_permissions, repr(revoked_readback)
        assert read_rows(
            'SELECT team_member_permissions FROM "LiteLLM_TeamTable" WHERE team_id = %s',
            (team,),
        ) == [{"team_member_permissions": revoked_permissions}], revoked.text
        _refused(_update_team_key(gateway, holder, "member after revoke"), 401, PERMISSION_ERROR)
        _refused(_update_team_key(peer, holder, "member after revoke"), 401, PERMISSION_ERROR)
        assert _team_key_row(team_key) == [{"team_id": team, "metadata": {"owner": "member via peer"}}]
        revoked_gateway: Final = gateway.request("POST", "/key/generate", {"team_id": team}, key=member_key)
        _refused(revoked_gateway, 401, PERMISSION_ERROR)
        revoked_peer: Final = peer.request("POST", "/key/generate", {"team_id": team}, key=member_key)
        _refused(revoked_peer, 401, PERMISSION_ERROR)
        observed: Final = _observed_models(upstream)
        assert observed == (), repr(observed)


def test_permissions_bulk_update_appends_only_to_the_listed_teams(
    gateway: Gateway, peer: Gateway, upstream: httpx.Client
) -> None:
    with gateway.scenario() as scenario:
        listed: Final = _member(scenario, ["/key/info"])
        team_two: Final = scenario.team(team_member_permissions=["/key/info", "/key/update"])
        team_three_permission: Final = "/team/daily/activity"
        team_three: Final = _member(scenario, [team_three_permission])
        unlisted: Final = _member(scenario, ["/key/info"])
        team_ids: Final = (listed.team_id, team_two, team_three.team_id, unlisted.team_id)
        for proxy in (gateway, peer):
            for member in (listed, team_three, unlisted):
                _refused(_update_team_key(proxy, member, "member before bulk"), 401, PERMISSION_ERROR)
        before_non_admin: Final = _team_permission_rows(team_ids)
        caller: Final = scenario.user(user_role="internal_user")
        caller_key: Final = scenario.key(user_id=caller, allowed_routes=["/team/permissions_bulk_update"])
        denied: Final = gateway.request(
            "POST",
            "/team/permissions_bulk_update",
            {"permissions": ["/key/update"], "team_ids": [listed.team_id, team_two]},
            key=caller_key,
        )
        assert denied.status_code == 403, denied.text
        assert _HTTPErrorResponse.model_validate_json(denied.text) == _HTTPErrorResponse(
            detail=_HTTPErrorDetail(error="Only proxy admins can bulk-update team permissions")
        ), denied.text
        after_denied: Final = _team_permission_rows(team_ids)
        assert after_denied == before_non_admin, repr(after_denied)

        selected: Final = gateway.request(
            "POST",
            "/team/permissions_bulk_update",
            {"permissions": ["/key/update"], "team_ids": [listed.team_id, team_two, team_three.team_id]},
        )
        assert selected.status_code == 200, selected.text
        selected_response: Final = _BulkPermissionsUpdate.model_validate_json(selected.text)
        assert selected_response == _BulkPermissionsUpdate(
            message="Team permissions updated successfully",
            teams_updated=2,
            permissions_appended=["/key/update"],
        ), selected.text
        selected_rows: Final = _team_permission_rows(team_ids)
        assert tuple(sorted(selected_rows, key=lambda row: row.team_id)) == tuple(
            sorted(
                (
                    _TeamPermissionRow(team_id=listed.team_id, team_member_permissions=["/key/info", "/key/update"]),
                    _TeamPermissionRow(team_id=team_two, team_member_permissions=["/key/info", "/key/update"]),
                    _TeamPermissionRow(
                        team_id=team_three.team_id,
                        team_member_permissions=["/key/update", team_three_permission],
                    ),
                    _TeamPermissionRow(team_id=unlisted.team_id, team_member_permissions=["/key/info"]),
                ),
                key=lambda row: row.team_id,
            )
        ), repr(selected_rows)
        listed_readback: Final = _permissions(gateway, listed.team_id)
        assert listed_readback.team_member_permissions == ["/key/info", "/key/update"], repr(listed_readback)
        team_three_readback: Final = _permissions(gateway, team_three.team_id)
        assert team_three_readback.team_member_permissions == ["/key/update", team_three_permission], repr(
            team_three_readback
        )
        unlisted_readback: Final = _permissions(gateway, unlisted.team_id)
        assert unlisted_readback.team_member_permissions == ["/key/info"], repr(unlisted_readback)

        gateway_update: Final = _update_team_key(gateway, listed, "member via gateway")
        assert gateway_update.status_code == 200, gateway_update.text
        assert _team_key_row(listed.team_key) == [
            {"team_id": listed.team_id, "metadata": {"owner": "member via gateway"}}
        ], gateway_update.text
        peer_update: Final = _update_team_key(peer, listed, "member via peer")
        assert peer_update.status_code == 200, peer_update.text
        assert _team_key_row(listed.team_key) == [
            {"team_id": listed.team_id, "metadata": {"owner": "member via peer"}}
        ], peer_update.text
        for proxy in (gateway, peer):
            _refused(_update_team_key(proxy, unlisted, "unlisted member"), 401, PERMISSION_ERROR)
        assert _team_key_row(unlisted.team_key) == [{"team_id": unlisted.team_id, "metadata": {"owner": "team"}}]

        all_before: Final = tuple(
            _TeamPermissionRow.model_validate(row)
            for row in read_rows(
                'SELECT team_id, team_member_permissions FROM "LiteLLM_TeamTable" ORDER BY team_id',
                (),
            )
        )
        for row in all_before:
            if row.team_id not in team_ids and "/key/update" not in (row.team_member_permissions or []):
                scenario.cleanups.callback(_restore_team_permissions, row.team_id, row.team_member_permissions)
        missing: Final = tuple(
            row.team_id for row in all_before if "/key/update" not in (row.team_member_permissions or [])
        )
        all_updated: Final = gateway.request(
            "POST",
            "/team/permissions_bulk_update",
            {"permissions": ["/key/update"], "apply_to_all_teams": True},
        )
        assert all_updated.status_code == 200, all_updated.text
        all_response: Final = _BulkPermissionsUpdate.model_validate_json(all_updated.text)
        assert all_response == _BulkPermissionsUpdate(
            message="Team permissions updated successfully",
            teams_updated=len(missing),
            permissions_appended=["/key/update"],
        ), all_updated.text
        all_after: Final = tuple(
            _TeamPermissionRow.model_validate(row)
            for row in read_rows(
                'SELECT team_id, team_member_permissions FROM "LiteLLM_TeamTable" ORDER BY team_id',
                (),
            )
        )
        assert tuple(row.team_id for row in all_after) == tuple(row.team_id for row in all_before), repr(all_after)
        assert all("/key/update" in (row.team_member_permissions or []) for row in all_after), repr(all_after)
        unlisted_after_all: Final = _update_team_key(peer, unlisted, "unlisted member after all teams")
        assert unlisted_after_all.status_code == 200, unlisted_after_all.text
        assert _team_key_row(unlisted.team_key) == [
            {"team_id": unlisted.team_id, "metadata": {"owner": "unlisted member after all teams"}}
        ], unlisted_after_all.text
        observed: Final = _observed_models(upstream)
        assert observed == (), repr(observed)


def test_default_member_permissions_only_allow_reading_team_keys(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        member: Final = _member(scenario, None)
        generated: Final = gateway.request("POST", "/key/generate", {"team_id": member.team_id}, key=member.member_key)
        _refused(generated, 401, PERMISSION_ERROR)
        updated: Final = gateway.request(
            "POST",
            "/key/update",
            {"key": member.team_key, "team_id": "ATTACKER_TEAM_ID", "metadata": {"owner": "member"}},
            key=member.member_key,
        )
        _refused(updated, 401, PERMISSION_ERROR)
        _refused(gateway.request("POST", "/key/delete", {"keys": [member.team_key]}, key=member.member_key), 403)
        _refused(gateway.request("POST", "/key/regenerate", {"key": member.team_key}, key=member.member_key), 401)
        info: Final = gateway.request("GET", "/key/info", key=member.member_key, params={"key": member.team_key})
        assert info.status_code == 200, info.text
        assert object_value(info.json()["info"])["team_id"] == member.team_id
        assert _team_key_row(member.team_key) == [{"team_id": member.team_id, "metadata": {"owner": "team"}}]
        assert _team_key_count(member.team_id) == 1


def test_update_and_delete_permissions_let_a_member_edit_and_delete_but_not_create_or_regenerate(
    gateway: Gateway,
) -> None:
    with gateway.scenario() as scenario:
        member: Final = _member(scenario, ["/key/update", "/key/delete", "/key/info"])
        spare: Final = string_value(gateway.post("/key/generate", {"team_id": member.team_id})["key"])
        scenario.cleanups.callback(delete_key_if_present, gateway, spare)
        updated: Final = gateway.request(
            "POST",
            "/key/update",
            {"key": member.team_key, "team_id": member.team_id, "metadata": {"owner": "member"}},
            key=member.member_key,
        )
        assert updated.status_code == 200, updated.text
        assert _team_key_row(member.team_key) == [{"team_id": member.team_id, "metadata": {"owner": "member"}}]
        deleted: Final = gateway.request("POST", "/key/delete", {"keys": [spare]}, key=member.member_key)
        assert deleted.status_code == 200, deleted.text
        assert _team_key_row(spare) == []
        generated: Final = gateway.request("POST", "/key/generate", {"team_id": member.team_id}, key=member.member_key)
        _refused(generated, 401, PERMISSION_ERROR)
        regenerated: Final = gateway.request(
            "POST", "/key/regenerate", {"key": member.team_key, "team_id": member.team_id}, key=member.member_key
        )
        _refused(regenerated, 401)
        assert _team_key_count(member.team_id) == 1


def test_generate_permission_lets_a_member_create_team_keys_but_not_change_existing_ones(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        member: Final = _member(scenario, ["/key/generate"])
        generated: Final = gateway.request("POST", "/key/generate", {"team_id": member.team_id}, key=member.member_key)
        assert generated.status_code == 200, generated.text
        created: Final = string_value(generated.json()["key"])
        scenario.cleanups.callback(scenario.delete_key, created)
        assert _team_key_row(created) == [{"team_id": member.team_id, "metadata": {}}]
        updated: Final = gateway.request(
            "POST",
            "/key/update",
            {"key": member.team_key, "team_id": member.team_id, "metadata": {"owner": "member"}},
            key=member.member_key,
        )
        _refused(updated, 401, PERMISSION_ERROR)
        assert _team_key_row(member.team_key) == [{"team_id": member.team_id, "metadata": {"owner": "team"}}]
        _refused(gateway.request("POST", "/key/delete", {"keys": [member.team_key]}, key=member.member_key), 403)
        regenerated: Final = gateway.request(
            "POST", "/key/regenerate", {"key": member.team_key, "team_id": member.team_id}, key=member.member_key
        )
        _refused(regenerated, 401, PERMISSION_ERROR)
        assert _team_key_count(member.team_id) == 2


def _ownerless_team_key(gateway: Gateway, scenario: Scenario, team_id: str, **fields: JsonValue) -> str:
    created: Final = string_value(gateway.post("/key/generate", {"team_id": team_id, **fields})["key"])
    scenario.cleanups.callback(delete_key_if_present, gateway, created)
    return created


def _key_status(gateway: Gateway, key: str) -> int:
    return gateway.request("GET", "/key/info", key=key).status_code


def _ownership_and_limits(key: str) -> list[dict[str, JsonValue]]:
    return read_rows(
        "SELECT team_id, user_id, key_alias, models, rpm_limit, expires::text AS expires, metadata, spend "
        'FROM "LiteLLM_VerificationToken" WHERE token = %s',
        (sha256(key.encode()).hexdigest(),),
    )


@pytest.mark.parametrize("path_param", [False, True], ids=["key_in_body", "key_in_path"])
def test_regenerate_permission_lets_a_member_rotate_a_team_key_nobody_owns(gateway: Gateway, path_param: bool) -> None:
    with gateway.scenario() as scenario:
        team: Final = scenario.team(team_member_permissions=["/key/regenerate"])
        member_key: Final = scenario.key(user_id=scenario.member(team))
        shared: Final = _ownerless_team_key(gateway, scenario, team, rpm_limit=50, metadata={"owner": "team"})
        write_rows(
            'UPDATE "LiteLLM_VerificationToken" SET spend = 1.5 WHERE token = %s',
            (sha256(shared.encode()).hexdigest(),),
        )
        before: Final = _ownership_and_limits(shared)
        assert [(row["user_id"], row["spend"]) for row in before] == [(None, 1.5)]
        rotated: Final = (
            gateway.request("POST", f"/key/{shared}/regenerate", {}, key=member_key)
            if path_param
            else gateway.request("POST", "/key/regenerate", {"key": shared}, key=member_key)
        )
        assert rotated.status_code == 200, rotated.text
        replacement: Final = string_value(rotated.json()["key"])
        scenario.cleanups.callback(delete_key_if_present, gateway, replacement)
        assert replacement != shared
        assert _key_status(gateway, shared) == 401
        assert _key_status(gateway, replacement) == 200
        assert _ownership_and_limits(replacement) == before


def test_regenerate_permission_does_not_reach_teammates_keys_other_teams_or_delete(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        team: Final = scenario.team(team_member_permissions=["/key/regenerate"])
        member_key: Final = scenario.key(user_id=scenario.member(team))
        outsider_key: Final = scenario.key(user_id=scenario.member(scenario.team()))
        teammate_key: Final = scenario.key(team_id=team, user_id=scenario.member(team))
        shared: Final = _ownerless_team_key(gateway, scenario, team)

        _refused(gateway.request("POST", "/key/regenerate", {"key": teammate_key}, key=member_key), 403)
        _refused(gateway.request("POST", "/key/regenerate", {"key": shared}, key=outsider_key), 401, PERMISSION_ERROR)
        _refused(gateway.request("POST", "/key/delete", {"keys": [shared]}, key=member_key), 403)
        assert _key_status(gateway, teammate_key) == 200
        assert _key_status(gateway, shared) == 200


def test_member_rotating_a_team_key_nobody_owns_cannot_change_its_settings(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        team: Final = scenario.team(team_member_permissions=["/key/regenerate"])
        other_team: Final = scenario.team()
        member_key: Final = scenario.key(user_id=scenario.member(team))
        shared: Final = _ownerless_team_key(gateway, scenario, team, rpm_limit=50, duration="30d")
        before: Final = _ownership_and_limits(shared)
        changes: Final[tuple[dict[str, JsonValue], ...]] = (
            {"team_id": None},
            {"team_id": other_team},
            {"rpm_limit": 5000},
            {"rpm_limit": None},
            {"models": ["any-model"]},
            {"duration": None},
            {"duration": "365d"},
            {"metadata": {"owner": "member"}},
            {"policies": []},
        )
        for change in changes:
            _refused(gateway.request("POST", "/key/regenerate", {"key": shared, **change}, key=member_key), 403)
            assert _ownership_and_limits(shared) == before, repr(change)
        assert _key_status(gateway, shared) == 200

        rotated: Final = gateway.request(
            "POST", "/key/regenerate", {"key": shared, "grace_period": "1h"}, key=member_key
        )
        assert rotated.status_code == 200, rotated.text
        replacement: Final = string_value(rotated.json()["key"])
        scenario.cleanups.callback(delete_key_if_present, gateway, replacement)
        assert _ownership_and_limits(replacement) == before
        assert _key_status(gateway, shared) == 200


@pytest.mark.parametrize(
    "grant",
    [
        {"permissions": {"get_spend_routes": True}},
        {"allowed_routes": ["management_routes"]},
        {"allowed_passthrough_routes": ["/private-upstream"]},
        {"metadata": {"disable_global_guardrails": True}},
        {"throttle_on_budget_exceeded": True},
        {"metadata": {"customer_org_id": "integration-customer"}},
        {"metadata": {"max_batch_file_records": 5}},
        {"metadata": {"default_estimated_output_tokens": 1}},
        {"metadata": {"cache_params": {"similarity_threshold": 0.5}}},
    ],
    ids=[
        "permissions",
        "routes",
        "passthrough_routes",
        "guardrail_opt_out",
        "budget_throttle",
        "customer_binding",
        "batch_limit",
        "output_token_estimate",
        "semantic_cache",
    ],
)
def test_member_cannot_take_over_an_ownerless_key_with_access_only_an_admin_can_grant(
    gateway: Gateway, grant: dict[str, JsonValue]
) -> None:
    with gateway.scenario() as scenario:
        team: Final = scenario.team(team_member_permissions=["/key/regenerate"])
        member_key: Final = scenario.key(user_id=scenario.member(team))
        team_admin_key: Final = scenario.key(user_id=scenario.member(team, role="admin"))
        privileged: Final = _ownerless_team_key(gateway, scenario, team, **grant)
        before: Final = _team_key_row(privileged)
        refused: Final = gateway.request("POST", "/key/regenerate", {"key": privileged}, key=member_key)
        _refused(refused, 403)
        assert "only an admin can grant" in refused.text
        assert _team_key_row(privileged) == before
        rotated: Final = gateway.request("POST", "/key/regenerate", {"key": privileged}, key=team_admin_key)
        assert rotated.status_code == 200, rotated.text
        scenario.cleanups.callback(delete_key_if_present, gateway, string_value(rotated.json()["key"]))


_DAILY_MODEL_BUDGET: Final[dict[str, JsonValue]] = {
    "model_max_budget": {"integration-model": {"budget_limit": 10, "time_period": "1d"}}
}


@pytest.mark.parametrize(
    "own, linked",
    [
        ({"budget_limits": [{"budget_duration": "1d", "max_budget": 10}]}, None),
        ({"tpd_limit": 1000}, None),
        ({"max_budget": 10}, None),
        ({}, _DAILY_MODEL_BUDGET),
        ({}, {"tpd_limit": 1000}),
        ({}, {"max_budget": 10}),
    ],
    ids=[
        "daily_budget",
        "daily_tokens",
        "total_budget",
        "linked_per_model_budget",
        "linked_daily_tokens",
        "linked_total_budget",
    ],
)
def test_member_cannot_reset_an_ownerless_keys_limits_by_rotating_it(
    gateway: Gateway, own: dict[str, JsonValue], linked: dict[str, JsonValue] | None
) -> None:
    with gateway.scenario() as scenario:
        team: Final = scenario.team(team_member_permissions=["/key/regenerate"])
        member_key: Final = scenario.key(user_id=scenario.member(team))
        team_admin_key: Final = scenario.key(user_id=scenario.member(team, role="admin"))
        budget: Final[dict[str, JsonValue]] = {} if linked is None else {"budget_id": scenario.budget(**linked)}
        shared: Final = _ownerless_team_key(gateway, scenario, team, **own, **budget)
        refused: Final = gateway.request("POST", "/key/regenerate", {"key": shared}, key=member_key)
        _refused(refused, 403)
        assert "that regenerating could reset" in refused.text
        assert _key_status(gateway, shared) == 200
        rotated: Final = gateway.request("POST", "/key/regenerate", {"key": shared}, key=team_admin_key)
        assert rotated.status_code == 200, rotated.text
        scenario.cleanups.callback(delete_key_if_present, gateway, string_value(rotated.json()["key"]))


def test_member_rotates_an_ownerless_key_whose_linked_budget_caps_no_spend(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        team: Final = scenario.team(team_member_permissions=["/key/regenerate"])
        member_key: Final = scenario.key(user_id=scenario.member(team))
        budget: Final = scenario.budget(soft_budget=5, rpm_limit=50)
        shared: Final = _ownerless_team_key(gateway, scenario, team, budget_id=budget)
        rotated: Final = gateway.request("POST", "/key/regenerate", {"key": shared}, key=member_key)
        assert rotated.status_code == 200, rotated.text
        replacement: Final = string_value(rotated.json()["key"])
        scenario.cleanups.callback(delete_key_if_present, gateway, replacement)
        assert _key_status(gateway, replacement) == 200


def _delete_access_group(gateway: Gateway, group_id: str) -> None:
    deleted: Final = gateway.request("DELETE", f"/v1/access_group/{group_id}")
    assert deleted.status_code == 204, deleted.text


def _call_model(gateway: Gateway, key: str, model: str) -> int:
    body: Final[dict[str, JsonValue]] = {"model": model, "messages": [{"role": "user", "content": "access group"}]}
    return gateway.request("POST", "/v1/chat/completions", body, key=key).status_code


@pytest.mark.parametrize("team_has_group, status", [(False, 403), (True, 200)], ids=["outside_the_team", "team_group"])
def test_member_rotates_an_ownerless_key_only_when_the_team_has_its_access_group(
    gateway: Gateway, team_has_group: bool, status: int
) -> None:
    with gateway.scenario() as scenario:
        group_model: Final = scenario.model()
        team: Final = scenario.team(team_member_permissions=["/key/regenerate"], models=[scenario.model()])
        member_key: Final = scenario.key(team_id=team, user_id=scenario.member(team))
        group: Final = gateway.request(
            "POST",
            "/v1/access_group",
            {
                "access_group_name": f"integration-{uuid.uuid4().hex}",
                "access_model_names": [group_model],
                "assigned_team_ids": [team] if team_has_group else [],
            },
        )
        assert group.status_code == 201, group.text
        group_id: Final = string_value(group.json()["access_group_id"])
        scenario.cleanups.callback(_delete_access_group, gateway, group_id)
        shared: Final = _ownerless_team_key(gateway, scenario, team, access_group_ids=[group_id])
        assert _call_model(gateway, shared, group_model) == 200
        assert (_call_model(gateway, member_key, group_model) == 200) is team_has_group

        rotated: Final = gateway.request("POST", "/key/regenerate", {"key": shared}, key=member_key)
        assert rotated.status_code == status, rotated.text
        if status == 403:
            assert "only an admin can grant" in rotated.text
            assert _call_model(gateway, shared, group_model) == 200
            return
        replacement: Final = string_value(rotated.json()["key"])
        scenario.cleanups.callback(delete_key_if_present, gateway, replacement)
        assert _call_model(gateway, replacement, group_model) == 200


@pytest.mark.parametrize("by_tool_permission", [False, True], ids=["server_list", "tool_permission"])
@pytest.mark.parametrize(
    "team_has_server, status", [(False, 403), (True, 200)], ids=["outside_the_team", "team_server"]
)
def test_member_rotates_an_ownerless_key_only_when_the_team_has_its_mcp_server(
    gateway: Gateway, team_has_server: bool, status: int, by_tool_permission: bool
) -> None:
    with peer_of("http") as peer, gateway.scenario() as scenario:
        server: Final = register_mcp(scenario, peer, "regen" + uuid.uuid4().hex[:8])
        team: Final = scenario.team(
            team_member_permissions=["/key/regenerate"],
            object_permission={"mcp_servers": [server] if team_has_server else []},
        )
        member_key: Final = scenario.key(team_id=team, user_id=scenario.member(team))
        held: Final[dict[str, JsonValue]] = (
            {"mcp_tool_permissions": {server: ["add"]}} if by_tool_permission else {"mcp_servers": [server]}
        )
        created: Final = gateway.post("/key/generate", {"object_permission": held})
        shared: Final = string_value(created["key"])
        scenario.cleanups.callback(delete_key_if_present, gateway, shared)
        moved: Final = gateway.request("POST", "/key/update", {"key": shared, "team_id": team})
        assert moved.status_code == 200, moved.text

        rotated: Final = gateway.request("POST", "/key/regenerate", {"key": shared}, key=member_key)
        assert rotated.status_code == status, rotated.text
        if status == 403:
            assert "only an admin can grant" in rotated.text
            assert _key_status(gateway, shared) == 200
            return
        scenario.cleanups.callback(delete_key_if_present, gateway, string_value(rotated.json()["key"]))


@pytest.mark.parametrize(
    "team_has_toolset, status", [(False, 403), (True, 200)], ids=["team_lists_no_toolsets", "team_toolset"]
)
def test_member_rotates_an_ownerless_key_only_when_the_team_has_its_mcp_toolset(
    gateway: Gateway, team_has_toolset: bool, status: int
) -> None:
    with peer_of("http") as peer, gateway.scenario() as scenario:
        server: Final = register_mcp(scenario, peer, "regen" + uuid.uuid4().hex[:8])
        toolset: Final = create_toolset(scenario, ((server, "add"),))
        team: Final = (
            scenario.team(team_member_permissions=["/key/regenerate"], object_permission={"mcp_toolsets": [toolset]})
            if team_has_toolset
            else scenario.team(team_member_permissions=["/key/regenerate"])
        )
        member_key: Final = scenario.key(team_id=team, user_id=scenario.member(team))
        created: Final = gateway.post(
            "/key/generate", {"team_id": team, "object_permission": {"mcp_toolsets": [toolset]}}
        )
        shared: Final = string_value(created["key"])
        scenario.cleanups.callback(delete_key_if_present, gateway, shared)

        rotated: Final = gateway.request("POST", "/key/regenerate", {"key": shared}, key=member_key)
        assert rotated.status_code == status, rotated.text
        if status == 403:
            assert "only an admin can grant" in rotated.text
            assert _key_status(gateway, shared) == 200
            return
        scenario.cleanups.callback(delete_key_if_present, gateway, string_value(rotated.json()["key"]))


def test_member_rotates_an_ownerless_key_limited_to_model_calls(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        team: Final = scenario.team(team_member_permissions=["/key/regenerate"])
        member_key: Final = scenario.key(user_id=scenario.member(team))
        shared: Final = _ownerless_team_key(
            gateway,
            scenario,
            team,
            key_type="llm_api",
            metadata={"service_account_id": "ci"},
            object_permission={"vector_stores": []},
        )
        rotated: Final = gateway.request("POST", "/key/regenerate", {"key": shared}, key=member_key)
        assert rotated.status_code == 200, rotated.text
        scenario.cleanups.callback(delete_key_if_present, gateway, string_value(rotated.json()["key"]))


def _link_object_permission(scenario: Scenario, key: str, column: LiteralString, value: LiteralString) -> None:
    permission_id: Final = f"integration-{uuid.uuid4().hex}"
    write_rows(
        f'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, {column}) VALUES (%s, {value})',
        (permission_id,),
    )
    scenario.cleanups.callback(
        write_rows,
        'DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
        (permission_id,),
    )
    write_rows(
        'UPDATE "LiteLLM_VerificationToken" SET object_permission_id = %s WHERE token = %s',
        (permission_id, sha256(key.encode()).hexdigest()),
    )


@pytest.mark.parametrize(
    "column, value, status",
    [
        ("mcp_servers", "ARRAY['all-proxy-mcpservers']", 403),
        ("mcp_auth_profiles", """'{"server-1": "finance"}'::jsonb""", 403),
        ("vector_stores", "ARRAY['store-1']", 200),
    ],
    ids=["all_mcp_servers", "mcp_identity_profile", "ordinary_vector_store"],
)
def test_member_regenerates_an_ownerless_key_only_without_admin_only_linked_grants(
    gateway: Gateway, column: LiteralString, value: LiteralString, status: int
) -> None:
    with gateway.scenario() as scenario:
        team: Final = scenario.team(team_member_permissions=["/key/regenerate"])
        member_key: Final = scenario.key(user_id=scenario.member(team))
        shared: Final = _ownerless_team_key(gateway, scenario, team)
        _link_object_permission(scenario, shared, column, value)
        response: Final = gateway.request("POST", "/key/regenerate", {"key": shared}, key=member_key)
        assert response.status_code == status, response.text
        if status == 200:
            scenario.cleanups.callback(delete_key_if_present, gateway, string_value(response.json()["key"]))
