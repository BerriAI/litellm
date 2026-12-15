import hashlib
import uuid
from collections.abc import Mapping
from typing import Final

import pytest

from litellm.proxy._types import UI_TEAM_ID, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.types.proxy.agent_identity import EntraIdentityConfig
from tests.integration._support.database import read_rows, write_rows
from tests.integration.management._change_request_routed_world import new_agent, routed_world

MEMBER: Final = {"user_id": "ana", "role": "user"}


def _propose(change: Mapping[str, object], team_id: str | None = None) -> Mapping[str, object]:
    return {"resource_type": "agent", "change": change, **({} if team_id is None else {"team_id": team_id})}


def _proposals_for(team_id: str) -> int:
    return len(read_rows('SELECT 1 FROM "LiteLLM_ResourceVersion" WHERE team_id = %s', (team_id,)))


@pytest.mark.asyncio
async def test_a_dashboard_session_proposes_for_a_team_it_names_and_is_asked_to_pick_one_otherwise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with routed_world(monkeypatch) as world:
        own_team: Final = await world.team([MEMBER])
        stranger_team: Final = await world.team([{"user_id": "ben", "role": "user"}])
        ana: Final = UserAPIKeyAuth(user_id="ana", team_id=UI_TEAM_ID, user_role=LitellmUserRoles.INTERNAL_USER)
        async with world.signed_in(ana) as client:
            named: Final = await client.post("/v1/change_requests", json=_propose(new_agent(), own_team))
            unnamed: Final = await client.post("/v1/change_requests", json=_propose(new_agent()))
            sentinel: Final = await client.post("/v1/change_requests", json=_propose(new_agent(), UI_TEAM_ID))
            invalid: Final = await client.post("/v1/change_requests", json=_propose(new_agent(), "test\x00team"))
            malformed: Final = await client.post(
                "/v1/change_requests",
                content=rb'{"resource_type":"agent","team_id":"test\ud800team","change":{}}',
                headers={"Content-Type": "application/json"},
            )
            stranger: Final = await client.post("/v1/change_requests", json=_propose(new_agent(), stranger_team))
            read: Final = await client.get(f"/v1/change_requests/{named.json()['id']}")
    assert (named.status_code, named.json()["team_id"], named.json()["created_by"]) == (200, own_team, "ana")
    assert (read.status_code, read.json()["team_id"]) == (200, own_team)
    assert (unnamed.status_code, unnamed.json()) == (400, {"detail": "Pick a team to propose for"})
    assert sentinel.status_code == 400
    assert (invalid.status_code, invalid.json()) == (400, {"detail": "Pick a team to propose for"}), invalid.text
    assert (malformed.status_code, malformed.json()) == (400, {"detail": "Pick a team to propose for"}), malformed.text
    assert stranger.status_code == 403


@pytest.mark.asyncio
async def test_a_dashboard_user_cannot_distinguish_another_team_from_a_missing_team(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with routed_world(monkeypatch) as world:
        dashboard: Final = UserAPIKeyAuth(user_id="ana", team_id=UI_TEAM_ID, user_role=LitellmUserRoles.INTERNAL_USER)
        deleted_team: Final = UserAPIKeyAuth(
            user_id="ana", team_id="cr-routed-no-such-team", user_role=LitellmUserRoles.INTERNAL_USER
        )
        private_team: Final = await world.team([{"user_id": "ben", "role": "user"}])
        async with world.signed_in(dashboard) as client:
            unauthorized: Final = await client.post("/v1/change_requests", json=_propose(new_agent(), private_team))
            named: Final = await client.post("/v1/change_requests", json=_propose(new_agent(), "cr-routed-no-team"))
        async with world.signed_in(deleted_team) as client:
            own: Final = await client.post("/v1/change_requests", json=_propose(new_agent()))
    assert (named.status_code, named.json()) == (403, unauthorized.json())
    assert unauthorized.status_code == 403
    assert (own.status_code, own.json()) == (400, {"detail": "Pick a team to propose for"})


@pytest.mark.asyncio
async def test_only_a_dashboard_session_names_a_team_and_any_other_key_proposes_for_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with routed_world(monkeypatch) as world:
        keys_team: Final = await world.team([MEMBER])
        other_team: Final = await world.team([MEMBER])
        ana: Final = UserAPIKeyAuth(user_id="ana", team_id=keys_team, user_role=LitellmUserRoles.INTERNAL_USER)
        personal: Final = UserAPIKeyAuth(user_id="ana", user_role=LitellmUserRoles.INTERNAL_USER)
        async with world.signed_in(ana) as client:
            default: Final = await client.post("/v1/change_requests", json=_propose(new_agent()))
            own: Final = await client.post("/v1/change_requests", json=_propose(new_agent(), keys_team))
            other: Final = await client.post("/v1/change_requests", json=_propose(new_agent(), other_team))
        async with world.signed_in(personal) as client:
            from_personal: Final = await client.post("/v1/change_requests", json=_propose(new_agent(), other_team))
        stored_for_other: Final = _proposals_for(other_team)
    assert (default.status_code, default.json()["team_id"]) == (200, keys_team)
    assert (own.status_code, own.json()["team_id"]) == (200, keys_team)
    assert (other.status_code, from_personal.status_code, stored_for_other) == (403, 403, 0)


@pytest.mark.asyncio
async def test_a_dashboard_session_stores_an_update_with_the_named_team_and_the_users_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with routed_world(monkeypatch) as world:
        team: Final = await world.team([MEMBER])
        agent_id: Final = await world.admin_agent()
        ana: Final = UserAPIKeyAuth(user_id="ana", team_id=UI_TEAM_ID, user_role=LitellmUserRoles.INTERNAL_USER)
        async with world.signed_in(ana) as client:
            update: Final = await client.post(
                "/v1/change_requests",
                json={**_propose({"agent_name": "renamed"}, team), "resource_id": agent_id},
            )
        stored: Final = read_rows(
            'SELECT resource_id, team_id, created_by, status, made_from FROM "LiteLLM_ResourceVersion" WHERE id = %s',
            (update.json()["id"],),
        )
    assert update.status_code == 200
    assert stored == [
        {"resource_id": agent_id, "team_id": team, "created_by": "ana", "status": "proposed", "made_from": 1}
    ]


@pytest.mark.asyncio
async def test_a_dashboard_session_proposes_an_update_only_to_an_agent_the_named_team_reaches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with routed_world(monkeypatch) as world:
        reached: Final = await world.admin_agent()
        unreached: Final = await world.admin_agent()
        team: Final = await world.team([MEMBER], agents=[reached])
        ana: Final = UserAPIKeyAuth(user_id="ana", team_id=UI_TEAM_ID, user_role=LitellmUserRoles.INTERNAL_USER)
        async with world.signed_in(ana) as client:
            responses: Final = [
                await client.post(
                    "/v1/change_requests",
                    json={**_propose({"agent_name": f"renamed-{agent_id}"}, team), "resource_id": agent_id},
                )
                for agent_id in (reached, unreached)
            ]
        stored: Final = _proposals_for(team)
    assert ([response.status_code for response in responses], stored) == ([200, 403], 1)


@pytest.mark.asyncio
async def test_a_dashboard_session_uses_only_the_selected_team_for_managed_agents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    author: Final = f"dashboard-{uuid.uuid4().hex}"
    token: Final = hashlib.sha256(uuid.uuid4().bytes).hexdigest()
    caller: Final = UserAPIKeyAuth(
        user_id=author, user_role=LitellmUserRoles.INTERNAL_USER, team_id=UI_TEAM_ID, token=token
    )
    async with routed_world(monkeypatch) as world:
        target: Final = await world.admin_agent()
        identity: Final = EntraIdentityConfig(
            provider="microsoft_entra",
            tenant_id=str(uuid.uuid4()),
            client_id=str(uuid.uuid4()),
            service_principal_id=str(uuid.uuid4()),
        )
        await AgentRegistry().patch_agent_in_db(target, {"identity": identity}, world.client, "root")
        roster: Final = [{"user_id": author, "role": "user"}]
        granted: Final = await world.team(roster, agents=[target])
        other: Final = await world.team(roster, agents=[await world.admin_agent()])
        write_rows(
            'INSERT INTO "LiteLLM_UserTable" (user_id, teams, models) VALUES (%s, ARRAY[%s, %s], ARRAY[]::text[])',
            (author, granted, other),
        )
        world.cleanup.callback(write_rows, 'DELETE FROM "LiteLLM_UserTable" WHERE user_id = %s', (author,))
        write_rows(
            'INSERT INTO "LiteLLM_VerificationToken" (key_id, token, user_id, team_id, models, updated_at) '
            "VALUES (%s, %s, %s, %s, ARRAY[]::text[], now())",
            (str(uuid.uuid4()), token, author, UI_TEAM_ID),
        )
        remove_key: Final = 'DELETE FROM "LiteLLM_VerificationToken" WHERE token = %s'
        world.cleanup.callback(write_rows, remove_key, (token,))
        async with world.signed_in(caller) as client:
            change: Final = {"resource_type": "agent", "resource_id": target, "change": None}
            allowed: Final = await client.post("/v1/change_requests", json={**change, "team_id": granted})
            refused: Final = await client.post("/v1/change_requests", json={**change, "team_id": other})
            write_rows(remove_key, (token,))
            revoked: Final = await client.post("/v1/change_requests", json={**change, "team_id": granted})
        counts: Final = (_proposals_for(granted), _proposals_for(other))
    assert (allowed.status_code, refused.status_code, revoked.status_code) == (200, 403, 401)
    assert counts == (1, 0)


@pytest.mark.asyncio
async def test_an_impersonated_member_can_name_only_a_team_they_belong_to(monkeypatch: pytest.MonkeyPatch) -> None:
    async with routed_world(monkeypatch) as world:
        own: Final = await world.team([MEMBER])
        other: Final = await world.team([{"user_id": "ben", "role": "user"}])
        subject: Final = UserAPIKeyAuth(user_id="ana", user_role=LitellmUserRoles.INTERNAL_USER).model_copy(
            update={"impersonated_by": "control-plane"}
        )
        async with world.signed_in(subject) as client:
            submitted: Final = await client.post("/v1/change_requests", json=_propose(new_agent(), own))
            outside: Final = await client.post("/v1/change_requests", json=_propose(new_agent(), other))
            absent: Final = await client.post("/v1/change_requests", json=_propose(new_agent(), "no-such-team"))
            unnamed: Final = await client.post("/v1/change_requests", json=_propose(new_agent()))
        assert submitted.status_code == 200
        assert (submitted.json()["created_by"], submitted.json()["team_id"]) == ("ana", own)
        assert (outside.status_code, absent.status_code, unnamed.status_code) == (403, 403, 403)
        assert outside.json() == absent.json()
        assert (_proposals_for(own), _proposals_for(other)) == (1, 0)


@pytest.mark.asyncio
async def test_a_rejected_custom_create_keeps_its_empty_destination_in_the_author_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with routed_world(monkeypatch) as world:
        team: Final = await world.team([MEMBER])
        author: Final = UserAPIKeyAuth(user_id="ana", team_id=UI_TEAM_ID, user_role=LitellmUserRoles.INTERNAL_USER)
        reviewer: Final = UserAPIKeyAuth(user_id="root", user_role=LitellmUserRoles.PROXY_ADMIN)
        card: Final = {"name": "Custom", "protocolVersion": "1.0", "url": "", "description": "Invoices"}
        change: Final = {**new_agent(), "agent_card_params": card}
        async with world.signed_in(author) as client:
            submitted: Final = await client.post("/v1/change_requests", json=_propose(change, team))
            assert submitted.status_code == 200, submitted.text
            path: Final = f"/v1/change_requests/{submitted.json()['id']}"
        async with world.signed_in(reviewer) as client:
            rejected: Final = await client.post(f"{path}/decide", json={"deploy": False})
            assert rejected.status_code == 200
        async with world.signed_in(author) as client:
            item: Final = await client.get(path)
            assert item.json()["status"] == "rejected"
            assert item.json()["config"]["agent_card_params"]["url"] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["agent_card_params", "agent_card_patch"])
async def test_editing_a_members_copy_of_a_custom_card_preserves_the_empty_destination(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    async with routed_world(monkeypatch) as world:
        team: Final = await world.team([MEMBER])
        author: Final = UserAPIKeyAuth(user_id="ana", team_id=team, user_role=LitellmUserRoles.INTERNAL_USER)
        reviewer: Final = UserAPIKeyAuth(user_id="root", user_role=LitellmUserRoles.PROXY_ADMIN)
        card: Final = {"name": "Custom", "protocolVersion": "1.0", "url": "", "description": "Invoices"}
        change: Final = {**new_agent(), "agent_card_params": card}
        async with world.signed_in(author) as client:
            create: Final = await client.post("/v1/change_requests", json=_propose(change, team))
            assert create.status_code == 200, create.text
            agent_id: Final = create.json()["resource_id"]
        async with world.signed_in(reviewer) as client:
            approved: Final = await client.post(
                f"/v1/change_requests/{create.json()['id']}/decide", json={"deploy": True}
            )
            assert approved.status_code == 200, approved.text
        async with world.signed_in(author) as client:
            response: Final = await client.get(f"/v1/agents/{agent_id}")
            assert response.status_code == 200, response.text
            shown: Final = response.json()["agent_card_params"]
            assert shown["url"] == f"http://gateway.example/a2a/{agent_id}"
            edit: Final = _propose({field: {**shown, "description": "Updated"}}, team)
            update: Final = await client.post("/v1/change_requests", json={**edit, "resource_id": agent_id})
            assert update.status_code == 200, update.text
        stored: Final = read_rows(
            """SELECT config->'agent_card_params'->>'url' AS url,
                      config->'agent_card_params'->>'description' AS description
               FROM "LiteLLM_ResourceVersion" WHERE id = %s""",
            (update.json()["id"],),
        )
        assert stored == [{"url": "", "description": "Updated"}]
