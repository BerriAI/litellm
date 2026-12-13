import uuid
from collections.abc import Mapping
from typing import Final

import httpx
import pytest
from fastapi import FastAPI, Request
from psycopg.types.json import Jsonb
from pydantic import JsonValue, TypeAdapter

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.change_requests.routes import router
from litellm.proxy.change_requests.types import Proposal
from litellm.proxy.common_utils.http_parsing_utils import read_request_body
from tests.integration._support.database import read_rows, write_rows
from tests.integration.management._change_request_routed_world import RoutedWorld, new_agent, routed_world
from tests.integration.management._change_request_world import agent_rows

MEMBERS: Final = [{"user_id": "ana", "role": "user"}]
ADMIN: Final = UserAPIKeyAuth(user_id="root", user_role=LitellmUserRoles.PROXY_ADMIN)
ROWS: Final = TypeAdapter(list[dict[str, JsonValue]])


async def _edited_agent(world: RoutedWorld, original_version: int) -> str:
    agent_id: Final = await world.admin_agent()
    if original_version == 0:
        write_rows('UPDATE "LiteLLM_AgentsTable" SET version = 0 WHERE agent_id = %s', (agent_id,))
        write_rows('DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s', (agent_id,))
    await AgentRegistry().patch_agent_in_db(agent_id, {"tpm_limit": 17}, world.client, "root")
    return agent_id


@pytest.mark.asyncio
@pytest.mark.parametrize("target", [0, 1])
@pytest.mark.parametrize(
    "future",
    [
        {"execution_mode": "fake-future-marker"},
        {"identity": {"provider": "fake-future-marker", "client_id": "fake-future-client"}},
        {"kill_switch": {"url": "https://example.org/stop", "method": "fake-future-marker"}},
        {"object_permission": {"mcp_tool_permissions": {"server": {"scope": "fake-future-marker"}}}},
    ],
)
async def test_a_version_a_newer_release_stored_shows_an_empty_config_and_refuses_rollback(
    monkeypatch: pytest.MonkeyPatch, future: Mapping[str, object], target: int
) -> None:
    async with routed_world(monkeypatch) as world, world.signed_in(ADMIN) as admin:
        agent_id: Final = await _edited_agent(world, target)
        write_rows(
            'UPDATE "LiteLLM_ResourceVersion" SET config = config || %s WHERE resource_id = %s AND version = %s',
            (Jsonb(future), agent_id, target),
        )
        live: Final = agent_rows(agent_id)
        history: Final = await admin.get("/v1/change_requests", params={"resource_id": agent_id})
        assert history.status_code == 200, history.text
        stored, current = ROWS.validate_json(history.content)
        rollback: Final = await admin.post(
            "/v1/change_requests/rollback", json={"resource_type": "agent", "resource_id": agent_id, "version": target}
        )
        after: Final = await admin.get("/v1/change_requests", params={"resource_id": agent_id})
        assert rollback.status_code == 409, rollback.text
        assert (stored["version"], stored["config"]) == (target, {})
        assert isinstance(current["config"], dict)
        assert (current["version"], current["config"]["tpm_limit"]) == (target + 1, 17)
        assert (agent_rows(agent_id), after.json()) == (live, history.json())
        assert "fake-future-marker" not in history.text + rollback.text


@pytest.mark.asyncio
async def test_each_route_answers_with_the_engines_result_or_its_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    change: Final = new_agent("cr-routes")
    proposal: Final = {"resource_type": "agent", "change": change}
    async with routed_world(monkeypatch) as world:
        team: Final = await world.team(MEMBERS)
        ana: Final = UserAPIKeyAuth(user_id="ana", team_id=team, user_role=LitellmUserRoles.INTERNAL_USER)
        async with world.signed_in(ana) as as_ana, world.signed_in(ADMIN) as as_admin:
            first: Final = await as_ana.post("/v1/change_requests", json=proposal)
            second: Final = await as_ana.post("/v1/change_requests", json=proposal)
            pending_path: Final = f"/v1/change_requests/{second.json()['id']}"
            for flag in (0, 1, 0.0, 1.0, "0", "1", "false", "true", "off", "on", None):
                invalid = await as_admin.post(f"{pending_path}/decide", json={"deploy": flag})
                assert invalid.status_code == 422, repr(flag)
                pending = await as_ana.get(pending_path)
                assert (pending.status_code, pending.json()) == (200, second.json())
            read: Final = await as_ana.get(f"/v1/change_requests/{first.json()['id']}")
            withdrawn: Final = await as_ana.post(f"/v1/change_requests/{first.json()['id']}/withdraw")
            rejected: Final = await as_admin.post(
                f"/v1/change_requests/{second.json()['id']}/decide", json={"deploy": False, "note": "not now"}
            )
            decided_twice: Final = await as_admin.post(
                f"/v1/change_requests/{second.json()['id']}/decide", json={"deploy": False}
            )
            third: Final = await as_ana.post("/v1/change_requests", json=proposal)
            deployed: Final = await as_admin.post(
                f"/v1/change_requests/{third.json()['id']}/decide", json={"deploy": True, "note": "approved"}
            )
            deployed_twice: Final = await as_admin.post(
                f"/v1/change_requests/{third.json()['id']}/decide", json={"deploy": True}
            )
            agent_id: Final = Proposal.model_validate_json(deployed.content).resource_id
            history: Final = await as_admin.get("/v1/change_requests", params={"resource_id": agent_id})
            rolled_back: Final = await as_admin.post(
                "/v1/change_requests/rollback", json={"resource_type": "agent", "resource_id": agent_id, "version": 1}
            )
            member_history: Final = await as_ana.get("/v1/change_requests", params={"resource_id": agent_id})
            member_rollback: Final = await as_ana.post(
                "/v1/change_requests/rollback", json={"resource_type": "agent", "resource_id": agent_id, "version": 1}
            )
            listed: Final = await as_ana.get("/v1/change_requests", params={"status": "withdrawn"})
            missing: Final = await as_ana.get(f"/v1/change_requests/{uuid.uuid4()}")

    assert (first.status_code, first.json()["status"], first.json()["created_by"]) == (200, "proposed", "ana")
    assert (read.status_code, read.json()) == (200, first.json())
    assert listed.status_code == 200
    rows: Final = ROWS.validate_json(listed.content)
    assert [row["id"] for row in rows if row["team_id"] == team] == [first.json()["id"]]
    assert (withdrawn.status_code, withdrawn.json()["status"]) == (200, "withdrawn")
    assert (rejected.status_code, rejected.json()["status"], rejected.json()["note"]) == (200, "rejected", "not now")
    assert decided_twice.status_code == 409
    assert (deployed.status_code, deployed.json()["status"], deployed.json()["version"]) == (200, "deployed", 1)
    assert deployed_twice.status_code == 409
    assert deployed.json()["note"] == "approved"
    assert (history.status_code, [version["version"] for version in ROWS.validate_json(history.content)]) == (200, [1])
    assert (rolled_back.status_code, rolled_back.json()["version"]) == (200, 2)
    assert (member_history.status_code, member_rollback.status_code) == (403, 403)
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_rollback_requires_an_integer_and_can_restore_version_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    async with routed_world(monkeypatch) as world, world.signed_in(ADMIN) as admin:
        agent_id: Final = await _edited_agent(world, original_version=0)
        params: Final = {"resource_id": agent_id}
        target: Final = {**params, "resource_type": "agent"}
        before: Final = ROWS.validate_json((await admin.get("/v1/change_requests", params=params)).content)
        live: Final = agent_rows(agent_id)
        statuses: Final = [
            (await admin.post("/v1/change_requests/rollback", json={**target, "version": value})).status_code
            for value in (False, True, "0", "1", 0.0, 1.0)
        ]
        after: Final = ROWS.validate_json((await admin.get("/v1/change_requests", params=params)).content)
        assert (statuses, agent_rows(agent_id), after) == ([422] * 6, live, before)
        assert [row["version"] for row in before] == [0, 1]

        for missing in (-(2**31) - 1, -1, 2**31 - 1, 2**31, 2**63):
            result = await admin.post("/v1/change_requests/rollback", json={**target, "version": missing})
            assert result.status_code == 404, result.text
        assert agent_rows(agent_id) == live
        assert (await admin.get("/v1/change_requests", params=params)).json() == before

        rollback: Final = await admin.post("/v1/change_requests/rollback", json={**target, "version": 0})
        assert rollback.status_code == 200, rollback.text
        history: Final = ROWS.validate_json((await admin.get("/v1/change_requests", params=params)).content)
        assert history == [*before, rollback.json()]
        assert [row["restored_from"] for row in history] == [None, None, 0]
        assert (history[-1]["version"], history[-1]["config"]) == (2, before[0]["config"])
        assert agent_rows(agent_id) == [{**live[0], "version": 2, "tpm_limit": None}]

        assert read_rows(
            'SELECT made_from, restored_from FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s AND version = 2',
            (agent_id,),
        ) == [{"made_from": 1, "restored_from": 0}]


@pytest.mark.asyncio
async def test_history_pages_are_bounded_and_do_not_shift_after_another_write(monkeypatch: pytest.MonkeyPatch) -> None:
    async with routed_world(monkeypatch) as world, world.signed_in(ADMIN) as admin:
        agent_id: Final = await _edited_agent(world, 0)
        write_rows(
            """INSERT INTO "LiteLLM_ResourceVersion"
                   (id, resource_type, resource_id, config, made_from, version, status, created_by, decided_by, decided_at)
               SELECT id || '-' || n, resource_type, resource_id, config, n-1, n, status, created_by, decided_by, decided_at
               FROM "LiteLLM_ResourceVersion", generate_series(2, 101) n WHERE resource_id = %s AND version = 1""",
            (agent_id,),
        )
        path: Final = "/v1/change_requests"
        params: Final = {"resource_id": agent_id}
        latest: Final = ROWS.validate_json((await admin.get(path, params=params)).content)
        assert [row["version"] for row in latest] == list(range(2, 102))
        write_rows('UPDATE "LiteLLM_AgentsTable" SET version = 101 WHERE agent_id = %s', (agent_id,))
        await AgentRegistry().patch_agent_in_db(agent_id, {"tpm_limit": 42}, world.client, "root")
        earlier: Final = await admin.get(path, params={**params, "before_version": 2})
        assert [row["version"] for row in ROWS.validate_json(earlier.content)] == [0, 1]
        assert (await admin.get(path, params={**params, "before_version": 0})).json() == []
        assert (await admin.get(path, params={"before_version": 2})).status_code == 400
        assert (await admin.get(path, params={**params, "before_version": -1})).status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("as_form", (False, True), ids=("json", "form"))
async def test_empty_json_and_consumed_empty_forms_withdraw_but_fields_leave_the_request_pending(
    monkeypatch: pytest.MonkeyPatch,
    as_form: bool,
) -> None:
    async with routed_world(monkeypatch) as world:
        team: Final = await world.team(MEMBERS)

        async def authenticated(request: Request) -> UserAPIKeyAuth:
            await read_request_body(request)
            return UserAPIKeyAuth(user_id="ana", team_id=team, user_role=LitellmUserRoles.INTERNAL_USER)

        app: Final = FastAPI()
        app.include_router(router)
        assert callable(user_api_key_auth)
        app.dependency_overrides[user_api_key_auth] = authenticated
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.example"
        ) as client:
            proposed: Final = await client.post(
                "/v1/change_requests", json={"resource_type": "agent", "change": new_agent()}
            )
            assert proposed.status_code == 200, proposed.text
            path: Final = f"/v1/change_requests/{proposed.json()['id']}"
            withdraw: Final = f"{path}/withdraw"
            invalid: Final = (
                await client.post(withdraw, data={"note": "x"})
                if as_form
                else await client.post(withdraw, json={"note": "x"})
            )
            assert invalid.status_code == 422, invalid.text
            assert (await client.get(path)).json()["status"] == "proposed"
            valid: Final = (
                await client.post(withdraw, content=b"", headers={"content-type": "application/x-www-form-urlencoded"})
                if as_form
                else await client.post(withdraw, json={})
            )
            assert (valid.status_code, valid.json()["status"]) == (200, "withdrawn")
            assert (await client.get(path)).json()["status"] == "withdrawn"


@pytest.mark.asyncio
async def test_only_explicit_null_proposes_deletion(monkeypatch: pytest.MonkeyPatch) -> None:
    async with routed_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        team: Final = await world.team(MEMBERS)
        author: Final = UserAPIKeyAuth(user_id="ana", team_id=team, user_role=LitellmUserRoles.INTERNAL_USER)
        target: Final = {"resource_type": "agent", "resource_id": agent_id}
        before: Final = agent_rows(agent_id)
        async with world.signed_in(author) as client:
            omitted: Final = await client.post("/v1/change_requests", json=target)
            assert omitted.status_code == 422, omitted.text
            assert (
                read_rows(
                    'SELECT id FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s AND from_proposal', (agent_id,)
                )
                == []
            )
            edit: Final = await client.post("/v1/change_requests", json={**target, "change": {}})
            assert edit.status_code == 200, edit.text
            assert edit.json()["config"]["agent_name"] == before[0]["agent_name"]
            deletion: Final = await client.post("/v1/change_requests", json={**target, "change": None})
            assert deletion.status_code == 200, deletion.text
            assert deletion.json()["config"] is None
        assert agent_rows(agent_id) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("delete", [False, True], ids=["edit", "delete"])
async def test_revision_cannot_silently_rebase_onto_a_newer_admin_edit(
    monkeypatch: pytest.MonkeyPatch, delete: bool
) -> None:
    async with routed_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        team: Final = await world.team(MEMBERS)
        author: Final = UserAPIKeyAuth(user_id="ana", team_id=team, user_role=LitellmUserRoles.INTERNAL_USER)
        request: Final = {
            "resource_type": "agent",
            "resource_id": agent_id,
            "change": None if delete else {"agent_name": f"revision-{agent_id}"},
            "expected_version": 1,
        }
        async with world.signed_in(author) as client, world.signed_in(ADMIN) as admin:
            first: Final = await client.post("/v1/change_requests", json=request)
            assert first.status_code == 200, first.text
            decision: Final = await admin.post(
                f"/v1/change_requests/{first.json()['id']}/decide", json={"deploy": False}
            )
            assert decision.status_code == 200, decision.text
            await AgentRegistry().patch_agent_in_db(agent_id, {"tpm_limit": 17}, world.client, "root")
            stale: Final = await client.post("/v1/change_requests", json=request)
            assert stale.status_code == 409, stale.text
            assert read_rows(
                'SELECT status FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s AND from_proposal', (agent_id,)
            ) == [{"status": "rejected"}]
            assert agent_rows(agent_id)[0]["tpm_limit"] == 17
