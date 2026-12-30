import json
import os
import time
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final

import jwt
import psycopg
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from integration._support.client import Gateway, Scenario, string_value
from integration._support.mcp import McpCaller
from integration._support.prisma_clients import connected_proxy_prisma
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

import litellm
from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.mcp_server.memory_tools import MEMORY_ID as MEMORY_SERVER_ID
from litellm.proxy.memory import scoped
from litellm.repositories.database import Database

_TENANT: Final = str(uuid.uuid4())
_ISSUER: Final = f"https://login.microsoftonline.com/{_TENANT}/v2.0"
_AUDIENCE: Final = "api://memory-gateway"
_USER_ISSUER: Final = "https://idp.example.com"
_CONFIG_AGENT: Final = {
    "agent_name": "memory-support",
    "agent_card_params": {"name": "Support", "url": "https://example.com/support"},
}
_TARGET: Final = {"litellm_tool_target": "litellm_memory"}


@pytest.fixture(scope="module")
def memory_gateway(
    session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("memory")
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = directory / "memory.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                **config,
                "litellm_settings": {**config["litellm_settings"], "beta_memory_features_enabled": True},
                "general_settings": {
                    **config["general_settings"],
                    "agent_access_default_deny": getattr(request, "param", False),
                    "user_header_mappings": [
                        {"header_name": "x-test-attribution", "litellm_user_role": "internal_user"}
                    ],
                },
            }
        )
    )
    with owned_proxy(session_gateway, directory, {}, config=path) as candidate:
        migration: Final = Path(
            "litellm/proxy-extras/litellm_proxy_extras/migrations/20261221010000_memory_owner_deletion/migration.sql"
        )
        with psycopg.connect(candidate.database_url or os.environ["DATABASE_URL"]) as connection:
            connection.execute(migration.read_text())
        yield candidate


def test_disabled_memory_keeps_legacy_calls_and_hides_native_tools(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        key: Final = scenario.key(user_id=scenario.user())
        caller: Final = McpCaller(gateway, key, "mcp")
        assert not any(name.endswith("save_knowledge") for name in caller.list_tools().tools)
        assert not caller.call("save_knowledge", {**_TARGET, "content": "Private note"}).ok
        assert gateway.request("POST", "/v1/memory", {"content": "Private note"}).status_code == 403
        assert gateway.request("GET", "/v1/memory", params={"query": "note"}).status_code == 403


def test_personal_memory_is_private_on_a_team_key_and_shared_memory_crosses_sessions(memory_gateway: Gateway) -> None:
    gateway: Final = memory_gateway
    with gateway.scenario() as scenario:
        team: Final = scenario.team()
        owner: Final = scenario.member(team)
        peer: Final = scenario.member(team)
        writer: Final = McpCaller(gateway, scenario.key(user_id=owner, team_id=team), "mcp")
        reader: Final = McpCaller(gateway, scenario.key(user_id=peer, team_id=team), "rest")
        later: Final = McpCaller(gateway, scenario.key(user_id=owner), "mcp")
        assert any(name.endswith("save_knowledge") for name in writer.list_tools().tools)
        private: Final = writer.call("save_knowledge", {**_TARGET, "content": "My release notes"})
        shared: Final = writer.call("save_knowledge", {**_TARGET, "scope": "team", "content": "Friday release"})
        assert private.ok and private.text and shared.ok and shared.text
        personal_id: Final = json.loads(private.text)["id"]
        shared_id: Final = json.loads(shared.text)["id"]
        found: Final = reader.call("search_knowledge", {**_TARGET, "query": "RELEASE"}, MEMORY_SERVER_ID)
        assert found.ok and found.text
        assert [row["id"] for row in json.loads(found.text)["entries"]] == [shared_id]
        assert not reader.call("delete_knowledge", {**_TARGET, "id": shared_id}, MEMORY_SERVER_ID).ok
        assert later.call("update_knowledge", {**_TARGET, "id": shared_id, "content": "Monday release"}).ok
        updated: Final = reader.call("search_knowledge", {**_TARGET, "query": "release monday"}, MEMORY_SERVER_ID)
        assert updated.ok and updated.text and json.loads(updated.text)["entries"][0]["id"] == shared_id
        assert later.call("delete_knowledge", {**_TARGET, "id": personal_id}).ok
        assert later.call("delete_knowledge", {**_TARGET, "id": shared_id}).ok


def test_memory_and_mcp_share_facts_without_exposing_legacy_keys(memory_gateway: Gateway) -> None:
    gateway: Final = memory_gateway
    with gateway.scenario() as scenario:
        team: Final = scenario.team()
        owner: Final = scenario.key(user_id=scenario.member(team), team_id=team)
        peer: Final = scenario.key(user_id=scenario.member(team), team_id=team)
        tools: Final = McpCaller(gateway, owner, "mcp")
        saved: Final = gateway.post("/v1/memory", {"content": "Print summary"}, key=owner)
        path: Final = f"/v1/memory/{saved['key']}"
        assert saved["scope"] == "personal"
        assert gateway.request("GET", path, key=peer).status_code in (403, 404)
        assert gateway.request("GET", "/v1/memory", key=peer, params={"query": "summary"}).json()["memories"] == []
        assert gateway.request("GET", "/v1/memory", key=owner).status_code in (401, 403)
        matches: Final = tools.call("search_knowledge", {**_TARGET, "query": "summary"})
        assert matches.ok and matches.text and json.loads(matches.text)["entries"][0]["id"] == saved["memory_id"]
        assert tools.call("update_knowledge", {**_TARGET, "id": saved["memory_id"], "content": "Email summary"}).ok
        assert gateway.request("GET", path, key=owner).json()["value"] == "Email summary"
        assert gateway.request("DELETE", path, key=owner).status_code == 200
        shared: Final = tools.call("save_knowledge", {**_TARGET, "content": "Friday release", "scope": "team"})
        assert shared.ok and shared.text
        matches_peer: Final = gateway.request("GET", "/v1/memory", params={"query": "releases"}, key=peer).json()
        assert matches_peer["total"] == 1
        shared_path: Final = f"/v1/memory/{matches_peer['memories'][0]['key']}"
        edited: Final = gateway.request("PUT", shared_path, {"content": "Monday release"}, key=owner)
        assert edited.status_code == 200 and edited.json()["value"] == "Monday release"
        assert gateway.request("DELETE", shared_path, key=peer).status_code == 404
        assert gateway.request("DELETE", shared_path, key=owner).status_code == 200


@pytest.fixture(scope="module")
def signed_gateway(
    session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[Gateway, rsa.RSAPrivateKey]]:
    tmp_path: Final = tmp_path_factory.mktemp("signed-memory")
    private: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public: Final = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private.public_key()))

    def respond(request: Request) -> Reply:
        return Reply(body=json.dumps({"keys": [{**public, "kid": "memory"}]}).encode())

    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = tmp_path / "jwt-memory.yaml"
    with wire_server(respond) as jwks:
        settings: Final = {
            "issuers": [
                {"issuer": issuer, "jwks_url": jwks.url, "audience": _AUDIENCE} for issuer in (_ISSUER, _USER_ISSUER)
            ],
            "user_id_jwt_field": "sub",
            "team_id_jwt_field": "team",
            "user_id_upsert": True,
            "fallback_to_db_teams": True,
            "agent_id_jwt_field": "agent",
            "team_allowed_routes": ["mcp_routes", "/v1/memory", "/v1/memory/*"],
        }
        path.write_text(
            yaml.safe_dump(
                {
                    **config,
                    "agents": [_CONFIG_AGENT],
                    "litellm_settings": {**config["litellm_settings"], "beta_memory_features_enabled": True},
                    "general_settings": {
                        **config["general_settings"],
                        "enable_jwt_auth": True,
                        "litellm_jwtauth": settings,
                    },
                }
            )
        )
        with owned_proxy(session_gateway, tmp_path, {}, config=path) as candidate:
            yield candidate, private


def _agent(gateway: Gateway, scenario: Scenario, **fields: JsonValue) -> str:
    created: Final = gateway.post("/v1/agents", {"agent_name": f"memory-{uuid.uuid4().hex}", **fields})
    identity: Final = string_value(created["agent_id"])
    scenario.cleanups.callback(gateway.request, "DELETE", f"/v1/agents/{identity}")
    return identity


def test_agent_memory_is_shared_across_authorized_users_and_teams(
    signed_gateway: tuple[Gateway, rsa.RSAPrivateKey],
) -> None:
    gateway, private = signed_gateway
    with gateway.scenario() as scenario:
        release: Final = _agent(gateway, scenario)
        agents: Final = gateway.request("GET", "/v1/agents").json()
        support: Final = next(a["agent_id"] for a in agents if a["agent_name"] == _CONFIG_AGENT["agent_name"])
        engineering: Final = scenario.team(object_permission={"agents": [release, support]})
        sales: Final = scenario.team(object_permission={"agents": [release]})
        author: Final = scenario.member(engineering)
        peer: Final = scenario.member(engineering)
        direct: Final = scenario.user(user_role="internal_user", object_permission={"agents": [release]})
        outsider: Final = scenario.user(user_role="internal_user")

        def token(user: str, agent: str, team: str | None = None) -> str:
            return jwt.encode(
                {
                    "iss": _USER_ISSUER,
                    "aud": _AUDIENCE,
                    "sub": user,
                    "agent": agent,
                    **({"team": team} if team else {}),
                    "exp": int(time.time()) + 300,
                },
                private,
                algorithm="RS256",
                headers={"kid": "memory"},
            )

        def read(key: str) -> set[str]:
            response: Final = gateway.request("GET", "/v1/memory", params={"query": "release"}, key=key)
            assert response.status_code == 200
            return {row["value"] for row in response.json()["memories"]}

        human: Final = scenario.key(user_id=author)
        writer: Final = token(author, release, engineering)
        reader: Final = token(peer, release, engineering)
        sibling: Final = token(author, support, engineering)
        other_team: Final = token(scenario.member(sales), release, sales)
        teamless: Final = token(direct, release)
        gateway.post("/v1/memory", {"content": "Personal release notes"}, key=human)
        saved: Final = gateway.post("/v1/memory", {"content": "Release checklist"}, key=writer)
        assert saved["scope"] == "agent"
        path: Final = f"/v1/memory/{saved['key']}"
        tools: Final = McpCaller(gateway, reader, "mcp")
        shared: Final = tools.call("save_knowledge", {**_TARGET, "content": "Friday release", "scope": "team"})
        assert shared.ok
        assert read(reader) == {"Release checklist", "Friday release"}
        assert read(sibling) == {"Friday release"}
        note: Final = gateway.post("/v1/memory", {"content": "Release FAQ"}, key=sibling)
        assert note["scope"] == "agent"
        assert read(sibling) == {"Friday release", "Release FAQ"}
        assert read(other_team) == {"Release checklist"}
        assert read(teamless) == {"Release checklist"}
        peer_without_claim: Final = token(peer, release)
        assert read(peer_without_claim) == {"Release checklist", "Friday release"}
        assert gateway.request("GET", path, key=token(outsider, release)).status_code in (401, 403, 404)
        assert read(human) == {"Personal release notes", "Friday release"}
        assert (
            gateway.request("POST", "/v1/memory", {"content": "Mine", "scope": "personal"}, key=writer).status_code
            == 403
        )
        forged: Final = {"content": "Mine", "scope": "agent", "scope_id": saved["scope_id"]}
        for caller in (scenario.key(user_id=outsider), sibling):
            assert gateway.request("POST", "/v1/memory", forged, key=caller).status_code == 403
            assert gateway.request("GET", path, key=caller).status_code in (403, 404)
            assert gateway.request("PUT", path, {"content": "Changed"}, key=caller).status_code == 404
            assert gateway.request("DELETE", path, key=caller).status_code in (403, 404)
        editor: Final = McpCaller(gateway, other_team, "mcp")
        assert editor.call("update_knowledge", {**_TARGET, "id": saved["memory_id"], "content": "Release steps"}).ok
        assert read(writer) == {"Release steps", "Friday release"}
        gateway.post("/team/member_delete", {"team_id": engineering, "user_id": peer})
        revoked: Final = gateway.request("GET", path, key=peer_without_claim)
        assert revoked.status_code in (401, 403, 404)
        assert gateway.request("DELETE", path, key=writer).status_code == 200


def test_user_can_manage_granted_agent_memory_without_an_agent_claim(
    signed_gateway: tuple[Gateway, rsa.RSAPrivateKey],
) -> None:
    gateway, private = signed_gateway
    with gateway.scenario() as scenario:
        agent: Final = _agent(gateway, scenario)
        other: Final = _agent(gateway, scenario)
        team: Final = scenario.team(object_permission={"agents": [agent]})
        member: Final = scenario.member(team)
        direct: Final = scenario.user(user_role="internal_user", object_permission={"agents": [agent]})

        def login(user: str, team_id: str | None = None) -> str:
            return jwt.encode(
                {
                    "iss": _USER_ISSUER,
                    "aud": _AUDIENCE,
                    "sub": user,
                    **({"team": team_id} if team_id else {}),
                    "exp": int(time.time()) + 300,
                },
                private,
                algorithm="RS256",
                headers={"kid": "memory"},
            )

        writer: Final = login(member, team)
        reader: Final = login(direct)
        scope: Final = {"scope": "agent", "scope_id": agent}
        endpoint: Final = "/v1/memory"
        payload: Final = {**scope, "content": "Release checklist"}
        saved: Final = gateway.post(endpoint, payload, key=writer)
        path: Final = f"/v1/memory/{saved['key']}"
        assert saved["scope_id"] == agent
        assert gateway.request("GET", endpoint, params={"query": "release"}, key=reader).json()["memories"] == []
        assert (
            gateway.request("GET", endpoint, params=scope, key=reader).json()["memories"][0]["value"]
            == payload["content"]
        )
        assert gateway.request("POST", endpoint, {**payload, "scope_id": other}, key=writer).status_code == 403
        tools: Final = McpCaller(gateway, reader, "mcp")
        edit: Final = {**_TARGET, "id": saved["memory_id"], "content": "Release steps"}
        assert tools.call("update_knowledge", edit).ok
        assert gateway.request("GET", path, key=writer).json()["value"] == "Release steps"
        member_without_claim: Final = login(member)
        assert gateway.request("GET", path, key=member_without_claim).json()["value"] == "Release steps"
        gateway.post("/team/member_delete", {"team_id": team, "user_id": member})
        for denied in (member_without_claim, login(scenario.user(user_role="internal_user"))):
            assert gateway.request("GET", path, key=denied).status_code in (401, 403, 404)
            assert gateway.request("POST", endpoint, payload, key=denied).status_code in (401, 403)
            assert gateway.request("DELETE", path, key=denied).status_code in (401, 403, 404)
        assert tools.call("delete_knowledge", {**_TARGET, "id": saved["memory_id"]}).ok
        assert gateway.request("GET", path, key=reader).status_code in (403, 404)


def test_virtual_key_can_only_narrow_agent_memory_grants(memory_gateway: Gateway) -> None:
    with memory_gateway.scenario() as scenario:
        agent: Final = _agent(memory_gateway, scenario)
        grants: Final = {"agents": [agent]}
        user: Final = scenario.user(user_role="internal_user", object_permission=grants)
        granted: Final = scenario.key(user_id=user)
        restricted: Final = scenario.key(user_id=user, object_permission={"agents": [_agent(memory_gateway, scenario)]})
        key_only: Final = scenario.key(user_id=scenario.user(user_role="internal_user"), object_permission=grants)
        body: Final = {"scope": "agent", "scope_id": agent, "content": "Release checklist"}
        saved: Final = memory_gateway.post("/v1/memory", body, key=granted)
        path: Final = f"/v1/memory/{saved['key']}"
        for denied in (key_only, restricted):
            assert memory_gateway.request("GET", path, key=denied).status_code in (403, 404)
            assert memory_gateway.request("POST", "/v1/memory", body, key=denied).status_code == 403
            assert memory_gateway.request("DELETE", path, key=denied).status_code in (403, 404)
        assert memory_gateway.request("GET", path, key=granted).json()["value"] == body["content"]


@pytest.mark.asyncio
async def test_agent_grant_revoked_during_embedding_blocks_the_write(
    gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    url: Final = gateway.database_url or os.environ["DATABASE_URL"]
    with gateway.scenario() as scenario:
        agent: Final = _agent(gateway, scenario)
        user: Final = scenario.user(user_role="internal_user", object_permission={"agents": [agent]})
        auth: Final = UserAPIKeyAuth(user_id=user, jwt_claims={"sub": user})
        async with connected_proxy_prisma(url) as client:
            database: Final = await Database.open(client, url, None, writer_connections=2, reader_connections=0)
            try:
                monkeypatch.setattr(proxy_server, "prisma_client", client)
                monkeypatch.setattr(litellm, "beta_memory_features_enabled", True)
                store: Final = await scoped.store_for(auth)

                async def revoke(texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
                    await client.writer_db.execute_raw(
                        'UPDATE "LiteLLM_UserTable" SET object_permission_id=NULL WHERE user_id=$1', user
                    )
                    return ((1.0,),)

                request: Final = scoped.SaveMemory(scope="agent", scope_id=agent, content="Release checklist")
                identity: Final = str(uuid.uuid4())
                with pytest.raises(HTTPException) as denied:
                    await replace(store, encode=revoke).save(request, identity)
                assert denied.value.status_code == 409
                assert gateway.rows('SELECT memory_id FROM "LiteLLM_MemoryTable" WHERE memory_id=%s', (identity,)) == []
            finally:
                await database.aclose()


@pytest.mark.asyncio
async def test_search_ranks_the_fact_closest_in_meaning_first_without_shared_words(
    gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    url: Final = gateway.database_url or os.environ["DATABASE_URL"]
    meanings: Final = {
        "Deploys freeze on Fridays": (1.0, 0.0, 0.0),
        "The cafeteria closes at three": (0.0, 1.0, 0.0),
        "Invoices go out on the first": (0.0, 0.0, 1.0),
        "lunch": (0.1, 0.9, 0.1),
    }

    async def encode(texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        return tuple(meanings[text] for text in texts)

    with gateway.scenario() as scenario:
        user: Final = scenario.user(user_role="internal_user")
        async with connected_proxy_prisma(url) as client:
            database: Final = await Database.open(client, url, None, writer_connections=2, reader_connections=0)
            try:
                monkeypatch.setattr(proxy_server, "prisma_client", client)
                monkeypatch.setattr(litellm, "beta_memory_features_enabled", True)
                monkeypatch.setattr(litellm, "memory_embedding_model", "meaning")
                store: Final = replace(await scoped.store_for(UserAPIKeyAuth(user_id=user)), encode=encode)
                saved: Final = [
                    await store.save(scoped.SaveMemory(content=content), str(uuid.uuid4()))
                    for content in tuple(meanings)[:3]
                ]
                try:
                    found: Final = await store.search(scoped.SearchMemory(query="lunch"))
                    assert [fact.value for fact in found.memories] == [
                        "The cafeteria closes at three",
                        "Invoices go out on the first",
                        "Deploys freeze on Fridays",
                    ]
                    assert found.total == 3
                finally:
                    for fact in saved:
                        await store.delete(fact.key)
            finally:
                await database.aclose()


def test_autonomous_agents_have_their_own_memory_without_a_user(
    signed_gateway: tuple[Gateway, rsa.RSAPrivateKey],
) -> None:
    gateway, private = signed_gateway
    with gateway.scenario() as scenario:

        def agent_tools() -> McpCaller:
            client: Final = str(uuid.uuid4())
            principal: Final = str(uuid.uuid4())
            _agent(
                gateway,
                scenario,
                identity={
                    "provider": "microsoft_entra",
                    "tenant_id": _TENANT,
                    "client_id": client,
                    "service_principal_id": principal,
                },
                execution_mode="autonomous",
                object_permission={"mcp_servers": [MEMORY_SERVER_ID]},
            )
            token: Final = jwt.encode(
                {
                    "iss": _ISSUER,
                    "aud": _AUDIENCE,
                    "tid": _TENANT,
                    "azp": client,
                    "oid": principal,
                    "sub": principal,
                    "idtyp": "app",
                    "iat": int(time.time()),
                    "exp": int(time.time()) + 300,
                },
                private,
                algorithm="RS256",
                headers={"kid": "memory"},
            )
            return McpCaller(gateway, token, "mcp")

        writer: Final = agent_tools()
        other: Final = agent_tools()
        assert any(name.endswith("save_knowledge") for name in writer.list_tools().tools)
        saved: Final = writer.call("save_knowledge", {**_TARGET, "content": "Monday release"})
        assert saved.ok and saved.text
        found: Final = writer.call("search_knowledge", {**_TARGET, "query": "release"})
        assert found.ok and found.text
        assert [entry["scope"] for entry in json.loads(found.text)["entries"]] == ["agent"]
        hidden: Final = other.call("search_knowledge", _TARGET)
        assert hidden.ok and hidden.text and not json.loads(hidden.text)["entries"]
        assert not writer.call("save_knowledge", {**_TARGET, "scope": "team", "content": "release"}).ok
        delete: Final = {**_TARGET, "id": json.loads(saved.text)["id"]}
        assert not other.call("delete_knowledge", delete).ok
        assert writer.call("delete_knowledge", delete).ok


def test_mcp_attribution_header_cannot_change_the_memory_owner(memory_gateway: Gateway) -> None:
    with memory_gateway.scenario() as scenario:
        owner: Final = scenario.user()
        other: Final = scenario.user()
        owner_key: Final = scenario.key(user_id=owner)
        other_key: Final = scenario.key(user_id=other)
        saved: Final = memory_gateway.post("/v1/memory", {"content": "Private reminder"}, key=owner_key)
        caller: Final = McpCaller(memory_gateway, other_key, "rest", headers={"x-test-attribution": owner})
        page: Final = caller.call("search_knowledge", _TARGET, MEMORY_SERVER_ID)
        assert page.ok and page.text
        assert json.loads(page.text)["entries"] == []
        target: Final = {**_TARGET, "id": saved["memory_id"]}
        assert not caller.call("update_knowledge", {**target, "content": "Changed"}, MEMORY_SERVER_ID).ok
        assert not caller.call("delete_knowledge", target, MEMORY_SERVER_ID).ok
        created: Final = caller.call("save_knowledge", {**_TARGET, "content": "New reminder"}, MEMORY_SERVER_ID)
        assert created.ok and created.text
        result: Final = memory_gateway.request("GET", "/v1/memory", params={"query": "reminder"}, key=other_key)
        assert [fact["value"] for fact in result.json()["memories"]] == ["New reminder"]


def test_virtual_key_attribution_cannot_act_as_an_agent(memory_gateway: Gateway) -> None:
    with memory_gateway.scenario() as scenario:
        agent: Final = _agent(memory_gateway, scenario)
        team: Final = scenario.team(object_permission={"agents": [agent]})
        key: Final = scenario.key(user_id=scenario.member(team), team_id=team, agent_id=agent)
        assert memory_gateway.request("POST", "/v1/memory", {"content": "Release notes"}, key=key).status_code == 403
        assert not McpCaller(memory_gateway, key, "mcp").call("search_knowledge", _TARGET).ok


def test_jwt_team_removal_revokes_rest_and_native_memory(signed_gateway: tuple[Gateway, rsa.RSAPrivateKey]) -> None:
    candidate, private = signed_gateway
    with candidate.scenario() as scenario:
        team: Final = scenario.team()
        member: Final = scenario.member(team)
        token: Final = jwt.encode(
            {"iss": _USER_ISSUER, "aud": _AUDIENCE, "sub": member, "exp": int(time.time()) + 300},
            private,
            algorithm="RS256",
            headers={"kid": "memory"},
        )
        saved: Final = candidate.post(
            "/v1/memory", {"content": "Release checklist", "scope": "team", "scope_id": team}, key=token
        )
        tools: Final = McpCaller(candidate, token, "rest")
        found: Final = tools.call("search_knowledge", {**_TARGET, "query": "release"}, MEMORY_SERVER_ID)
        assert found.ok and found.text and json.loads(found.text)["entries"][0]["id"] == saved["memory_id"]
        candidate.post("/team/member_delete", {"team_id": team, "user_id": member})
        assert candidate.request("GET", "/v1/memory", params={"query": "release"}, key=token).json()["memories"] == []
        revoked: Final = tools.call("search_knowledge", {**_TARGET, "query": "release"}, MEMORY_SERVER_ID)
        assert revoked.ok and revoked.text and json.loads(revoked.text)["entries"] == []


def test_org_memory_respects_membership_and_admin_edits(memory_gateway: Gateway) -> None:
    gateway: Final = memory_gateway
    with gateway.scenario() as scenario:
        org: Final = scenario.organization()
        author: Final = scenario.key(user_id=scenario.org_member(org, "internal_user"))
        admin: Final = scenario.key(user_id=scenario.org_member(org, "org_admin"))
        other: Final = scenario.key(user_id=scenario.user())
        payload: Final = {"scope": "org", "scope_id": org, "content": "Release checklist"}
        assert gateway.request("POST", "/v1/memory", payload, key=other).status_code == 403
        saved: Final = gateway.post("/v1/memory", payload, key=author)
        path: Final = f"/v1/memory/{saved['key']}"
        assert gateway.request("GET", path, key=other).status_code in (403, 404)
        assert gateway.request("PUT", path, {"content": "Mobile releases"}, key=admin).status_code == 200
        results: Final = gateway.request("GET", "/v1/memory", params={"query": "mobile release"}, key=author).json()
        assert results["memories"][0]["memory_id"] == saved["memory_id"]
        assert gateway.request("DELETE", path, key=admin).status_code == 200


def test_discovered_memory_tool_keeps_its_server_when_called(memory_gateway: Gateway) -> None:
    with memory_gateway.scenario() as scenario:
        key: Final = scenario.key(user_id=scenario.user(), object_permission={"mcp_tool_search_enabled": True})
        caller: Final = McpCaller(memory_gateway, key, "mcp")
        found: Final = caller.call("mcp_tool_search", {"query": "search_knowledge"})
        assert found.ok and found.text
        name: Final = next(tool["name"] for tool in json.loads(found.text) if tool["name"].endswith("search_knowledge"))
        result: Final = caller.call("mcp_tool_call", {"tool_name": name, "arguments": {**_TARGET, "query": "release"}})
        assert result.ok and result.text and json.loads(result.text)["entries"] == []


@pytest.mark.parametrize("scope", ("personal", "team", "org"))
def test_recreated_owner_has_no_old_notes(memory_gateway: Gateway, scope: str) -> None:
    gateway: Final = memory_gateway
    identity: Final = str(uuid.uuid4())

    def new_owner(scenario: Scenario) -> str:
        if scope == "team":
            return scenario.member(scenario.team(team_id=identity))
        if scope == "org":
            return scenario.org_member(scenario.organization(organization_id=identity), "internal_user")
        return scenario.user(user_id=identity)

    with gateway.scenario() as first:
        key: Final = first.key(user_id=new_owner(first))
        saved: Final = gateway.post("/v1/memory", {"scope": scope, "content": "Previous account"}, key=key)
        assert saved["scope_id"] == identity
    with gateway.scenario() as second:
        reader: Final = second.key(user_id=new_owner(second))
        results: Final = gateway.request("GET", "/v1/memory", key=reader, params={"query": "previous"})
        assert results.json()["memories"] == []
        assert gateway.request("GET", f"/v1/memory/{saved['key']}", key=reader).status_code in (403, 404)


@pytest.mark.parametrize("memory_gateway", [True], indirect=True, ids=["default-deny"])
def test_agent_notes_require_a_key_grant_under_default_deny(memory_gateway: Gateway) -> None:
    with memory_gateway.scenario() as scenario:
        agent: Final = _agent(memory_gateway, scenario)
        grants: Final = {"agents": [agent]}
        user: Final = scenario.user(user_role="internal_user", object_permission=grants)
        denied: Final = scenario.key(user_id=user)
        allowed: Final = scenario.key(user_id=user, object_permission=grants)
        payload: Final = {"scope": "agent", "scope_id": agent, "content": "Release checklist"}
        saved: Final = memory_gateway.post("/v1/memory", payload, key=allowed)
        assert memory_gateway.request("POST", "/v1/memory", payload, key=denied).status_code == 403
        page: Final = memory_gateway.request("GET", "/v1/memory", key=denied, params={"scope": "agent"})
        assert page.json()["memories"] == []
        assert memory_gateway.request("GET", f"/v1/memory/{saved['key']}", key=denied).status_code in (403, 404)


def test_viewer_cannot_publish_team_notes(memory_gateway: Gateway) -> None:
    with memory_gateway.scenario() as scenario:
        team: Final = scenario.team()
        viewer: Final = scenario.user(user_role="internal_user_viewer")
        memory_gateway.post("/team/member_add", {"team_id": team, "member": {"role": "user", "user_id": viewer}})
        key: Final = scenario.key(user_id=viewer, team_id=team)
        payload: Final = {"scope": "team", "content": "Read only"}
        assert memory_gateway.request("POST", "/v1/memory", payload, key=key).status_code == 403


def test_memory_rejects_null_characters(memory_gateway: Gateway) -> None:
    with memory_gateway.scenario() as scenario:
        key: Final = scenario.key(user_id=scenario.user())
        invalid: Final = "two\x00words"
        assert memory_gateway.request("POST", "/v1/memory", {"content": invalid}, key=key).status_code in (400, 422)
        assert memory_gateway.request("GET", "/v1/memory", params={"query": invalid}, key=key).status_code in (400, 422)
