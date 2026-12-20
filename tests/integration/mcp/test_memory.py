import json
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from integration._support.client import Gateway, Scenario, string_value
from integration._support.mcp import McpCaller
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

from litellm.proxy.auth.dpop import access_token_hash
from litellm.proxy.mcp_server.memory_tools import MEMORY_ID as MEMORY_SERVER_ID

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
def memory_gateway(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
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
                    "user_header_mappings": [
                        {"header_name": "x-test-attribution", "litellm_user_role": "internal_user"}
                    ],
                },
            }
        )
    )
    with owned_proxy(session_gateway, directory, {}, config=path) as candidate:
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


def test_agent_memory_is_shared_only_within_the_same_team_and_agent(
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
        gateway.post("/team/member_add", {"team_id": sales, "member": {"role": "user", "user_id": author}})

        def token(user: str, agent: str, team: str) -> str:
            return jwt.encode(
                {
                    "iss": _USER_ISSUER,
                    "aud": _AUDIENCE,
                    "sub": user,
                    "agent": agent,
                    "team": team,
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
        other_team: Final = token(author, release, sales)
        gateway.post("/v1/memory", {"content": "Personal release notes"}, key=human)
        saved: Final = gateway.post("/v1/memory", {"content": "Release checklist"}, key=writer)
        assert saved["scope"] == "agent"
        mixed: Final = _proof(ec.generate_private_key(ec.SECP256R1()), writer)
        assert gateway.request("GET", "/v1/memory", key=writer, headers=mixed, params={"query": ""}).status_code == 403
        path: Final = f"/v1/memory/{saved['key']}"
        tools: Final = McpCaller(gateway, reader, "mcp")
        shared: Final = tools.call("save_knowledge", {**_TARGET, "content": "Friday release", "scope": "team"})
        assert shared.ok
        assert read(reader) == {"Release checklist", "Friday release"}
        assert read(sibling) == {"Friday release"}
        note: Final = gateway.post("/v1/memory", {"content": "Release FAQ"}, key=sibling)
        assert note["scope"] == "agent"
        assert read(sibling) == {"Friday release", "Release FAQ"}
        assert read(other_team) == set()
        assert read(human) == {"Personal release notes", "Friday release"}
        assert (
            gateway.request("POST", "/v1/memory", {"content": "Mine", "scope": "personal"}, key=writer).status_code
            == 403
        )
        forged: Final = {"content": "Mine", "scope": "agent", "scope_id": saved["scope_id"]}
        for caller in (human, sibling, other_team):
            assert gateway.request("POST", "/v1/memory", forged, key=caller).status_code == 403
            assert gateway.request("GET", path, key=caller).status_code in (403, 404)
            assert gateway.request("PUT", path, {"content": "Changed"}, key=caller).status_code == 404
            assert gateway.request("DELETE", path, key=caller).status_code in (403, 404)
        assert tools.call("update_knowledge", {**_TARGET, "id": saved["memory_id"], "content": "Release steps"}).ok
        assert read(writer) == {"Release steps", "Friday release"}
        gateway.post("/team/member_delete", {"team_id": engineering, "user_id": peer})
        revoked: Final = gateway.request("GET", path, key=reader)
        assert revoked.status_code in (401, 403, 404)
        assert gateway.request("DELETE", path, key=writer).status_code == 200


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


def _proof(
    bot: ec.EllipticCurvePrivateKey, key: str, method: str = "GET", path: str = "/v1/memory", *, age: int = 0
) -> dict[str, str]:
    public: Final = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(bot.public_key()))
    signed: Final = jwt.encode(
        {
            "htm": method,
            "htu": f"urn:litellm:{path}",
            "ath": access_token_hash(key),
            "iat": int(time.time()) - age,
            "jti": uuid.uuid4().hex,
        },
        bot,
        algorithm="ES256",
        headers={"typ": "dpop+jwt", "jwk": public},
    )
    return {"x-litellm-memory-proof": signed}


def test_bot_memory_follows_the_signing_key_and_shared_facts_follow_the_user(memory_gateway: Gateway) -> None:
    gateway: Final = memory_gateway
    with gateway.scenario() as scenario:
        team: Final = scenario.team()
        key: Final = scenario.key(user_id=scenario.member(team), team_id=team)
        peer: Final = scenario.key(user_id=scenario.member(team), team_id=team)
        other_team: Final = scenario.team()
        other: Final = scenario.key(user_id=scenario.member(other_team), team_id=other_team)
        bot: Final = ec.generate_private_key(ec.SECP256R1())
        sibling: Final = ec.generate_private_key(ec.SECP256R1())
        gateway.post("/v1/memory", {"content": "Personal"}, key=key)
        gateway.post("/v1/memory", {"content": "Team", "scope": "team"}, key=key)
        created: Final = gateway.request(
            "POST", "/v1/memory", {"content": "Thursday deploys"}, key=key, headers=_proof(bot, key, "POST")
        )
        assert created.status_code == 200 and created.json()["scope"] == "agent"
        path: Final = f"/v1/memory/{created.json()['key']}"

        def read(token: str, signer: ec.EllipticCurvePrivateKey | None = None) -> set[str]:
            headers: Final = _proof(signer, token) if signer else {}
            response: Final = gateway.request("GET", "/v1/memory", key=token, headers=headers, params={"query": ""})
            assert response.status_code == 200
            return {m["value"] for m in response.json()["memories"]}

        assert read(key) == {"Personal", "Team"}
        assert read(peer, bot) == {"Thursday deploys", "Team"}
        assert read(other, bot) == {"Thursday deploys"}
        assert read(key, sibling) == {"Team"}
        forged: Final = {"scope": "agent", "scope_id": created.json()["scope_id"], "content": "Other"}
        assert gateway.request("POST", "/v1/memory", forged, key=key).status_code == 403
        assert (
            gateway.request(
                "PUT", path, {"content": "Other"}, key=key, headers=_proof(sibling, key, "PUT", path)
            ).status_code
            == 404
        )
        assert gateway.request("DELETE", path, key=key, headers=_proof(sibling, key, "DELETE", path)).status_code == 403
        caller: Final = McpCaller(gateway, key, "mcp", headers=_proof(bot, key, "POST", "/mcp/save_knowledge"))
        assert caller.call("save_knowledge", {**_TARGET, "content": "Release notes"}).ok
        rest: Final = McpCaller(gateway, peer, "rest", headers=_proof(bot, peer, "POST", "/mcp/search_knowledge"))
        result: Final = rest.call("search_knowledge", _TARGET, MEMORY_SERVER_ID)
        assert result.ok and result.text
        assert {e["content"] for e in json.loads(result.text)["entries"]} == {
            "Thursday deploys",
            "Team",
            "Release notes",
        }
        assert gateway.request("DELETE", path, key=peer, headers=_proof(bot, peer, "DELETE", path)).status_code == 200
        assert read(key, bot) == {"Team", "Release notes"}


def test_invalid_bot_proofs_never_fall_back_to_personal_memory(memory_gateway: Gateway) -> None:
    gateway: Final = memory_gateway
    with gateway.scenario() as scenario:
        token: Final = scenario.key(user_id=scenario.user())
        bot: Final = ec.generate_private_key(ec.SECP256R1())
        gateway.post("/v1/memory", {"content": "Personal"}, key=token)

        def search(headers: dict[str, str]) -> int:
            return gateway.request("GET", "/v1/memory", key=token, headers=headers, params={"query": ""}).status_code

        proof: Final = _proof(bot, token)
        assert search(proof) == 200
        assert search(proof) == 403
        assert search(_proof(bot, token, age=180)) == 403
        assert search(_proof(bot, token, "POST")) == 403
        assert search(_proof(bot, token, path="/mcp/search_knowledge")) == 403
        assert search(_proof(bot, scenario.key(user_id=scenario.user()))) == 403
        assert search({"x-litellm-memory-proof": "invalid"}) == 403
        assert gateway.request("GET", "/v1/memory", key=token, headers=_proof(bot, token)).status_code == 403
