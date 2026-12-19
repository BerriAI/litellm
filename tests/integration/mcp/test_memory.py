import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from integration._support.client import Gateway
from integration._support.mcp import McpCaller
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server

from litellm.proxy.mcp_server.memory_tools import MEMORY_ID as MEMORY_SERVER_ID

_TARGET: Final = {"litellm_tool_target": "litellm_memory"}


@pytest.fixture(scope="module")
def memory_gateway(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("memory")
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = directory / "memory.yaml"
    path.write_text(
        yaml.safe_dump(
            {**config, "litellm_settings": {**config["litellm_settings"], "memory_content_search_enabled": True}}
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


def test_jwt_team_removal_revokes_rest_and_native_memory(gateway: Gateway, tmp_path: Path) -> None:
    private: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public: Final = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private.public_key()))

    def respond(request: Request) -> Reply:
        return Reply(body=json.dumps({"keys": [{**public, "kid": "memory"}]}).encode())

    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = tmp_path / "jwt-memory.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                **config,
                "litellm_settings": {**config["litellm_settings"], "memory_content_search_enabled": True},
                "general_settings": {
                    **config["general_settings"],
                    "enable_jwt_auth": True,
                    "litellm_jwtauth": {"user_id_jwt_field": "sub"},
                },
            }
        )
    )
    with (
        wire_server(respond) as jwks,
        owned_proxy(gateway, tmp_path, {"JWT_PUBLIC_KEY_URL": jwks.url}, config=path) as candidate,
        candidate.scenario() as scenario,
    ):
        team: Final = scenario.team()
        member: Final = scenario.member(team)
        token: Final = jwt.encode(
            {"sub": member, "exp": int(time.time()) + 300}, private, algorithm="RS256", headers={"kid": "memory"}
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
