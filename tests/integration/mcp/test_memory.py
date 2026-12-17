import json
from typing import Final

from integration._support.client import Gateway
from integration._support.mcp import MEMORY_SERVER_ID, McpCaller

_TARGET: Final = {"litellm_tool_target": "litellm_memory"}


def test_personal_memory_is_private_on_a_team_key_and_shared_memory_crosses_sessions(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        team: Final = scenario.team()
        owner: Final = scenario.member(team)
        peer: Final = scenario.member(team)
        writer: Final = McpCaller(gateway, scenario.key(user_id=owner, team_id=team), "mcp")
        reader: Final = McpCaller(gateway, scenario.key(user_id=peer, team_id=team), "rest")
        later: Final = McpCaller(gateway, scenario.key(user_id=owner), "mcp")
        assert any(name.endswith("save_knowledge") for name in writer.list_tools().tools)
        private: Final = writer.call("save_knowledge", {**_TARGET, "content": "My release notes"})
        shared: Final = writer.call("litellm_remember", {**_TARGET, "scope": "team", "content": "Friday release"})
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


def test_memory_v2_and_mcp_share_facts_and_enforce_membership(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        team: Final = scenario.team()
        owner: Final = scenario.key(user_id=scenario.member(team), team_id=team)
        peer: Final = scenario.key(user_id=scenario.member(team), team_id=team)
        tools: Final = McpCaller(gateway, owner, "mcp")
        saved: Final = gateway.request("POST", "/v2/memory", {"content": "Print summary"}, key=owner)
        assert saved.status_code == 201
        identity: Final = saved.json()["id"]
        path: Final = f"/v2/memory/{identity}"
        assert gateway.request("GET", path, key=peer).status_code == 404
        assert gateway.request("GET", "/v2/memory/settings", key=peer).status_code == 403
        matches: Final = tools.call("search_knowledge", {**_TARGET, "query": "summary"})
        assert matches.ok and matches.text and json.loads(matches.text)["entries"][0]["id"] == identity
        assert tools.call("update_knowledge", {**_TARGET, "id": identity, "content": "Email summary"}).ok
        assert gateway.request("GET", path, key=owner).json()["content"] == "Email summary"
        assert gateway.request("DELETE", path, key=owner).status_code == 200
        shared: Final = tools.call("save_knowledge", {**_TARGET, "content": "Friday release", "scope": "team"})
        assert shared.ok and shared.text
        shared_path: Final = f"/v2/memory/{json.loads(shared.text)['id']}"
        assert gateway.request("PATCH", shared_path, {"content": "Monday release"}, key=owner).status_code == 200
        found: Final = gateway.request("GET", "/v2/memory", params={"query": "Monday"}, key=peer)
        assert found.json()["entries"][0]["content"] == "Monday release"
        assert gateway.request("DELETE", shared_path, key=peer).status_code == 404
        assert gateway.request("DELETE", shared_path, key=owner).status_code == 200
