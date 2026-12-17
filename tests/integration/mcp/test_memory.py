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
        assert any(name.endswith("litellm_remember") for name in writer.list_tools().tools)
        private: Final = writer.call("litellm_remember", {**_TARGET, "content": "My release notes"})
        shared: Final = writer.call("litellm_remember", {**_TARGET, "scope": "team", "content": "Friday release"})
        assert private.ok and private.text and shared.ok and shared.text
        personal_id: Final = json.loads(private.text)["id"]
        shared_id: Final = json.loads(shared.text)["id"]
        found: Final = reader.call("litellm_search_memory", {**_TARGET, "query": "RELEASE"}, MEMORY_SERVER_ID)
        assert found.ok and found.text
        assert [row["id"] for row in json.loads(found.text)["entries"]] == [shared_id]
        assert not reader.call("litellm_forget_memory", {**_TARGET, "id": shared_id}, MEMORY_SERVER_ID).ok
        assert later.call("litellm_update_memory", {**_TARGET, "id": shared_id, "content": "Monday release"}).ok
        updated: Final = reader.call("litellm_search_memory", {**_TARGET, "query": "release monday"}, MEMORY_SERVER_ID)
        assert updated.ok and updated.text and json.loads(updated.text)["entries"][0]["id"] == shared_id
        assert later.call("litellm_forget_memory", {**_TARGET, "id": personal_id}).ok
        assert later.call("litellm_forget_memory", {**_TARGET, "id": shared_id}).ok
