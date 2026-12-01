import json
import uuid
from pathlib import Path
from typing import Final

import httpx
import yaml
from integration._support.client import Gateway
from integration._support.mcp import ScriptedTool, _parse_rpc_body, scripted_peer, text_result, tool_calls
from integration._support.process import OwnedState, owned_proxy_process
from integration._support.wire import Reply, Request, wire_server


def _rpc(gateway: Gateway, key: str, method: str, params: dict[str, object]) -> dict[str, object]:
    response: Final = gateway.client.post(
        "/mcp",
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json, text/event-stream"},
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
    )
    body: Final = _parse_rpc_body(response)
    assert response.status_code == 200 and body is not None, response.text
    result: Final = body.get("result")
    assert isinstance(result, dict), response.text
    return result


def test_virtual_tool_uses_primary_schema_and_falls_back_with_mapped_arguments(tmp_path: Path) -> None:
    primary_id: Final = str(uuid.uuid4())
    backup_id: Final = str(uuid.uuid4())
    unavailable_id: Final = str(uuid.uuid4())
    master: Final = f"sk-{uuid.uuid4().hex}"
    schema: Final = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
    failure: Final = {**text_result("primary unavailable"), "isError": True}
    success: Final = text_result("backup answer")
    unavailable_requests: Final[list[str]] = []

    def unavailable(request: Request) -> Reply:
        unavailable_requests.append(json.loads(request.body)["method"])
        return Reply(status=503)

    with (
        scripted_peer(ScriptedTool("search", lambda _: failure, input_schema=schema)) as primary,
        scripted_peer(ScriptedTool("find", lambda _: success)) as backup,
        wire_server(unavailable) as offline,
        httpx.Client() as client,
    ):
        config: Final = tmp_path / "fallbacks.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "general_settings": {"master_key": master},
                    "mcp_servers": {
                        "primary": {**primary.registration(), "server_id": primary_id},
                        "offline": {"url": f"{offline.url}/mcp", "transport": "http", "server_id": unavailable_id},
                        "backup": {
                            **backup.registration(),
                            "server_id": backup_id,
                            "mcp_info": {"tool_response_cache": {"ttl": 300}},
                        },
                    },
                    "litellm_settings": {
                        "mcp_tool_fallbacks": {
                            "web_search": [
                                {"server": "primary", "tool": "search"},
                                {"server": "backup", "tool": "find", "arg_map": {"query": "q"}},
                            ],
                            "cold_search": [
                                {"server": "offline", "tool": "search"},
                                {"server": "backup", "tool": "find", "arg_map": {"query": "q"}},
                            ],
                            "mapped_search": [
                                {"server": "primary", "tool": "search", "arg_map": {"term": "query"}},
                                {"server": "backup", "tool": "find", "arg_map": {"term": "q"}},
                            ],
                        }
                    },
                }
            )
        )
        seed: Final = Gateway(client, master, primary.url)
        with (
            owned_proxy_process(seed, tmp_path / "proxy", {}, config=config, state=OwnedState.PRIVATE) as proxy,
            proxy.gateway.scenario() as scenario,
        ):
            both: Final = scenario.key(object_permission={"mcp_servers": [primary_id, backup_id]})
            backup_only: Final = scenario.key(
                object_permission={
                    "mcp_servers": [primary_id, backup_id],
                    "mcp_tool_permissions": {primary_id: ["different_tool"]},
                }
            )
            primary_only: Final = scenario.key(object_permission={"mcp_servers": [primary_id]})
            neither: Final = scenario.key(object_permission={"mcp_servers": []})
            listing: Final = _rpc(proxy.gateway, both, "tools/list", {})
            tools: Final = {tool["name"]: tool for tool in listing["tools"]}
            assert tools["web_search"]["inputSchema"] == schema, listing
            denied_listing: Final = _rpc(proxy.gateway, backup_only, "tools/list", {})
            assert "web_search" not in {tool["name"] for tool in denied_listing["tools"]}, denied_listing
            params: Final = {"name": "web_search", "arguments": {"query": "mcp", "limit": 3}}
            for key, expected in ((both, success), (backup_only, success), (primary_only, failure)):
                result: Final = _rpc(proxy.gateway, key, "tools/call", params)
                assert result == expected, result
            different: Final = {**params, "arguments": {"query": "mcp", "limit": 4}}
            result = _rpc(proxy.gateway, backup_only, "tools/call", different)
            assert result == success, result
            denied: Final = _rpc(proxy.gateway, neither, "tools/call", params)
            assert denied["isError"] is True, denied
            with_offline: Final = scenario.key(object_permission={"mcp_servers": [unavailable_id, backup_id]})
            before: Final = len(unavailable_requests)
            cold_result: Final = _rpc(proxy.gateway, with_offline, "tools/call", {**params, "name": "cold_search"})
            assert cold_result == success, cold_result
            assert "initialize" in unavailable_requests[before:], unavailable_requests
            mapped_schema: Final = tools["mapped_search"]["inputSchema"]
            assert mapped_schema == {
                "type": "object",
                "properties": {"term": {"type": "string"}},
                "required": ["term"],
            }, listing
            mapped_params: Final = {
                "name": "mapped_search",
                "arguments": {field: "from listing" for field in mapped_schema["required"]},
            }
            assert _rpc(proxy.gateway, both, "tools/call", mapped_params) == success
        assert [call["body"]["params"]["arguments"] for call in tool_calls(primary.drain())] == [
            {"query": "mcp", "limit": 3},
            {"query": "mcp", "limit": 3},
            {"query": "from listing"},
        ]
        assert [call["body"]["params"]["arguments"] for call in tool_calls(backup.drain())] == [
            {"q": "mcp"},
            {"q": "mcp"},
            {"q": "mcp"},
            {"q": "from listing"},
        ]
