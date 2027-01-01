import json
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

import pytest
import yaml
from integration._support.client import (
    Gateway,
    eventually,
    gateway_from_environment,
    list_value,
    object_value,
    string_value,
)
from integration._support.mcp import McpCaller
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.shares_worker_state

_BASE_CONFIG: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
_PROTOCOL: Final = "2026-07-28"
_SERVER: Final = "researcher"
_SAMPLING_MODEL: Final = "sampling-search-model"
_SEARCH_TOOL: Final = "litellm_web_search"
_SEARCH_TARGET: Final = "/tavily/search"
_CHAT_TARGET: Final = "/v1/chat/completions"
_TAVILY_KEY: Final = "synthetic-tavily-key"
_ANSWER: Final = "answered from the search results"
_ROWS: Final = TypeAdapter(list[dict[str, JsonValue]])
_SEARCH_INPUT: Final = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
_RESEARCH_TOOL: Final = {
    "name": "research",
    "inputSchema": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]},
}


def _prompt(topic: str) -> str:
    return f"research {topic}"


def _text(content: JsonValue) -> str:
    if isinstance(content, str):
        return content
    blocks: Final = list_value(content) if isinstance(content, list) else [content]
    return "".join(string_value(block["text"]) for block in map(object_value, blocks) if block.get("type") == "text")


def _chat_completion(message: Mapping[str, JsonValue], finish_reason: str) -> Reply:
    return Reply(
        body=json.dumps(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": 1,
                "model": _SAMPLING_MODEL,
                "choices": [{"index": 0, "message": dict(message), "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            }
        ).encode()
    )


def _provider(request: Request) -> Reply:
    path: Final = urlsplit(request.target).path
    if request.method == "GET":
        return Reply(body=b'{"object":"list","data":[]}')
    body: Final = object_value(json.loads(request.body))
    if path == _SEARCH_TARGET:
        assert request.headers["authorization"] == f"Bearer {_TAVILY_KEY}", request.headers
        result: Final = {"title": "Result", "url": "https://result.invalid/a", "content": "snippet"}
        return Reply(body=json.dumps({"query": body["query"], "results": [result]}).encode())
    assert path == _CHAT_TARGET, request.target
    messages: Final = tuple(map(object_value, list_value(body["messages"])))
    if any(message["role"] == "tool" for message in messages):
        return _chat_completion({"role": "assistant", "content": _ANSWER}, "stop")
    call: Final = {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {"name": _SEARCH_TOOL, "arguments": json.dumps({"query": _text(messages[-1]["content"])})},
    }
    return _chat_completion({"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls")


def _jsonrpc(identity: JsonValue, result: Mapping[str, JsonValue]) -> Reply:
    return Reply(body=json.dumps({"jsonrpc": "2.0", "id": identity, "result": dict(result)}).encode())


def _sampling_request(topic: str) -> dict[str, JsonValue]:
    return {
        "method": "sampling/createMessage",
        "params": {
            "messages": [{"role": "user", "content": {"type": "text", "text": _prompt(topic)}}],
            "maxTokens": 64,
            "tools": [{"name": _SEARCH_TOOL, "description": "Search the web", "inputSchema": _SEARCH_INPUT}],
        },
    }


def _research_peer(request: Request) -> Reply:
    if request.method != "POST":
        return Reply(status=405)
    body: Final = object_value(json.loads(request.body))
    if "id" not in body:
        return Reply(status=202, body=b"")
    params: Final = object_value(body.get("params") or {})
    match body["method"]:
        case "server/discover":
            return _jsonrpc(
                body["id"],
                {
                    "resultType": "complete",
                    "supportedVersions": [_PROTOCOL],
                    "capabilities": {"tools": {}},
                    "cacheScope": "private",
                    "ttlMs": 0,
                },
            )
        case "tools/list":
            return _jsonrpc(
                body["id"], {"resultType": "complete", "tools": [_RESEARCH_TOOL], "cacheScope": "private", "ttlMs": 0}
            )
        case "tools/call" if not params.get("requestState"):
            topic: Final = string_value(object_value(params["arguments"])["topic"])
            return _jsonrpc(
                body["id"],
                {
                    "resultType": "input_required",
                    "requestState": "research",
                    "inputRequests": {"sample": _sampling_request(topic)},
                },
            )
        case "tools/call":
            sampled: Final = object_value(object_value(params["inputResponses"])["sample"])
            return _jsonrpc(
                body["id"],
                {
                    "resultType": "complete",
                    "content": [{"type": "text", "text": _text(sampled["content"])}],
                    "isError": False,
                },
            )
        case _:
            return Reply(
                body=json.dumps(
                    {"jsonrpc": "2.0", "id": body["id"], "error": {"code": -32601, "message": "Method not found"}}
                ).encode()
            )


@dataclass(frozen=True, slots=True)
class SamplingSearchRig:
    proxy: Gateway
    provider: Wire


def _config(directory: Path, ledger: bool, provider: Wire, peer: Wire) -> Path:
    base: Final = object_value(yaml.safe_load(_BASE_CONFIG.read_text()))
    model: Final = {
        "model_name": _SAMPLING_MODEL,
        "litellm_params": {
            "model": f"openai/{_SAMPLING_MODEL}",
            "api_base": provider.url + "/v1",
            "api_key": "synthetic-provider-key",
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
        },
    }
    server: Final = {
        "url": peer.url,
        "transport": "http",
        "protocol_version": _PROTOCOL,
        "auth_type": "true_passthrough",
        "allow_sampling": True,
        "allow_all_keys": True,
    }
    search_tool: Final = {
        "search_tool_name": "integration-search",
        "litellm_params": {"search_provider": "tavily", "api_key": _TAVILY_KEY, "api_base": provider.url + "/tavily"},
    }
    config: Final = directory / "sampling-search.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                **base,
                "model_list": [*list_value(base["model_list"]), model],
                "mcp_servers": {_SERVER: server},
                "search_tools": [search_tool],
                "general_settings": {
                    **object_value(base["general_settings"]),
                    "exclude_team_spend_from_user_spend": True,
                    "use_spend_logs_ledger": ledger,
                    "mcp_passthrough_trust_team_header": True,
                    "mcp_advertised_versions": ["2025-11-25", _PROTOCOL],
                },
                "litellm_settings": {
                    **object_value(base["litellm_settings"]),
                    "default_mcp_sampling_model": _SAMPLING_MODEL,
                    "callbacks": ["websearch_interception"],
                    "websearch_interception_params": {
                        "enabled_providers": ["openai"],
                        "search_tool_name": "integration-search",
                    },
                },
            }
        )
    )
    return config


@pytest.fixture(scope="module", params=(True, False), ids=("ledger_on", "ledger_off"))
def sampling_search_rig(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[SamplingSearchRig]:
    directory: Final = tmp_path_factory.mktemp("sampling-search")
    with wire_server(_provider) as provider, wire_server(_research_peer) as peer:
        config: Final = _config(directory, request.param is True, provider, peer)
        with gateway_from_environment() as shared, owned_proxy(shared, directory, {}, config=config) as proxy:
            yield SamplingSearchRig(proxy=proxy, provider=provider)


def _spend_logs(proxy: Gateway, key: str) -> list[dict[str, JsonValue]]:
    response: Final = proxy.request("GET", "/spend/logs", params={"api_key": key})
    assert response.status_code == 200, response.text
    return _ROWS.validate_json(response.content)


def _user_spend(proxy: Gateway, user: str) -> float:
    spend: Final = object_value(proxy.get("/user/info", {"user_id": user})["user_info"])["spend"]
    assert isinstance(spend, int | float), spend
    return float(spend)


def _row_spend(row: Mapping[str, JsonValue]) -> float:
    spend: Final = row["spend"]
    assert isinstance(spend, int | float), row
    return float(spend)


def _charged_for_every_row(observed: tuple[list[dict[str, JsonValue]], float]) -> bool:
    rows, spend = observed
    return (
        any(row["call_type"] == "asearch" for row in rows)
        and any(row["model_group"] == _SAMPLING_MODEL for row in rows)
        and spend == pytest.approx(sum(map(_row_spend, rows)))
    )


def test_a_web_search_an_mcp_sampling_call_runs_under_a_trusted_team_header_still_charges_the_user_when_excluded(
    sampling_search_rig: SamplingSearchRig,
) -> None:
    proxy: Final = sampling_search_rig.proxy
    topic: Final = uuid.uuid4().hex
    with proxy.scenario() as scenario:
        user: Final = scenario.user()
        team: Final = scenario.team()
        key: Final = scenario.key(user_id=user)
        caller: Final = McpCaller(
            proxy, key, "server_mcp", _SERVER, headers={"x-litellm-team-id": team}, protocol_version=_PROTOCOL
        )
        sampling_search_rig.provider.drain()

        outcome: Final = caller.call(f"{_SERVER}-research", {"topic": topic})

        assert outcome.ok and outcome.text == _ANSWER, outcome.raw
        posted: Final = tuple(
            (urlsplit(request.target).path, object_value(json.loads(request.body)))
            for request in sampling_search_rig.provider.drain()
            if request.method == "POST"
        )
        assert [path for path, _ in posted] == [_CHAT_TARGET, _SEARCH_TARGET, _CHAT_TARGET], posted
        assert posted[1][1]["query"] == _prompt(topic), posted

        rows, spend = eventually(
            lambda: (_spend_logs(proxy, key), _user_spend(proxy, user)),
            _charged_for_every_row,
            seconds=70,
            return_last_on_timeout=True,
        )
        searches: Final = tuple(row for row in rows if row["call_type"] == "asearch")
        assert [(row["user"], row["team_id"]) for row in searches] == [(user, team)], rows
        assert _row_spend(searches[0]) > 0, rows
        assert spend == pytest.approx(sum(map(_row_spend, rows))), (spend, rows)
