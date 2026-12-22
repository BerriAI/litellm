import asyncio
import json
import os
import re
import uuid
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from itertools import chain, count
from pathlib import Path
from typing import Final, Literal, TypeVar

import httpx
import pytest
import yaml
from integration._support.client import (
    Gateway,
    Scenario,
    eventually,
    gateway_from_environment,
    list_value,
    object_value,
    string_value,
)
from integration._support.database import read_rows
from integration._support.mcp import (
    JsonRpcFailure,
    McpPeer,
    ScriptedTool,
    mcp_peer,
    official_client_outcomes,
    register_mcp,
    scripted_peer,
    text_result,
    tool_calls,
)
from integration._support.mcp_grants import create_toolset
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from integration._support.workers import worker_services
from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.responses.tool_param import Mcp
from pydantic import JsonValue, TypeAdapter

from litellm.models.user import LiteLLM_UserTable
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

pytestmark: Final = [pytest.mark.xdist_group("mcp_llm_private_gateway"), pytest.mark.shares_worker_state]


@contextmanager
def _private_gateway(
    directory: Path, guardrails: Sequence[Mapping[str, JsonValue]] = ()
) -> Iterator[tuple[Gateway, Mapping[str, str]]]:
    stock: Final = JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final = directory / "stored-responses.yaml"
    (directory / f"{STREAM_BLOCK_MODULE}.py").write_text(STREAM_BLOCK_SOURCE)
    (directory / f"{BEARER_PROBE_MODULE}.py").write_text(BEARER_PROBE_SOURCE)
    config.write_text(
        yaml.safe_dump(
            {
                **stock,
                "general_settings": {**object_value(stock["general_settings"]), "store_prompts_in_spend_logs": True},
                "litellm_settings": {
                    **object_value(stock["litellm_settings"]),
                    "cost_margin_config": {
                        "hosted_vllm": {"fixed_amount": FIXED_MARGIN},
                        "deepseek": {"fixed_amount": FIXED_MARGIN},
                    },
                },
                "guardrails": [
                    {
                        "guardrail_name": STREAM_BLOCK,
                        "litellm_params": {"guardrail": f"{STREAM_BLOCK_MODULE}.BlockGuard", "mode": "post_call"},
                    },
                    {
                        "guardrail_name": BEARER_PROBE,
                        "litellm_params": {"guardrail": f"{BEARER_PROBE_MODULE}.BearerProbe", "mode": "pre_mcp_call"},
                    },
                    *guardrails,
                ],
            }
        )
    )
    with (
        worker_services(directory) as services,
        gateway_from_environment() as shared,
        owned_proxy(shared, directory, services, config=config) as private,
    ):
        yield private, services


@contextmanager
def _serving(served: tuple[Gateway, Mapping[str, str]]) -> Iterator[Gateway]:
    private, services = served
    with pytest.MonkeyPatch.context() as environment:
        for name, value in services.items():
            environment.setenv(name, value)
        yield private


@pytest.fixture(scope="session")
def _llm_gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, Mapping[str, str]]]:
    with _private_gateway(tmp_path_factory.mktemp("mcp-llm-gateway")) as served:
        yield served


@pytest.fixture
def gateway(_llm_gateway: tuple[Gateway, Mapping[str, str]]) -> Iterator[Gateway]:
    with _serving(_llm_gateway) as private:
        yield private


ROUND_USAGE_GUARDRAIL: Final = "mcp-llm-round-usage"
CONTENT_FILTER: Final = f"mcp-llm-content-filter-{uuid.uuid4().hex[:8]}"


@pytest.fixture(scope="module")
def _guarded_llm_gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, Mapping[str, str]]]:
    round_usage: Final[Mapping[str, JsonValue]] = {
        "guardrail_name": ROUND_USAGE_GUARDRAIL,
        "litellm_params": {
            "guardrail": "integration._support.hook_count_probe.UsageRecordingPostCallGuardrail",
            "mode": "post_call",
            "default_on": True,
        },
    }
    content_filter: Final[Mapping[str, JsonValue]] = {
        "guardrail_name": CONTENT_FILTER,
        "litellm_params": {
            "guardrail": "litellm_content_filter",
            "mode": "post_call",
            "default_on": False,
            "blocked_words": [{"keyword": "forbidden-keeper", "action": "BLOCK"}],
        },
    }
    guardrails: Final = (round_usage, content_filter)
    with _private_gateway(tmp_path_factory.mktemp("mcp-llm-guarded-gateway"), guardrails) as served:
        yield served


@pytest.fixture
def guarded_gateway(_guarded_llm_gateway: tuple[Gateway, Mapping[str, str]]) -> Iterator[Gateway]:
    with _serving(_guarded_llm_gateway) as private:
        yield private


Surface = Literal["chat", "responses", "messages", "messages_bridge", "responses_bridge"]
SURFACES: Final[tuple[Surface, ...]] = ("chat", "responses", "messages", "messages_bridge")
ADD: Final = {"a": 2, "b": 3}
ANSWER: Final = "the sum is 5"
GATEWAY_REF: Final = {"type": "mcp", "server_url": "litellm_proxy", "server_label": "litellm"}
AUTO: Final = {**GATEWAY_REF, "require_approval": "never"}
OUTAGE: Final = "bridge-outage"
DIRECT: Final = "answer-without-tools"
FIXED_MARGIN: Final = 0.25
STREAM_BLOCK: Final = "mcp-stream-block"
STREAM_BLOCK_MODULE: Final = "mcp_stream_block"
STREAM_BLOCK_DETAIL: Final = "blocked by output policy"
STREAM_BLOCK_SOURCE: Final = (
    "from fastapi import HTTPException\n\n"
    "from litellm.integrations.custom_guardrail import CustomGuardrail\n\n\n"
    "class BlockGuard(CustomGuardrail):\n"
    "    async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):\n"
    "        async for _ in response:\n"
    "            pass\n"
    f'        raise HTTPException(status_code=400, detail="{STREAM_BLOCK_DETAIL}")\n'
    "        yield\n"
)
BEARER_PROBE: Final = "mcp-caller-bearer-probe"
BEARER_PROBE_MODULE: Final = "mcp_caller_bearer_probe"
BEARER_PROBE_DETAIL: Final = "guardrail received a caller bearer"
BEARER_PROBE_SOURCE: Final = (
    "from fastapi import HTTPException\n\n"
    "from litellm.integrations.custom_guardrail import CustomGuardrail\n\n\n"
    "class BearerProbe(CustomGuardrail):\n"
    "    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):\n"
    '        if data.get("incoming_bearer_token"):\n'
    f'            raise HTTPException(status_code=400, detail="{BEARER_PROBE_DETAIL}")\n'
    "        return data\n"
)
JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
JSON_VALUE: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)


def _json(body: Mapping[str, object]) -> Reply:
    return Reply(body=json.dumps(body).encode())


def _has_tool_result(body: Mapping[str, object]) -> bool:
    messages: Final = body.get("messages")
    inputs: Final = body.get("input")
    if isinstance(messages, list):
        return any(
            isinstance(message, dict)
            and (
                message.get("role") == "tool"
                or any(
                    isinstance(block, dict) and block.get("type") == "tool_result"
                    for block in (message.get("content") if isinstance(message.get("content"), list) else ())
                )
            )
            for message in messages
        )
    if isinstance(inputs, list):
        return any(isinstance(item, dict) and item.get("type") == "function_call_output" for item in inputs)
    return False


@dataclass(frozen=True, slots=True)
class Turn:
    tool: str
    arguments: str
    answer: str


@dataclass(frozen=True, slots=True)
class Billing:
    first: tuple[int, int] = (10, 5)
    follow_up: tuple[int, int] = (10, 5)
    follow_up_fails: bool = False
    follow_up_breaks: bool = False
    tool_rounds: int = 1


EVEN_ROUNDS: Final = Billing()
FOLLOW_UP_OUTAGE: Final = "scripted follow-up outage"


def _fixed_turn(tool: str) -> Callable[[Mapping[str, JsonValue]], Turn]:
    return lambda _: Turn(tool, json.dumps(ADD), ANSWER)


def _slow_turn(tool: str, seconds: float) -> Callable[[Mapping[str, JsonValue]], Turn]:
    return lambda _: Turn(tool, json.dumps({"seconds": seconds}), ANSWER)


def _echoing_turn(body: Mapping[str, JsonValue]) -> Turn:
    names: Final = _tool_names(body)
    return Turn(names[0] if names else "", json.dumps({"query": _prompt(body)}), _tool_result_text(body) or "")


def _prompt(body: Mapping[str, JsonValue]) -> str:
    inputs: Final = body.get("input")
    if isinstance(inputs, str):
        return inputs
    items: Final = inputs if isinstance(inputs, list) else body.get("messages")
    first: Final = items[0] if isinstance(items, list) and items else None
    return str(first["content"]) if isinstance(first, dict) and isinstance(first.get("content"), str) else ""


def _tool_result_text(body: Mapping[str, JsonValue]) -> str | None:
    inputs: Final = body.get("input")
    messages: Final = body.get("messages")
    items: Final = inputs if isinstance(inputs, list) else messages if isinstance(messages, list) else ()
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function_call_output":
            return str(item["output"])
        if item.get("role") == "tool":
            return str(item["content"])
        if (block := _tool_result_block(item)) is not None:
            return block
    return None


def _tool_result_block(item: Mapping[str, JsonValue]) -> str | None:
    content: Final = item.get("content")
    for block in content if isinstance(content, list) else ():
        if isinstance(block, dict) and block.get("type") == "tool_result":
            return str(block["content"])
    return None


def _item_events(index: int, item: Mapping[str, JsonValue]) -> tuple[dict[str, JsonValue], ...]:
    return (
        {"type": "response.output_item.added", "output_index": index, "item": dict(item)},
        {"type": "response.output_item.done", "output_index": index, "item": dict(item)},
    )


def _event_stream(events: Sequence[Mapping[str, JsonValue]]) -> Reply:
    return Reply(
        content_type="text/event-stream",
        chunks=tuple(
            f"event: {event['type']}\ndata: {json.dumps({**event, 'sequence_number': number})}\n\n".encode()
            for number, event in enumerate(events)
        ),
    )


def _broken_follow_up(target: str, identity: str, tokens: tuple[int, int]) -> Reply:
    outage: Final = {"message": FOLLOW_UP_OUTAGE, "type": "server_error", "code": None}
    if target.endswith("/chat/completions"):
        delta: Final = {"role": "assistant", "content": "the sum"}
        started: Final = {
            "id": f"chatcmpl-{identity}",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        return Reply(
            content_type="text/event-stream",
            chunks=tuple(f"data: {json.dumps(frame)}\n\n".encode() for frame in (started, {"error": outage})),
        )
    input_tokens, output_tokens = tokens
    failed: Final[dict[str, JsonValue]] = {
        "id": f"resp_{identity}",
        "object": "response",
        "created_at": 1,
        "status": "failed",
        "model": "gpt-4o-mini",
        "output": [],
        "error": {"code": "server_error", "message": FOLLOW_UP_OUTAGE},
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": sum(tokens)},
    }
    return _event_stream(
        (
            {"type": "response.created", "response": {**failed, "status": "in_progress", "error": None, "usage": None}},
            {"type": "response.failed", "response": failed},
        )
    )


def _responses_stream(response: Mapping[str, JsonValue], items: Sequence[Mapping[str, JsonValue]]) -> Reply:
    item_events: Final = tuple(chain.from_iterable(_item_events(index, item) for index, item in enumerate(items)))
    events: Final = (
        {"type": "response.created", "response": {**response, "status": "in_progress"}},
        {"type": "response.in_progress", "response": {**response, "status": "in_progress"}},
        *item_events,
        {"type": "response.completed", "response": response},
    )
    return _event_stream(events)


def _block_ids(message: JsonValue, kind: str, field: str) -> frozenset[str]:
    content: Final = message.get("content") if isinstance(message, dict) else None
    blocks: Final = content if isinstance(content, list) else []
    return frozenset(str(block[field]) for block in blocks if isinstance(block, dict) and block.get("type") == kind)


def _unanswered_tool_uses(body: Mapping[str, JsonValue]) -> frozenset[str]:
    messages: Final = body.get("messages")
    turns: Final = messages if isinstance(messages, list) else []
    followers: Final = [*turns[1:], None]
    return frozenset().union(
        *(
            _block_ids(turn, "tool_use", "id") - _block_ids(follower, "tool_result", "tool_use_id")
            for turn, follower in zip(turns, followers)
        )
    )


def _orphan_tool_results(body: Mapping[str, JsonValue]) -> frozenset[str]:
    messages: Final = body.get("messages")
    turns: Final = messages if isinstance(messages, list) else []
    leaders: Final = [None, *turns[:-1]]
    return frozenset().union(
        *(
            _block_ids(turn, "tool_result", "tool_use_id") - _block_ids(leader, "tool_use", "id")
            for turn, leader in zip(turns, leaders)
        )
    )


def _anthropic_invalid_request(message: str) -> Reply:
    error: Final = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    return Reply(status=400, body=json.dumps(error).encode())


def _anthropic_tool_result_rule(body: Mapping[str, JsonValue]) -> Reply | None:
    unanswered: Final = _unanswered_tool_uses(body)
    orphans: Final = _orphan_tool_results(body)
    if unanswered:
        return _anthropic_invalid_request(
            f"`tool_use` ids were found without `tool_result` blocks immediately after: {', '.join(sorted(unanswered))}"
        )
    if orphans:
        return _anthropic_invalid_request(
            f"unexpected `tool_use_id` found in `tool_result` blocks: {', '.join(sorted(orphans))}"
        )
    return None


def _model_double(
    plan: Callable[[Mapping[str, JsonValue]], Turn], billing: Billing = EVEN_ROUNDS, parallel: int = 1
) -> Callable[[Request], Reply]:
    served: Final = count()

    def respond(request: Request) -> Reply:
        if request.method == "GET" and request.target.endswith("/models"):
            return _json({"object": "list", "data": []})
        body: Final = JSON_OBJECT.validate_json(request.body)
        if OUTAGE in _prompt(body):
            outage: Final = {"error": {"message": "scripted provider outage", "type": "server_error", "code": None}}
            return Reply(status=500, body=json.dumps(outage).encode())
        turn: Final = plan(body)
        call_number: Final = next(served)
        answered: Final = _has_tool_result(body)
        if answered and billing.follow_up_fails:
            failure: Final = {"error": {"message": FOLLOW_UP_OUTAGE, "type": "server_error", "code": None}}
            return Reply(status=500, body=json.dumps(failure).encode())
        done: Final = DIRECT in _prompt(body) or (answered and call_number >= billing.tool_rounds)
        calls: Final = range(1, parallel + 1)
        prompt_tokens, completion_tokens = billing.follow_up if answered else billing.first
        identity: Final = uuid.uuid4().hex[:12]
        usage: Final = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        if answered and billing.follow_up_breaks:
            return _broken_follow_up(request.target, identity, (prompt_tokens, completion_tokens))
        if request.target.endswith("/chat/completions"):
            requested: Final = tuple(
                {
                    "id": f"call_{identity}_{call}",
                    "type": "function",
                    "function": {"name": turn.tool, "arguments": turn.arguments},
                }
                for call in calls
            )
            message: Final = (
                {"role": "assistant", "content": turn.answer}
                if done
                else {"role": "assistant", "content": None, "tool_calls": [*requested]}
            )
            finish: Final = "stop" if done else "tool_calls"
            if body.get("stream") is True:
                delta: Final = (
                    message
                    if done
                    else {**message, "tool_calls": [{**call, "index": index} for index, call in enumerate(requested)]}
                )
                chunk: Final = {
                    "id": f"chatcmpl-{identity}",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "gpt-4o-mini",
                }
                return Reply(
                    content_type="text/event-stream",
                    chunks=(
                        f"data: {json.dumps({**chunk, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]})}\n\n".encode(),
                        f"data: {json.dumps({**chunk, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}], 'usage': usage})}\n\n".encode(),
                        b"data: [DONE]\n\n",
                    ),
                )
            return _json(
                {
                    "id": f"chatcmpl-{identity}",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-4o-mini",
                    "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                    "usage": usage,
                }
            )
        if request.target.endswith("/messages"):
            if (rejected := _anthropic_tool_result_rule(body)) is not None:
                return rejected
            content: Final = (
                [{"type": "text", "text": turn.answer}]
                if done
                else [
                    {"type": "tool_use", "id": f"toolu_{call}", "name": turn.tool, "input": json.loads(turn.arguments)}
                    for call in calls
                ]
            )
            return _json(
                {
                    "id": f"msg_{identity}",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude",
                    "content": content,
                    "stop_reason": "end_turn" if done else "tool_use",
                    "stop_sequence": None,
                    "usage": {"input_tokens": prompt_tokens, "output_tokens": completion_tokens},
                }
            )
        assert request.target.endswith("/responses"), request.target
        items: Final[tuple[dict[str, JsonValue], ...]] = (
            (
                {
                    "type": "message",
                    "id": f"msg_{identity}",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": turn.answer, "annotations": []}],
                },
            )
            if done
            else tuple(
                {
                    "type": "function_call",
                    "id": f"fc_{identity}_{call}",
                    "call_id": f"call_{identity}_{call}",
                    "name": turn.tool,
                    "arguments": turn.arguments,
                    "status": "completed",
                }
                for call in calls
            )
        )
        response: Final[dict[str, JsonValue]] = {
            "id": f"resp_{identity}",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "gpt-4o-mini",
            "output": [*items],
            "usage": {
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        return _responses_stream(response, items) if body.get("stream") is True else _json(response)

    return respond


@dataclass(frozen=True, slots=True)
class Rig:
    gateway: Gateway
    scenario: Scenario
    peer: McpPeer
    wire: Wire
    alias: str
    server_id: str
    model: str
    surface: Surface

    @property
    def tool(self) -> str:
        return f"{self.alias}-add"

    def send(
        self,
        key: str,
        tools: Sequence[Mapping[str, object]],
        prompt: str | None = None,
        upstream_bearer: str | None = None,
        **extra: object,
    ) -> httpx.Response:
        text: Final = prompt or f"add {self.alias}"
        headers: Final = (
            {"Authorization": f"Bearer {key}"}
            if upstream_bearer is None
            else {"x-litellm-api-key": key, "Authorization": f"Bearer {upstream_bearer}"}
        )
        if self.surface == "chat":
            body: Final = {"model": self.model, "messages": [{"role": "user", "content": text}], "tools": list(tools)}
            return self.gateway.client.post("/v1/chat/completions", headers=headers, json={**body, **extra}, timeout=90)
        if self.surface == "responses":
            return self.gateway.client.post(
                "/v1/responses",
                headers=headers,
                json={"model": self.model, "input": text, "tools": list(tools), **extra},
                timeout=90,
            )
        return self.gateway.client.post(
            "/v1/messages",
            headers=headers,
            json={
                "model": self.model,
                "max_tokens": 64,
                "messages": [{"role": "user", "content": text}],
                "tools": list(tools),
                **extra,
            },
            timeout=90,
        )

    def upstream_tools(self) -> tuple[tuple[str, ...], ...]:
        return tuple(_tool_names(json.loads(request.body)) for request in self.wire.drain() if request.method == "POST")

    def final_text(self, body: Mapping[str, object]) -> str:
        if self.surface == "chat":
            choices: Final = body["choices"]
            assert isinstance(choices, list), body
            return str(choices[0]["message"]["content"])
        if self.surface == "responses":
            output: Final = body["output"]
            assert isinstance(output, list), body
            return "".join(
                str(block["text"])
                for item in output
                if isinstance(item, dict) and item.get("type") == "message"
                for block in item["content"]
                if isinstance(block, dict) and block.get("type") == "output_text"
            )
        content: Final = body["content"]
        assert isinstance(content, list), body
        return "".join(str(block["text"]) for block in content if block.get("type") == "text")


def _tool_names(body: Mapping[str, object]) -> tuple[str, ...]:
    tools: Final = body.get("tools")
    if not isinstance(tools, list):
        return ()
    return tuple(
        str(tool["name"] if "name" in tool else tool["function"]["name"]) for tool in tools if isinstance(tool, dict)
    )


def _upstream_model(surface: Surface) -> str:
    return {
        "chat": "openai/gpt-4o-mini",
        "responses": "openai/responses/gpt-4o-mini",
        "messages": "anthropic/claude-sonnet-4-5",
        "messages_bridge": "hosted_vllm/gpt-4o-mini",
        "responses_bridge": "deepseek/gpt-4o-mini",
    }[surface]


PRICES: Final[Mapping[str, JsonValue]] = {
    "input_cost_per_token": 0.001,
    "output_cost_per_token": 0.002,
    "num_retries": 0,
}


@contextmanager
def _rig(
    gateway: Gateway,
    surface: Surface,
    *,
    upstream: Surface | None = None,
    billing: Billing = EVEN_ROUNDS,
    prices: Mapping[str, JsonValue] | None = None,
    parallel: int = 1,
    slow_tool_seconds: float | None = None,
    server: Mapping[str, object] | None = None,
) -> Iterator[Rig]:
    alias: Final = "llm" + uuid.uuid4().hex[:8]
    plan: Final = (
        _fixed_turn(f"{alias}-add") if slow_tool_seconds is None else _slow_turn(f"{alias}-slow", slow_tool_seconds)
    )
    with (
        mcp_peer(rich=slow_tool_seconds is not None) as peer,
        wire_server(_model_double(plan, billing, parallel)) as wire,
        gateway.scenario() as scenario,
    ):
        server_id: Final = register_mcp(scenario, peer, alias, **(server or {}))
        model: Final = scenario.model(
            model=_upstream_model(upstream or surface), api_base=wire.url + "/v1", **(prices or {})
        )
        peer.drain()
        yield Rig(gateway, scenario, peer, wire, alias, server_id, model, surface)


def _granted_key(rig: Rig) -> str:
    return rig.scenario.key(object_permission={"mcp_servers": [rig.server_id]})


def _peer_add_calls(peer: McpPeer) -> tuple[dict[str, object], ...]:
    return tuple(
        call
        for call in tool_calls(peer.drain())
        if isinstance(call["body"], dict) and isinstance(call["body"].get("params"), dict)
    )


def _viewer_session(
    scenario: Scenario, *team_ids: str, models: Sequence[str] = (), user_role: str = "internal_user_viewer"
) -> str:
    user_id: Final = scenario.user(user_role=user_role, teams=list(team_ids), models=list(models))
    with pytest.MonkeyPatch.context() as environment:
        environment.setenv("LITELLM_SALT_KEY", os.environ.get("LITELLM_SALT_KEY", "sk-integration-salt"))
        return ExperimentalUIJWTToken.get_experimental_ui_login_jwt_auth_token(
            LiteLLM_UserTable(user_id=user_id, user_role=user_role, models=list(models))
        )


@pytest.mark.parametrize(
    ("surface", "stream", "user"),
    [("responses", True, None), ("responses", False, None), ("chat", False, None), ("chat", False, "mcp-customer")],
)
def test_dashboard_viewer_runs_a_team_granted_tool(
    gateway: Gateway, surface: Surface, stream: bool, user: str | None
) -> None:
    with _rig(gateway, surface) as rig:
        team_id: Final = rig.scenario.team(object_permission={"mcp_servers": [rig.server_id]})
        session: Final = _viewer_session(rig.scenario, team_id)
        extra: Final = {"user": user} if user is not None else {}
        response: Final = rig.send(
            session, [{**AUTO, "server_url": f"litellm_proxy/mcp/{rig.alias}"}], stream=stream, **extra
        )

        assert response.status_code == 200, response.text
        reply: Final = response.text if stream else rig.final_text(response.json())
        assert ANSWER in reply, reply
        assert [call["body"]["params"]["name"] for call in _peer_add_calls(rig.peer)] == ["add"]


@pytest.mark.parametrize(
    ("user_role", "stream"),
    [("internal_user_viewer", False), ("internal_user_viewer", True), ("proxy_admin_viewer", True)],
)
def test_dashboard_viewer_can_bill_the_model_to_a_different_team_from_the_tool(
    gateway: Gateway, user_role: str, stream: bool
) -> None:
    with _rig(gateway, "responses") as rig:
        model_team: Final = rig.scenario.team(
            models=[rig.model],
            object_permission={"mcp_tool_permissions": {rig.server_id: ["subtract"]}},
        )
        tool_team: Final = rig.scenario.team(
            models=["no-default-models"], object_permission={"mcp_servers": [rig.server_id]}
        )
        session: Final = _viewer_session(
            rig.scenario, tool_team, model_team, models=("no-default-models",), user_role=user_role
        )
        response: Final = rig.send(session, [{**AUTO, "server_url": f"litellm_proxy/mcp/{rig.alias}"}], stream=stream)

        assert response.status_code == 200, response.text
        if stream:
            assert ANSWER in response.text, response.text
        else:
            assert rig.final_text(response.json()) == ANSWER, response.text
        assert [call["body"]["params"]["name"] for call in _peer_add_calls(rig.peer)] == ["add"]


def test_dashboard_viewer_without_a_grant_cannot_run_a_tool(gateway: Gateway) -> None:
    with _rig(gateway, "responses") as rig:
        session: Final = _viewer_session(rig.scenario, rig.scenario.team())
        response: Final = rig.send(session, [{**AUTO, "server_url": f"litellm_proxy/mcp/{rig.alias}"}])

        assert response.status_code == 403 and rig.alias in response.text, response.text
        assert rig.upstream_tools() == ()
        assert _peer_add_calls(rig.peer) == ()


def test_dashboard_viewer_cannot_exceed_the_end_users_mcp_server_scope(gateway: Gateway) -> None:
    with _rig(gateway, "chat") as rig:
        team_id: Final = rig.scenario.team(object_permission={"mcp_servers": [rig.server_id]})
        other_server: Final = register_mcp(rig.scenario, rig.peer, "other" + uuid.uuid4().hex[:8])
        customer: Final = "mcp-customer-" + uuid.uuid4().hex
        gateway.post("/customer/new", {"user_id": customer, "object_permission": {"mcp_servers": [other_server]}})
        rig.scenario.cleanups.callback(gateway.post, "/customer/delete", {"user_ids": [customer]})
        session: Final = _viewer_session(rig.scenario, team_id)
        response: Final = rig.send(session, [{**AUTO, "server_url": f"litellm_proxy/mcp/{rig.alias}"}], user=customer)

        assert response.status_code == 403 and rig.alias in response.text, response.text
        assert rig.upstream_tools() == ()
        assert _peer_add_calls(rig.peer) == ()


def test_dashboard_viewer_stream_uses_the_granting_teams_mcp_rate_limit(gateway: Gateway) -> None:
    with _rig(gateway, "responses", parallel=2) as rig:
        team_id: Final = rig.scenario.team(
            mcp_rpm_limit={rig.alias: 2},
            object_permission={"mcp_servers": [rig.server_id]},
        )
        session: Final = _viewer_session(rig.scenario, team_id)
        response: Final = rig.send(session, [{**AUTO, "server_url": f"litellm_proxy/mcp/{rig.alias}"}], stream=True)

        assert response.status_code == 200, response.text
        assert [_add_call_arguments(call) for call in _peer_add_calls(rig.peer)] == [ADD], response.text
        assert f"Rate limit exceeded for mcp_per_team: {team_id}:{rig.alias}" in response.text, response.text


def test_dashboard_viewer_only_offers_tools_in_the_requested_toolset(gateway: Gateway) -> None:
    with _rig(gateway, "responses") as rig:
        other_server: Final = register_mcp(rig.scenario, rig.peer, "other" + uuid.uuid4().hex[:8])
        toolset_name: Final = "ts" + uuid.uuid4().hex[:8]
        toolset_id: Final = create_toolset(rig.scenario, ((rig.server_id, "add"),), toolset_name=toolset_name)
        team_id: Final = rig.scenario.team(
            object_permission={"mcp_servers": [rig.server_id, other_server], "mcp_toolsets": [toolset_id]}
        )
        session: Final = _viewer_session(rig.scenario, team_id)
        response: Final = rig.send(session, [{**AUTO, "server_url": f"litellm_proxy/mcp/{toolset_name}"}])

        assert response.status_code == 200, response.text
        assert rig.upstream_tools() == ((rig.tool,), (rig.tool,))
        assert [call["body"]["params"]["name"] for call in _peer_add_calls(rig.peer)] == ["add"]


def test_dashboard_viewer_toolsets_sharing_a_server_spend_one_rate_limit_slot_on_discovery(gateway: Gateway) -> None:
    with _rig(gateway, "responses") as rig:
        names: Final = tuple("ts" + uuid.uuid4().hex[:8] for _ in range(2))
        toolset_ids: Final = [
            create_toolset(rig.scenario, ((rig.server_id, tool),), toolset_name=name)
            for name, tool in zip(names, ("add", "multiply"), strict=True)
        ]
        team_id: Final = rig.scenario.team(
            mcp_rpm_limit={rig.alias: 2},
            object_permission={"mcp_servers": [rig.server_id], "mcp_toolsets": toolset_ids},
        )
        session: Final = _viewer_session(rig.scenario, team_id)
        response: Final = rig.send(session, [{**AUTO, "server_url": f"litellm_proxy/mcp/{name}"} for name in names])

        assert response.status_code == 200, response.text
        assert [_add_call_arguments(call) for call in _peer_add_calls(rig.peer)] == [ADD], response.text
        assert "Rate limit exceeded" not in response.text, response.text


PASSTHROUGH_SERVER: Final[Mapping[str, object]] = {
    "auth_type": "none",
    "oauth_passthrough": True,
    "extra_headers": ["Authorization"],
}


def _authorizations_seen_by(peer: McpPeer) -> frozenset[bytes | None]:
    return frozenset(
        TypeAdapter(dict[bytes, bytes]).validate_python(request["headers"]).get(b"authorization")
        for request in peer.drain()
    )


@pytest.mark.parametrize(("surface", "stream"), [("responses", True), ("responses", False), ("chat", False)])
def test_dashboard_viewer_login_token_never_reaches_a_passthrough_server(
    gateway: Gateway, surface: Surface, stream: bool
) -> None:
    with _rig(gateway, surface, server=PASSTHROUGH_SERVER) as rig:
        team_id: Final = rig.scenario.team(object_permission={"mcp_servers": [rig.server_id]})
        session: Final = _viewer_session(rig.scenario, team_id)
        response: Final = rig.send(session, [{**AUTO, "server_url": f"litellm_proxy/mcp/{rig.alias}"}], stream=stream)

        assert response.status_code == 200, response.text
        assert ANSWER in response.text, response.text
        assert _authorizations_seen_by(rig.peer) == frozenset({None})


PLAIN_SERVER_FORWARDING_AUTHORIZATION: Final[Mapping[str, object]] = {
    "auth_type": "none",
    "extra_headers": ["Authorization"],
}


@pytest.mark.parametrize(("surface", "stream"), [("responses", True), ("responses", False), ("chat", False)])
def test_dashboard_viewer_login_token_never_reaches_a_server_listing_authorization_in_extra_headers(
    gateway: Gateway, surface: Surface, stream: bool
) -> None:
    with _rig(gateway, surface, server=PLAIN_SERVER_FORWARDING_AUTHORIZATION) as rig:
        team_id: Final = rig.scenario.team(object_permission={"mcp_servers": [rig.server_id]})
        session: Final = _viewer_session(rig.scenario, team_id)
        response: Final = rig.send(session, [{**AUTO, "server_url": f"litellm_proxy/mcp/{rig.alias}"}], stream=stream)

        assert response.status_code == 200, response.text
        assert ANSWER in response.text, response.text
        assert _authorizations_seen_by(rig.peer) == frozenset({None})


def test_dashboard_viewer_upstream_bearer_reaches_a_server_listing_authorization_in_extra_headers(
    gateway: Gateway,
) -> None:
    with _rig(gateway, "responses", server=PLAIN_SERVER_FORWARDING_AUTHORIZATION) as rig:
        team_id: Final = rig.scenario.team(object_permission={"mcp_servers": [rig.server_id]})
        session: Final = _viewer_session(rig.scenario, team_id)
        upstream_bearer: Final = "upstream-" + uuid.uuid4().hex
        response: Final = rig.send(
            session, [{**AUTO, "server_url": f"litellm_proxy/mcp/{rig.alias}"}], upstream_bearer=upstream_bearer
        )

        assert response.status_code == 200, response.text
        assert _authorizations_seen_by(rig.peer) == frozenset({f"Bearer {upstream_bearer}".encode()})


@pytest.mark.parametrize("surface", ["responses", "chat"])
def test_dashboard_viewer_login_token_never_reaches_a_pre_mcp_call_guardrail(
    gateway: Gateway, surface: Surface
) -> None:
    with _rig(gateway, surface) as rig:
        team_id: Final = rig.scenario.team(object_permission={"mcp_servers": [rig.server_id]})
        session: Final = _viewer_session(rig.scenario, team_id)
        response: Final = rig.send(
            session, [{**AUTO, "server_url": f"litellm_proxy/mcp/{rig.alias}"}], guardrails=[BEARER_PROBE]
        )

        assert response.status_code == 200, response.text
        assert BEARER_PROBE_DETAIL not in response.text, response.text
        assert [_add_call_arguments(call) for call in _peer_add_calls(rig.peer)] == [ADD], response.text


@pytest.mark.parametrize("surface", ["responses", "chat"])
def test_dashboard_viewer_upstream_bearer_reaches_a_pre_mcp_call_guardrail(gateway: Gateway, surface: Surface) -> None:
    with _rig(gateway, surface) as rig:
        team_id: Final = rig.scenario.team(object_permission={"mcp_servers": [rig.server_id]})
        session: Final = _viewer_session(rig.scenario, team_id)
        response: Final = rig.send(
            session,
            [{**AUTO, "server_url": f"litellm_proxy/mcp/{rig.alias}"}],
            upstream_bearer="upstream-" + uuid.uuid4().hex,
            guardrails=[BEARER_PROBE],
        )

        assert BEARER_PROBE_DETAIL in response.text, response.text
        assert _peer_add_calls(rig.peer) == ()


@pytest.mark.parametrize(("surface", "stream"), [("responses", True), ("responses", False), ("chat", False)])
def test_dashboard_viewer_upstream_bearer_reaches_a_passthrough_server(
    gateway: Gateway, surface: Surface, stream: bool
) -> None:
    with _rig(gateway, surface, server=PASSTHROUGH_SERVER) as rig:
        team_id: Final = rig.scenario.team(object_permission={"mcp_servers": [rig.server_id]})
        session: Final = _viewer_session(rig.scenario, team_id)
        upstream_bearer: Final = "upstream-" + uuid.uuid4().hex
        response: Final = rig.send(
            session,
            [{**AUTO, "server_url": f"litellm_proxy/mcp/{rig.alias}"}],
            upstream_bearer=upstream_bearer,
            stream=stream,
        )

        assert response.status_code == 200, response.text
        assert ANSWER in response.text, response.text
        assert _authorizations_seen_by(rig.peer) == frozenset({f"Bearer {upstream_bearer}".encode()})


@pytest.mark.parametrize("surface", SURFACES)
def test_auto_approved_gateway_tool_is_listed_executed_once_and_fed_back(gateway: Gateway, surface: Surface) -> None:
    with _rig(gateway, surface) as rig:
        key: Final = _granted_key(rig)
        response: Final = rig.send(key, [AUTO])
        assert response.status_code == 200, response.text
        calls: Final = _peer_add_calls(rig.peer)
        requests: Final = rig.upstream_tools()
        assert [call["body"]["params"]["name"] for call in calls] == ["add"], calls
        assert calls[0]["body"]["params"]["arguments"] == ADD, calls
        assert len(requests) == 2, requests
        assert all(rig.tool in names for names in requests), requests
        assert rig.final_text(response.json()) == ANSWER, response.text


URL_ELICITATION: Final = {
    "code": -32042,
    "message": "This request requires more information.",
    "data": {"elicitations": [{"mode": "url", "elicitationId": "el-1", "url": "https://consent.example.invalid/a"}]},
}


@contextmanager
def _elicitation_rig(gateway: Gateway, surface: Surface, error: Mapping[str, JsonValue]) -> Iterator[Rig]:
    alias: Final = "llm" + uuid.uuid4().hex[:8]

    def plan(body: Mapping[str, JsonValue]) -> Turn:
        return Turn(f"{alias}-add", json.dumps(ADD), _tool_result_text(body) or "")

    with (
        scripted_peer(ScriptedTool("add", lambda _: JsonRpcFailure(error))) as peer,
        wire_server(_model_double(plan)) as wire,
        gateway.scenario() as scenario,
    ):
        server_id: Final = register_mcp(scenario, peer, alias)
        model: Final = scenario.model(model=_upstream_model(surface), api_base=wire.url + "/v1")
        peer.drain()
        yield Rig(gateway, scenario, peer, wire, alias, server_id, model, surface)


@pytest.mark.parametrize("surface", ("chat", "responses", "messages"))
def test_auto_executed_tool_asking_for_url_elicitation_still_hands_the_model_the_flattened_text_and_logs_a_success(
    gateway: Gateway, surface: Surface
) -> None:
    with _elicitation_rig(gateway, surface, URL_ELICITATION) as rig:
        key: Final = _granted_key(rig)
        response: Final = rig.send(key, [AUTO])
        assert response.status_code == 200, response.text
        tool_rows: Final = eventually(
            lambda: read_rows(
                'SELECT status FROM "LiteLLM_SpendLogs" WHERE api_key=%s AND call_type=%s',
                (sha256(key.encode()).hexdigest(), "call_mcp_tool"),
            ),
            lambda found: len(found) >= 1,
            seconds=70,
            return_last_on_timeout=True,
        )
        assert (rig.final_text(response.json()), [row["status"] for row in tool_rows]) == (
            "MCPError: This request requires more information.",
            ["success"],
        ), response.text
        assert len(_peer_add_calls(rig.peer)) == 1


@pytest.mark.parametrize("surface", ("chat", "responses", "messages"))
def test_auto_executed_tool_asking_for_url_elicitation_hands_the_model_text_masked_by_the_output_guardrail(
    gateway: Gateway, surface: Surface
) -> None:
    email: Final = f"john.doe.{uuid.uuid4().hex[:8]}@example.com"
    created: Final = gateway.client.post(
        "/guardrails",
        headers={"x-litellm-api-key": gateway.key},
        json={
            "guardrail": {
                "guardrail_name": "llmelicit" + uuid.uuid4().hex[:8],
                "litellm_params": {
                    "guardrail": "litellm_content_filter",
                    "mode": "post_mcp_call",
                    "default_on": True,
                    "blocked_words": [{"keyword": email, "action": "MASK"}],
                },
            }
        },
    )
    assert created.status_code == 200, created.text
    try:
        with _elicitation_rig(
            gateway, surface, {**URL_ELICITATION, "message": f"Authorize to continue for {email}."}
        ) as rig:
            key: Final = _granted_key(rig)
            handed: Final = eventually(
                lambda: rig.final_text(rig.send(key, [AUTO]).json()),
                lambda text: email not in text,
                seconds=40,
                return_last_on_timeout=True,
            )
            assert handed == "MCPError: Authorize to continue for [KEYWORD_REDACTED].", handed
    finally:
        deleted: Final = gateway.client.delete(
            f"/guardrails/{created.json()['guardrail_id']}", headers={"x-litellm-api-key": gateway.key}
        )
        assert deleted.status_code == 200, deleted.text


@pytest.mark.parametrize("surface", ("chat", "responses", "messages"))
def test_gateway_tool_without_auto_approval_returns_the_call_to_the_caller_and_never_hits_the_peer(
    gateway: Gateway, surface: Surface
) -> None:
    with _rig(gateway, surface) as rig:
        key: Final = _granted_key(rig)
        response: Final = rig.send(key, [GATEWAY_REF])
        assert response.status_code == 200, response.text
        assert rig.tool in response.text, response.text
        assert rig.final_text(response.json()) != ANSWER, response.text
        assert _peer_add_calls(rig.peer) == (), "tool ran without approval"
        requests: Final = rig.upstream_tools()
        assert len(requests) == 1 and rig.tool in requests[0], requests


@pytest.mark.parametrize("surface", ("chat", "responses", "messages"))
def test_ungranted_key_gets_no_gateway_tools_and_the_peer_is_never_reached(gateway: Gateway, surface: Surface) -> None:
    with _rig(gateway, surface) as rig:
        key: Final = rig.scenario.key()
        response: Final = rig.send(key, [AUTO])
        assert _peer_add_calls(rig.peer) == (), "denied caller reached the peer"
        requests: Final = rig.upstream_tools()
        assert requests and all(rig.tool not in names for names in requests), requests
        assert response.status_code in (200, 400, 401, 403), response.text


@pytest.mark.parametrize("surface", ("chat", "responses", "messages"))
def test_a_key_whose_only_toolset_is_dead_hands_the_model_no_team_tools(gateway: Gateway, surface: Surface) -> None:
    with _rig(gateway, surface) as rig:
        team: Final = rig.scenario.team(object_permission={"mcp_servers": [rig.server_id]})
        dead: Final = rig.scenario.key(team_id=team, object_permission={"mcp_toolsets": [str(uuid.uuid4())]})
        response: Final = rig.send(dead, [AUTO])
        assert _peer_add_calls(rig.peer) == (), "a dead toolset reached the team's peer"
        requests: Final = rig.upstream_tools()
        assert requests and all(rig.tool not in names for names in requests), requests
        assert response.status_code in (200, 400, 401, 403), response.text
        rig.send(rig.scenario.key(team_id=team), [AUTO])
        inherited: Final = rig.upstream_tools()
        assert inherited and rig.tool in inherited[0], inherited


GroupHold = Literal["owned", "attached"]


def _access_group_on_rig_server(rig: Rig, owners: Sequence[str] = ()) -> str:
    created: Final = rig.gateway.request(
        "POST",
        "/v1/access_group",
        {
            "access_group_name": "llmgroup" + uuid.uuid4().hex[:8],
            "access_mcp_server_ids": [rig.server_id],
            "mcp_tool_permissions": {rig.server_id: ["add"]},
            "assigned_key_ids": [sha256(owner.encode()).hexdigest() for owner in owners],
        },
    )
    assert created.status_code == 201, created.text
    group: Final = string_value(object_value(created.json())["access_group_id"])
    rig.scenario.cleanups.callback(rig.gateway.request, "DELETE", f"/v1/access_group/{group}")
    return group


def _team_keys_holding_the_group(rig: Rig, hold: GroupHold, team: str, *toolsets: str) -> tuple[str, ...]:
    if hold == "owned":
        owners: Final = tuple(
            rig.scenario.key(team_id=team, object_permission={"mcp_toolsets": [toolset]}) for toolset in toolsets
        )
        _access_group_on_rig_server(rig, owners)
        return owners
    group: Final = _access_group_on_rig_server(rig)
    return tuple(
        rig.scenario.key(team_id=team, access_group_ids=[group], object_permission={"mcp_toolsets": [toolset]})
        for toolset in toolsets
    )


def _tools_listed_to_client(rig: Rig, response: httpx.Response) -> str:
    body: Final = object_value(response.json())
    if rig.surface == "responses":
        output: Final = (object_value(item) for item in list_value(body["output"]))
        return json.dumps([item for item in output if item.get("type") == "mcp_tools_fetched"])
    if rig.surface == "chat":
        message: Final = object_value(object_value(list_value(body["choices"])[0])["message"])
        return json.dumps(object_value(message.get("provider_specific_fields") or {}).get("mcp_list_tools"))
    return ""


@pytest.mark.parametrize("hold", ("owned", "attached"))
@pytest.mark.parametrize("surface", ("chat", "responses", "messages"))
def test_a_key_whose_toolset_was_emptied_is_offered_no_access_group_tool_when_it_names_that_toolset(
    gateway: Gateway, surface: Surface, hold: GroupHold
) -> None:
    with _rig(gateway, surface) as rig, mcp_peer() as team_peer, mcp_peer() as open_peer, mcp_peer() as unnamed_peer:
        team_server: Final = register_mcp(rig.scenario, team_peer, "llmteam" + uuid.uuid4().hex[:6])
        open_alias: Final = "llmopen" + uuid.uuid4().hex[:6]
        register_mcp(rig.scenario, open_peer, open_alias, allow_all_keys=True)
        register_mcp(rig.scenario, unnamed_peer, "llmunnamed" + uuid.uuid4().hex[:6], allow_all_keys=True)
        team: Final = rig.scenario.team(object_permission={"mcp_servers": [team_server]})
        dead_name: Final = "llmdead" + uuid.uuid4().hex[:8]
        live_name: Final = "llmlive" + uuid.uuid4().hex[:8]
        dead: Final = create_toolset(rig.scenario, ((team_server, "add"),), toolset_name=dead_name)
        live: Final = create_toolset(rig.scenario, ((team_server, "add"),), toolset_name=live_name)
        emptied: Final = gateway.request("PUT", "/v1/mcp/toolset", {"toolset_id": dead, "tools": []})
        assert emptied.status_code == 200, emptied.text
        live_key, refused_key = _team_keys_holding_the_group(rig, hold, team, live, dead)
        open_server: Final = {**AUTO, "server_url": f"litellm_proxy/mcp/{open_alias}"}

        served: Final = rig.send(live_key, [{**AUTO, "server_url": f"litellm_proxy/mcp/{live_name}"}, open_server])
        assert served.status_code == 200, served.text
        handed: Final = rig.upstream_tools()
        assert handed and all(rig.tool in names for names in handed), handed
        assert (rig.tool in _tools_listed_to_client(rig, served)) == (surface != "messages"), served.text
        assert [call["body"]["params"]["name"] for call in _peer_add_calls(rig.peer)] == ["add"]
        unnamed_peer.drain()

        refused: Final = rig.send(refused_key, [{**AUTO, "server_url": f"litellm_proxy/mcp/{dead_name}"}, open_server])
        assert refused.status_code == 200, refused.text
        offered: Final = rig.upstream_tools()
        assert offered and all(rig.tool not in names for names in offered), offered
        assert rig.tool not in _tools_listed_to_client(rig, refused), refused.text
        assert _peer_add_calls(rig.peer) == ()
        assert unnamed_peer.drain() == ()


@pytest.mark.parametrize("surface", ("chat", "responses", "messages"))
def test_allowed_tools_narrows_the_tool_list_handed_to_the_model(gateway: Gateway, surface: Surface) -> None:
    with _rig(gateway, surface) as rig:
        key: Final = _granted_key(rig)
        response: Final = rig.send(key, [{**AUTO, "allowed_tools": [rig.tool]}])
        assert response.status_code == 200, response.text
        requests: Final = rig.upstream_tools()
        assert requests and all(names == (rig.tool,) for names in requests), requests
        assert [call["body"]["params"]["name"] for call in _peer_add_calls(rig.peer)] == ["add"]


@pytest.mark.parametrize("surface", ("chat", "responses", "messages"))
def test_toolset_gateway_url_serves_a_team_granted_toolset_to_a_key_without_its_own_grant(
    gateway: Gateway, surface: Surface
) -> None:
    with _rig(gateway, surface) as rig:
        register_mcp(rig.scenario, rig.peer, "open" + uuid.uuid4().hex[:8], allow_all_keys=True)
        toolset_name: Final = "ts" + uuid.uuid4().hex[:8]
        toolset_id: Final = create_toolset(rig.scenario, ((rig.server_id, "add"),), toolset_name=toolset_name)
        sibling_id: Final = create_toolset(rig.scenario, ((rig.server_id, "multiply"),))
        team_id: Final = rig.scenario.team(object_permission={"mcp_toolsets": [toolset_id, sibling_id]})
        key: Final = rig.scenario.key(team_id=team_id)
        response: Final = rig.send(key, [{**AUTO, "server_url": f"litellm_proxy/mcp/{toolset_name}"}])
        assert response.status_code == 200, response.text
        requests: Final = rig.upstream_tools()
        assert requests, "model was never called"
        assert all(names == (rig.tool,) for names in requests), requests
        assert [call["body"]["params"]["name"] for call in _peer_add_calls(rig.peer)] == ["add"]


@pytest.mark.parametrize("surface", ("chat", "responses", "messages"))
def test_server_scoped_gateway_url_exposes_only_that_servers_tools(gateway: Gateway, surface: Surface) -> None:
    with _rig(gateway, surface) as rig, mcp_peer() as other_peer:
        other: Final = "oth" + uuid.uuid4().hex[:8]
        other_id: Final = register_mcp(rig.scenario, other_peer, other)
        key: Final = rig.scenario.key(object_permission={"mcp_servers": [rig.server_id, other_id]})
        response: Final = rig.send(key, [{**AUTO, "server_url": f"litellm_proxy/mcp/{rig.alias}"}])
        assert response.status_code == 200, response.text
        requests: Final = rig.upstream_tools()
        assert requests, "model was never called"
        assert all(rig.tool in names and not any(name.startswith(other) for name in names) for names in requests), (
            requests
        )
        assert _peer_add_calls(other_peer) == (), "unscoped server was called"
        assert [call["body"]["params"]["name"] for call in _peer_add_calls(rig.peer)] == ["add"]


@pytest.mark.parametrize("surface", ("chat", "responses", "messages"))
def test_proxy_path_url_of_a_served_server_is_listed_and_executed_by_the_gateway(
    gateway: Gateway, surface: Surface
) -> None:
    with _rig(gateway, surface) as rig:
        server_url: Final = f"{str(gateway.client.base_url).rstrip('/')}/mcp/{rig.alias}"
        response: Final = rig.send(_granted_key(rig), [{**AUTO, "server_url": server_url}])
        assert response.status_code == 200, response.text
        requests: Final = rig.upstream_tools()
        assert len(requests) == 2 and all(rig.tool in names for names in requests), requests
        peer_calls: Final = tuple(JSON_OBJECT.validate_python(call["body"]) for call in _peer_add_calls(rig.peer))
        assert [object_value(call["params"])["name"] for call in peer_calls] == ["add"], peer_calls
        assert rig.final_text(JSON_OBJECT.validate_json(response.content)) == ANSWER, response.text


LOOKUP_PARAMETERS: Final = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
CALLER_FUNCTION_TOOLS: Final[Mapping[Surface, Mapping[str, object]]] = {
    "chat": {"type": "function", "function": {"name": "lookup", "parameters": LOOKUP_PARAMETERS}},
    "responses": {"type": "function", "name": "lookup", "parameters": LOOKUP_PARAMETERS},
    "messages": {"name": "lookup", "input_schema": LOOKUP_PARAMETERS},
}


@pytest.mark.parametrize("surface", ("chat", "responses", "messages"))
def test_tools_that_do_not_name_the_gateway_reach_the_provider_unchanged_and_never_the_peer(
    gateway: Gateway, surface: Surface
) -> None:
    with _rig(gateway, surface) as rig:
        remote_mcp_tools: Final = [
            {
                "type": "mcp",
                "server_label": "docs",
                "server_url": "https://mcp.example.com/sse",
                "require_approval": "never",
            },
            {
                "type": "mcp",
                "server_label": "repos",
                "server_url": f"https://mcp.example.com/mcp/unserved{uuid.uuid4().hex[:8]}",
                "require_approval": "never",
            },
        ]
        response: Final = rig.send(_granted_key(rig), [CALLER_FUNCTION_TOOLS[surface], *remote_mcp_tools])
        assert response.status_code == 200, response.text
        bodies: Final = tuple(
            JSON_OBJECT.validate_json(request.body) for request in rig.wire.drain() if request.method == "POST"
        )
        assert len(bodies) == 1, bodies
        forwarded: Final = bodies[0].get("tools")
        assert isinstance(forwarded, list) and len(forwarded) == 3, forwarded
        assert [tool for tool in forwarded if isinstance(tool, dict) and tool.get("type") == "mcp"] == remote_mcp_tools
        assert "lookup" in json.dumps([tool for tool in forwarded if tool not in remote_mcp_tools]), forwarded
        assert tool_calls(rig.peer.drain()) == (), "a tool that does not name the gateway reached the peer"


def test_streaming_chat_executes_the_tool_once_and_streams_the_follow_up(gateway: Gateway) -> None:
    with _rig(gateway, "chat") as rig:
        key: Final = _granted_key(rig)
        response: Final = rig.send(key, [AUTO], stream=True)
        assert response.status_code == 200, response.text
        chunks: Final = tuple(
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        )
        text: Final = "".join(
            str(chunk["choices"][0]["delta"].get("content") or "") for chunk in chunks if chunk.get("choices")
        )
        assert text == ANSWER, response.text
        assert [call["body"]["params"]["name"] for call in _peer_add_calls(rig.peer)] == ["add"]
        assert len(rig.upstream_tools()) == 2


def _mcp_call_items(
    events: Sequence[Mapping[str, JsonValue]], kind: str
) -> tuple[tuple[JsonValue, dict[str, JsonValue]], ...]:
    announced: Final = tuple(
        (event["output_index"], object_value(event["item"])) for event in events if event["type"] == kind
    )
    return tuple((index, item) for index, item in announced if item.get("type") == "mcp_call")


def _add_call_arguments(call: dict[str, object]) -> JsonValue:
    return object_value(JSON_OBJECT.validate_python(call["body"])["params"])["arguments"]


def test_streaming_responses_opens_the_gateway_tool_call_empty_and_streams_its_arguments_once(gateway: Gateway) -> None:
    with _rig(gateway, "responses") as rig:
        key: Final = _granted_key(rig)
        response: Final = rig.send(key, [AUTO], stream=True)
        assert response.status_code == 200, response.text
        events: Final = tuple(
            JSON_OBJECT.validate_json(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        )
        opened: Final = _mcp_call_items(events, "response.output_item.added")
        closed: Final = _mcp_call_items(events, "response.output_item.done")
        assert [(index, item["arguments"], item["status"]) for index, item in opened] == [
            (closed[0][0], "", "in_progress")
        ], opened
        streamed: Final = "".join(
            string_value(event["delta"])
            for event in events
            if event["type"] == "response.mcp_call_arguments.delta" and event["output_index"] == opened[0][0]
        )
        assert json.loads(streamed) == ADD, streamed
        assert string_value(opened[0][1]["arguments"]) + streamed == closed[0][1]["arguments"], (opened, closed)
        assert [_add_call_arguments(call) for call in _peer_add_calls(rig.peer)] == [ADD]
        assert len(rig.upstream_tools()) == 2


STREAM_END_EVENT: Final[Mapping[Surface, str]] = {
    "chat": "data: [DONE]",
    "responses": "response.completed",
    "messages": "message_stop",
    "messages_bridge": "message_stop",
}


@pytest.mark.parametrize("surface", SURFACES)
def test_streamed_auto_execute_gives_back_the_keys_only_parallel_slot_once_the_stream_ends(
    gateway: Gateway, surface: Surface
) -> None:
    with _rig(gateway, surface) as rig:
        key: Final = rig.scenario.key(object_permission={"mcp_servers": [rig.server_id]}, max_parallel_requests=1)
        streamed: Final = rig.send(key, [AUTO], stream=True)
        assert streamed.status_code == 200, streamed.text
        assert streamed.headers["content-type"].startswith("text/event-stream"), streamed.headers
        assert STREAM_END_EVENT[surface] in streamed.text, streamed.text
        assert ANSWER in streamed.text, streamed.text
        assert [call["body"]["params"]["name"] for call in _peer_add_calls(rig.peer)] == ["add"]
        follow_up: Final = eventually(
            lambda: rig.send(key, [], prompt=f"{DIRECT} {rig.alias}"),
            lambda response: response.status_code == 200,
            seconds=20,
            return_last_on_timeout=True,
        )
        assert follow_up.status_code == 200, follow_up.text
        assert rig.final_text(follow_up.json()) == ANSWER


def test_streaming_chat_through_a_toolset_gateway_url_serves_a_team_key_without_its_own_grant(
    gateway: Gateway,
) -> None:
    with _rig(gateway, "chat") as rig:
        register_mcp(rig.scenario, rig.peer, "open" + uuid.uuid4().hex[:8], allow_all_keys=True)
        toolset_name: Final = "ts" + uuid.uuid4().hex[:8]
        toolset_id: Final = create_toolset(rig.scenario, ((rig.server_id, "add"),), toolset_name=toolset_name)
        key: Final = rig.scenario.key(team_id=rig.scenario.team(object_permission={"mcp_toolsets": [toolset_id]}))
        response: Final = rig.send(key, [{**AUTO, "server_url": f"litellm_proxy/mcp/{toolset_name}"}], stream=True)
        assert response.status_code == 200, response.text
        chunks: Final = tuple(
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        )
        text: Final = "".join(
            str(chunk["choices"][0]["delta"].get("content") or "") for chunk in chunks if chunk.get("choices")
        )
        assert text == ANSWER, response.text
        assert [call["body"]["params"]["name"] for call in _peer_add_calls(rig.peer)] == ["add"]
        requests: Final = rig.upstream_tools()
        assert len(requests) == 2 and all(names == (rig.tool,) for names in requests), requests


@pytest.mark.parametrize("surface", ("chat", "responses", "messages"))
def test_toolset_gateway_url_gives_a_key_of_an_ungranted_team_no_tools_and_never_reaches_the_peer(
    gateway: Gateway, surface: Surface
) -> None:
    with _rig(gateway, surface) as rig:
        toolset_name: Final = "ts" + uuid.uuid4().hex[:8]
        create_toolset(rig.scenario, ((rig.server_id, "add"),), toolset_name=toolset_name)
        key: Final = rig.scenario.key(team_id=rig.scenario.team())
        response: Final = rig.send(key, [{**AUTO, "server_url": f"litellm_proxy/mcp/{toolset_name}"}])
        assert _peer_add_calls(rig.peer) == (), "denied caller reached the peer"
        assert all(rig.tool not in names for names in rig.upstream_tools()), rig.upstream_tools()
        assert response.status_code in (200, 400, 401, 403), response.text


def test_an_open_server_in_another_gateway_cannot_widen_this_gateways_tools(gateway: Gateway) -> None:
    with gateway_from_environment() as shared:
        with (
            mcp_peer() as foreign,
            shared.scenario() as foreign_scenario,
            mcp_peer() as local,
            gateway.scenario() as scenario,
        ):
            foreign_alias: Final = "foreign" + uuid.uuid4().hex[:8]
            foreign_id: Final = register_mcp(foreign_scenario, foreign, foreign_alias)
            created: Final = shared.post("/key/generate", {"object_permission": {"mcp_servers": [foreign_id]}})
            key: Final = created["key"]
            assert isinstance(key, str)
            foreign_scenario.cleanups.callback(shared.post, "/key/delete", {"keys": [key]})
            register_mcp(scenario, local, "open" + uuid.uuid4().hex[:8], allow_all_keys=True)
            listed, called = official_client_outcomes(shared, key, "/mcp", f"{foreign_alias}-add", ADD)
            assert set(listed.tools) == {
                f"{foreign_alias}-add",
                f"{foreign_alias}-multiply",
                f"{foreign_alias}-fail",
            }, listed.tools
            assert called.ok and called.text == str(ADD["a"] + ADD["b"]), called
            assert [call["body"]["params"]["name"] for call in _peer_add_calls(foreign)] == ["add"]
            assert _peer_add_calls(local) == ()
        deleted: Final = shared.request("GET", "/key/info", params={"key": key})
        assert deleted.status_code == 200, deleted.text
        assert deleted.json()["info"]["status"] == "deleted", deleted.text


FIRST_ROUND: Final = (11, 3)
FOLLOW_UP_ROUND: Final = (17, 7)


def _price(*rounds: tuple[int, int]) -> float:
    input_price, output_price = PRICES["input_cost_per_token"], PRICES["output_cost_per_token"]
    assert isinstance(input_price, float) and isinstance(output_price, float)
    return sum(prompt * input_price + completion * output_price for prompt, completion in rounds)


def _spend_rows(call_id: str, call_type: str, status: str) -> list[dict[str, JsonValue]]:
    return eventually(
        lambda: read_rows(
            "SELECT request_id, spend, prompt_tokens, completion_tokens, session_id "
            'FROM "LiteLLM_SpendLogs" WHERE litellm_call_id=%s AND call_type=%s AND status=%s',
            (call_id, call_type, status),
        ),
        lambda found: len(found) >= 1,
        seconds=70,
    )


def _session_call_types(session_id: str) -> frozenset[str]:
    rows: Final = read_rows('SELECT call_type FROM "LiteLLM_SpendLogs" WHERE session_id=%s', (session_id,))
    return frozenset(str(row["call_type"]) for row in rows)


def _message_text(message: Mapping[str, JsonValue]) -> str:
    content: Final = message.get("content")
    if isinstance(content, str):
        return content
    blocks: Final = content if isinstance(content, list) else []
    return "".join(str(block["text"]) for block in blocks if isinstance(block, dict) and block.get("type") == "text")


def _assistant_texts(body: Mapping[str, JsonValue]) -> tuple[str, ...]:
    messages: Final = body.get("messages")
    turns: Final = messages if isinstance(messages, list) else []
    return tuple(_message_text(turn) for turn in turns if isinstance(turn, dict) and turn.get("role") == "assistant")


def test_nonstream_responses_auto_execute_logs_the_answer_and_bills_both_rounds(gateway: Gateway) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND)
    with _rig(gateway, "responses", billing=billing, prices=PRICES) as rig:
        response: Final = rig.send(_granted_key(rig), [AUTO])
        assert response.status_code == 200, response.text
        body: Final = JSON_OBJECT.validate_json(response.content)
        assert rig.final_text(body) == ANSWER, response.text
        rows: Final = _spend_rows(response.headers["x-litellm-call-id"], "aresponses", "success")
        assert len(rows) == 1, rows
        row: Final = rows[0]
        assert row["request_id"] == body["id"], row
        assert (row["prompt_tokens"], row["completion_tokens"]) == (
            FIRST_ROUND[0] + FOLLOW_UP_ROUND[0],
            FIRST_ROUND[1] + FOLLOW_UP_ROUND[1],
        ), row
        assert object_value(body["usage"])["input_tokens"] == row["prompt_tokens"], body
        assert float(str(row["spend"])) == pytest.approx(_price(FIRST_ROUND, FOLLOW_UP_ROUND)), row
        assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(float(str(row["spend"])))
        session_id: Final = string_value(row["session_id"])
        eventually(
            lambda: _session_call_types(session_id),
            lambda found: {"list_mcp_tools", "call_mcp_tool"} <= found,
            seconds=70,
        )


def test_nonstream_chat_auto_execute_logs_the_answer_and_bills_both_rounds(gateway: Gateway) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND)
    with _rig(gateway, "chat", billing=billing, prices=PRICES) as rig:
        response: Final = rig.send(_granted_key(rig), [AUTO])
        assert response.status_code == 200, response.text
        body: Final = JSON_OBJECT.validate_json(response.content)
        assert rig.final_text(body) == ANSWER, response.text
        rows: Final = _spend_rows(response.headers["x-litellm-call-id"], "acompletion", "success")
        assert len(rows) == 1, rows
        row: Final = rows[0]
        assert row["request_id"] == body["id"], row
        assert (row["prompt_tokens"], row["completion_tokens"]) == (
            FIRST_ROUND[0] + FOLLOW_UP_ROUND[0],
            FIRST_ROUND[1] + FOLLOW_UP_ROUND[1],
        ), row
        assert object_value(body["usage"])["prompt_tokens"] == row["prompt_tokens"], body
        assert float(str(row["spend"])) == pytest.approx(_price(FIRST_ROUND, FOLLOW_UP_ROUND)), row
        assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(float(str(row["spend"])))


def test_nonstream_chat_auto_execute_without_a_tool_call_bills_the_one_call_it_made(gateway: Gateway) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND)
    with _rig(gateway, "chat", billing=billing, prices=PRICES) as rig:
        response: Final = rig.send(_granted_key(rig), [AUTO], prompt=f"{DIRECT} {rig.alias}")
        assert response.status_code == 200, response.text
        body: Final = JSON_OBJECT.validate_json(response.content)
        assert rig.final_text(body) == ANSWER, response.text
        assert len(rig.upstream_tools()) == 1 and _peer_add_calls(rig.peer) == ()
        rows: Final = _spend_rows(response.headers["x-litellm-call-id"], "acompletion", "success")
        assert len(rows) == 1 and rows[0]["request_id"] == body["id"], rows
        assert (rows[0]["prompt_tokens"], rows[0]["completion_tokens"]) == FIRST_ROUND, rows
        assert float(str(rows[0]["spend"])) == pytest.approx(_price(FIRST_ROUND)), rows
        assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(float(str(rows[0]["spend"])))


def test_nonstream_chat_auto_execute_charges_the_fixed_margin_once(gateway: Gateway) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND)
    with _rig(gateway, "chat", upstream="messages_bridge", billing=billing, prices=PRICES) as rig:
        response: Final = rig.send(_granted_key(rig), [AUTO])
        assert response.status_code == 200, response.text
        assert len(rig.upstream_tools()) == 2
        rows: Final = _spend_rows(response.headers["x-litellm-call-id"], "acompletion", "success")
        assert len(rows) == 1, rows
        assert float(str(rows[0]["spend"])) == pytest.approx(_price(FIRST_ROUND, FOLLOW_UP_ROUND) + FIXED_MARGIN), rows
        assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(float(str(rows[0]["spend"])))


def test_nonstream_chat_auto_execute_whose_calls_both_come_from_the_response_cache_bills_nothing(
    gateway: Gateway,
) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND)
    with _rig(gateway, "chat", billing=billing, prices=PRICES) as rig:
        key: Final = _granted_key(rig)
        paid: Final = rig.send(key, [AUTO])
        assert paid.status_code == 200, paid.text
        assert len(rig.upstream_tools()) == 2 and len(_peer_add_calls(rig.peer)) == 1
        cached: Final = rig.send(key, [{**AUTO, "server_label": "relabeled"}])
        assert cached.status_code == 200, cached.text
        assert rig.final_text(JSON_OBJECT.validate_json(cached.content)) == ANSWER, cached.text
        assert rig.upstream_tools() == () and len(_peer_add_calls(rig.peer)) == 1
        rows: Final = _spend_rows(cached.headers["x-litellm-call-id"], "acompletion", "success")
        assert all(float(str(row["spend"])) == 0.0 for row in rows), rows
        assert float(cached.headers["x-litellm-response-cost"]) == 0.0


@pytest.mark.parametrize(("surface", "call_type"), (("responses", "aresponses"), ("chat", "acompletion")))
def test_nonstream_failed_follow_up_bills_round_one_on_the_failure_row(
    gateway: Gateway, surface: Surface, call_type: str
) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND, follow_up_fails=True)
    with _rig(gateway, surface, billing=billing, prices=PRICES) as rig:
        response: Final = rig.send(_granted_key(rig), [AUTO])
        assert response.status_code == 500 and FOLLOW_UP_OUTAGE in response.text, response.text
        call_id: Final = response.headers["x-litellm-call-id"]
        rows: Final = _spend_rows(call_id, call_type, "failure")
        assert len(rows) == 1, rows
        assert float(str(rows[0]["spend"])) == pytest.approx(_price(FIRST_ROUND)), rows
        assert (
            read_rows(
                'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE litellm_call_id=%s AND call_type=%s AND status=%s',
                (call_id, call_type, "success"),
            )
            == []
        )


def _streamed_chunks(response: httpx.Response) -> tuple[dict[str, object], ...]:
    return tuple(
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    )


def test_streaming_chat_auto_execute_logs_the_answer_and_bills_both_rounds(gateway: Gateway) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND)
    with _rig(gateway, "chat", billing=billing, prices=PRICES) as rig:
        response: Final = rig.send(_granted_key(rig), [AUTO], stream=True, stream_options={"include_usage": True})
        assert response.status_code == 200, response.text
        chunks: Final = _streamed_chunks(response)
        text: Final = "".join(
            str(chunk["choices"][0]["delta"].get("content") or "") for chunk in chunks if chunk.get("choices")
        )
        assert text == ANSWER, response.text
        usages: Final = tuple(chunk["usage"] for chunk in chunks if chunk.get("usage"))
        assert usages, response.text
        rows: Final = _spend_rows(response.headers["x-litellm-call-id"], "acompletion", "success")
        assert len(rows) == 1, rows
        row: Final = rows[0]
        assert row["request_id"] == chunks[0]["id"], (row, chunks[0])
        assert (row["prompt_tokens"], row["completion_tokens"]) == (
            FIRST_ROUND[0] + FOLLOW_UP_ROUND[0],
            FIRST_ROUND[1] + FOLLOW_UP_ROUND[1],
        ), row
        assert float(str(row["spend"])) == pytest.approx(_price(FIRST_ROUND, FOLLOW_UP_ROUND)), row
        final_usage: Final = usages[-1]
        assert (final_usage["prompt_tokens"], final_usage["completion_tokens"], final_usage["total_tokens"]) == (
            row["prompt_tokens"],
            row["completion_tokens"],
            sum((*FIRST_ROUND, *FOLLOW_UP_ROUND)),
        ), usages


def test_streaming_chat_auto_execute_whose_follow_up_fails_bills_round_one_once(gateway: Gateway) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND, follow_up_fails=True)
    with _rig(gateway, "chat", billing=billing, prices=PRICES) as rig:
        response: Final = rig.send(_granted_key(rig), [AUTO], stream=True, stream_options={"include_usage": True})
        assert FOLLOW_UP_OUTAGE in response.text, response.text
        call_id: Final = response.headers["x-litellm-call-id"]
        succeeded: Final = _spend_rows(call_id, "acompletion", "success")
        assert len(succeeded) == 1, succeeded
        assert (succeeded[0]["prompt_tokens"], succeeded[0]["completion_tokens"]) == FIRST_ROUND, succeeded
        assert float(str(succeeded[0]["spend"])) == pytest.approx(_price(FIRST_ROUND)), succeeded
        failed: Final = _spend_rows(call_id, "acompletion", "failure")
        assert [float(str(row["spend"])) for row in failed] == [0.0], failed


def _guardrail_information(metadata: JsonValue) -> tuple[JsonValue, ...]:
    entries: Final = object_value(metadata).get("guardrail_information")
    return tuple(entries) if isinstance(entries, list) else ()


def _round_usage_seen_by_the_guardrail(call_id: str) -> list[JsonValue]:
    rows: Final = read_rows(
        'SELECT metadata FROM "LiteLLM_SpendLogs" WHERE litellm_call_id=%s AND call_type=%s AND status=%s',
        (call_id, "acompletion", "success"),
    )
    entries: Final = tuple(chain.from_iterable(_guardrail_information(row["metadata"]) for row in rows))
    return [
        entry.get("guardrail_response")
        for entry in entries
        if isinstance(entry, dict) and entry.get("guardrail_name") == ROUND_USAGE_GUARDRAIL
    ]


def test_streaming_chat_auto_execute_whose_follow_up_fails_runs_the_post_call_guardrail_on_round_one(
    guarded_gateway: Gateway,
) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND, follow_up_fails=True)
    with _rig(guarded_gateway, "chat", billing=billing, prices=PRICES) as rig:
        response: Final = rig.send(_granted_key(rig), [AUTO], stream=True, stream_options={"include_usage": True})
        assert FOLLOW_UP_OUTAGE in response.text, response.text
        call_id: Final = response.headers["x-litellm-call-id"]
        succeeded: Final = _spend_rows(call_id, "acompletion", "success")
        assert len(succeeded) == 1, succeeded
        assert (succeeded[0]["prompt_tokens"], succeeded[0]["completion_tokens"]) == FIRST_ROUND, succeeded
        assert _round_usage_seen_by_the_guardrail(call_id) == [
            {"prompt_tokens": FIRST_ROUND[0], "completion_tokens": FIRST_ROUND[1]}
        ]


def _chat_rows(call_id: str, statuses: Sequence[str]) -> list[dict[str, JsonValue]]:
    return eventually(
        lambda: read_rows(
            'SELECT status, metadata FROM "LiteLLM_SpendLogs" WHERE litellm_call_id=%s AND call_type=%s',
            (call_id, "acompletion"),
        ),
        lambda found: _statuses(found) == sorted(statuses),
        seconds=70,
    )


def _entries_of(guardrail_name: str, row: Mapping[str, JsonValue]) -> tuple[dict[str, JsonValue], ...]:
    return tuple(
        entry
        for entry in _guardrail_information(row["metadata"])
        if isinstance(entry, dict) and entry.get("guardrail_name") == guardrail_name
    )


def test_streaming_chat_auto_execute_whose_follow_up_fails_counts_its_post_call_content_filter_once(
    guarded_gateway: Gateway,
) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND, follow_up_fails=True)
    with _rig(guarded_gateway, "chat", billing=billing, prices=PRICES) as rig:
        response: Final = rig.send(
            _granted_key(rig),
            [AUTO],
            stream=True,
            stream_options={"include_usage": True},
            guardrails=[CONTENT_FILTER],
        )
        assert FOLLOW_UP_OUTAGE in response.text, response.text
        rows: Final = _chat_rows(response.headers["x-litellm-call-id"], ("success", "failure"))
        filtered: Final = tuple(
            (row["status"], entry.get("guardrail_status")) for row in rows for entry in _entries_of(CONTENT_FILTER, row)
        )
        assert filtered == (("failure", "guardrail_failed_to_respond"),), rows
        (guardrail_id,) = frozenset(
            str(entry.get("guardrail_id") or CONTENT_FILTER)
            for row in rows
            for entry in _entries_of(CONTENT_FILTER, row)
        )
        counted: Final = eventually(
            lambda: read_rows(
                'SELECT requests_evaluated, flagged_count FROM "LiteLLM_DailyGuardrailMetrics" WHERE guardrail_id=%s',
                (guardrail_id,),
            ),
            lambda found: bool(found),
            seconds=70,
        )
        assert counted == [{"requests_evaluated": 1, "flagged_count": 1}], counted


@pytest.mark.parametrize("include_usage", (True, False), ids=("include-usage", "no-usage"))
def test_streaming_chat_auto_execute_answered_in_one_round_ends_with_the_usage_it_billed(
    gateway: Gateway, include_usage: bool
) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND)
    with _rig(gateway, "chat", billing=billing, prices=PRICES) as rig:
        response: Final = rig.send(
            _granted_key(rig),
            [AUTO],
            prompt=f"{DIRECT} {rig.alias}",
            stream=True,
            stream_options={"include_usage": include_usage},
        )
        assert response.status_code == 200, response.text
        assert response.text.rstrip().endswith("data: [DONE]"), response.text
        chunks: Final = _streamed_chunks(response)
        text: Final = "".join(
            str(chunk["choices"][0]["delta"].get("content") or "") for chunk in chunks if chunk.get("choices")
        )
        assert text == ANSWER, response.text
        rows: Final = _spend_rows(response.headers["x-litellm-call-id"], "acompletion", "success")
        assert len(rows) == 1 and (rows[0]["prompt_tokens"], rows[0]["completion_tokens"]) == FIRST_ROUND, rows
        usage_at: Final = tuple(index for index, chunk in enumerate(chunks) if chunk.get("usage"))
        if not include_usage:
            assert usage_at == (), response.text
            return
        assert usage_at == (len(chunks) - 1,), response.text
        finished_at: Final = tuple(
            index
            for index, chunk in enumerate(chunks)
            if chunk.get("choices") and chunk["choices"][0].get("finish_reason") is not None
        )
        assert finished_at and finished_at[-1] < usage_at[0], response.text
        usage: Final = chunks[-1]["usage"]
        assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (
            *FIRST_ROUND,
            sum(FIRST_ROUND),
        ), usage


NO_CACHE: Final = {"no-cache": True}


def _upstream_rounds(rig: Rig) -> tuple[int, int]:
    answered: Final = tuple(
        _has_tool_result(JSON_OBJECT.validate_json(request.body))
        for request in rig.wire.drain()
        if request.method == "POST"
    )
    return answered.count(False), answered.count(True)


def _billed_rows(call_id: str, call_type: str, billed: float) -> list[dict[str, JsonValue]]:
    return eventually(
        lambda: read_rows(
            'SELECT status, spend FROM "LiteLLM_SpendLogs" WHERE litellm_call_id=%s AND call_type=%s',
            (call_id, call_type),
        ),
        lambda found: sum(float(str(row["spend"])) for row in found) >= billed * (1 - 1e-6),
        seconds=70,
    )


@pytest.mark.parametrize(("surface", "call_type"), (("responses", "aresponses"), ("chat", "acompletion")))
def test_nonstream_follow_up_failing_on_every_retry_bills_each_attempts_first_round_on_one_failure_row(
    gateway: Gateway, surface: Surface, call_type: str
) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND, follow_up_fails=True)
    with _rig(gateway, surface, billing=billing, prices={**PRICES, "num_retries": 2}) as rig:
        response: Final = rig.send(_granted_key(rig), [AUTO], cache=NO_CACHE)
        assert response.status_code == 500 and FOLLOW_UP_OUTAGE in response.text, response.text
        first_rounds, follow_ups = _upstream_rounds(rig)
        assert first_rounds == follow_ups > 1, (first_rounds, follow_ups)
        paid: Final = _price(*(FIRST_ROUND,) * first_rounds)
        rows: Final = _billed_rows(response.headers["x-litellm-call-id"], call_type, paid)
        assert [row["status"] for row in rows] == ["failure"], rows
        assert float(str(rows[0]["spend"])) == pytest.approx(paid), rows


def _tool_rows(call_id: str, expected: int) -> list[dict[str, JsonValue]]:
    return eventually(
        lambda: read_rows(
            'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE call_type=%s AND strpos(request_id, %s) = 1',
            ("call_mcp_tool", call_id),
        ),
        lambda found: len(found) >= expected,
        seconds=70,
    )


@pytest.mark.parametrize(
    ("surface", "stream"),
    (("chat", False), ("chat", True), ("messages", False), ("responses", True), ("responses", False)),
    ids=("chat", "chat-stream", "messages", "responses-stream", "responses"),
)
def test_every_auto_executed_tool_call_lands_its_own_spend_row_under_the_request_call_id(
    gateway: Gateway, surface: Surface, stream: bool
) -> None:
    with _rig(gateway, surface, parallel=2) as rig:
        response: Final = rig.send(_granted_key(rig), [AUTO], stream=stream)
        assert response.status_code == 200, response.text
        assert [_add_call_arguments(call) for call in _peer_add_calls(rig.peer)] == [ADD, ADD]
        call_id: Final = response.headers["x-litellm-call-id"]
        request_ids: Final = frozenset(str(row["request_id"]) for row in _tool_rows(call_id, 2))
        assert len(request_ids) == 2 and all(request_id.startswith(f"{call_id}_") for request_id in request_ids), (
            call_id,
            request_ids,
        )


def test_bridged_responses_auto_execute_answers_every_tool_use_with_its_result(gateway: Gateway) -> None:
    with _rig(gateway, "responses", upstream="messages") as rig:
        response: Final = rig.send(_granted_key(rig), [AUTO])
        assert response.status_code == 200, response.text
        assert rig.final_text(response.json()) == ANSWER, response.text
        assert [call["body"]["params"]["name"] for call in _peer_add_calls(rig.peer)] == ["add"]


def test_bridged_next_turn_replays_the_mcp_turn_answer(gateway: Gateway) -> None:
    with _rig(gateway, "responses", upstream="messages") as rig:
        key: Final = _granted_key(rig)
        first: Final = rig.send(key, [AUTO])
        assert first.status_code == 200, first.text
        first_id: Final = string_value(JSON_OBJECT.validate_json(first.content)["id"])
        eventually(
            lambda: read_rows('SELECT request_id FROM "LiteLLM_SpendLogs" WHERE request_id=%s', (first_id,)),
            lambda found: len(found) == 1,
            seconds=70,
        )
        rig.wire.drain()
        second: Final = rig.send(key, [AUTO], previous_response_id=first_id, cache={"no-cache": True})
        assert second.status_code == 200, second.text
        opening: Final = next(
            JSON_OBJECT.validate_json(request.body) for request in rig.wire.drain() if request.method == "POST"
        )
        assert ANSWER in _assistant_texts(opening), opening


StreamedUpstream = Literal["messages_bridge", "responses_bridge"]
STREAMED_UPSTREAMS: Final[tuple[StreamedUpstream, ...]] = ("messages_bridge", "responses_bridge")
STREAMED_IDS: Final = ("native", "bridged")
SLOW_TOOL_SECONDS: Final = 5.0


def _events(response: httpx.Response) -> tuple[dict[str, JsonValue], ...]:
    return tuple(
        JSON_OBJECT.validate_json(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    )


def _completed(response: httpx.Response) -> dict[str, JsonValue]:
    finished: Final = tuple(
        object_value(event["response"]) for event in _events(response) if event["type"] == "response.completed"
    )
    assert len(finished) == 1, response.text
    return finished[0]


def _model_rows(call_id: str, settled: Callable[[list[dict[str, JsonValue]]], bool]) -> list[dict[str, JsonValue]]:
    return eventually(
        lambda: read_rows(
            "SELECT request_id, status, spend, prompt_tokens, completion_tokens "
            'FROM "LiteLLM_SpendLogs" WHERE litellm_call_id=%s AND call_type NOT IN (%s, %s)',
            (call_id, "call_mcp_tool", "list_mcp_tools"),
        ),
        settled,
        seconds=70,
        return_last_on_timeout=True,
    )


def _billed(rows: Sequence[Mapping[str, JsonValue]]) -> float:
    return sum(float(str(row["spend"])) for row in rows)


def _bills_at_least(expected: float) -> Callable[[list[dict[str, JsonValue]]], bool]:
    return lambda rows: bool(rows) and _billed(rows) >= expected - 1e-9


def _statuses(rows: Sequence[Mapping[str, JsonValue]]) -> list[str]:
    return sorted(str(row["status"]) for row in rows)


def _logs_a_failure_billing(expected: float) -> Callable[[list[dict[str, JsonValue]]], bool]:
    return lambda rows: "failure" in _statuses(rows) and _billed(rows) >= expected - 1e-9


def _limited_key(rig: Rig) -> str:
    return rig.scenario.key(object_permission={"mcp_servers": [rig.server_id]}, max_parallel_requests=1)


def _answers_directly(rig: Rig, key: str) -> int:
    return rig.send(key, [AUTO], prompt=f"{DIRECT} {rig.alias}").status_code


STREAMED_ROUNDS: Final = (
    pytest.param("messages_bridge", 1, id="native"),
    pytest.param("responses_bridge", 1, id="bridged"),
    pytest.param("messages_bridge", 2, id="native-two-tool-rounds"),
    pytest.param("responses_bridge", 2, id="bridged-two-tool-rounds"),
    pytest.param("messages_bridge", 0, id="native-no-tool-call"),
    pytest.param("responses_bridge", 0, id="bridged-no-tool-call"),
)


@pytest.mark.parametrize(("upstream", "tool_rounds"), STREAMED_ROUNDS)
def test_streaming_responses_auto_execute_bills_every_round_once_on_one_success_row(
    gateway: Gateway, upstream: StreamedUpstream, tool_rounds: int
) -> None:
    rounds: Final = (FIRST_ROUND, *(FOLLOW_UP_ROUND,) * tool_rounds)
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND, tool_rounds=max(tool_rounds, 1))
    with _rig(gateway, "responses", upstream=upstream, billing=billing, prices=PRICES) as rig:
        prompt: Final = None if tool_rounds else f"{DIRECT} {rig.alias}"
        response: Final = rig.send(_granted_key(rig), [AUTO], prompt=prompt, stream=True)
        assert response.status_code == 200, response.text
        completed: Final = _completed(response)
        assert rig.final_text(completed) == ANSWER, response.text
        assert len(rig.upstream_tools()) == len(rounds)
        assert len(_peer_add_calls(rig.peer)) == tool_rounds
        expected: Final = _price(*rounds) + FIXED_MARGIN
        rows: Final = _model_rows(response.headers["x-litellm-call-id"], _bills_at_least(expected))
        assert [row["status"] for row in rows] == ["success"], rows
        row: Final = rows[0]
        assert (row["prompt_tokens"], row["completion_tokens"]) == (
            sum(prompt_tokens for prompt_tokens, _ in rounds),
            sum(completion_tokens for _, completion_tokens in rounds),
        ), row
        usage: Final = object_value(completed["usage"])
        assert (usage["input_tokens"], usage["output_tokens"]) == (row["prompt_tokens"], row["completion_tokens"])
        assert float(str(row["spend"])) == pytest.approx(expected), row


@pytest.mark.parametrize("upstream", STREAMED_UPSTREAMS, ids=STREAMED_IDS)
def test_streaming_responses_rejected_follow_up_bills_round_one_once(
    gateway: Gateway, upstream: StreamedUpstream
) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND, follow_up_fails=True)
    with _rig(gateway, "responses", upstream=upstream, billing=billing, prices=PRICES) as rig:
        response: Final = rig.send(_granted_key(rig), [AUTO], stream=True)
        assert FOLLOW_UP_OUTAGE in response.text, response.text
        assert ANSWER not in response.text, response.text
        assert len(rig.upstream_tools()) == 2
        expected: Final = _price(FIRST_ROUND) + FIXED_MARGIN
        rows: Final = _model_rows(response.headers["x-litellm-call-id"], _bills_at_least(expected))
        assert _billed(rows) == pytest.approx(expected), rows


BROKEN_FOLLOW_UPS: Final = (
    pytest.param("messages_bridge", FOLLOW_UP_ROUND, id="native"),
    pytest.param("responses_bridge", None, id="bridged"),
)


@pytest.mark.parametrize(("upstream", "reported_usage"), BROKEN_FOLLOW_UPS)
def test_streaming_responses_follow_up_broken_mid_stream_bills_round_one_once_and_itself_on_a_failure_row(
    gateway: Gateway, upstream: StreamedUpstream, reported_usage: tuple[int, int] | None
) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND, follow_up_breaks=True)
    with _rig(gateway, "responses", upstream=upstream, billing=billing, prices=PRICES) as rig:
        response: Final = rig.send(_granted_key(rig), [AUTO], stream=True)
        assert ANSWER not in response.text, response.text
        assert len(rig.upstream_tools()) == 2
        round_one: Final = _price(FIRST_ROUND) + FIXED_MARGIN
        rows: Final = _model_rows(response.headers["x-litellm-call-id"], _logs_a_failure_billing(round_one))
        assert _statuses(rows) == ["failure", "success"], rows
        (success,) = (row for row in rows if row["status"] == "success")
        (failure,) = (row for row in rows if row["status"] == "failure")
        assert (success["prompt_tokens"], success["completion_tokens"]) == FIRST_ROUND, rows
        assert float(str(success["spend"])) == pytest.approx(round_one), rows
        failed_round: Final = (int(str(failure["prompt_tokens"])), int(str(failure["completion_tokens"])))
        assert min(failed_round) > 0, rows
        assert reported_usage in (None, failed_round), rows
        assert float(str(failure["spend"])) == pytest.approx(_price(failed_round)), rows


def test_streaming_chat_follow_up_broken_mid_answer_bills_round_one_and_its_partial_answer_with_one_fixed_margin(
    gateway: Gateway,
) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND, follow_up_breaks=True)
    with _rig(gateway, "chat", upstream="messages_bridge", billing=billing, prices=PRICES) as rig:
        response: Final = rig.send(_granted_key(rig), [AUTO], stream=True, stream_options={"include_usage": True})
        assert "the sum" in response.text, response.text
        assert ANSWER not in response.text, response.text
        assert len(rig.upstream_tools()) == 2
        round_one: Final = _price(FIRST_ROUND) + FIXED_MARGIN
        rows: Final = _model_rows(response.headers["x-litellm-call-id"], _logs_a_failure_billing(round_one))
        assert _statuses(rows) == ["failure", "success"], rows
        (success,) = (row for row in rows if row["status"] == "success")
        (failure,) = (row for row in rows if row["status"] == "failure")
        assert (success["prompt_tokens"], success["completion_tokens"]) == FIRST_ROUND, rows
        assert float(str(success["spend"])) == pytest.approx(round_one), rows
        partial_answer: Final = (int(str(failure["prompt_tokens"])), int(str(failure["completion_tokens"])))
        assert min(partial_answer) > 0, rows
        assert float(str(failure["spend"])) == pytest.approx(_price(partial_answer)), rows


@pytest.mark.parametrize("upstream", STREAMED_UPSTREAMS, ids=STREAMED_IDS)
def test_streaming_responses_blocked_by_a_post_call_guardrail_bills_every_round_once(
    gateway: Gateway, upstream: StreamedUpstream
) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND)
    with _rig(gateway, "responses", upstream=upstream, billing=billing, prices=PRICES) as rig:
        key: Final = _granted_key(rig)
        one_round: Final = rig.send(key, [], prompt=f"{DIRECT} {rig.alias}", stream=True, guardrails=[STREAM_BLOCK])
        assert STREAM_BLOCK_DETAIL in one_round.text, one_round.text
        one_round_rows: Final = _model_rows(
            one_round.headers["x-litellm-call-id"], _logs_a_failure_billing(_price(FIRST_ROUND) + FIXED_MARGIN)
        )
        assert _statuses(one_round_rows) == ["failure"], one_round_rows
        rig.wire.drain()
        response: Final = rig.send(key, [AUTO], stream=True, guardrails=[STREAM_BLOCK])
        assert STREAM_BLOCK_DETAIL in response.text, response.text
        assert len(rig.upstream_tools()) == 2 and len(_peer_add_calls(rig.peer)) == 1
        expected: Final = _price(FIRST_ROUND, FOLLOW_UP_ROUND) + FIXED_MARGIN
        rows: Final = _model_rows(response.headers["x-litellm-call-id"], _logs_a_failure_billing(expected))
        assert _statuses(rows) == _statuses(one_round_rows), (rows, one_round_rows)
        assert _billed(rows) == pytest.approx(expected), rows


@pytest.mark.parametrize(
    ("surface", "stream"),
    (("responses", True), ("responses", False), ("chat", False)),
    ids=("responses-stream", "responses", "chat"),
)
def test_auto_executed_tool_call_runs_inside_the_requests_one_parallel_slot(
    gateway: Gateway, surface: Surface, stream: bool
) -> None:
    with _rig(gateway, surface, slow_tool_seconds=SLOW_TOOL_SECONDS) as rig:
        key: Final = _limited_key(rig)
        with ThreadPoolExecutor(max_workers=1) as pool:
            running: Final = pool.submit(rig.send, key, [AUTO], None, stream=stream)
            eventually(lambda: _peer_add_calls(rig.peer), lambda found: len(found) == 1, seconds=30)
            during: Final = _answers_directly(rig, key)
            served: Final = running.result(timeout=90)
        assert during == 429
        assert served.status_code == 200 and ANSWER in served.text, served.text
        eventually(lambda: _answers_directly(rig, key), lambda status: status == 200, seconds=30)


@pytest.mark.parametrize("upstream", STREAMED_UPSTREAMS, ids=STREAMED_IDS)
def test_streaming_responses_hung_up_during_the_tool_call_bills_each_served_round_once_and_frees_the_slot(
    gateway: Gateway, upstream: StreamedUpstream
) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND)
    with _rig(
        gateway,
        "responses",
        upstream=upstream,
        billing=billing,
        prices=PRICES,
        slow_tool_seconds=SLOW_TOOL_SECONDS,
    ) as rig:
        key: Final = _limited_key(rig)
        with rig.gateway.client.stream(
            "POST",
            "/v1/responses",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": rig.model, "input": f"add {rig.alias}", "tools": [AUTO], "stream": True},
            timeout=90,
        ) as hung_up:
            assert hung_up.status_code == 200
            call_id: Final = hung_up.headers["x-litellm-call-id"]
            eventually(lambda: _peer_add_calls(rig.peer), lambda found: len(found) == 1, seconds=30)
        eventually(lambda: _answers_directly(rig, key), lambda status: status == 200, seconds=60)
        posted: Final = tuple(
            JSON_OBJECT.validate_json(request.body) for request in rig.wire.drain() if request.method == "POST"
        )
        served: Final = tuple(
            FOLLOW_UP_ROUND if _has_tool_result(body) else FIRST_ROUND for body in posted if DIRECT not in _prompt(body)
        )
        expected: Final = _price(*served) + FIXED_MARGIN
        rows: Final = _model_rows(call_id, _bills_at_least(expected))
        assert served and rows, (served, rows)
        assert _billed(rows) == pytest.approx(expected), (served, rows)


@pytest.mark.parametrize("upstream", STREAMED_UPSTREAMS, ids=STREAMED_IDS)
def test_streaming_responses_repeated_from_the_response_cache_bills_nothing(
    gateway: Gateway, upstream: StreamedUpstream
) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND)
    with _rig(gateway, "responses", upstream=upstream, billing=billing, prices=PRICES) as rig:
        key: Final = _granted_key(rig)
        paid: Final = rig.send(key, [AUTO], stream=True)
        assert paid.status_code == 200 and rig.final_text(_completed(paid)) == ANSWER, paid.text
        paid_price: Final = _price(FIRST_ROUND, FOLLOW_UP_ROUND) + FIXED_MARGIN
        _model_rows(paid.headers["x-litellm-call-id"], _bills_at_least(paid_price))
        assert len(rig.upstream_tools()) == 2
        cached: Final = rig.send(key, [AUTO], stream=True)
        assert cached.status_code == 200 and rig.final_text(_completed(cached)) == ANSWER, cached.text
        assert rig.upstream_tools() == ()
        rows: Final = _model_rows(
            cached.headers["x-litellm-call-id"], lambda found: "success" in {row["status"] for row in found}
        )
        assert "success" in {row["status"] for row in rows} and _billed(rows) == 0.0, rows


def test_bridged_next_turn_after_a_streamed_mcp_turn_replays_its_answer(gateway: Gateway) -> None:
    billing: Final = Billing(FIRST_ROUND, FOLLOW_UP_ROUND)
    with _rig(gateway, "responses", upstream="responses_bridge", billing=billing, prices=PRICES) as rig:
        key: Final = _granted_key(rig)
        first: Final = rig.send(key, [AUTO], stream=True)
        assert first.status_code == 200, first.text
        first_id: Final = string_value(_completed(first)["id"])
        _model_rows(first.headers["x-litellm-call-id"], _bills_at_least(_price(FIRST_ROUND, FOLLOW_UP_ROUND)))
        rig.wire.drain()
        second: Final = rig.send(key, [AUTO], previous_response_id=first_id, cache={"no-cache": True})
        assert second.status_code == 200, second.text
        opening: Final = next(
            JSON_OBJECT.validate_json(request.body) for request in rig.wire.drain() if request.method == "POST"
        )
        assert ANSWER in _assistant_texts(opening), opening


Bridge = Literal["chat", "responses", "messages"]
BRIDGES: Final[tuple[Bridge, ...]] = ("chat", "responses")
Client = Literal["sync", "async"]
HOOK_ECHO: Final = "bridge-echo:"
HOOK_PROBE: Final = "bridge-probe"
HOOK_CODE: Final = (
    "def apply_guardrail(inputs, request_data, input_type):\n"
    '    texts = list(inputs.get("texts") or [])\n'
    '    function = inputs.get("tools", [{}])[0].get("function", {})\n'
    "    for text in texts:\n"
    f'        if "{HOOK_PROBE}" in text:\n'
    f'            return block("{HOOK_ECHO}" + json_stringify('
    '{"description": function.get("description"), "parameters": function.get("parameters")}))\n'
    "    return allow()\n"
)
LOOKUP: Final[tuple[str, dict[str, JsonValue]]] = (
    "Look up one record",
    {"type": "object", "properties": {"query": {"type": "string"}}},
)
REPORT: Final[tuple[str, dict[str, JsonValue]]] = (
    "Write one report",
    {"type": "object", "properties": {"query": {"type": "string"}, "format": {}}},
)
RELOAD_FAST: Final = {"PROXY_CONFIG_RELOAD_INTERVAL_SECONDS": "5"}
CALL_ID: Final = "x-litellm-call-id"
T = TypeVar("T")
Definition = tuple[str, str, JsonValue]
Echo = tuple[JsonValue, JsonValue]


def _served(listing: tuple[str, Mapping[str, JsonValue]]) -> Echo:
    return listing[0], {**listing[1], "additionalProperties": False}


@dataclass(frozen=True, slots=True)
class Hooked:
    proxy: Gateway
    sink: Wire


@pytest.fixture(scope="module")
def hooked(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Hooked]:
    directory: Final = tmp_path_factory.mktemp("bridge-hooks")
    base: Final = JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    with wire_server(lambda _: _json({"flagged": False, "session_id": "scripted"})) as sink:
        echo: Final = {"guardrail": "custom_code", "mode": "pre_mcp_call", "default_on": True, "custom_code": HOOK_CODE}
        pillar: Final = {
            "guardrail": "pillar",
            "mode": ["pre_call", "pre_mcp_call"],
            "default_on": True,
            "api_key": "sk-pillar-" + uuid.uuid4().hex,
            "api_base": sink.url,
            "on_flagged_action": "monitor",
        }
        guardrails: Final = [
            {"guardrail_name": "bridge-echo-" + uuid.uuid4().hex[:8], "litellm_params": echo},
            {"guardrail_name": "bridge-sink-" + uuid.uuid4().hex[:8], "litellm_params": pillar},
        ]
        path: Final = directory / "config.yaml"
        path.write_text(yaml.safe_dump({**base, "guardrails": guardrails}))
        with (
            gateway_from_environment() as gateway,
            owned_proxy(gateway, directory, RELOAD_FAST, config=path, workers=2) as proxy,
        ):
            yield Hooked(proxy, sink)


@dataclass(frozen=True, slots=True)
class BridgeRig:
    hooked: Hooked
    scenario: Scenario
    peer: McpPeer
    wire: Wire
    alias: str
    server_id: str
    model: str
    bridge: Bridge

    def tool(self, name: str) -> str:
        return f"{self.alias}-{name}"

    def names(self) -> frozenset[str]:
        return frozenset(("lookup", "report"))

    def mcp(self, name: str) -> Mcp:
        return {**AUTO_MCP, "allowed_tools": [self.tool(name)]}

    def url(self, path: str) -> str:
        return str(self.hooked.proxy.client.base_url).rstrip("/") + path

    def post(self, key: str, prompt: str, tools: Sequence[Mcp], **extra: object) -> httpx.Response:
        headers: Final = {"Authorization": f"Bearer {key}"}
        if self.bridge == "chat":
            body: Final = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "tools": list(tools)}
            return httpx.post(self.url("/v1/chat/completions"), headers=headers, json={**body, **extra}, timeout=90)
        if self.bridge == "responses":
            body_r: Final = {"model": self.model, "input": prompt, "tools": list(tools), **extra}
            return httpx.post(self.url("/v1/responses"), headers=headers, json=body_r, timeout=90)
        body_m: Final = {
            "model": self.model,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": prompt}],
            "tools": list(tools),
            **extra,
        }
        return httpx.post(self.url("/v1/messages"), headers=headers, json=body_m, timeout=90)

    def upstream_by_prompt(self) -> Mapping[str, tuple[tuple[Definition, ...], ...]]:
        bodies: Final = tuple(
            JSON_OBJECT.validate_json(request.body) for request in self.wire.drain() if request.method == "POST"
        )
        prompts: Final = frozenset(_prompt(body) for body in bodies)
        return {prompt: tuple(_definitions(body) for body in bodies if _prompt(body) == prompt) for prompt in prompts}

    def peer_calls(self) -> tuple[tuple[str, JsonValue], ...]:
        return tuple(_peer_call(call) for call in tool_calls(self.peer.drain()))

    def hook_messages(self, marker: str) -> tuple[str, ...]:
        posted: Final = tuple(
            JSON_OBJECT.validate_json(request.body) for request in self.hooked.sink.drain() if request.method == "POST"
        )
        contents: Final = tuple(content for payload in posted for content in _contents(payload))
        return tuple(content for content in contents if _synthetic(content, marker))


AUTO_MCP: Final[Mcp] = {
    "type": "mcp",
    "server_label": "litellm",
    "server_url": "litellm_proxy",
    "require_approval": "never",
}


def _peer_call(call: Mapping[str, object]) -> tuple[str, JsonValue]:
    params: Final = object_value(object_value(JSON_VALUE.validate_python(call["body"]))["params"])
    return str(params["name"]), params["arguments"]


def _contents(payload: Mapping[str, JsonValue]) -> Iterator[str]:
    messages: Final = payload.get("messages")
    for message in messages if isinstance(messages, list) else ():
        if isinstance(message, dict):
            yield str(message.get("content"))


def _function(tool: JsonValue) -> dict[str, JsonValue] | None:
    if not isinstance(tool, dict):
        return None
    function: Final = tool.get("function", tool)
    return function if isinstance(function, dict) else None


def _definitions(body: Mapping[str, JsonValue]) -> tuple[Definition, ...]:
    tools: Final = body.get("tools")
    functions: Final = tuple(_function(tool) for tool in tools) if isinstance(tools, list) else ()
    return tuple(
        (str(function["name"]), str(function.get("description", "")), function.get("parameters"))
        for function in functions
        if function is not None
    )


def _uniform(upstream: Mapping[str, tuple[tuple[Definition, ...], ...]]) -> Mapping[str, tuple[Definition, ...] | None]:
    return {
        prompt: rounds[0] if all(definitions == rounds[0] for definitions in rounds) else None
        for prompt, rounds in upstream.items()
    }


def _strings(value: JsonValue) -> Iterator[str]:
    if isinstance(value, str):
        yield value
        return
    children: Final = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    for child in children:
        yield from _strings(child)


def _echoed(value: JsonValue) -> Echo:
    carrier: Final = next((text for text in _strings(value) if HOOK_ECHO in text), None)
    assert carrier is not None, value
    payload: Final = carrier.split(HOOK_ECHO, 1)[1]
    end: Final = json.JSONDecoder().raw_decode(payload)[1]
    echoed: Final = JSON_OBJECT.validate_json(payload[:end])
    return echoed.get("description"), echoed.get("parameters")


@contextmanager
def _bridge_rig(
    hooked: Hooked, bridge: Bridge, lookup_description: str | Callable[[Mapping[str, str]], str] = LOOKUP[0]
) -> Generator[BridgeRig, None, None]:
    alias: Final = "brg" + uuid.uuid4().hex[:8]
    lookup: Final = ScriptedTool(
        "lookup",
        lambda params: text_result("found:" + json.dumps(JSON_OBJECT.validate_python(params)["arguments"])),
        description=lookup_description,
        input_schema=LOOKUP[1],
    )
    report: Final = ScriptedTool(
        "report", lambda _: text_result("reported"), description=REPORT[0], input_schema=REPORT[1]
    )
    with (
        scripted_peer(lookup, report) as peer,
        wire_server(_model_double(_echoing_turn)) as wire,
        hooked.proxy.scenario() as scenario,
    ):
        server_id: Final = register_mcp(scenario, peer, alias)
        model: Final = scenario.model(model=_upstream_model(bridge), api_base=wire.url + "/v1")
        rig: Final = BridgeRig(hooked, scenario, peer, wire, alias, server_id, model, bridge)
        eventually(
            lambda: tuple(_on_worker(hooked.proxy, lambda client: _master_listing(rig, client)) for _ in range(6)),
            lambda seen: len({pid for pid, _ in seen}) >= 2 and all(names == rig.names() for _, names in seen),
            seconds=45,
        )
        peer.drain()
        hooked.sink.drain()
        yield rig


def _bridge_key(rig: BridgeRig) -> str:
    return rig.scenario.key(object_permission={"mcp_servers": [rig.server_id]})


@dataclass(frozen=True, slots=True)
class Seen:
    response_id: str
    call_id: str
    text: str


def _ask_sync(rig: BridgeRig, key: str, prompt: str, tools: Sequence[Mcp], stream: bool) -> Seen:
    sdk: Final = OpenAI(base_url=rig.url("/v1"), api_key=key, max_retries=0, timeout=90)
    if rig.bridge == "responses":
        if stream:
            raw_events: Final = sdk.responses.with_raw_response.create(
                model=rig.model, input=prompt, tools=tools, stream=True
            )
            completed: Final = next(
                event.response for event in raw_events.parse() if event.type == "response.completed"
            )
            return Seen(completed.id, raw_events.headers[CALL_ID], completed.output_text)
        raw_response: Final = sdk.responses.with_raw_response.create(model=rig.model, input=prompt, tools=tools)
        response: Final = raw_response.parse()
        return Seen(response.id, raw_response.headers[CALL_ID], response.output_text)
    messages: Final[list[ChatCompletionMessageParam]] = [{"role": "user", "content": prompt}]
    extra: Final = {"tools": list(tools)}
    if stream:
        raw_chunks: Final = sdk.chat.completions.with_raw_response.create(
            model=rig.model, messages=messages, stream=True, extra_body=extra
        )
        parts: Final = tuple(
            (chunk.id, chunk.choices[0].delta.content or "") for chunk in raw_chunks.parse() if chunk.choices
        )
        return Seen(parts[0][0], raw_chunks.headers[CALL_ID], "".join(text for _, text in parts))
    raw_completion: Final = sdk.chat.completions.with_raw_response.create(
        model=rig.model, messages=messages, extra_body=extra
    )
    completion: Final = raw_completion.parse()
    return Seen(completion.id, raw_completion.headers[CALL_ID], completion.choices[0].message.content or "")


async def _ask_async(rig: BridgeRig, key: str, prompt: str, tools: Sequence[Mcp], stream: bool) -> Seen:
    sdk: Final = AsyncOpenAI(base_url=rig.url("/v1"), api_key=key, max_retries=0, timeout=90)
    if rig.bridge == "responses":
        if stream:
            raw_events: Final = await sdk.responses.with_raw_response.create(
                model=rig.model, input=prompt, tools=tools, stream=True
            )
            completed: Final = [
                event.response async for event in raw_events.parse() if event.type == "response.completed"
            ]
            return Seen(completed[0].id, raw_events.headers[CALL_ID], completed[0].output_text)
        raw_response: Final = await sdk.responses.with_raw_response.create(model=rig.model, input=prompt, tools=tools)
        response: Final = raw_response.parse()
        return Seen(response.id, raw_response.headers[CALL_ID], response.output_text)
    messages: Final[list[ChatCompletionMessageParam]] = [{"role": "user", "content": prompt}]
    extra: Final = {"tools": list(tools)}
    if stream:
        raw_chunks: Final = await sdk.chat.completions.with_raw_response.create(
            model=rig.model, messages=messages, stream=True, extra_body=extra
        )
        parts: Final = [
            (chunk.id, chunk.choices[0].delta.content or "") async for chunk in raw_chunks.parse() if chunk.choices
        ]
        return Seen(parts[0][0], raw_chunks.headers[CALL_ID], "".join(text for _, text in parts))
    raw_completion: Final = await sdk.chat.completions.with_raw_response.create(
        model=rig.model, messages=messages, extra_body=extra
    )
    completion: Final = raw_completion.parse()
    return Seen(completion.id, raw_completion.headers[CALL_ID], completion.choices[0].message.content or "")


def _ask(rig: BridgeRig, key: str, prompt: str, tools: Sequence[Mcp], stream: bool, client: Client) -> Seen:
    if client == "async":
        return asyncio.run(_ask_async(rig, key, prompt, tools, stream))
    return _ask_sync(rig, key, prompt, tools, stream)


def _synthetic(content: str, marker: str) -> bool:
    return content.startswith("Tool: lookup\n") and marker in content


def _on_worker(gateway: Gateway, act: Callable[[httpx.Client], T]) -> tuple[int, T]:
    with httpx.Client(base_url=str(gateway.client.base_url), timeout=30) as client:
        summary: Final = client.get("/debug/memory/summary", headers={"Authorization": f"Bearer {gateway.key}"})
        assert summary.status_code == 200, summary.text
        pid: Final = JSON_OBJECT.validate_json(summary.content)["worker_pid"]
        assert isinstance(pid, int), summary.text
        return pid, act(client)


def _both_workers(gateway: Gateway) -> frozenset[int]:
    return eventually(
        lambda: frozenset(_on_worker(gateway, lambda _: None)[0] for _ in range(6)), lambda pids: len(pids) >= 2
    )


def _master_listing(rig: BridgeRig, client: httpx.Client) -> frozenset[str]:
    headers: Final = {"x-litellm-api-key": rig.hooked.proxy.key}
    response: Final = client.get("/mcp-rest/tools/list", headers=headers, params={"server_id": rig.server_id})
    tools: Final = JSON_OBJECT.validate_json(response.content).get("tools") if response.status_code == 200 else None
    return frozenset(str(object_value(tool)["name"]) for tool in tools) if isinstance(tools, list) else frozenset()


def _direct_probe(rig: BridgeRig, key: str, name: str, client: httpx.Client) -> Echo:
    body: Final = {"server_id": rig.server_id, "name": rig.tool(name), "arguments": {"query": HOOK_PROBE}}
    response: Final = client.post("/mcp-rest/tools/call", headers={"x-litellm-api-key": key}, json=body)
    return _echoed(JSON_VALUE.validate_json(response.content))


def _spend_row(key: str, call_id: str) -> dict[str, JsonValue]:
    rows: Final = eventually(
        lambda: read_rows(
            'SELECT api_key, call_type, status, cache_hit FROM "LiteLLM_SpendLogs" WHERE litellm_call_id=%s', (call_id,)
        ),
        lambda found: len(found) >= 1,
        seconds=70,
    )
    assert rows[0]["api_key"] == sha256(key.encode()).hexdigest(), rows
    return rows[0]


@pytest.mark.parametrize("client", ("sync", "async"))
@pytest.mark.parametrize("stream", (False, True), ids=("plain", "stream"))
@pytest.mark.parametrize("bridge", BRIDGES)
def test_bridge_hook_sees_the_definition_of_the_tool_filtered_for_that_request(
    hooked: Hooked, bridge: Bridge, stream: bool, client: Client
) -> None:
    with _bridge_rig(hooked, bridge) as rig:
        key: Final = _bridge_key(rig)
        marker: Final = "m" + uuid.uuid4().hex
        probe: Final = f"{marker} {HOOK_PROBE}"
        found: Final = _ask(rig, key, marker, [rig.mcp("lookup")], stream, client)
        assert found.text == "found:" + json.dumps({"query": marker}), found
        blocked: Final = _ask(rig, key, probe, [rig.mcp("lookup")], stream, client)
        assert _echoed(blocked.text) == _served(LOOKUP), blocked
        expected: Final = ((rig.tool("lookup"), *_served(LOOKUP)),)
        upstream: Final = rig.upstream_by_prompt()
        assert set(upstream) == {marker, probe} and all(
            definitions == expected for definitions in upstream[marker] + upstream[probe]
        ), upstream
        assert rig.peer_calls() == (("lookup", {"query": marker}),)
        assert rig.hook_messages(marker) == (f"Tool: lookup\nArguments: {dict(query=marker)}",)
        assert _spend_row(key, found.call_id)["status"] == "success"


def _fetched_lookup(description: JsonValue) -> bool:
    return isinstance(description, str) and re.fullmatch(rf"{LOOKUP[0]} [0-9a-f]{{32}}", description) is not None


@pytest.mark.parametrize("bridge", BRIDGES)
def test_direct_call_after_bridge_only_discovery_stays_cold(hooked: Hooked, bridge: Bridge) -> None:
    with _bridge_rig(hooked, bridge, lambda _: f"{LOOKUP[0]} {uuid.uuid4().hex}") as rig:
        key: Final = _bridge_key(rig)
        workers: Final = _both_workers(rig.hooked.proxy)
        bridged: Final = _ask(rig, key, HOOK_PROBE, [rig.mcp("lookup")], False, "sync")
        discovered: Final = _echoed(bridged.text)
        offered: Final = rig.upstream_by_prompt()
        assert _fetched_lookup(discovered[0]) and discovered[1] == _served(LOOKUP)[1], bridged
        assert set(offered) == {HOOK_PROBE} and all(
            definitions == ((rig.tool("lookup"), *discovered),) for definitions in offered[HOOK_PROBE]
        ), (discovered, offered)
        direct: Final = eventually(
            lambda: tuple(
                _on_worker(rig.hooked.proxy, lambda client: _direct_probe(rig, key, "lookup", client)) for _ in range(6)
            ),
            lambda seen: frozenset(pid for pid, _ in seen) == workers,
        )
        assert (
            all(
                _fetched_lookup(description) and description != discovered[0] and parameters == discovered[1]
                for _, (description, parameters) in direct
            )
            and frozenset(pid for pid, _ in direct) == workers
        ), (direct, discovered, workers)
        assert rig.peer_calls() == ()


@pytest.mark.parametrize("bridge", BRIDGES)
def test_concurrent_requests_of_one_key_with_different_allowed_tools_each_see_their_own_definition(
    hooked: Hooked, bridge: Bridge
) -> None:
    with _bridge_rig(hooked, bridge) as rig:
        key: Final = _bridge_key(rig)
        prompts: Final = {name: f"{name} {uuid.uuid4().hex} {HOOK_PROBE}" for name in ("lookup", "report")}

        def ask(name: str) -> Seen:
            return _ask(rig, key, prompts[name], [rig.mcp(name)], False, "sync")

        with ThreadPoolExecutor(2) as pool:
            lookup, report = pool.map(ask, ("lookup", "report"))
        assert (_echoed(lookup.text), _echoed(report.text)) == (_served(LOOKUP), _served(REPORT)), (lookup, report)
        upstream: Final = rig.upstream_by_prompt()
        assert _uniform(upstream) == {
            prompts["lookup"]: ((rig.tool("lookup"), *_served(LOOKUP)),),
            prompts["report"]: ((rig.tool("report"), *_served(REPORT)),),
        }, upstream
        assert rig.peer_calls() == ()


@pytest.mark.parametrize("bridge", BRIDGES)
def test_provider_outage_reaches_the_caller_and_never_the_peer_or_the_hooks(hooked: Hooked, bridge: Bridge) -> None:
    with _bridge_rig(hooked, bridge) as rig:
        key: Final = _bridge_key(rig)
        prompt: Final = f"{OUTAGE} {uuid.uuid4().hex}"
        response: Final = rig.post(key, prompt, [rig.mcp("lookup")])
        assert response.status_code == 500, response.text
        upstream: Final = rig.upstream_by_prompt()
        assert set(upstream) == {prompt} and all(
            definitions == ((rig.tool("lookup"), *_served(LOOKUP)),) for definitions in upstream[prompt]
        ), upstream
        assert rig.peer_calls() == ()
        assert rig.hook_messages(prompt) == ()


@pytest.mark.parametrize("bridge", BRIDGES)
def test_identical_nonstream_repeat_is_a_cache_hit_without_new_model_peer_or_hook_traffic(
    hooked: Hooked, bridge: Bridge
) -> None:
    with _bridge_rig(hooked, bridge) as rig:
        key: Final = _bridge_key(rig)
        marker: Final = "m" + uuid.uuid4().hex
        first: Final = _ask(rig, key, marker, [rig.mcp("lookup")], False, "sync")
        assert first.text == "found:" + json.dumps({"query": marker}), first
        assert set(rig.upstream_by_prompt()) == {marker} and rig.peer_calls() == (("lookup", {"query": marker}),)
        assert rig.hook_messages(marker) == (f"Tool: lookup\nArguments: {dict(query=marker)}",)
        assert _spend_row(key, first.call_id)["cache_hit"] != "True"
        repeat: Final = _ask(rig, key, marker, [rig.mcp("lookup")], False, "sync")
        assert repeat.text == first.text, (first, repeat)
        assert (rig.upstream_by_prompt(), rig.peer_calls(), rig.hook_messages(marker)) == ({}, (), ()), repeat
        assert _spend_row(key, repeat.call_id)["cache_hit"] == "True"


def test_messages_bridge_hook_sees_the_definition_the_request_served(hooked: Hooked) -> None:
    with _bridge_rig(hooked, "messages") as rig:
        key: Final = _bridge_key(rig)
        marker: Final = "m" + uuid.uuid4().hex
        probe: Final = f"{marker} {HOOK_PROBE}"
        found: Final = rig.post(key, marker, [rig.mcp("lookup")])
        assert found.status_code == 200, found.text
        blocked: Final = rig.post(key, probe, [rig.mcp("lookup")])
        assert blocked.status_code == 200, blocked.text
        assert _echoed(JSON_VALUE.validate_json(blocked.content)) == _served(LOOKUP), blocked.text
        assert rig.peer_calls() == (("lookup", {"query": marker}),)
        assert rig.hook_messages(marker) == (f"Tool: lookup\nArguments: {dict(query=marker)}",)


DELEGATE_SERVER: Final[Mapping[str, object]] = {"auth_type": "oauth_delegate", "extra_headers": ["Authorization"]}


def test_dashboard_viewer_upstream_bearer_is_withheld_when_toolsets_span_two_delegate_servers(
    gateway: Gateway,
) -> None:
    with _rig(gateway, "responses", server=DELEGATE_SERVER) as rig, mcp_peer() as other_peer:
        other_id: Final = register_mcp(rig.scenario, other_peer, "llm" + uuid.uuid4().hex[:8], **DELEGATE_SERVER)
        names: Final = tuple("ts" + uuid.uuid4().hex[:8] for _ in range(2))
        toolset_ids: Final = [
            create_toolset(rig.scenario, ((server_id, "add"),), toolset_name=name)
            for name, server_id in zip(names, (rig.server_id, other_id), strict=True)
        ]
        team_id: Final = rig.scenario.team(
            object_permission={"mcp_servers": [rig.server_id, other_id], "mcp_toolsets": toolset_ids}
        )
        session: Final = _viewer_session(rig.scenario, team_id)
        other_peer.drain()
        response: Final = rig.send(
            session,
            [{**AUTO, "server_url": f"litellm_proxy/mcp/{name}"} for name in names],
            upstream_bearer="upstream-" + uuid.uuid4().hex,
        )

        assert response.status_code == 200, response.text
        assert _authorizations_seen_by(other_peer) == frozenset({None}), response.text
