import json
import uuid
from collections.abc import AsyncIterator
from contextlib import ExitStack
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from httpx import ASGITransport
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

pytest.importorskip("a2a.compat.v0_3.types")

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.a2a.context_scope import context_scope_principal, scope_request_params, unscope_context_ids

UPSTREAM_BASE = "http://testserver"

ALICE = UserAPIKeyAuth(api_key="hashed-alice-key", user_id="alice")
BOB = UserAPIKeyAuth(api_key="hashed-bob-key", user_id="bob")


class MemoryAgent:
    """An A2A 0.3 agent that keeps one conversation per contextId, the way most agents remember."""

    def __init__(self) -> None:
        self.turns: dict[str, list[str]] = {}
        self.tasks: dict[str, dict[str, Any]] = {}

    def _turn(self, message: dict[str, Any]) -> dict[str, Any]:
        if message.get("taskId"):
            context_id = self.tasks[message["taskId"]]["contextId"]
        else:
            context_id = message.get("contextId") or uuid.uuid4().hex
        history = self.turns.setdefault(context_id, [])
        history.append(message["parts"][0]["text"])
        task = {
            "kind": "task",
            "id": f"task-{uuid.uuid4().hex}",
            "contextId": context_id,
            "status": {
                "state": "completed",
                "message": {
                    "kind": "message",
                    "role": "agent",
                    "messageId": uuid.uuid4().hex,
                    "contextId": context_id,
                    "parts": [{"kind": "text", "text": " | ".join(history)}],
                },
            },
        }
        self.tasks[task["id"]] = task
        return task

    async def handle(self, request: Request) -> Response:
        body = await request.json()
        method, params, rpc_id = body["method"], body.get("params", {}), body.get("id")
        if method == "message/send":
            return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "result": self._turn(params["message"])})
        if method == "message/stream":
            task = self._turn(params["message"])
            status_event = {
                "kind": "status-update",
                "taskId": task["id"],
                "contextId": task["contextId"],
                "status": task["status"],
                "final": True,
            }
            return _sse(rpc_id, [task, status_event])
        if method == "tasks/get":
            return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "result": self.tasks[params["id"]]})
        if method == "tasks/list":
            wanted = params.get("contextId")
            matching = [task for task in self.tasks.values() if wanted in (None, task["contextId"])]
            return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "result": {"tasks": matching}})
        if method == "tasks/resubscribe":
            return _sse(rpc_id, [self.tasks[params["id"]]])
        return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32601, "message": method}})

    def app(self) -> Starlette:
        async def card(_: Request) -> JSONResponse:
            return JSONResponse(
                {
                    "protocolVersion": "0.3",
                    "name": "memory-agent",
                    "description": "remembers by contextId",
                    "url": f"{UPSTREAM_BASE}/",
                    "version": "1.0.0",
                    "capabilities": {"streaming": True},
                    "defaultInputModes": ["text"],
                    "defaultOutputModes": ["text"],
                    "skills": [],
                }
            )

        return Starlette(
            routes=[
                Route("/.well-known/agent-card.json", card, methods=["GET"]),
                Route("/.well-known/agent.json", card, methods=["GET"]),
                Route("/", self.handle, methods=["POST"]),
            ]
        )


def _sse(rpc_id: object, results: list[dict[str, Any]]) -> StreamingResponse:
    async def events() -> AsyncIterator[bytes]:
        for result in results:
            yield f"data: {json.dumps({'jsonrpc': '2.0', 'id': rpc_id, 'result': result})}\n\n".encode()

    return StreamingResponse(events(), media_type="text/event-stream")


class UpstreamHandler:
    def __init__(self, upstream: Starlette) -> None:
        self.client = httpx.AsyncClient(transport=ASGITransport(upstream), base_url=UPSTREAM_BASE)

    async def post(self, url: str, json: object, headers: dict[str, str]) -> httpx.Response:
        return await self.client.post(url, json=json, headers=headers)


def _agent(litellm_params: dict[str, object]) -> MagicMock:
    agent = MagicMock()
    agent.agent_id = "memory-agent"
    agent.agent_name = "memory-agent"
    agent.agent_card_params = {"url": f"{UPSTREAM_BASE}/", "name": "memory-agent", "protocolVersion": "0.3"}
    agent.litellm_params = litellm_params
    agent.static_headers = None
    agent.extra_headers = None
    agent.identity_managed = False
    return agent


async def _add_proxy_data(data: dict[str, Any], **_: Any) -> dict[str, Any]:
    data["proxy_server_request"] = {"url": "http://localhost:4000/a2a/memory-agent", "method": "POST"}
    data.setdefault("metadata", {})
    return data


class Proxy:
    def __init__(self, scope_context_id_to_key: bool | None) -> None:
        self.memory = MemoryAgent()
        params: dict[str, object] = {}
        if scope_context_id_to_key is not None:
            params["scope_context_id_to_key"] = scope_context_id_to_key
        self.agent = _agent(params)

    def _patches(self) -> ExitStack:
        from litellm.proxy.agent_endpoints import a2a_endpoints

        def upstream(llm_provider: object = None, params: object = None) -> UpstreamHandler:
            return UpstreamHandler(self.memory.app())

        stack = ExitStack()
        for item in (
            patch.object(a2a_endpoints, "_get_agent", return_value=self.agent),
            patch(
                "litellm.proxy.agent_endpoints.auth.agent_permission_handler.AgentRequestHandler.is_agent_allowed",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "litellm.proxy.common_request_processing.add_litellm_data_to_request",
                new=AsyncMock(side_effect=_add_proxy_data),
            ),
            patch("litellm.proxy.proxy_server.general_settings", {}),
            patch("litellm.proxy.proxy_server.proxy_config", MagicMock()),
            patch("litellm.proxy.proxy_server.version", "1.0.0"),
            patch("litellm.a2a_protocol.main.get_async_httpx_client", side_effect=upstream),
            patch("litellm.llms.custom_httpx.http_handler.get_async_httpx_client", side_effect=upstream),
            patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", True),
        ):
            stack.enter_context(item)
        return stack

    async def call(self, caller: UserAPIKeyAuth, method: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        request = MagicMock()
        request.headers = {}
        request.json = AsyncMock(return_value={"jsonrpc": "2.0", "id": "req-1", "method": method, "params": params})
        with self._patches():
            response = await invoke_agent_a2a(
                agent_id="memory-agent", request=request, fastapi_response=MagicMock(), user_api_key_dict=caller
            )
            if not isinstance(response, StreamingResponse):
                return [json.loads(response.body)]
            frames = [frame async for frame in response.body_iterator]
        lines = (
            line for frame in frames for line in str(frame if isinstance(frame, str) else frame.decode()).split("\n")
        )
        return [json.loads(line.removeprefix("data:")) for line in lines if line.startswith("data:")]

    async def send(self, caller: UserAPIKeyAuth, text: str, **ids: str) -> dict[str, Any]:
        message = {"role": "user", "messageId": uuid.uuid4().hex, "parts": [{"kind": "text", "text": text}], **ids}
        [reply] = await self.call(caller, "message/send", {"message": message})
        assert "error" not in reply, reply
        return reply["result"]


def _said(task: dict[str, Any]) -> str:
    return task["status"]["message"]["parts"][0]["text"]


def _context_ids(payload: object) -> list[str]:
    if isinstance(payload, list):
        return [found for item in payload for found in _context_ids(item)]
    if not isinstance(payload, dict):
        return []
    own = [payload["contextId"]] if isinstance(payload.get("contextId"), str) else []
    return own + [found for value in payload.values() for found in _context_ids(value)]


@pytest.mark.asyncio
async def test_two_keys_sending_one_context_id_stay_in_separate_conversations():
    proxy = Proxy(scope_context_id_to_key=True)

    alice_first = await proxy.send(ALICE, "alice secret", contextId="ctx-shared-1")
    bob_first = await proxy.send(BOB, "bob turn", contextId="ctx-shared-1")
    alice_second = await proxy.send(ALICE, "alice again", contextId="ctx-shared-1")

    assert _said(bob_first) == "bob turn"
    assert _said(alice_second) == "alice secret | alice again"
    assert set(_context_ids([alice_first, bob_first, alice_second])) == {"ctx-shared-1"}
    assert len(proxy.memory.turns) == 2
    assert "ctx-shared-1" not in proxy.memory.turns


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", [None, False])
async def test_an_agent_without_the_setting_gets_the_context_id_the_caller_sent(setting: bool | None):
    proxy = Proxy(scope_context_id_to_key=setting)

    await proxy.send(ALICE, "alice", contextId="ctx-shared-1")
    bob = await proxy.send(BOB, "bob", contextId="ctx-shared-1")

    assert _said(bob) == "alice | bob"
    assert list(proxy.memory.turns) == ["ctx-shared-1"]


@pytest.mark.asyncio
async def test_a_conversation_started_without_a_context_id_continues_with_the_id_it_was_given():
    proxy = Proxy(scope_context_id_to_key=True)

    first = await proxy.send(ALICE, "one")
    given = first["contextId"]
    second = await proxy.send(ALICE, "two", contextId=given)
    stranger = await proxy.send(BOB, "three", contextId=given)

    assert _said(second) == "one | two"
    assert _said(stranger) == "three"
    assert set(_context_ids([first, second, stranger])) == {given}


@pytest.mark.asyncio
async def test_a_task_followed_up_by_task_id_alone_stays_in_its_conversation():
    proxy = Proxy(scope_context_id_to_key=True)

    first = await proxy.send(ALICE, "one", contextId="ctx-a")
    follow_up = await proxy.send(ALICE, "two", taskId=first["id"])

    assert _said(follow_up) == "one | two"
    assert follow_up["contextId"] == "ctx-a"


@pytest.mark.asyncio
async def test_a_snake_case_context_id_is_scoped_too():
    proxy = Proxy(scope_context_id_to_key=True)

    await proxy.send(ALICE, "alice secret", contextId="ctx-shared-1")
    alice_scoped_id = next(iter(proxy.memory.turns))
    bob = await proxy.send(BOB, "bob", context_id=alice_scoped_id)

    assert _said(bob) == "bob"


@pytest.mark.asyncio
async def test_streamed_events_carry_the_context_id_the_caller_sent():
    proxy = Proxy(scope_context_id_to_key=True)
    await proxy.send(ALICE, "alice secret", contextId="ctx-shared-1")
    message = {
        "role": "user",
        "messageId": "m-1",
        "parts": [{"kind": "text", "text": "bob"}],
        "contextId": "ctx-shared-1",
    }

    events = await proxy.call(BOB, "message/stream", {"message": message})

    results = [event["result"] for event in events]
    assert results and all("error" not in event for event in events), events
    assert set(_context_ids(results)) == {"ctx-shared-1"}
    assert _said(results[-1]) == "bob"


@pytest.mark.asyncio
async def test_task_reads_answer_each_key_with_its_own_context_id():
    proxy = Proxy(scope_context_id_to_key=True)
    alice_task = await proxy.send(ALICE, "alice", contextId="ctx-shared-1")
    await proxy.send(BOB, "bob", contextId="ctx-shared-1")

    [got] = await proxy.call(ALICE, "tasks/get", {"id": alice_task["id"]})
    [alice_list] = await proxy.call(ALICE, "tasks/list", {"contextId": "ctx-shared-1"})
    resubscribed = await proxy.call(ALICE, "tasks/resubscribe", {"id": alice_task["id"]})

    assert got["result"]["contextId"] == "ctx-shared-1"
    assert [task["id"] for task in alice_list["result"]["tasks"]] == [alice_task["id"]]
    assert set(_context_ids(alice_list["result"])) == {"ctx-shared-1"}
    assert set(_context_ids([event["result"] for event in resubscribed])) == {"ctx-shared-1"}


def test_another_keys_context_id_comes_back_still_scoped():
    alice_scoped = scope_request_params({"message": {"contextId": "ctx"}}, "alice", method="message/send")

    seen_by_bob = unscope_context_ids(alice_scoped, "bob")

    assert seen_by_bob == alice_scoped
    assert unscope_context_ids(alice_scoped, "alice") == {"message": {"contextId": "ctx"}}


@pytest.mark.parametrize(
    ("litellm_params", "api_key", "expected"),
    [
        ({"scope_context_id_to_key": True}, "hashed", "hashed"),
        ({"scope_context_id_to_key": True}, None, None),
        ({"scope_context_id_to_key": "true"}, "hashed", None),
        ({"scope_context_id_to_key": True, "custom_llm_provider": "bedrock"}, "hashed", None),
        ({}, "hashed", None),
    ],
)
def test_context_scope_principal(litellm_params: dict[str, object], api_key: str | None, expected: str | None):
    assert context_scope_principal(litellm_params, api_key) == expected
