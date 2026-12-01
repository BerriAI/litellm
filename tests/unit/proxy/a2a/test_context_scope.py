import json
import uuid
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from httpx import ASGITransport
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

pytest.importorskip("a2a.compat.v0_3.types")

import litellm
from litellm.a2a_protocol.utils import scope_session_to_principal
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.a2a.context_scope import (
    MAX_NAMED_TASKS,
    ContextScope,
    ContextScopeRefusal,
    owns_task,
    scope_context,
    unscope_context_ids,
)
from litellm.types.agents import AgentResponse

UPSTREAM_BASE = "http://testserver"

ALICE = UserAPIKeyAuth(api_key="hashed-alice-key", user_id="alice")
BOB = UserAPIKeyAuth(api_key="hashed-bob-key", user_id="bob")
CAROL_JWT = UserAPIKeyAuth(api_key=None, user_id="carol")
DAVE_JWT = UserAPIKeyAuth(api_key=None, user_id="dave")


class MemoryAgent:
    """An A2A 0.3 agent that keeps one conversation per contextId and trusts the message's contextId over its task's."""

    def __init__(self, task_get_method: str = "tasks/get") -> None:
        self.task_get_method = task_get_method
        self.turns: dict[str, list[str]] = {}
        self.tasks: dict[str, dict[str, Any]] = {}
        self.methods: list[str] = []

    def calls_after_lookup(self, method: str) -> list[str]:
        return [called for called in self.methods if called == method and method != "tasks/get"]

    def _turn(self, message: dict[str, Any]) -> dict[str, Any]:
        if message.get("contextId"):
            context_id = message["contextId"]
        elif message.get("taskId"):
            context_id = self.tasks[message["taskId"]]["contextId"]
        else:
            context_id = uuid.uuid4().hex
        history = self.turns.setdefault(context_id, [])
        history.append(message["parts"][0]["text"])
        task: dict[str, Any] = {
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
                    "parts": [{"kind": "text", "text": " | ".join(history)}, *message["parts"][1:]],
                },
            },
        }
        self.tasks[task["id"]] = task
        return task

    async def handle(self, request: Request) -> Response:
        body = await request.json()
        method, params, rpc_id = body["method"], body.get("params", {}), body.get("id")
        self.methods.append(method)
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
        if method == self.task_get_method:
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


class Proxy:
    def __init__(
        self, scope_context_id_to_key: bool | None, *, protocol_version: str = "0.3", task_get_method: str = "tasks/get"
    ) -> None:
        self.memory = MemoryAgent(task_get_method)
        params: dict[str, object] = {}
        if scope_context_id_to_key is not None:
            params["scope_context_id_to_key"] = scope_context_id_to_key
        self.agent = AgentResponse(
            agent_id="memory-agent",
            agent_name="memory-agent",
            agent_card_params={"url": f"{UPSTREAM_BASE}/", "name": "memory-agent", "protocolVersion": protocol_version},
            litellm_params=params,
        )

    def _upstream(self, llm_provider: object = None, params: object = None) -> UpstreamHandler:
        return UpstreamHandler(self.memory.app())

    async def call(self, caller: UserAPIKeyAuth, method: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a
        from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry

        body = json.dumps({"jsonrpc": "2.0", "id": "req-1", "method": method, "params": params}).encode()

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": body, "more_body": False}

        request = Request(
            {
                "type": "http",
                "method": "POST",
                "scheme": "http",
                "server": ("testserver", 4000),
                "path": "/a2a/memory-agent",
                "root_path": "",
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
            },
            receive,
        )
        global_agent_registry.register_agent(self.agent)
        try:
            with (
                patch("litellm.a2a_protocol.main.get_async_httpx_client", side_effect=self._upstream),
                patch("litellm.llms.custom_httpx.http_handler.get_async_httpx_client", side_effect=self._upstream),
            ):
                response = await invoke_agent_a2a(
                    agent_id="memory-agent", request=request, fastapi_response=Response(), user_api_key_dict=caller
                )
                if not isinstance(response, StreamingResponse):
                    return [json.loads(bytes(response.body))]
                frames = [frame async for frame in response.body_iterator]
        finally:
            global_agent_registry.deregister_agent("memory-agent")
        lines = (
            line for frame in frames for line in str(frame if isinstance(frame, str) else frame.decode()).split("\n")
        )
        return [json.loads(line.removeprefix("data:")) for line in lines if line.startswith("data:")]

    async def send(
        self, caller: UserAPIKeyAuth, text: str, extra_parts: tuple[dict[str, Any], ...] = (), **ids: str
    ) -> dict[str, Any]:
        parts = [{"kind": "text", "text": text}, *extra_parts]
        message = {"role": "user", "messageId": uuid.uuid4().hex, "parts": parts, **ids}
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
    bob_task = await proxy.send(BOB, "bob", contextId="ctx-b")

    bob = await proxy.send(BOB, "bob again", taskId=bob_task["id"], context_id=alice_scoped_id)

    assert _said(bob) == "bob again"
    assert proxy.memory.turns[alice_scoped_id] == ["alice secret"]


@pytest.mark.asyncio
async def test_a_streamed_turn_continues_only_the_callers_own_conversation():
    proxy = Proxy(scope_context_id_to_key=True)
    await proxy.send(ALICE, "alice secret", contextId="ctx-shared-1")
    await proxy.send(BOB, "bob turn", contextId="ctx-shared-1")
    message = {
        "role": "user",
        "messageId": "m-1",
        "parts": [{"kind": "text", "text": "bob streamed"}],
        "contextId": "ctx-shared-1",
    }

    events = await proxy.call(BOB, "message/stream", {"message": message})

    results = [event["result"] for event in events]
    assert results and all("error" not in event for event in events), events
    assert set(_context_ids(results)) == {"ctx-shared-1"}
    assert _said(results[-1]) == "bob turn | bob streamed"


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


@pytest.mark.asyncio
async def test_keyless_callers_are_scoped_by_their_user():
    proxy = Proxy(scope_context_id_to_key=True)
    await proxy.send(ALICE, "alice secret", contextId="ctx-shared-1")
    alice_scoped_id = next(iter(proxy.memory.turns))

    carol = await proxy.send(CAROL_JWT, "carol", contextId="ctx-shared-1")
    dave = await proxy.send(DAVE_JWT, "dave", contextId="ctx-shared-1")
    carol_aiming_at_alice = await proxy.send(CAROL_JWT, "carol again", contextId=alice_scoped_id)

    assert (_said(carol), _said(dave), _said(carol_aiming_at_alice)) == ("carol", "dave", "carol again")
    assert proxy.memory.turns[alice_scoped_id] == ["alice secret"]


@pytest.mark.asyncio
async def test_a_caller_with_neither_key_nor_user_is_refused():
    proxy = Proxy(scope_context_id_to_key=True)
    message = {"role": "user", "messageId": "m-1", "parts": [{"kind": "text", "text": "hi"}], "contextId": "ctx"}

    [reply] = await proxy.call(UserAPIKeyAuth(api_key=None, user_id=None), "message/send", {"message": message})

    assert reply["error"]["code"] == -32000, reply
    assert proxy.memory.turns == {}


@pytest.mark.asyncio
async def test_listing_tasks_without_a_context_id_is_refused():
    proxy = Proxy(scope_context_id_to_key=True)
    await proxy.send(ALICE, "alice secret", contextId="ctx-shared-1")

    [reply] = await proxy.call(BOB, "tasks/list", {})

    assert reply["error"]["code"] == -32602, reply
    assert "result" not in reply


@pytest.mark.asyncio
async def test_a_context_id_inside_message_data_comes_back_untouched():
    proxy = Proxy(scope_context_id_to_key=True)
    own_looking_value = scope_session_to_principal("app-record", ALICE.api_key)
    data_part = {"kind": "data", "data": {"contextId": own_looking_value}}

    task = await proxy.send(ALICE, "with data", contextId="ctx-a", extra_parts=(data_part,))

    assert task["status"]["message"]["parts"][1] == data_part
    assert task["contextId"] == "ctx-a"


@pytest.mark.asyncio
async def test_another_keys_task_cannot_be_continued_by_its_id():
    proxy = Proxy(scope_context_id_to_key=True)
    alice_task = await proxy.send(ALICE, "alice secret", contextId="ctx-a")
    message = {
        "role": "user",
        "messageId": "m-1",
        "parts": [{"kind": "text", "text": "bob"}],
        "taskId": alice_task["id"],
    }

    sent = await proxy.call(BOB, "message/send", {"message": message})
    streamed = await proxy.call(BOB, "message/stream", {"message": message})

    assert [reply["error"]["code"] for reply in sent + streamed] == [-32001, -32001]
    assert list(proxy.memory.turns.values()) == [["alice secret"]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("tasks/get", lambda task_id: {"id": task_id}),
        ("tasks/cancel", lambda task_id: {"id": task_id}),
        ("tasks/resubscribe", lambda task_id: {"id": task_id}),
        ("tasks/pushNotificationConfig/set", lambda task_id: {"taskId": task_id, "pushNotificationConfig": {}}),
    ],
)
async def test_another_keys_task_cannot_be_reached_by_its_id(method: str, params: Any):
    proxy = Proxy(scope_context_id_to_key=True)
    alice_task = await proxy.send(ALICE, "alice secret", contextId="ctx-a")

    replies = await proxy.call(BOB, method, params(alice_task["id"]))

    assert [reply.get("error", {}).get("code") for reply in replies] == [-32001], replies
    assert proxy.memory.calls_after_lookup(method) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("reference_key", ["referenceTaskIds", "reference_task_ids"])
async def test_another_keys_task_cannot_be_referenced(reference_key: str):
    proxy = Proxy(scope_context_id_to_key=True)
    alice_task = await proxy.send(ALICE, "alice secret", contextId="ctx-a")
    bob_task = await proxy.send(BOB, "bob", contextId="ctx-b")
    message = {
        "role": "user",
        "messageId": "m-1",
        "parts": [{"kind": "text", "text": "bob again"}],
        "contextId": "ctx-b",
    }

    [own] = await proxy.call(BOB, "message/send", {"message": {**message, reference_key: [bob_task["id"]]}})
    [foreign] = await proxy.call(
        BOB, "message/send", {"message": {**message, reference_key: [bob_task["id"], alice_task["id"]]}}
    )

    assert "error" not in own, own
    assert foreign["error"]["code"] == -32001, foreign


@pytest.mark.asyncio
async def test_each_named_task_is_looked_up_once_and_a_message_naming_too_many_is_refused():
    proxy = Proxy(scope_context_id_to_key=True)
    bob_task = await proxy.send(BOB, "bob", contextId="ctx-b")
    message = {
        "role": "user",
        "messageId": "m-1",
        "parts": [{"kind": "text", "text": "bob again"}],
        "contextId": "ctx-b",
    }
    lookups_before = proxy.memory.methods.count("tasks/get")

    [repeated] = await proxy.call(
        BOB, "message/send", {"message": {**message, "referenceTaskIds": [bob_task["id"]] * 50}}
    )
    lookups = proxy.memory.methods.count("tasks/get") - lookups_before
    too_many = [f"task-{n}" for n in range(MAX_NAMED_TASKS + 1)]
    [refused] = await proxy.call(BOB, "message/send", {"message": {**message, "referenceTaskIds": too_many}})

    assert "error" not in repeated, repeated
    assert lookups == 1
    assert refused["error"]["code"] == -32602, refused
    assert proxy.memory.methods.count("tasks/get") - lookups_before == 1


@pytest.mark.asyncio
async def test_a_second_spelling_of_the_task_id_cannot_slip_past_the_ownership_check():
    proxy = Proxy(scope_context_id_to_key=True, protocol_version="1.0")
    alice_task = await proxy.send(ALICE, "alice secret", contextId="ctx-a")
    bob_task = await proxy.send(BOB, "bob", contextId="ctx-b")
    message = {"role": "ROLE_USER", "messageId": "m-1", "parts": [{"text": "bob again"}]}
    both_ids = {**message, "taskId": bob_task["task"]["id"], "task_id": alice_task["task"]["id"]}

    await proxy.call(BOB, "SendMessage", {"message": both_ids})

    assert sorted(proxy.memory.turns.values()) == [["alice secret"], ["bob", "bob again"]]


@pytest.mark.asyncio
async def test_a_task_on_an_agent_that_only_knows_get_task_can_still_be_continued():
    proxy = Proxy(scope_context_id_to_key=True, task_get_method="GetTask")
    alice_task = await proxy.send(ALICE, "one", contextId="ctx-a")

    follow_up = await proxy.send(ALICE, "two", taskId=alice_task["id"])
    message = {
        "role": "user",
        "messageId": "m-1",
        "parts": [{"kind": "text", "text": "bob"}],
        "taskId": alice_task["id"],
    }
    [bob] = await proxy.call(BOB, "message/send", {"message": message})

    assert _said(follow_up) == "one | two"
    assert bob["error"]["code"] == -32001, bob


@pytest.mark.asyncio
async def test_a_refused_task_request_is_reported_to_the_failure_hooks(monkeypatch: pytest.MonkeyPatch):
    failures: list[Exception] = []

    class FailureRecorder(CustomLogger):
        async def async_post_call_failure_hook(
            self,
            request_data: dict[str, Any],
            original_exception: Exception,
            user_api_key_dict: UserAPIKeyAuth,
            traceback_str: str | None = None,
        ) -> None:
            failures.append(original_exception)

    proxy = Proxy(scope_context_id_to_key=True)
    alice_task = await proxy.send(ALICE, "alice secret", contextId="ctx-a")
    monkeypatch.setattr(litellm, "callbacks", [FailureRecorder()])
    message = {
        "role": "user",
        "messageId": "m-1",
        "parts": [{"kind": "text", "text": "bob"}],
        "taskId": alice_task["id"],
    }

    [reply] = await proxy.call(BOB, "message/send", {"message": message})

    assert reply["error"]["code"] == -32001, reply
    assert [getattr(failure, "status_code", None) for failure in failures] == [404]


@pytest.mark.parametrize("context_key", ["contextId", "context_id"])
def test_a_task_belongs_to_the_caller_whose_prefix_its_context_carries(context_key: str):
    alice_context = scope_session_to_principal("ctx-a", ALICE.api_key)

    assert owns_task({"id": "t-1", context_key: alice_context}, ALICE.api_key)
    assert not owns_task({"id": "t-1", context_key: alice_context}, BOB.api_key)


def test_another_keys_context_id_comes_back_still_scoped():
    alice_scope = scope_context(
        {"scope_context_id_to_key": True}, ALICE, {"message": {"contextId": "ctx"}}, method="message/send"
    )
    assert isinstance(alice_scope, ContextScope)

    assert unscope_context_ids(alice_scope.params, BOB.api_key) == alice_scope.params
    assert unscope_context_ids(alice_scope.params, ALICE.api_key) == {"message": {"contextId": "ctx"}}


@pytest.mark.parametrize(
    "litellm_params",
    [
        {"scope_context_id_to_key": "true"},
        {"scope_context_id_to_key": True, "custom_llm_provider": "bedrock"},
        {},
    ],
)
def test_the_context_id_passes_through_when_the_proxy_does_not_scope_it(litellm_params: dict[str, object]):
    params = {"message": {"contextId": "ctx"}}

    scope = scope_context(litellm_params, UserAPIKeyAuth(api_key=None), params, method="message/send")

    assert scope == ContextScope(principal=None, params=params)
    assert not isinstance(scope, ContextScopeRefusal)
