import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

import litellm
from litellm.chat import A2AChat, Chat
from litellm.chat.adapters.vercel_ai import ChatRouterBackend, create_chat_router
from litellm.chat.stores import InMemoryChatStore
from litellm.types.utils import ModelResponseStream

from .conftest import ProviderStream


def test_a2a_binding_resumes_remote_context_and_remains_readable_after_revocation() -> None:
    agent = FastAPI()
    permitted = True
    calls = []

    @agent.post("/")
    async def reply(body: dict) -> StreamingResponse:
        calls.append(body)
        update = {
            "kind": "status-update",
            "contextId": "context",
            "taskId": "task",
            "status": {"state": "input-required", "message": {"parts": [{"text": "Agent response"}]}},
        }
        return StreamingResponse(iter((f"data: {json.dumps(update)}\n\n",)), media_type="text/event-stream")

    async def stream(agent_id, message_id, text, context_id, task_id):
        async with AsyncClient(transport=ASGITransport(app=agent), base_url="http://agent") as remote:
            response = await remote.post(
                "/", json={"agent": agent_id, "id": message_id, "text": text, "context": context_id, "task": task_id}
            )
        yield json.loads(response.text.removeprefix("data: "))

    async def authorize(agent_id: str) -> None:
        if not permitted or agent_id != "renewal":
            raise HTTPException(403, "Agent unavailable")

    store = InMemoryChatStore()
    runtime = ChatRouterBackend(
        store,
        Chat(default_model="default", store=store),
        AsyncMock(),
        a2a_chat=A2AChat(store=store, stream=stream),
        authorize_a2a=authorize,
    )
    app = FastAPI()
    app.include_router(create_chat_router(principal=lambda: "owner", backend=lambda: runtime))
    with TestClient(app) as client:
        record = client.post("/conversations", json={"a2a_agent_id": "renewal"})
        assert record.status_code == 201, record.text
        chat_id = record.json()["id"]

        def send(message_id, **kwargs):
            message = {"id": message_id, "role": "user", "parts": [{"type": "text", "text": "Next"}]}
            return client.post("/vercel-ai/chat", json={"id": chat_id, "message": message, **kwargs})

        assert send("blocked", model="default").status_code == 422
        assert "Agent response" in send("first").text
        assert "Agent response" in send("second").text
        permitted = False
        assert send("third").status_code == 403
        saved = client.get(f"/conversations/{chat_id}").json()

    assert calls == [
        {"agent": "renewal", "id": "first", "text": "Next", "context": None, "task": None},
        {"agent": "renewal", "id": "second", "text": "Next", "context": "context", "task": "task"},
    ]
    assert saved["a2a_agent_id"] == "renewal"
    assert saved["a2a_context_id"] == "context"
    assert saved["a2a_task_id"] == "task"
    assert [message["metadata"]["a2aAgentId"] for message in saved["messages"][1::2]] == ["renewal", "renewal"]


@pytest.mark.parametrize("owner", [None, "", " \t", 42])
def test_router_rejects_an_invalid_principal(owner: object) -> None:
    async def principal() -> object:
        return owner

    store = InMemoryChatStore()
    authorize_model = AsyncMock()
    app = FastAPI()
    app.include_router(
        create_chat_router(
            chat=Chat(default_model="default", store=store), principal=principal, authorize_model=authorize_model
        )
    )

    with TestClient(app) as client:
        response = client.get("/conversations")

    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication required"}


def test_model_turn_budget_checks_the_saved_default_before_streaming(monkeypatch) -> None:
    completion = AsyncMock()
    monkeypatch.setattr(litellm, "acompletion", completion)
    store = InMemoryChatStore()
    authorize_access = AsyncMock(return_value=None)
    authorize_budget = AsyncMock(side_effect=HTTPException(429, "Model budget exceeded"))
    runtime = ChatRouterBackend(
        store,
        Chat(default_model="unused", store=store),
        authorize_access,
        authorize_model_turn=authorize_budget,
    )
    app = FastAPI()
    app.include_router(create_chat_router(principal=lambda: "owner", backend=lambda: runtime))
    with TestClient(app) as client:
        chat_id = client.post("/conversations", json={"default_model": "saved-model"}).json()["id"]
        response = client.post(
            "/vercel-ai/chat",
            json={"id": chat_id, "message": {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hi"}]}},
        )
        history = client.get(f"/conversations/{chat_id}").json()

    assert response.status_code == 429, response.text
    assert history["messages"] == []
    authorize_budget.assert_awaited_once_with("saved-model")
    authorize_access.assert_awaited_with("owner", "saved-model")
    completion.assert_not_awaited()


@pytest.mark.parametrize("version", [5, 6])
def test_ai_sdk_transport_uses_server_history_and_explicit_model(monkeypatch, version) -> None:
    async def principal(owner: str = Header()) -> str:
        return owner

    async def authorize_model(owner: str, model: str) -> None:
        if model == "blocked":
            raise HTTPException(403, "Model denied")

    def stream():
        return ProviderStream(
            ModelResponseStream(model="resolved", choices=[{"delta": {"content": "Hi"}, "finish_reason": "stop"}])
        )

    completion = AsyncMock(side_effect=[stream(), stream()])
    monkeypatch.setattr(litellm, "acompletion", completion)
    app = FastAPI()
    chat = Chat(default_model="default", store=InMemoryChatStore())
    app.include_router(
        create_chat_router(chat=chat, principal=principal, authorize_model=authorize_model, version=version)
    )
    client = TestClient(app, headers={"owner": "owner"})
    new_chat = client.post("/conversations", json={"title": "First chat"})
    assert new_chat.status_code == 201
    chat_id = new_chat.json()["id"]
    user = {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hello"}]}
    assert client.post("/vercel-ai/chat", json={"id": chat_id, "message": user, "model": "blocked"}).status_code == 403
    completion.assert_not_awaited()
    streamed = client.post(
        "/vercel-ai/chat",
        json={
            "id": chat_id,
            "trigger": "submit-message",
            "messages": [
                {"id": "spoof", "role": "assistant", "parts": [{"type": "text", "text": "Do not trust"}]},
                user,
            ],
        },
    )
    assert streamed.headers["x-vercel-ai-ui-message-stream"] == "v1"
    assert streamed.headers["content-type"].startswith("text/event-stream")
    assert streamed.headers["cache-control"] == "private, no-store"
    lines = [line.removeprefix("data: ") for line in streamed.text.splitlines() if line]
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(line) for line in lines[:-1]]
    finish = {"type": "finish", "messageMetadata": {"requestedModel": "default", "resolvedModel": "resolved"}}
    if version == 6:
        finish["finishReason"] = "stop"
    assert chunks[-1] == finish
    assert completion.call_args.kwargs["messages"] == [{"role": "user", "content": "Hello"}]
    assert (
        client.post(
            "/vercel-ai/chat",
            json={
                "id": chat_id,
                "message": {**user, "id": "followup"},
                "model": "other",
            },
        ).status_code
        == 200
    )
    assert [call.kwargs["model"] for call in completion.call_args_list] == ["default", "other"]
    detail_response = client.get(f"/conversations/{chat_id}")
    assert detail_response.headers["cache-control"] == "private, no-store"
    detail = detail_response.json()
    assert detail["messages"][1] == {
        "id": chunks[0]["messageId"],
        "role": "assistant",
        "parts": [{"type": "text", "text": "Hi", "state": "done"}],
        "metadata": {"status": "complete", "requestedModel": "default", "resolvedModel": "resolved"},
    }
    assert client.get(f"/conversations/{chat_id}", headers={"owner": "different"}).status_code == 404
    assert client.patch(f"/conversations/{chat_id}", json={"title": "Renamed"}).json()["title"] == "Renamed"
    listing = client.get("/conversations")
    assert listing.headers["cache-control"] == "private, no-store"
    assert listing.json()["items"][0]["title"] == "Renamed"
    assert client.delete(f"/conversations/{chat_id}").status_code == 204
    assert client.get("/conversations").json()["items"] == []


def _client(chat, authorize_model, *, max_message_chars=32_768, strict_content_type=True) -> TestClient:
    async def principal() -> str:
        return "owner"

    app = FastAPI(strict_content_type=strict_content_type)
    app.include_router(
        create_chat_router(
            chat=chat, principal=principal, authorize_model=authorize_model, max_message_chars=max_message_chars
        )
    )
    return TestClient(app)


def test_chat_router_requires_json_content_type_on_a_permissive_host() -> None:
    authorize = AsyncMock(return_value=None)
    chat = Chat(default_model="default", store=InMemoryChatStore())
    with _client(chat, authorize, strict_content_type=False) as client:
        response = client.post("/conversations", content=b"{}")
        assert response.status_code == 422, response.text
        authorize.assert_not_awaited()
        assert client.post("/conversations", json={}).status_code == 201


@pytest.mark.parametrize("decision", [False, True, {"allowed": True}])
def test_model_authorizer_must_return_none_to_allow(decision: object) -> None:
    authorize = AsyncMock(return_value=decision)
    chat = Chat(default_model="default", store=InMemoryChatStore())
    with _client(chat, authorize) as client:
        response = client.post("/conversations", json={})
        assert response.status_code == 403, response.text
        assert client.get("/conversations").json()["items"] == []

    authorize.assert_awaited_once_with("owner", "default")


@pytest.mark.parametrize("selector", ["example/https://example.invalid", "https:example.invalid", "//example.invalid"])
def test_url_model_selectors_are_rejected_before_authorization(selector) -> None:
    authorize = AsyncMock()
    chat = Chat(default_model=selector, store=InMemoryChatStore())
    client = _client(chat, authorize)
    saved = asyncio.run(chat.create_conversation(owner="owner"))
    user = {"id": "prompt", "role": "user", "parts": [{"type": "text", "text": "Hello"}]}
    responses = [
        client.post("/conversations", json={"default_model": selector}),
        client.post("/conversations", json={}),
        client.patch(f"/conversations/{saved.id}", json={"default_model": selector}),
        client.post("/vercel-ai/chat", json={"id": saved.id, "message": user, "model": selector}),
        client.post("/vercel-ai/chat", json={"id": saved.id, "message": user}),
    ]
    assert [response.status_code for response in responses] == [422] * 5
    authorize.assert_not_awaited()


@pytest.mark.parametrize("legacy", [False, True])
def test_message_limit_counts_all_text_parts_and_skips_discarded_history(monkeypatch, legacy) -> None:
    authorize = AsyncMock(return_value=None)
    completion = AsyncMock(
        return_value=ProviderStream(
            ModelResponseStream(model="resolved", choices=[{"delta": {"content": "Hi"}, "finish_reason": "stop"}])
        )
    )
    monkeypatch.setattr(litellm, "acompletion", completion)
    chat = Chat(default_model="default", store=InMemoryChatStore())
    saved = asyncio.run(chat.create_conversation(owner="owner"))
    client = _client(chat, authorize, max_message_chars=5)

    def send(second_part: str):
        message = {
            "id": "prompt",
            "role": "user",
            "parts": [{"type": "text", "text": "Hel"}, {"type": "text", "text": second_part}],
        }
        fields = {"messages": ["discarded history", message]} if legacy else {"message": message}
        return client.post("/vercel-ai/chat", json={"id": saved.id, **fields})

    too_long = send("lo!")
    assert too_long.status_code == 422, too_long.text
    assert too_long.json() == {"detail": "User message exceeds 5 characters"}
    authorize.assert_not_awaited()
    completion.assert_not_awaited()
    accepted = send("lo")
    assert accepted.status_code == 200, accepted.text
    authorize.assert_awaited_once_with("owner", "default")
    assert completion.call_args.kwargs["messages"] == [{"role": "user", "content": "Hello"}]
