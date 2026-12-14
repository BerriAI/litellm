"""Behavior pins for ``proxy_server.py`` threads routes.

Pins (PR2):
    - POST /v1/threads
    - POST /threads
    - GET /v1/threads/{thread_id}
    - GET /threads/{thread_id}
    - POST /v1/threads/{thread_id}/messages
    - POST /threads/{thread_id}/messages
    - GET /v1/threads/{thread_id}/messages
    - GET /threads/{thread_id}/messages
    - POST /v1/threads/{thread_id}/runs
    - POST /threads/{thread_id}/runs
"""

from __future__ import annotations

import asyncio
from contextlib import AbstractContextManager
from typing import Callable, Final, NoReturn
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.types import Message, Receive, Scope, Send

import litellm
from litellm.proxy import proxy_server

from .conftest import normalize  # type: ignore[import-not-found]

CREATE_THREAD = {"id": "thr_1", "object": "thread", "created_at": 0, "metadata": {}}
GET_THREAD = {
    "id": "thr_1",
    "object": "thread",
    "created_at": 0,
    "tool_resources": {},
}
ADD_MESSAGE = {
    "id": "msg_1",
    "object": "thread.message",
    "thread_id": "thr_1",
    "role": "user",
    "content": [],
}
GET_MESSAGES = {
    "object": "list",
    "data": [
        {
            "id": "msg_1",
            "object": "thread.message",
            "thread_id": "thr_1",
            "role": "user",
            "content": [],
        }
    ],
    "first_id": "msg_1",
    "last_id": "msg_1",
    "has_more": False,
}
RUN_THREAD = {
    "id": "run_1",
    "object": "thread.run",
    "thread_id": "thr_1",
    "assistant_id": "asst_1",
    "status": "queued",
}


@pytest.fixture
def patched_threads(monkeypatch):
    router = MagicMock()
    router.acreate_thread = AsyncMock(return_value=dict(CREATE_THREAD))
    router.aget_thread = AsyncMock(return_value=dict(GET_THREAD))
    router.a_add_message = AsyncMock(return_value=dict(ADD_MESSAGE))
    router.aget_messages = AsyncMock(return_value=dict(GET_MESSAGES))
    router.arun_thread = AsyncMock(return_value=dict(RUN_THREAD))
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        MagicMock(
            post_call_failure_hook=AsyncMock(), update_request_status=AsyncMock()
        ),
    )

    async def _add_data(data, **kwargs):
        return data

    monkeypatch.setattr(proxy_server, "add_litellm_data_to_request", _add_data)
    return router


@pytest.fixture
def no_router(monkeypatch):
    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        MagicMock(
            post_call_failure_hook=AsyncMock(), update_request_status=AsyncMock()
        ),
    )

    async def _add_data(data, **kwargs):
        return data

    monkeypatch.setattr(proxy_server, "add_litellm_data_to_request", _add_data)
    yield


# ---------------------------------------------------------------------------
# POST /v1/threads, POST /threads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/v1/threads", "/threads"])
def test_create_thread_happy(client, auth_as, patched_threads, path):
    """Pins ``POST /v1/threads`` and ``POST /threads``."""
    with auth_as():
        response = client.post(path, json={})
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "id": "<VOLATILE>",
        "object": "thread",
        "created_at": "<VOLATILE>",
        "metadata": {},
    }


@pytest.mark.parametrize("path", ["/v1/threads", "/threads"])
def test_create_thread_error(client, auth_as, no_router, path):
    """Pins ``POST /v1/threads`` / ``POST /threads`` (error: no llm_router)."""
    with auth_as():
        response = client.post(path, json={})
    assert response.status_code == 500
    assert len(response.content) > 0


# ---------------------------------------------------------------------------
# GET /v1/threads/{thread_id}, GET /threads/{thread_id}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/v1/threads/thr_1", "/threads/thr_1"])
def test_get_thread_happy(client, auth_as, patched_threads, path):
    """Pins ``GET /v1/threads/{thread_id}`` and ``GET /threads/{thread_id}``."""
    with auth_as():
        response = client.get(path)
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "id": "<VOLATILE>",
        "object": "thread",
        "created_at": "<VOLATILE>",
        "tool_resources": {},
    }


@pytest.mark.parametrize("path", ["/v1/threads/thr_1", "/threads/thr_1"])
def test_get_thread_error(client, auth_as, no_router, path):
    """Pins ``GET /v1/threads/{thread_id}`` / ``GET /threads/{thread_id}`` (error)."""
    with auth_as():
        response = client.get(path)
    assert response.status_code == 500
    assert len(response.content) > 0


# ---------------------------------------------------------------------------
# POST /v1/threads/{thread_id}/messages, POST /threads/{thread_id}/messages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    ["/v1/threads/thr_1/messages", "/threads/thr_1/messages"],
)
def test_add_message_happy(client, auth_as, patched_threads, path):
    """Pins ``POST /v1/threads/{thread_id}/messages`` and ``POST /threads/{thread_id}/messages``."""
    payload = {"role": "user", "content": "hi"}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "id": "<VOLATILE>",
        "object": "thread.message",
        "thread_id": "thr_1",
        "role": "user",
        "content": [],
    }


@pytest.mark.parametrize(
    "path",
    ["/v1/threads/thr_1/messages", "/threads/thr_1/messages"],
)
def test_add_message_error(client, auth_as, no_router, path):
    """Pins ``POST /v1/threads/{thread_id}/messages`` / ``POST /threads/{thread_id}/messages`` (error)."""
    with auth_as():
        response = client.post(path, json={"role": "user", "content": "hi"})
    assert response.status_code == 500
    assert len(response.content) > 0


# ---------------------------------------------------------------------------
# GET /v1/threads/{thread_id}/messages, GET /threads/{thread_id}/messages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    ["/v1/threads/thr_1/messages", "/threads/thr_1/messages"],
)
def test_get_messages_happy(client, auth_as, patched_threads, path):
    """Pins ``GET /v1/threads/{thread_id}/messages`` and ``GET /threads/{thread_id}/messages``."""
    with auth_as():
        response = client.get(path)
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "object": "list",
        "data": [
            {
                "id": "<VOLATILE>",
                "object": "thread.message",
                "thread_id": "thr_1",
                "role": "user",
                "content": [],
            }
        ],
        "first_id": "msg_1",
        "last_id": "msg_1",
        "has_more": False,
    }


@pytest.mark.parametrize(
    "path",
    ["/v1/threads/thr_1/messages", "/threads/thr_1/messages"],
)
def test_get_messages_error(client, auth_as, no_router, path):
    """Pins ``GET /v1/threads/{thread_id}/messages`` / ``GET /threads/{thread_id}/messages`` (error)."""
    with auth_as():
        response = client.get(path)
    assert response.status_code == 500
    assert len(response.content) > 0


# ---------------------------------------------------------------------------
# POST /v1/threads/{thread_id}/runs, POST /threads/{thread_id}/runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    ["/v1/threads/thr_1/runs", "/threads/thr_1/runs"],
)
def test_run_thread_happy(client, auth_as, patched_threads, path):
    """Pins ``POST /v1/threads/{thread_id}/runs`` and ``POST /threads/{thread_id}/runs``."""
    payload = {"assistant_id": "asst_1"}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "id": "<VOLATILE>",
        "object": "thread.run",
        "thread_id": "thr_1",
        "assistant_id": "asst_1",
        "status": "queued",
    }


@pytest.mark.parametrize(
    "path",
    ["/v1/threads/thr_1/runs", "/threads/thr_1/runs"],
)
def test_run_thread_error(client, auth_as, no_router, path):
    """Pins ``POST /v1/threads/{thread_id}/runs`` / ``POST /threads/{thread_id}/runs`` (error)."""
    with auth_as():
        response = client.post(path, json={"assistant_id": "asst_1"})
    assert response.status_code == 500
    assert len(response.content) > 0


@pytest.mark.parametrize(
    ("method", "path", "router_method", "payload"),
    [
        ("POST", "/v1/threads", "acreate_thread", {}),
        ("GET", "/v1/threads/thr_1", "aget_thread", None),
        ("POST", "/v1/threads/thr_1/messages", "a_add_message", {"role": "user", "content": "hi"}),
        ("GET", "/v1/threads/thr_1/messages", "aget_messages", None),
        ("POST", "/v1/threads/thr_1/runs", "arun_thread", {"assistant_id": "asst_1"}),
    ],
)
def test_threads_routes_keep_the_mapped_provider_status(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    patched_threads: MagicMock,
    method: str,
    path: str,
    router_method: str,
    payload: dict[str, str] | None,
) -> None:
    """A litellm NotFoundError carries status 404 and the SDK's ``code=None``; the route answers 404 with its message."""
    upstream_error: Final = litellm.NotFoundError(
        message="NotFoundError: OpenAIException - Error code: 404",
        model="gpt-5.4-mini",
        llm_provider="openai",
    )
    getattr(patched_threads, router_method).side_effect = upstream_error
    with auth_as():
        response: Final = client.request(method, path, json=payload)
    assert response.status_code == 404
    assert response.json()["error"] == {
        "message": upstream_error.message,
        "type": "invalid_request_error",
        "param": None,
        "code": "404",
    }


FAILING_THREADS_CALLS: Final = (
    ("POST", "/v1/threads", "acreate_thread", {}),
    ("GET", "/v1/threads/thr_1", "aget_thread", None),
    ("POST", "/v1/threads/thr_1/messages", "a_add_message", {"role": "user", "content": "hi"}),
    ("GET", "/v1/threads/thr_1/messages", "aget_messages", None),
    ("POST", "/v1/threads/thr_1/runs", "arun_thread", {"assistant_id": "asst_1"}),
    ("POST", "/v1/threads/thr_1/runs", "arun_thread", {"assistant_id": "asst_1", "stream": True}),
)


def _fail_threads_call(router: MagicMock, router_method: str, payload: dict[str, object] | None) -> None:
    not_found: Final = litellm.NotFoundError(
        message="NotFoundError: OpenAIException - Error code: 404", model="gpt-5.4-mini", llm_provider="openai"
    )
    if payload is None or payload.get("stream") is not True:
        getattr(router, router_method).side_effect = not_found
        return
    run_stream: Final = MagicMock()
    run_stream.__aenter__.side_effect = not_found
    router.arun_thread.return_value = run_stream


@pytest.mark.parametrize(("method", "path", "router_method", "payload"), FAILING_THREADS_CALLS)
def test_failed_threads_call_answers_and_logs_under_the_callers_call_id(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    patched_threads: MagicMock,
    failure_spend_rows: Callable[[], tuple[tuple[str, str], ...]],
    method: str,
    path: str,
    router_method: str,
    payload: dict[str, object] | None,
) -> None:
    _fail_threads_call(patched_threads, router_method, payload)
    with auth_as():
        response: Final = client.request(method, path, json=payload, headers={"x-litellm-call-id": "caller-call-id"})
    assert (response.status_code, response.headers["x-litellm-call-id"], failure_spend_rows()) == (
        404,
        "caller-call-id",
        (("caller-call-id", router_method),),
    )


@pytest.mark.parametrize(("method", "path", "router_method", "payload"), FAILING_THREADS_CALLS)
def test_failed_threads_calls_without_a_call_id_each_answer_and_log_under_their_own_id(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    patched_threads: MagicMock,
    failure_spend_rows: Callable[[], tuple[tuple[str, str], ...]],
    method: str,
    path: str,
    router_method: str,
    payload: dict[str, object] | None,
) -> None:
    _fail_threads_call(patched_threads, router_method, payload)
    with auth_as():
        answered_ids: Final = tuple(
            client.request(method, path, json=payload).headers["x-litellm-call-id"] for _ in range(2)
        )
    assert (failure_spend_rows(), len(set(answered_ids))) == (
        tuple((call_id, router_method) for call_id in answered_ids),
        2,
    )


def test_a_streamed_run_that_fails_after_its_keepalive_logs_under_the_callers_call_id(
    app: FastAPI,
    auth_as: Callable[..., AbstractContextManager[None]],
    patched_threads: MagicMock,
    failure_spend_rows: Callable[[], tuple[tuple[str, str], ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 0.01)
    pinged: Final = asyncio.Event()

    async def app_that_reports_its_first_ping(scope: Scope, receive: Receive, send: Send) -> None:
        async def send_then_report_a_ping(message: Message) -> None:
            await send(message)
            if message["type"] == "http.response.body" and message.get("body", b"").startswith(b": ping"):
                pinged.set()

        await app(scope, receive, send_then_report_a_ping)

    async def fail_once_a_ping_went_out(**_: object) -> NoReturn:
        await pinged.wait()
        raise litellm.NotFoundError(
            message="NotFoundError: OpenAIException - Error code: 404", model="gpt-5.4-mini", llm_provider="openai"
        )

    patched_threads.arun_thread.side_effect = fail_once_a_ping_went_out
    with auth_as():
        response: Final = TestClient(app_that_reports_its_first_ping).post(
            "/v1/threads/thr_1/runs",
            json={"assistant_id": "asst_1", "stream": True},
            headers={"x-litellm-call-id": "caller-call-id"},
        )
    assert (response.status_code, response.content.startswith(b": ping"), failure_spend_rows()) == (
        200,
        True,
        (("caller-call-id", "arun_thread"),),
    )
