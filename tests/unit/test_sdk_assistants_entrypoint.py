from __future__ import annotations

import json

import httpx
import openai
import pytest
import respx
from openai import AssistantEventHandler, AsyncAssistantEventHandler
from openai.types.beta.assistant import Assistant
from openai.types.beta.assistant_deleted import AssistantDeleted
from openai.types.beta.threads.run import Run

import litellm
from litellm.types.llms.openai import OpenAIMessage, Thread
from tests._support.sdk_blackbox import disable_aiohttp_transport

TEST_API_KEY = "test-assistants-key"


def _assistant_payload(*, assistant_id: str = "asst_sdk_1", name: str = "Helper") -> dict[str, object]:
    return {
        "id": assistant_id,
        "object": "assistant",
        "created_at": 1700000000,
        "name": name,
        "description": "SDK test assistant",
        "model": "gpt-4o-mini",
        "instructions": "Be concise",
        "tools": [],
        "metadata": {},
        "temperature": 0.2,
        "top_p": 1.0,
    }


def _thread_payload(*, thread_id: str = "thread_sdk_1") -> dict[str, object]:
    return {
        "id": thread_id,
        "object": "thread",
        "created_at": 1700000000,
        "metadata": {"source": "sdk"},
    }


def _message_payload(
    *,
    message_id: str = "msg_sdk_1",
    thread_id: str = "thread_sdk_1",
    text: str = "Hello assistant",
) -> dict[str, object]:
    return {
        "id": message_id,
        "object": "thread.message",
        "created_at": 1700000000,
        "thread_id": thread_id,
        "role": "user",
        "content": [{"type": "text", "text": {"value": text, "annotations": []}}],
        "assistant_id": None,
        "run_id": None,
        "attachments": [],
        "metadata": {},
    }


def _run_payload(
    *,
    run_id: str = "run_sdk_1",
    thread_id: str = "thread_sdk_1",
    assistant_id: str = "asst_sdk_1",
    status: str = "completed",
) -> dict[str, object]:
    return {
        "id": run_id,
        "object": "thread.run",
        "created_at": 1700000000,
        "thread_id": thread_id,
        "assistant_id": assistant_id,
        "status": status,
        "required_action": None,
        "last_error": None,
        "expires_at": 1700000600,
        "started_at": 1700000001,
        "cancelled_at": None,
        "failed_at": None,
        "completed_at": 1700000002,
        "model": "gpt-4o-mini",
        "instructions": "Be concise",
        "tools": [],
        "metadata": {},
        "incomplete_details": None,
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "parallel_tool_calls": True,
    }


def _assistant_sse_body() -> str:
    run_obj = _run_payload(status="in_progress")
    done_obj = _run_payload(status="completed")
    msg_created_obj = {
        "id": "msg_stream_1",
        "object": "thread.message",
        "created_at": 1700000001,
        "thread_id": "thread_sdk_1",
        "status": "in_progress",
        "role": "assistant",
        "content": [],
        "assistant_id": "asst_sdk_1",
        "run_id": "run_sdk_1",
        "attachments": [],
        "metadata": {},
    }
    delta_obj = {
        "id": "msg_stream_1",
        "object": "thread.message.delta",
        "delta": {
            "content": [{"index": 0, "type": "text", "text": {"value": "Streamed reply"}}],
        },
    }
    return (
        f"event: thread.run.created\ndata: {json.dumps(run_obj)}\n\n"
        f"event: thread.message.created\ndata: {json.dumps(msg_created_obj)}\n\n"
        f"event: thread.message.delta\ndata: {json.dumps(delta_obj)}\n\n"
        f"event: thread.run.completed\ndata: {json.dumps(done_obj)}\n\n"
        "event: done\ndata: [DONE]\n\n"
    )


def test_assistants_crud_sync_create_list_delete() -> None:
    list_payload = {
        "object": "list",
        "data": [_assistant_payload()],
        "first_id": "asst_sdk_1",
        "last_id": "asst_sdk_1",
        "has_more": False,
    }
    with respx.mock(assert_all_called=True) as mock:
        create_route = mock.post("https://api.openai.com/v1/assistants").mock(
            return_value=httpx.Response(200, json=_assistant_payload())
        )
        list_route = mock.get("https://api.openai.com/v1/assistants").mock(
            return_value=httpx.Response(200, json=list_payload)
        )
        del_route = mock.delete("https://api.openai.com/v1/assistants/asst_sdk_1").mock(
            return_value=httpx.Response(200, json={"id": "asst_sdk_1", "object": "assistant.deleted", "deleted": True})
        )

        created = litellm.create_assistants(
            custom_llm_provider="openai",
            model="gpt-4o-mini",
            name="Helper",
            instructions="Be concise",
            api_key=TEST_API_KEY,
        )
        listed = litellm.get_assistants(custom_llm_provider="openai", api_key=TEST_API_KEY)
        deleted = litellm.delete_assistant(
            custom_llm_provider="openai",
            assistant_id="asst_sdk_1",
            api_key=TEST_API_KEY,
        )

    assert isinstance(created, Assistant)
    assert created.id == "asst_sdk_1"
    assert json.loads(create_route.calls[0].request.content)["name"] == "Helper"
    assert len(listed.data) == 1
    assert listed.data[0].id == "asst_sdk_1"
    assert list_route.calls[0].request.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    assert isinstance(deleted, AssistantDeleted)
    assert deleted.deleted is True
    assert del_route.calls[0].request.method == "DELETE"


@pytest.mark.asyncio
async def test_assistants_crud_async_create_list_delete(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    list_payload = {
        "object": "list",
        "data": [_assistant_payload(assistant_id="asst_async_1")],
        "first_id": "asst_async_1",
        "last_id": "asst_async_1",
        "has_more": False,
    }

    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.openai.com/v1/assistants").mock(
            return_value=httpx.Response(200, json=_assistant_payload(assistant_id="asst_async_1"))
        )
        mock.get("https://api.openai.com/v1/assistants").mock(
            return_value=httpx.Response(200, json=list_payload)
        )
        mock.delete("https://api.openai.com/v1/assistants/asst_async_1").mock(
            return_value=httpx.Response(
                200, json={"id": "asst_async_1", "object": "assistant.deleted", "deleted": True}
            )
        )

        created = await litellm.acreate_assistants(
            custom_llm_provider="openai",
            model="gpt-4o-mini",
            name="AsyncHelper",
            api_key=TEST_API_KEY,
        )
        listed = await litellm.aget_assistants(custom_llm_provider="openai", api_key=TEST_API_KEY)
        deleted = await litellm.adelete_assistant(
            custom_llm_provider="openai",
            assistant_id="asst_async_1",
            api_key=TEST_API_KEY,
        )

    assert created.id == "asst_async_1"
    assert listed.data[0].id == "asst_async_1"
    assert deleted.deleted is True


def test_threads_and_messages_sync_create_get_add_list() -> None:
    messages_payload = {
        "object": "list",
        "data": [_message_payload()],
        "first_id": "msg_sdk_1",
        "last_id": "msg_sdk_1",
        "has_more": False,
    }
    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.openai.com/v1/threads").mock(
            return_value=httpx.Response(200, json=_thread_payload())
        )
        mock.get("https://api.openai.com/v1/threads/thread_sdk_1").mock(
            return_value=httpx.Response(200, json=_thread_payload())
        )
        add_route = mock.post("https://api.openai.com/v1/threads/thread_sdk_1/messages").mock(
            return_value=httpx.Response(200, json=_message_payload())
        )
        mock.get("https://api.openai.com/v1/threads/thread_sdk_1/messages").mock(
            return_value=httpx.Response(200, json=messages_payload)
        )

        thread = litellm.create_thread(
            custom_llm_provider="openai",
            metadata={"source": "sdk"},
            api_key=TEST_API_KEY,
        )
        fetched = litellm.get_thread(
            custom_llm_provider="openai",
            thread_id="thread_sdk_1",
            api_key=TEST_API_KEY,
        )
        added = litellm.add_message(
            custom_llm_provider="openai",
            thread_id="thread_sdk_1",
            role="user",
            content="Hello assistant",
            api_key=TEST_API_KEY,
        )
        listed = litellm.get_messages(
            custom_llm_provider="openai",
            thread_id="thread_sdk_1",
            api_key=TEST_API_KEY,
        )

    assert isinstance(thread, Thread)
    assert fetched.id == "thread_sdk_1"
    assert isinstance(added, OpenAIMessage)
    assert json.loads(add_route.calls[0].request.content)["content"] == "Hello assistant"
    assert len(listed.data) == 1
    assert listed.data[0].id == "msg_sdk_1"


@pytest.mark.asyncio
async def test_threads_and_messages_async_create_get_add_list(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    messages_payload = {
        "object": "list",
        "data": [_message_payload(message_id="msg_a1", thread_id="thread_a1")],
        "first_id": "msg_a1",
        "last_id": "msg_a1",
        "has_more": False,
    }

    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.openai.com/v1/threads").mock(
            return_value=httpx.Response(200, json=_thread_payload(thread_id="thread_a1"))
        )
        mock.get("https://api.openai.com/v1/threads/thread_a1").mock(
            return_value=httpx.Response(200, json=_thread_payload(thread_id="thread_a1"))
        )
        mock.post("https://api.openai.com/v1/threads/thread_a1/messages").mock(
            return_value=httpx.Response(200, json=_message_payload(message_id="msg_a1", thread_id="thread_a1"))
        )
        mock.get("https://api.openai.com/v1/threads/thread_a1/messages").mock(
            return_value=httpx.Response(200, json=messages_payload)
        )

        thread = await litellm.acreate_thread(custom_llm_provider="openai", api_key=TEST_API_KEY)
        fetched = await litellm.aget_thread(
            custom_llm_provider="openai",
            thread_id="thread_a1",
            api_key=TEST_API_KEY,
        )
        added = await litellm.a_add_message(
            custom_llm_provider="openai",
            thread_id="thread_a1",
            role="user",
            content="Hello async",
            api_key=TEST_API_KEY,
        )
        listed = await litellm.aget_messages(
            custom_llm_provider="openai",
            thread_id="thread_a1",
            api_key=TEST_API_KEY,
        )

    assert thread.id == "thread_a1"
    assert fetched.id == "thread_a1"
    assert added.id == "msg_a1"
    assert listed.data[0].id == "msg_a1"


def test_run_thread_sync_and_run_thread_stream() -> None:
    captured_text: list[str] = []

    class _SyncHandler(AssistantEventHandler):
        def on_text_delta(self, delta: object, snapshot: object) -> None:
            value = getattr(delta, "value", None)
            if isinstance(value, str):
                captured_text.append(value)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/threads/thread_sdk_1/runs").mock(
            side_effect=[
                httpx.Response(200, json=_run_payload(status="in_progress")),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    text=_assistant_sse_body(),
                ),
            ]
        )
        mock.get("https://api.openai.com/v1/threads/thread_sdk_1/runs/run_sdk_1").mock(
            return_value=httpx.Response(200, json=_run_payload(status="completed"))
        )

        run = litellm.run_thread(
            custom_llm_provider="openai",
            thread_id="thread_sdk_1",
            assistant_id="asst_sdk_1",
            instructions="Answer quickly",
            api_key=TEST_API_KEY,
        )

        with litellm.run_thread_stream(
            custom_llm_provider="openai",
            thread_id="thread_sdk_1",
            assistant_id="asst_sdk_1",
            event_handler=_SyncHandler(),
            api_key=TEST_API_KEY,
        ) as stream:
            stream.until_done()

    assert isinstance(run, Run)
    assert run.id == "run_sdk_1"
    assert json.loads(route.calls[0].request.content)["assistant_id"] == "asst_sdk_1"
    assert json.loads(route.calls[1].request.content)["stream"] is True
    assert captured_text == ["Streamed reply"]


@pytest.mark.asyncio
async def test_arun_thread_and_arun_thread_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    captured_text: list[str] = []

    class _AsyncHandler(AsyncAssistantEventHandler):
        async def on_text_delta(self, delta: object, snapshot: object) -> None:
            value = getattr(delta, "value", None)
            if isinstance(value, str):
                captured_text.append(value)

    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.openai.com/v1/threads/thread_sdk_1/runs").mock(
            side_effect=[
                httpx.Response(200, json=_run_payload(run_id="run_async_1", status="in_progress")),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    text=_assistant_sse_body(),
                ),
            ]
        )
        mock.get("https://api.openai.com/v1/threads/thread_sdk_1/runs/run_async_1").mock(
            return_value=httpx.Response(200, json=_run_payload(run_id="run_async_1", status="completed"))
        )

        run = await litellm.arun_thread(
            custom_llm_provider="openai",
            thread_id="thread_sdk_1",
            assistant_id="asst_sdk_1",
            api_key=TEST_API_KEY,
        )

        async with litellm.arun_thread_stream(
            custom_llm_provider="openai",
            thread_id="thread_sdk_1",
            assistant_id="asst_sdk_1",
            event_handler=_AsyncHandler(),
            api_key=TEST_API_KEY,
        ) as stream:
            await stream.until_done()

    assert isinstance(run, Run)
    assert run.id == "run_async_1"
    assert captured_text == ["Streamed reply"]


def test_assistants_azure_route_and_error_handling() -> None:
    with respx.mock(assert_all_called=True) as mock:
        az_route = mock.get(
            "https://test-asst.openai.azure.com/openai/threads/thread_az_1?api-version=2024-05-01-preview"
        ).mock(return_value=httpx.Response(200, json=_thread_payload(thread_id="thread_az_1")))
        mock.get("https://api.openai.com/v1/threads/thread_missing").mock(
            return_value=httpx.Response(
                404,
                json={"error": {"message": "No thread found", "type": "invalid_request_error"}},
            )
        )

        fetched = litellm.get_thread(
            custom_llm_provider="azure",
            thread_id="thread_az_1",
            api_key=TEST_API_KEY,
            api_base="https://test-asst.openai.azure.com",
            api_version="2024-05-01-preview",
        )

        with pytest.raises((litellm.NotFoundError, openai.NotFoundError)):
            litellm.get_thread(
                custom_llm_provider="openai",
                thread_id="thread_missing",
                api_key=TEST_API_KEY,
                max_retries=0,
            )

    assert fetched.id == "thread_az_1"
    assert az_route.calls[0].request.headers["api-key"] == TEST_API_KEY
