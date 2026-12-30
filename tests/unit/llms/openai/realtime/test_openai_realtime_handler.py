import asyncio
import json
from collections.abc import Mapping
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from pydantic import TypeAdapter
from websockets.asyncio.server import ServerConnection, serve

import litellm
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.custom_httpx.http_handler import get_shared_realtime_ssl_context
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.realtime import RealtimeQueryParams
from litellm.types.utils import GenericGuardrailAPIInputs


@pytest.mark.parametrize("api_base", ["https://api.openai.com/v1", "https://api.openai.com"])
def test_openai_realtime_handler_url_construction(api_base):
    from litellm.llms.openai.realtime.handler import OpenAIRealtime

    handler = OpenAIRealtime()
    url = handler.construct_url(
        api_base=api_base,
        query_params={
            "model": "gpt-4o-realtime-preview-2024-10-01",
        },
    )
    # Model parameter should be included in the URL
    assert url.startswith("wss://api.openai.com/v1/realtime?")
    assert "model=gpt-4o-realtime-preview-2024-10-01" in url


def test_openai_realtime_handler_url_with_extra_params():
    from litellm.llms.openai.realtime.handler import OpenAIRealtime
    from litellm.types.realtime import RealtimeQueryParams

    handler = OpenAIRealtime()
    api_base = "https://api.openai.com/v1"
    query_params: RealtimeQueryParams = {
        "model": "gpt-4o-realtime-preview-2024-10-01",
        "intent": "chat",
    }
    url = handler.construct_url(api_base=api_base, query_params=query_params)
    # Both 'model' and other params should be included in the query string
    assert url.startswith("wss://api.openai.com/v1/realtime?")
    assert "model=gpt-4o-realtime-preview-2024-10-01" in url
    assert "intent=chat" in url


def test_openai_realtime_handler_model_parameter_inclusion():
    """
    Test that the model parameter is properly included in the WebSocket URL
    to prevent 'missing_model' errors from OpenAI.

    This test specifically verifies the fix for the issue where model parameter
    was being excluded from the query string, causing OpenAI to return
    invalid_request_error.missing_model errors.
    """
    from litellm.llms.openai.realtime.handler import OpenAIRealtime
    from litellm.types.realtime import RealtimeQueryParams

    handler = OpenAIRealtime()
    api_base = "https://api.openai.com/"

    # Test with just model parameter
    query_params_model_only: RealtimeQueryParams = {"model": "gpt-4o-mini-realtime-preview"}
    url = handler.construct_url(api_base=api_base, query_params=query_params_model_only)

    # Verify the URL structure
    assert url.startswith("wss://api.openai.com/v1/realtime?")
    assert "model=gpt-4o-mini-realtime-preview" in url

    # Test with model + additional parameters
    query_params_with_extras: RealtimeQueryParams = {
        "model": "gpt-4o-mini-realtime-preview",
        "intent": "chat",
    }
    url_with_extras = handler.construct_url(api_base=api_base, query_params=query_params_with_extras)

    # Verify both parameters are included
    assert url_with_extras.startswith("wss://api.openai.com/v1/realtime?")
    assert "model=gpt-4o-mini-realtime-preview" in url_with_extras
    assert "intent=chat" in url_with_extras

    # Verify the URL is properly formatted for OpenAI
    # Should match the pattern: wss://api.openai.com/v1/realtime?model=MODEL_NAME
    expected_pattern = "wss://api.openai.com/v1/realtime?model="
    assert expected_pattern in url
    assert expected_pattern in url_with_extras



import pytest


@pytest.mark.asyncio
async def test_async_realtime_success():
    from litellm.llms.openai.realtime.handler import OpenAIRealtime
    from litellm.types.realtime import RealtimeQueryParams

    handler = OpenAIRealtime()
    api_base = "https://api.openai.com/v1"
    api_key = "test-key"
    model = "gpt-4o-realtime-preview-2024-10-01"
    query_params: RealtimeQueryParams = {"model": model, "intent": "chat"}

    dummy_websocket = AsyncMock()
    dummy_logging_obj = MagicMock()
    mock_backend_ws = AsyncMock()

    class DummyAsyncContextManager:
        def __init__(self, value):
            self.value = value

        async def __aenter__(self):
            return self.value

        async def __aexit__(self, exc_type, exc, tb):
            return None

    shared_context = get_shared_realtime_ssl_context()
    with (
        patch(
            "websockets.connect", return_value=DummyAsyncContextManager(mock_backend_ws)
        ) as mock_ws_connect,
        patch(
            "litellm.llms.openai.realtime.handler.RealTimeStreaming"
        ) as mock_realtime_streaming,
    ):
        mock_streaming_instance = MagicMock()
        mock_realtime_streaming.return_value = mock_streaming_instance
        mock_streaming_instance.bidirectional_forward = AsyncMock()

        await handler.async_realtime(
            model=model,
            websocket=dummy_websocket,
            logging_obj=dummy_logging_obj,
            api_base=api_base,
            api_key=api_key,
            query_params=query_params,
        )

        mock_realtime_streaming.assert_called_once()
        mock_streaming_instance.bidirectional_forward.assert_awaited_once()


@pytest.mark.asyncio
async def test_async_realtime_url_contains_model():
    """
    Test that the async_realtime method properly constructs a URL with the model parameter
    when connecting to OpenAI, preventing 'missing_model' errors.
    """
    from litellm.llms.openai.realtime.handler import OpenAIRealtime
    from litellm.types.realtime import RealtimeQueryParams

    handler = OpenAIRealtime()
    api_base = "https://api.openai.com/"
    api_key = "test-key"
    model = "gpt-4o-mini-realtime-preview"
    query_params: RealtimeQueryParams = {"model": model}

    dummy_websocket = AsyncMock()
    dummy_logging_obj = MagicMock()
    mock_backend_ws = AsyncMock()

    class DummyAsyncContextManager:
        def __init__(self, value):
            self.value = value

        async def __aenter__(self):
            return self.value

        async def __aexit__(self, exc_type, exc, tb):
            return None

    shared_context = get_shared_realtime_ssl_context()
    with (
        patch(
            "websockets.connect", return_value=DummyAsyncContextManager(mock_backend_ws)
        ) as mock_ws_connect,
        patch(
            "litellm.llms.openai.realtime.handler.RealTimeStreaming"
        ) as mock_realtime_streaming,
    ):

        mock_streaming_instance = MagicMock()
        mock_realtime_streaming.return_value = mock_streaming_instance
        mock_streaming_instance.bidirectional_forward = AsyncMock()

        await handler.async_realtime(
            model=model,
            websocket=dummy_websocket,
            logging_obj=dummy_logging_obj,
            api_base=api_base,
            api_key=api_key,
            query_params=query_params,
        )

        # Verify websockets.connect was called with the correct URL
        mock_ws_connect.assert_called_once()
        called_url = mock_ws_connect.call_args[0][0]

        # Verify the URL contains the model parameter
        assert called_url.startswith("wss://api.openai.com/v1/realtime?")
        assert f"model={model}" in called_url

        # Verify proper headers were set (GA default: no OpenAI-Beta unless client sent it)
        called_kwargs = mock_ws_connect.call_args[1]
        assert "additional_headers" in called_kwargs
        additional_headers = called_kwargs["additional_headers"]
        assert additional_headers["Authorization"] == f"Bearer {api_key}"
        assert "OpenAI-Beta" not in additional_headers
        # Verify SSL is configured (should be an SSLContext or True, not None or False)
        assert called_kwargs["ssl"] is not None
        assert called_kwargs["ssl"] is not False

        mock_realtime_streaming.assert_called_once()
        mock_streaming_instance.bidirectional_forward.assert_awaited_once()


@pytest.mark.asyncio
async def test_async_realtime_forwards_openai_beta_header_when_client_sends_it():
    """Upstream WS gets OpenAI-Beta: realtime=v1 only when the client WebSocket included it."""
    from litellm.llms.openai.realtime.handler import OpenAIRealtime
    from litellm.types.realtime import RealtimeQueryParams

    handler = OpenAIRealtime()
    api_base = "https://api.openai.com/"
    api_key = "test-key"
    model = "gpt-4o-mini-realtime-preview"
    query_params: RealtimeQueryParams = {"model": model}

    dummy_websocket = MagicMock()
    dummy_websocket.scope = {
        "headers": [
            (b"openai-beta", b"realtime=v1"),
        ]
    }
    dummy_logging_obj = MagicMock()
    mock_backend_ws = AsyncMock()

    class DummyAsyncContextManager:
        def __init__(self, value):
            self.value = value

        async def __aenter__(self):
            return self.value

        async def __aexit__(self, exc_type, exc, tb):
            return None

    with (
        patch(
            "websockets.connect", return_value=DummyAsyncContextManager(mock_backend_ws)
        ) as mock_ws_connect,
        patch(
            "litellm.llms.openai.realtime.handler.RealTimeStreaming"
        ) as mock_realtime_streaming,
    ):
        mock_streaming_instance = MagicMock()
        mock_realtime_streaming.return_value = mock_streaming_instance
        mock_streaming_instance.bidirectional_forward = AsyncMock()

        await handler.async_realtime(
            model=model,
            websocket=dummy_websocket,
            logging_obj=dummy_logging_obj,
            api_base=api_base,
            api_key=api_key,
            query_params=query_params,
        )

        mock_ws_connect.assert_called_once()
        called_kwargs = mock_ws_connect.call_args[1]
        additional_headers = called_kwargs["additional_headers"]
        assert additional_headers["Authorization"] == f"Bearer {api_key}"
        assert additional_headers["OpenAI-Beta"] == "realtime=v1"


@pytest.mark.asyncio
async def test_async_realtime_uses_max_size_parameter():
    """
    Test that the async_realtime method uses the REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES
    constant for the max_size parameter to handle large base64 audio payloads.

    This verifies the fix for: https://github.com/BerriAI/litellm/issues/15747
    """
    from litellm.llms.openai.realtime.handler import OpenAIRealtime
    from litellm.types.realtime import RealtimeQueryParams

    handler = OpenAIRealtime()
    api_base = "https://api.openai.com/"
    api_key = "test-key"
    model = "gpt-4o-realtime-preview"
    query_params: RealtimeQueryParams = {"model": model}

    dummy_websocket = AsyncMock()
    dummy_logging_obj = MagicMock()
    mock_backend_ws = AsyncMock()

    class DummyAsyncContextManager:
        def __init__(self, value):
            self.value = value

        async def __aenter__(self):
            return self.value

        async def __aexit__(self, exc_type, exc, tb):
            return None

    shared_context = get_shared_realtime_ssl_context()
    with (
        patch(
            "websockets.connect", return_value=DummyAsyncContextManager(mock_backend_ws)
        ) as mock_ws_connect,
        patch(
            "litellm.llms.openai.realtime.handler.RealTimeStreaming"
        ) as mock_realtime_streaming,
    ):

        mock_streaming_instance = MagicMock()
        mock_realtime_streaming.return_value = mock_streaming_instance
        mock_streaming_instance.bidirectional_forward = AsyncMock()

        await handler.async_realtime(
            model=model,
            websocket=dummy_websocket,
            logging_obj=dummy_logging_obj,
            api_base=api_base,
            api_key=api_key,
            query_params=query_params,
        )

        # Verify websockets.connect was called with the max_size parameter
        mock_ws_connect.assert_called_once()
        called_kwargs = mock_ws_connect.call_args[1]

        # Verify max_size is set (default None for unlimited, matching OpenAI's SDK)
        assert "max_size" in called_kwargs
        assert called_kwargs["max_size"] is None
        # Verify SSL is configured (should be an SSLContext or True, not None or False)
        assert called_kwargs["ssl"] is not None
        assert called_kwargs["ssl"] is not False
        # Default should be None (unlimited) to match OpenAI's official agents SDK
        # https://github.com/openai/openai-agents-python/blob/cf1b933660e44fd37b4350c41febab8221801409/src/agents/realtime/openai_realtime.py#L235

        mock_realtime_streaming.assert_called_once()
        mock_streaming_instance.bidirectional_forward.assert_awaited_once()


@pytest.mark.asyncio
async def test_async_realtime_ws_url_has_no_ssl():
    """
    Test that when using http:// api_base (converted to ws://), the ssl argument
    is set to None. The websockets library doesn't accept ssl argument for ws:// URIs.

    This verifies the fix for: https://github.com/BerriAI/litellm/issues/19222
    """
    from litellm.llms.openai.realtime.handler import OpenAIRealtime
    from litellm.types.realtime import RealtimeQueryParams

    handler = OpenAIRealtime()
    api_base = "http://localhost:8113"  # Non-SSL local server
    api_key = "test-key"
    model = "test-model"
    query_params: RealtimeQueryParams = {"model": model}

    dummy_websocket = AsyncMock()
    dummy_logging_obj = MagicMock()
    mock_backend_ws = AsyncMock()

    class DummyAsyncContextManager:
        def __init__(self, value):
            self.value = value

        async def __aenter__(self):
            return self.value

        async def __aexit__(self, exc_type, exc, tb):
            return None

    with (
        patch(
            "websockets.connect", return_value=DummyAsyncContextManager(mock_backend_ws)
        ) as mock_ws_connect,
        patch(
            "litellm.llms.openai.realtime.handler.RealTimeStreaming"
        ) as mock_realtime_streaming,
    ):

        mock_streaming_instance = MagicMock()
        mock_realtime_streaming.return_value = mock_streaming_instance
        mock_streaming_instance.bidirectional_forward = AsyncMock()

        await handler.async_realtime(
            model=model,
            websocket=dummy_websocket,
            logging_obj=dummy_logging_obj,
            api_base=api_base,
            api_key=api_key,
            query_params=query_params,
        )

        # Verify websockets.connect was called
        mock_ws_connect.assert_called_once()
        called_url = mock_ws_connect.call_args[0][0]
        called_kwargs = mock_ws_connect.call_args[1]

        # Verify URL was converted from http:// to ws://
        assert called_url.startswith("ws://localhost:8113/v1/realtime?")
        assert f"model={model}" in called_url

        # Verify ssl is None for ws:// URLs (the fix for issue #19222)
        assert called_kwargs["ssl"] is None


@pytest.mark.asyncio
async def test_async_realtime_upstream_handshake_refusal_sends_error_event_then_policy_close():
    from typing import cast

    from websockets.datastructures import Headers
    from websockets.exceptions import InvalidStatus
    from websockets.http11 import Response

    from litellm.llms.openai.realtime.handler import OpenAIRealtime
    from litellm.types.realtime import RealtimeErrorEvent

    handler = OpenAIRealtime()
    model = "gpt-realtime"

    sent: list[str] = []
    closed: list[tuple[int, str | None]] = []

    class RecordingClientWebSocket:
        scope: dict[str, list[tuple[bytes, bytes]]] = {"headers": []}

        async def send_text(self, data: str) -> None:
            sent.append(data)

        async def close(self, code: int = 1000, reason: str | None = None) -> None:
            closed.append((code, reason))

    dummy_websocket = RecordingClientWebSocket()
    dummy_logging_obj = MagicMock()

    refused = InvalidStatus(Response(401, "Unauthorized", Headers()))

    with patch("websockets.connect", side_effect=refused):
        await handler.async_realtime(  # pyright: ignore[reportUnknownMemberType]  # handler's websocket param is Any
            model=model,
            websocket=dummy_websocket,
            logging_obj=dummy_logging_obj,
            api_base="https://api.openai.com/",
            api_key="bad-key",
            query_params={"model": model},
        )

    assert len(sent) == 1
    event = cast(RealtimeErrorEvent, json.loads(sent[0]))
    assert event["type"] == "error"
    assert event["error"]["type"] == "server_error"
    assert "401" in event["error"]["message"]
    assert closed and closed[0][0] == 1008


@pytest.mark.asyncio
async def test_realtime_query_params_use_normalized_model_name(monkeypatch):
    """
    Ensure query params overwrite model with normalized provider model name.
    """
    from litellm.realtime_api import main as realtime_main

    mock_async_realtime = AsyncMock()
    monkeypatch.setattr(
        realtime_main,
        "openai_realtime",
        MagicMock(async_realtime=mock_async_realtime),
    )

    def fake_get_llm_provider(model, api_base=None, api_key=None, custom_llm_provider=None):
        return ("gpt-4o-realtime-preview", "openai", None, None)

    monkeypatch.setattr(realtime_main, "get_llm_provider", fake_get_llm_provider)

    query_params: RealtimeQueryParams = {
        "model": "openai/gpt-4o-realtime-preview",
        "intent": "chat",
    }

    await realtime_main._arealtime(
        model="openai/gpt-4o-realtime-preview",
        websocket=MagicMock(),
        api_key="sk-test",
        query_params=query_params,
        litellm_logging_obj=MagicMock(),
    )

    called_kwargs = mock_async_realtime.call_args.kwargs
    assert called_kwargs["query_params"]["model"] == "gpt-4o-realtime-preview"
    assert called_kwargs["query_params"]["intent"] == "chat"


@pytest.mark.asyncio
async def test_realtime_query_params_preserve_missing_model(monkeypatch):
    """
    OpenAI-compatible transcription clients can connect with only
    ?intent=transcription and send the model in session.update. Do not add
    model= back into the upstream query params when the client omitted it.
    """
    from litellm.realtime_api import main as realtime_main

    mock_async_realtime = AsyncMock()
    monkeypatch.setattr(
        realtime_main,
        "openai_realtime",
        MagicMock(async_realtime=mock_async_realtime),
    )

    def fake_get_llm_provider(model, api_base=None, api_key=None, custom_llm_provider=None):
        return ("gpt-realtime-whisper", "openai", None, None)

    monkeypatch.setattr(realtime_main, "get_llm_provider", fake_get_llm_provider)

    query_params: RealtimeQueryParams = {"intent": "transcription"}

    await realtime_main._arealtime(
        model="gpt-realtime-whisper",
        websocket=MagicMock(),
        api_key="sk-test",
        query_params=query_params,
        litellm_logging_obj=MagicMock(),
    )

    called_kwargs = mock_async_realtime.call_args.kwargs
    assert called_kwargs["query_params"] == {"intent": "transcription"}


class _BackendConnection:
    def __init__(self, connection):
        self.connection = connection

    async def __aenter__(self):
        return self.connection

    async def __aexit__(self, exc_type, exc, tb):
        return None


def test_translation_url_uses_dedicated_path():
    from litellm.llms.openai.realtime.handler import OpenAIRealtime

    handler = OpenAIRealtime()
    url = handler._construct_url(
        api_base="https://api.openai.com/v1",
        query_params={"model": "gpt-realtime-translate"},
        realtime_mode="translation",
    )
    assert url == "wss://api.openai.com/v1/realtime/translations?model=gpt-realtime-translate"


@pytest.mark.asyncio
@pytest.mark.parametrize("beta_client", (False, True))
async def test_translation_websocket_uses_direct_transport(beta_client: bool) -> None:
    from litellm.llms.openai.realtime.handler import OpenAIRealtime

    backend: Final = AsyncMock()
    pending: Final = asyncio.Event()

    async def receive_backend() -> str:
        await pending.wait()
        return ""

    backend.recv.side_effect = receive_backend
    websocket: Final = MagicMock()
    websocket.scope = {"headers": [(b"openai-beta", b"realtime=v1")] if beta_client else []}
    websocket.receive_text = AsyncMock(
        side_effect=(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"type": "translation", "audio": {"output": {"language": "fr"}}},
                }
            ),
            RuntimeError("connection closed"),
        )
    )
    websocket.close = AsyncMock()
    logging_obj: Final = MagicMock(dispatch_success_handlers=AsyncMock(), dispatch_failure_handlers=AsyncMock())
    handler: Final = OpenAIRealtime()
    expected_url: Final = "wss://api.openai.com/v1/realtime/translations?model=gpt-realtime-translate"
    assert (
        handler._construct_url(
            api_base="https://api.openai.com/v1",
            query_params={"model": "gpt-realtime-translate"},
            realtime_mode="translation",
        )
        == expected_url
    )

    with patch("websockets.connect", return_value=_BackendConnection(backend)) as connect:
        await handler.async_realtime(
            model="gpt-realtime-translate",
            websocket=websocket,
            logging_obj=logging_obj,
            api_base="https://api.openai.com/v1",
            api_key="sk-test",
            query_params={"model": "gpt-realtime-translate"},
            realtime_mode="translation",
        )

    connect.assert_called_once()
    assert connect.call_args.args[0] == expected_url
    assert "OpenAI-Beta" not in connect.call_args.kwargs["additional_headers"]
    sent: Final = TypeAdapter(Mapping[str, object]).validate_json(backend.send.call_args_list[0].args[0])
    assert sent["session"] == {"audio": {"output": {"language": "fr"}}}


_EVENT: Final = TypeAdapter(Mapping[str, object])
_ADDRESS: Final = TypeAdapter(tuple[str, int])


class _SecretWordGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        if any("hunter2" in text for text in inputs.get("texts", [])):
            raise HTTPException(status_code=400, detail={"error": "hunter2 is not allowed"})
        return inputs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "backend_events", "client_errors"),
    [
        ("openai/gpt-realtime-2.1", ["conversation.item.create"], ["guardrail_violation"]),
        ("xai/grok-voice-3.0", ["session.update", "conversation.item.create"], []),
    ],
    ids=["openai fills them in", "xai drops them"],
)
async def test_a_guardrail_screens_stored_prompt_variables_only_where_the_provider_fills_them_in(
    monkeypatch: pytest.MonkeyPatch, model: str, backend_events: list[str], client_errors: list[str]
) -> None:
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [_SecretWordGuardrail(guardrail_name="secrets", event_hook=GuardrailEventHooks.pre_call, default_on=True)],
    )
    openai_received: Final[list[object]] = []  # mutable-ok: records each event the fake OpenAI server receives

    async def handle(connection: ServerConnection) -> None:
        await connection.send(json.dumps({"type": "session.created", "session": {"id": "sess_1"}}))
        async for message in connection:
            openai_received.append(json.loads(message))
            if openai_received[-1]["type"] == "conversation.item.create":
                return

    client_messages: Final = asyncio.Queue[str]()
    client_messages.put_nowait(
        json.dumps(
            {"type": "session.update", "session": {"prompt": {"id": "pmpt_1", "variables": {"code": "hunter2"}}}}
        )
    )
    client_messages.put_nowait(
        json.dumps(
            {
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]},
            }
        )
    )
    client_received: Final[list[str]] = []  # mutable-ok: records what the proxy relays to the client
    client: Final = MagicMock(
        scope={"headers": []},
        receive_text=client_messages.get,
        send_text=AsyncMock(side_effect=client_received.append),
        close=AsyncMock(),
    )
    async with serve(handle, "127.0.0.1", 0) as server:
        _, port = _ADDRESS.validate_python(next(iter(server.sockets)).getsockname())
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "realtime",
                    "litellm_params": {
                        "model": model,
                        "api_base": f"http://127.0.0.1:{port}/v1",
                        "api_key": "<OPENAI_KEY>",
                    },
                }
            ]
        )
        await asyncio.wait_for(router._arealtime(model="realtime", websocket=client), timeout=10)

    assert [event["type"] for event in openai_received] == backend_events
    assert [
        event["error"]["type"] for event in map(_EVENT.validate_json, client_received) if event["type"] == "error"
    ] == client_errors
