"""Behavior pins for ``proxy_server.py`` audio routes.

Pins (PR2):
    - POST /v1/audio/speech
    - POST /audio/speech
    - POST /v1/audio/transcriptions
    - POST /audio/transcriptions
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import io
import json
import math
import re
import wave
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AbstractContextManager
from functools import partial
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import anyio.lowlevel
import httpx
import meteorjson
import pytest
import respx
from fastapi import HTTPException, Request, Response
from fastapi.testclient import TestClient
from openai import AsyncOpenAI
from starlette.background import BackgroundTask
from starlette.datastructures import FormData, UploadFile
from starlette.responses import StreamingResponse
from starlette.types import Message

import litellm
from litellm import Router
from litellm.caching.caching import Cache
from litellm.caching.dual_cache import DualCache
from litellm.constants import AUDIO_SPEECH_CHUNK_SIZE
from litellm.exceptions import ServiceUnavailableError
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.on_end_byte_stream import OnEndAsyncByteStream, StreamEnd, StreamFailed
from litellm.proxy import proxy_server
from litellm.proxy._types import ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.common_utils.http_parsing_utils import get_form_data
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
from litellm.proxy.route_llm_request import route_request
from litellm.proxy.utils import ProxyLogging, _failure_fields_to_lift
from litellm.types.guardrails import GuardrailEventHooks, GuardrailStreamScope
from litellm.types.llms.openai import HttpxBinaryResponseContent
from litellm.types.proxy.policy_engine.pipeline_types import GuardrailPipeline, PipelineStep
from litellm.types.router import RouterErrors
from litellm.types.utils import TranscriptionResponse

_TAG_ROUTING_DENIAL = f"{RouterErrors.no_deployments_with_tag_routing.value}. Passed model=tts-1 and tags=['x']"


@pytest.fixture
def patched_speech(monkeypatch, request):
    upstream_content_type = getattr(request, "param", "audio/mpeg")
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        MagicMock(
            pre_call_hook=AsyncMock(side_effect=lambda **kw: kw["data"]),
            post_call_failure_hook=AsyncMock(),
            post_call_response_headers_hook=AsyncMock(return_value={}),
            update_request_status=AsyncMock(),
            arelease_max_parallel_requests=AsyncMock(),
        ),
    )

    async def _add_data(data, **kwargs):
        return data

    monkeypatch.setattr(proxy_server, "add_litellm_data_to_request", _add_data)

    async def _llm_call():
        return HttpxBinaryResponseContent(
            httpx.Response(
                status_code=200,
                headers={} if upstream_content_type is None else {"content-type": upstream_content_type},
                content=b"\x00\x01\x02",
            )
        )

    async def _fake_route_request(*args, **kwargs):
        return _llm_call()

    monkeypatch.setattr(proxy_server, "route_request", _fake_route_request)
    yield


@pytest.fixture
def patched_speech_error(monkeypatch):
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        MagicMock(
            pre_call_hook=AsyncMock(side_effect=lambda **kw: kw["data"]),
            post_call_failure_hook=AsyncMock(),
            post_call_response_headers_hook=AsyncMock(return_value={}),
            update_request_status=AsyncMock(),
        ),
    )

    async def _add_data(data, **kwargs):
        return data

    monkeypatch.setattr(proxy_server, "add_litellm_data_to_request", _add_data)

    async def _raise(*args, **kwargs):
        raise ValueError("speech boom")

    monkeypatch.setattr(proxy_server, "route_request", _raise)
    yield


@pytest.fixture
def patched_speech_provider_rejection(monkeypatch, patched_speech_error):
    import litellm

    async def _raise(*args, **kwargs):
        raise litellm.BadRequestError(
            message=(
                "Gemini TTS only produces raw PCM16 audio, so response_format='mp3' is not supported."
                " Supported response formats: pcm, wav."
            ),
            model="gemini-3.1-flash-tts-preview",
            llm_provider="gemini",
        )

    monkeypatch.setattr(proxy_server, "route_request", _raise)
    yield


@pytest.fixture
def patched_transcription(monkeypatch):
    router = MagicMock()
    router.model_names = ["whisper-1"]
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        MagicMock(
            pre_call_hook=AsyncMock(side_effect=lambda **kw: kw["data"]),
            post_call_failure_hook=AsyncMock(),
            post_call_response_headers_hook=AsyncMock(return_value={}),
            update_request_status=AsyncMock(),
        ),
    )

    async def _add_data(data, **kwargs):
        return data

    monkeypatch.setattr(proxy_server, "add_litellm_data_to_request", _add_data)
    monkeypatch.setattr(proxy_server, "check_file_size_under_limit", lambda **kwargs: True)

    async def _form_data(request):
        from starlette.datastructures import FormData, UploadFile

        upload = UploadFile(
            filename="audio.mp3",
            file=io.BytesIO(b"\x00\x01\x02"),
        )
        return FormData([("file", upload), ("model", "whisper-1")])

    monkeypatch.setattr(proxy_server, "get_form_data", _form_data)

    async def _llm_call():
        return {"text": "hello world"}

    async def _fake_route_request(*args, **kwargs):
        return _llm_call()

    monkeypatch.setattr(proxy_server, "route_request", _fake_route_request)
    yield


@pytest.fixture
def patched_transcription_error(monkeypatch, patched_transcription):
    async def _raise(*args, **kwargs):
        raise ValueError("transcription boom")

    monkeypatch.setattr(proxy_server, "route_request", _raise)
    yield


@pytest.fixture
def patched_transcription_stream(monkeypatch, patched_transcription):
    class _FakeEvent:
        def model_dump_json(self, exclude_unset: bool = False) -> str:
            return '{"type":"transcript.text.done","text":"hello world"}'

    class _FakeAsyncStream:
        def __init__(self):
            self.closed = False

        def __aiter__(self):
            async def _events():
                yield _FakeEvent()

            return _events()

        async def aclose(self):
            self.closed = True

    async def _form_data(request):
        from starlette.datastructures import FormData, UploadFile

        upload = UploadFile(
            filename="audio.mp3",
            file=io.BytesIO(b"\x00\x01\x02"),
        )
        return FormData([("file", upload), ("model", "gpt-transcribe"), ("stream", "true")])

    stream = _FakeAsyncStream()

    async def _llm_call():
        return stream

    async def _fake_route_request(*args, **kwargs):
        return _llm_call()

    monkeypatch.setattr(proxy_server, "get_form_data", _form_data)
    monkeypatch.setattr(proxy_server, "route_request", _fake_route_request)
    yield stream


@pytest.mark.parametrize("path", ["/v1/audio/speech", "/audio/speech"])
def test_audio_speech_happy_path(client, auth_as, patched_speech, path):
    """Pins ``POST /v1/audio/speech`` and ``POST /audio/speech`` (happy)."""
    payload = {"model": "tts-1", "input": "Hi", "voice": "alloy"}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 200
    response_summary = {
        "status_code": response.status_code,
        "content_type": response.headers.get("content-type", ""),
        "body_bytes": response.content,
    }
    assert response_summary == {
        "status_code": 200,
        "content_type": "audio/mpeg",
        "body_bytes": b"\x00\x01\x02",
    }


@pytest.mark.parametrize(
    ("response_cost", "expected_header"), [(0.0, "0.0"), (0.25, "0.25"), (None, None), (math.nan, None)]
)
@pytest.mark.usefixtures("patched_speech")
def test_audio_speech_reports_a_free_clip_as_zero_cost(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    response_cost: float | None,
    expected_header: str | None,
) -> None:
    async def _priced_speech(*args: object, **kwargs: object) -> HttpxBinaryResponseContent:
        clip: Final = HttpxBinaryResponseContent(httpx.Response(status_code=200, content=b"\x00\x01\x02"))
        clip._hidden_params = {"response_cost": response_cost}
        return clip

    async def _route_request(*args: object, **kwargs: object) -> Awaitable[HttpxBinaryResponseContent]:
        return _priced_speech()

    monkeypatch.setattr(proxy_server, "route_request", _route_request)

    with auth_as():
        response: Final = client.post("/v1/audio/speech", json={"model": "tts-1", "input": "Hi", "voice": "alloy"})

    assert response.status_code == 200, response.text
    assert response.headers.get("x-litellm-response-cost") == expected_header


@pytest.mark.parametrize(
    ("patched_speech", "response_format", "expected_content_type"),
    [
        ("audio/wav", "wav", "audio/wav"),
        ("audio/flac", "flac", "audio/flac"),
        ("audio/pcm", "pcm", "audio/pcm"),
        ("audio/wav", "mp3", "audio/wav"),
        ("application/json", "flac", "audio/flac"),
        (None, "wav", "audio/wav"),
        (None, None, "audio/mpeg"),
    ],
    indirect=["patched_speech"],
)
def test_audio_speech_content_type_matches_audio_format(
    client, auth_as, patched_speech, response_format, expected_content_type
):
    """Regression for LIT-6482: /v1/audio/speech mislabeled wav/flac/pcm as audio/mpeg."""
    payload = {
        "model": "tts-1",
        "input": "Hi",
        "voice": "alloy",
        **({} if response_format is None else {"response_format": response_format}),
    }
    with auth_as():
        response = client.post("/v1/audio/speech", json=payload)
    assert response.status_code == 200
    assert response.headers.get("content-type", "").split(";")[0] == expected_content_type


@pytest.mark.parametrize("path", ["/v1/audio/speech", "/audio/speech"])
def test_audio_speech_error(client, auth_as, patched_speech_error, path):
    """Pins ``POST /v1/audio/speech`` and ``POST /audio/speech`` (error)."""
    payload = {"model": "tts-1", "input": "Hi", "voice": "alloy"}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 500
    error = response.json()["error"]
    assert (error["type"], error["param"]) == ("internal_server_error", None)


def test_audio_speech_bad_request_maps_to_400(client, auth_as, patched_speech_provider_rejection):
    """Regression for LIT-6501: a BadRequestError from the speech path surfaced as a generic 500."""
    payload = {"model": "gemini-tts", "input": "Hi", "voice": "Kore", "response_format": "mp3"}
    with auth_as():
        response = client.post("/v1/audio/speech", json=payload)
    assert response.status_code == 400
    error = response.json()["error"]
    assert "response_format='mp3'" in error["message"]
    assert "pcm" in error["message"]
    assert "wav" in error["message"]


@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/audio/transcriptions"])
def test_audio_transcription_happy_path(client, auth_as, patched_transcription, path):
    """Pins ``POST /v1/audio/transcriptions`` / ``POST /audio/transcriptions`` (happy)."""
    files = {"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")}
    data = {"model": "whisper-1"}
    with auth_as():
        response = client.post(path, files=files, data=data)
    assert response.status_code == 200
    body = response.json()
    assert body == {"text": "hello world"}
    response_summary = {
        "status_code": response.status_code,
        "text_field": body["text"],
        "media_type_hint": response.headers.get("content-type", "").split(";")[0],
    }
    assert response_summary == {
        "status_code": 200,
        "text_field": "hello world",
        "media_type_hint": "application/json",
    }


def _transcription_form_with(monkeypatch: pytest.MonkeyPatch, fields: Mapping[str, str]) -> None:
    async def _form_data(request: Request) -> FormData:
        upload: Final = UploadFile(filename="audio.mp3", file=io.BytesIO(b"\x00\x01\x02"))
        return FormData([("file", upload), ("model", "whisper-1"), *fields.items()])

    monkeypatch.setattr(proxy_server, "get_form_data", _form_data)


@pytest.mark.parametrize("field", ["fallbacks", "context_window_fallbacks", "content_policy_fallbacks"])
@pytest.mark.parametrize(
    ("raw", "expected"),
    [('[{"whisper-1": ["backup"]}]', [{"whisper-1": ["backup"]}]), ("backup", "backup")],
)
def test_audio_transcription_routes_json_array_form_fallbacks_as_a_list(
    client, auth_as, patched_transcription, monkeypatch, field, raw, expected
):
    routed: Final[list[Mapping[str, object]]] = []

    async def _llm_call() -> Mapping[str, str]:
        return {"text": "hello world"}

    async def _capture_route_request(*, data: Mapping[str, object], **_: object) -> Awaitable[Mapping[str, str]]:
        routed.append(data)
        return _llm_call()

    monkeypatch.setattr(proxy_server, "route_request", _capture_route_request)
    _transcription_form_with(monkeypatch, {field: raw})
    with auth_as():
        response = client.post("/v1/audio/transcriptions", files={"file": ("audio.mp3", b"\x00", "audio/mpeg")})
    assert response.status_code == 200, response.text
    assert [data[field] for data in routed] == [expected]


@pytest.mark.parametrize(
    ("field", "raw", "expected"),
    [("num_retries", "1", 1), ("max_retries", "2", 2), ("cooldown_time", "0", 0.0)],
)
def test_audio_transcription_routes_numeric_form_routing_fields_as_numbers(
    client, auth_as, patched_transcription, monkeypatch, field, raw, expected
):
    routed: Final[list[Mapping[str, object]]] = []

    async def _llm_call() -> Mapping[str, str]:
        return {"text": "hello world"}

    async def _capture_route_request(*, data: Mapping[str, object], **_: object) -> Awaitable[Mapping[str, str]]:
        routed.append(data)
        return _llm_call()

    monkeypatch.setattr(proxy_server, "route_request", _capture_route_request)
    _transcription_form_with(monkeypatch, {field: raw})
    with auth_as():
        response = client.post("/v1/audio/transcriptions", files={"file": ("audio.mp3", b"\x00", "audio/mpeg")})
    assert response.status_code == 200, response.text
    assert [(type(data[field]), data[field]) for data in routed] == [(type(expected), expected)]


@pytest.mark.parametrize("field", ["num_retries", "max_retries", "cooldown_time"])
def test_audio_transcription_rejects_a_non_numeric_form_routing_field_as_a_bad_request(
    client, auth_as, patched_transcription, monkeypatch, field
):
    _transcription_form_with(monkeypatch, {field: "soon"})
    with auth_as():
        response = client.post("/v1/audio/transcriptions", files={"file": ("audio.mp3", b"\x00", "audio/mpeg")})
    assert response.status_code == 400, response.text
    error: Final = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == field


@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/audio/transcriptions"])
def test_audio_transcription_over_the_file_size_cap_is_rejected_as_a_bad_request(
    client, auth_as, patched_transcription, monkeypatch, path
):
    from litellm.proxy.common_utils.http_parsing_utils import check_file_size_under_limit

    capped_router = Router(
        model_list=[
            {"model_name": "whisper-1", "litellm_params": {"model": "openai/whisper-1", "max_file_size_mb": 0.000001}}
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", capped_router)
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(proxy_server, "check_file_size_under_limit", check_file_size_under_limit)
    files = {"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")}
    with auth_as():
        response = client.post(path, files=files, data={"model": "whisper-1"})
    assert response.status_code == 400
    error = response.json()["error"]
    assert "File size is too large" in error["message"]
    assert error["param"] == "file"


def test_audio_speech_answers_only_its_own_call_id_when_the_raised_error_carries_one(
    client, auth_as, patched_speech_error, monkeypatch
):
    async def _busy(*args, **kwargs):
        raise HTTPException(
            status_code=429, detail="busy", headers={"Retry-After": "3", "X-Litellm-Call-Id": "raised-call-id"}
        )

    monkeypatch.setattr(proxy_server, "route_request", _busy)
    with auth_as():
        response = client.post(
            "/v1/audio/speech",
            json={"model": "tts-1", "input": "Hi", "voice": "alloy"},
            headers={"x-litellm-call-id": "speech-call-1"},
        )
    assert response.status_code == 429, response.text
    assert response.headers.get_list("x-litellm-call-id") == ["speech-call-1"]
    assert response.headers.get("retry-after") == "3"


def test_audio_speech_tag_routing_denial_is_typed_as_a_proxy_auth_error(
    client, auth_as, patched_speech_error, monkeypatch
):
    async def _deny(*args, **kwargs):
        raise ValueError(_TAG_ROUTING_DENIAL)

    monkeypatch.setattr(proxy_server, "route_request", _deny)
    with auth_as():
        response = client.post("/v1/audio/speech", json={"model": "tts-1", "input": "Hi", "voice": "alloy"})
    assert response.status_code == 401
    error = response.json()["error"]
    assert (error["type"], error["param"]) == ("auth_error", None)


@pytest.mark.parametrize(
    ("failure", "expected_status", "expected_type"),
    [
        pytest.param(ValueError(_TAG_ROUTING_DENIAL), 401, "auth_error", id="tag_routing_denial"),
        pytest.param(
            HTTPException(status_code=403, detail="Blocked by the content policy"),
            403,
            "permission_error",
            id="hook_policy_block",
        ),
    ],
)
def test_audio_transcription_failure_is_typed_by_who_rejected_it(
    client, auth_as, patched_transcription, monkeypatch, failure, expected_status, expected_type
):
    async def _deny(*args, **kwargs):
        raise failure

    monkeypatch.setattr(proxy_server, "route_request", _deny)
    files = {"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")}
    with auth_as():
        response = client.post("/v1/audio/transcriptions", files=files, data={"model": "whisper-1"})
    assert response.status_code == expected_status
    error = response.json()["error"]
    assert (error["type"], error["param"]) == (expected_type, None)


@pytest.mark.parametrize(
    "rejection",
    [
        pytest.param(
            ProxyException(
                message="Invalid type for 'metadata': expected an object, but got an integer instead.",
                type=ProxyErrorTypes.bad_request_error,
                param="metadata",
                code=400,
            ),
            id="bad_metadata",
        ),
        pytest.param(
            ProxyException(
                message="tag budgets are unavailable", type=ProxyErrorTypes.no_db_connection, param=None, code=503
            ),
            id="tag_budget_store_down",
        ),
    ],
)
def test_audio_transcription_keeps_the_status_of_a_proxy_rejection(
    client, auth_as, patched_transcription, monkeypatch, rejection
):
    async def _reject(data, **kwargs):
        raise rejection

    monkeypatch.setattr(proxy_server, "add_litellm_data_to_request", _reject)
    files = {"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")}
    with auth_as():
        response = client.post("/v1/audio/transcriptions", files=files, data={"model": "whisper-1"})
    assert response.status_code == int(rejection.code)
    assert response.json()["error"] == rejection.to_dict()


def test_audio_transcription_keeps_the_retry_after_of_a_proxy_rejection(
    client, auth_as, patched_transcription, monkeypatch
):
    async def _reject(data, **kwargs):
        raise ProxyException(
            message="capacity_limit",
            type="throttling_error",
            param=None,
            code=429,
            headers={"Retry-After": "17", "X-Test-Reason": "capacity_limit", "Authorization": "<CALLBACK_CREDENTIAL>"},
        )

    monkeypatch.setattr(proxy_server, "add_litellm_data_to_request", _reject)
    files = {"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")}
    with auth_as():
        response = client.post("/v1/audio/transcriptions", files=files, data={"model": "whisper-1"})
    assert response.status_code == 429, response.text
    relayed = {name: response.headers.get(name) for name in ("retry-after", "x-test-reason", "authorization")}
    assert relayed == {"retry-after": "17", "x-test-reason": "capacity_limit", "authorization": None}, response.headers


class _RejectsBeforeTheCall(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> None:
        rejection: Final = ServiceUnavailableError(message="budget reached", llm_provider="", model="")
        rejection.headers = {"Retry-After": "17", "X-Check": "kept", "Set-Cookie": "session=1", "Content-Length": "1"}
        raise rejection


def test_audio_speech_keeps_the_safe_headers_of_a_litellm_error_a_callback_raised(
    client: TestClient, auth_as: Callable[..., AbstractContextManager[None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=MagicMock()))
    monkeypatch.setattr(litellm, "callbacks", [_RejectsBeforeTheCall()])
    with auth_as():
        response: Final = client.post("/v1/audio/speech", json={"model": "tts-1", "input": "hi", "voice": "alloy"})
    assert response.status_code == 503, response.text
    relayed: Final = {name: response.headers.get(name) for name in ("retry-after", "x-check", "set-cookie")}
    assert relayed == {"retry-after": "17", "x-check": "kept", "set-cookie": None}, response.headers


def test_audio_transcription_keeps_the_safe_headers_of_a_litellm_error_a_callback_raised(
    client: TestClient, auth_as: Callable[..., AbstractContextManager[None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    router: Final = MagicMock()
    router.model_names = ["whisper-1"]
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=MagicMock()))
    monkeypatch.setattr(litellm, "callbacks", [_RejectsBeforeTheCall()])
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")},
            data={"model": "whisper-1"},
        )
    assert response.status_code == 503, response.text
    relayed: Final = {name: response.headers.get(name) for name in ("retry-after", "x-check", "set-cookie")}
    assert relayed == {"retry-after": "17", "x-check": "kept", "set-cookie": None}, response.headers
    assert response.headers["content-length"] == str(len(response.content))


@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/audio/transcriptions"])
def test_audio_transcription_error(client, auth_as, patched_transcription_error, path):
    """Pins ``POST /v1/audio/transcriptions`` / ``POST /audio/transcriptions`` (error)."""
    files = {"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")}
    data = {"model": "whisper-1"}
    with auth_as():
        response = client.post(path, files=files, data=data)
    assert response.status_code == 500
    assert len(response.content) > 0


_PROVIDER_API_BASE: Final = "https://transcription-provider.example/v1"
_SUBTITLES: Final = "1\n00:00:00,000 --> 00:00:02,000\nGrüße, 世界\n\n"


@pytest.fixture
def patched_transcription_formats(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, patched_transcription: None
) -> None:
    monkeypatch.setattr(proxy_server, "get_form_data", get_form_data)
    proxy_server.proxy_logging_obj.post_call_response_headers_hook = AsyncMock(
        return_value={"x-callback-trace": "callback-value"}
    )

    def _provider_reply(request: httpx.Request) -> httpx.Response:
        bodies: Final = {"text": "hello world\n", "srt": _SUBTITLES, "vtt": f"WEBVTT\n\n{_SUBTITLES}"}
        requested: Final = next(
            (name for name in bodies if f'name="response_format"\r\n\r\n{name}\r\n'.encode() in request.content), None
        )
        if requested is None:
            return httpx.Response(200, json={"text": "hello world"})
        return httpx.Response(200, text=bodies[requested], headers={"content-type": "text/plain; charset=utf-8"})

    respx_mock.post(url__startswith=_PROVIDER_API_BASE).mock(side_effect=_provider_reply)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "whisper-1",
                    "litellm_params": {
                        "model": "openai/whisper-1",
                        "api_base": _PROVIDER_API_BASE,
                        "api_key": "provider-key",
                        "max_retries": 0,
                    },
                    "model_info": {"id": "transcription-model-id"},
                }
            ],
            num_retries=0,
        ),
    )
    monkeypatch.setattr(proxy_server, "route_request", route_request)


@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/audio/transcriptions"], ids=["v1", "alias"])
@pytest.mark.parametrize(
    ("response_format", "expected_body"),
    [("text", "hello world\n"), ("srt", _SUBTITLES), ("vtt", f"WEBVTT\n\n{_SUBTITLES}")],
)
def test_audio_transcription_text_formats_return_the_bare_body_as_plain_text(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    patched_transcription_formats: None,
    path: str,
    response_format: str,
    expected_body: str,
) -> None:
    with auth_as():
        response: Final = client.post(
            path,
            files={"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")},
            data={"model": "whisper-1", "response_format": response_format},
        )

    assert response.status_code == 200
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert response.content == expected_body.encode("utf-8")
    assert response.headers["x-litellm-call-id"]
    assert response.headers["x-litellm-model-id"] == "transcription-model-id"
    assert response.headers["x-callback-trace"] == "callback-value"


@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/audio/transcriptions"], ids=["v1", "alias"])
@pytest.mark.parametrize("response_format", [None, "json", "verbose_json"])
def test_audio_transcription_json_formats_keep_the_json_body_and_headers(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    patched_transcription_formats: None,
    path: str,
    response_format: str | None,
) -> None:
    with auth_as():
        response: Final = client.post(
            path,
            files={"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")},
            data={"model": "whisper-1"} | ({} if response_format is None else {"response_format": response_format}),
        )

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.json()["text"] == "hello world"
    assert response.headers["x-litellm-model-id"] == "transcription-model-id"
    assert response.headers["x-callback-trace"] == "callback-value"


@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/audio/transcriptions"], ids=["v1", "alias"])
def test_audio_transcription_text_format_failure_stays_a_json_error(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    patched_transcription_formats: None,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    monkeypatch.setattr(proxy_server, "route_request", AsyncMock(side_effect=ValueError("transcription boom")))
    with auth_as():
        response: Final = client.post(
            path,
            files={"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")},
            data={"model": "whisper-1", "response_format": "text"},
        )

    assert response.status_code == 500
    assert response.headers["content-type"] == "application/json"
    assert response.json()["error"]["message"] == "transcription boom"


@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/audio/transcriptions"], ids=["v1", "alias"])
def test_audio_transcription_provider_failure_names_the_deployment_that_failed(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    patched_transcription_formats: None,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    path: str,
) -> None:
    monkeypatch.setattr(proxy_server, "add_litellm_data_to_request", add_litellm_data_to_request)
    respx_mock.post(url__startswith=_PROVIDER_API_BASE).mock(
        return_value=httpx.Response(500, json={"error": {"type": "api_error", "message": "boom"}})
    )
    with auth_as():
        response: Final = client.post(
            path,
            files={"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")},
            data={"model": "whisper-1"},
        )

    assert response.status_code == 500, response.text
    assert response.headers["x-litellm-call-id"]
    assert response.headers["x-litellm-model-id"] == "transcription-model-id"


def test_audio_transcription_failure_before_a_deployment_is_picked_names_no_deployment(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    patched_transcription_formats: None,
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")},
            data={"model": "not-a-configured-model"},
        )

    assert response.status_code == 400, response.text
    assert response.headers["x-litellm-call-id"]
    assert "x-litellm-model-id" not in response.headers


_TEXT_FORM_FIELD: Final = re.compile(rb'name="([^"]+)"\r\n\r\n(.*?)\r\n--', re.DOTALL)


def _upstream_text_fields(request: httpx.Request) -> list[tuple[str, str]]:
    return sorted((name.decode(), value.decode()) for name, value in _TEXT_FORM_FIELD.findall(request.content))


@pytest.fixture
def onprem_transcription_upstream(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, patched_transcription: None
) -> respx.Route:
    monkeypatch.setattr(proxy_server, "get_form_data", get_form_data)

    def _provider_reply(request: httpx.Request) -> httpx.Response:
        if b'name="response_format"\r\n\r\ntext\r\n' in request.content:
            return httpx.Response(200, text="hello world\n", headers={"content-type": "text/plain; charset=utf-8"})
        if b'name="stream"\r\n\r\ntrue\r\n' in request.content:
            return httpx.Response(
                200,
                content=b'data: {"type":"transcript.text.done","text":"hello world"}\n\n',
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json={"text": "hello world"})

    upstream: Final = respx_mock.post(url__startswith=_PROVIDER_API_BASE).mock(side_effect=_provider_reply)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": model_name,
                    "litellm_params": {
                        "model": f"{provider}/stt-model",
                        "api_base": _PROVIDER_API_BASE,
                        "api_key": "provider-key",
                        "max_retries": 0,
                    },
                }
                for model_name, provider in (("stt-onprem", "hosted_vllm"), ("stt-compatible", "openai"))
            ]
            + [
                {
                    "model_name": "stt-onprem-diarizing",
                    "litellm_params": {
                        "model": "hosted_vllm/stt-model",
                        "api_base": _PROVIDER_API_BASE,
                        "api_key": "provider-key",
                        "max_retries": 0,
                        "extra_body": {"chunking_strategy": "auto"},
                    },
                },
                {
                    "model_name": "stt-onprem-json-text-defaults",
                    "litellm_params": {
                        "model": "hosted_vllm/stt-model",
                        "api_base": _PROVIDER_API_BASE,
                        "api_key": "provider-key",
                        "max_retries": 0,
                        "extra_body": '{"chunking_strategy": "auto"}',
                    },
                },
                {
                    "model_name": "stt-onprem-drops-extra-body",
                    "litellm_params": {
                        "model": "hosted_vllm/stt-model",
                        "api_base": _PROVIDER_API_BASE,
                        "api_key": "provider-key",
                        "max_retries": 0,
                        "additional_drop_params": ["extra_body"],
                    },
                },
            ],
            num_retries=0,
        ),
    )
    monkeypatch.setattr(proxy_server, "route_request", route_request)
    return upstream


@pytest.mark.parametrize(
    ("model", "litellm_added_fields"),
    [("stt-onprem", []), ("stt-compatible", [("response_format", "verbose_json")])],
)
def test_a_form_extra_body_reaches_the_backend_as_form_fields(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
    model: str,
    litellm_added_fields: list[tuple[str, str]],
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={
                "model": model,
                "extra_body": '{"chunking_strategy": "auto", "num_speakers": 2, "known_speaker_names": ["agent", "customer"]}',
            },
        )

    assert response.status_code == 200, response.text
    assert response.json()["text"] == "hello world"
    assert _upstream_text_fields(onprem_transcription_upstream.calls.last.request) == sorted(
        [
            ("chunking_strategy", "auto"),
            ("known_speaker_names[]", "agent"),
            ("known_speaker_names[]", "customer"),
            ("model", "stt-model"),
            ("num_speakers", "2"),
            *litellm_added_fields,
        ]
    )


def test_a_text_response_format_inside_a_form_extra_body_answers_plain_text(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={"model": "stt-onprem", "extra_body": '{"response_format": "text", "num_speakers": 2}'},
        )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert response.text == "hello world\n"
    assert _upstream_text_fields(onprem_transcription_upstream.calls.last.request) == [
        ("model", "stt-model"),
        ("num_speakers", "2"),
        ("response_format", "text"),
    ]


def test_a_top_level_form_field_wins_over_the_same_field_in_a_form_extra_body(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={
                "model": "stt-onprem",
                "response_format": "json",
                "num_speakers": "3",
                "extra_body": '{"response_format": "text", "num_speakers": 2}',
            },
        )

    assert response.status_code == 200, response.text
    assert response.json()["text"] == "hello world"
    assert _upstream_text_fields(onprem_transcription_upstream.calls.last.request) == [
        ("model", "stt-model"),
        ("num_speakers", "3"),
        ("response_format", "json"),
    ]


@pytest.mark.parametrize("raw", ["num_speakers=2", '["auto"]', '"auto"', "2", '{"num_speakers": 2'])
def test_a_form_extra_body_that_is_not_a_json_object_is_rejected_as_a_bad_request(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
    raw: str,
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={"model": "stt-onprem", "extra_body": raw},
        )

    assert response.status_code == 400, response.text
    assert "`extra_body` must be a JSON object" in response.json()["error"]["message"]
    assert not onprem_transcription_upstream.called


@pytest.mark.parametrize("raw", ['{"response_format": "text"}', "{}"])
def test_a_form_extra_body_with_only_top_level_fields_keeps_the_deployment_extra_body(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
    raw: str,
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={"model": "stt-onprem-diarizing", "extra_body": raw},
        )

    assert response.status_code == 200, response.text
    assert ("chunking_strategy", "auto") in _upstream_text_fields(onprem_transcription_upstream.calls.last.request)


def test_a_deployment_that_drops_extra_body_drops_a_form_extra_body_that_is_not_a_json_object(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={"model": "stt-onprem-drops-extra-body", "extra_body": "num_speakers=2"},
        )

    assert response.status_code == 200, response.text
    assert _upstream_text_fields(onprem_transcription_upstream.calls.last.request) == [("model", "stt-model")]


def test_a_deployment_extra_body_set_as_json_text_reaches_the_backend(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={"model": "stt-onprem-json-text-defaults"},
        )

    assert response.status_code == 200, response.text
    assert _upstream_text_fields(onprem_transcription_upstream.calls.last.request) == [
        ("chunking_strategy", "auto"),
        ("model", "stt-model"),
    ]


@pytest.mark.parametrize(
    "fields",
    [{"extra_body": '{"response_format": ["text"]}'}, {"response_format[]": "text"}],
    ids=["inside-extra-body", "top-level"],
)
def test_a_list_response_format_keeps_the_json_response(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
    fields: dict[str, str],
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={"model": "stt-onprem", **fields},
        )

    assert response.status_code == 200, response.text
    assert response.json()["text"] == "hello world"
    assert ("response_format[]", "text") in _upstream_text_fields(onprem_transcription_upstream.calls.last.request)


def test_a_form_extra_body_never_sends_extra_headers_upstream(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={"model": "stt-onprem", "extra_body": '{"extra_headers": {"x-probe": "1"}, "num_speakers": 2}'},
        )

    assert response.status_code == 200, response.text
    upstream_request: Final = onprem_transcription_upstream.calls.last.request
    assert "x-probe" not in upstream_request.headers
    assert _upstream_text_fields(upstream_request) == [("model", "stt-model"), ("num_speakers", "2")]


def test_a_text_stream_inside_a_form_extra_body_streams_like_the_top_level_field(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={"model": "stt-compatible", "extra_body": '{"stream": "true"}'},
        )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "hello world" in response.text


def test_a_non_boolean_stream_inside_a_form_extra_body_is_rejected_like_the_top_level_field(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={"model": "stt-compatible", "extra_body": '{"stream": [1]}'},
        )

    assert response.status_code == 400, response.text
    assert "`stream` must be a boolean" in response.json()["error"]["message"]
    assert not onprem_transcription_upstream.called


def test_a_top_level_form_field_wins_over_a_mistyped_value_in_a_form_extra_body(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={"model": "stt-onprem", "language": "en", "extra_body": '{"language": 5}'},
        )

    assert response.status_code == 200, response.text
    assert _upstream_text_fields(onprem_transcription_upstream.calls.last.request) == [
        ("language", "en"),
        ("model", "stt-model"),
    ]


def test_a_form_extra_body_cannot_add_a_second_file_or_model(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={"model": "stt-onprem", "extra_body": '{"file": "other.wav", "model": "other-model", "num_speakers": 2}'},
        )

    assert response.status_code == 200, response.text
    upstream_request: Final = onprem_transcription_upstream.calls.last.request
    assert upstream_request.content.count(b'name="file"') == 1
    assert _upstream_text_fields(upstream_request) == [("model", "stt-model"), ("num_speakers", "2")]


@pytest.mark.parametrize("raw", ["", " "])
def test_a_blank_form_extra_body_is_served_as_if_none_was_sent(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
    raw: str,
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={"model": "stt-onprem", "num_speakers": "2", "extra_body": raw},
        )

    assert response.status_code == 200, response.text
    assert _upstream_text_fields(onprem_transcription_upstream.calls.last.request) == [
        ("model", "stt-model"),
        ("num_speakers", "2"),
    ]


@pytest.mark.parametrize(
    "raw",
    ['{"num_speakers": "\\ud800"}', '{"a": ' * 2000 + "1" + "}" * 2000],
    ids=["lone-surrogate", "nested-too-deep"],
)
def test_a_form_extra_body_no_provider_can_encode_is_rejected_as_a_bad_request(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
    raw: str,
) -> None:
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={"model": "stt-onprem", "extra_body": raw},
        )

    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == "extra_body"
    assert not onprem_transcription_upstream.called


def test_drop_params_drops_a_form_extra_body_that_is_not_a_json_object(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    onprem_transcription_upstream: respx.Route,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"\x00\x01\x02", "audio/wav")},
            data={"model": "stt-onprem", "num_speakers": "2", "extra_body": "num_speakers=3"},
        )

    assert response.status_code == 200, response.text
    assert _upstream_text_fields(onprem_transcription_upstream.calls.last.request) == [
        ("model", "stt-model"),
        ("num_speakers", "2"),
    ]


class _RecordingAudioStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], produced: list[bytes]):
        self._chunks = chunks
        self._produced = produced
        self.closed = False

    async def __aiter__(self):
        for chunk in self._chunks:
            self._produced.append(chunk)
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_audio_speech_chunk_generator_forwards_an_unread_upstream_stream():
    """A streaming upstream response reaches the client piece by piece as it arrives, with no
    wait for a full AUDIO_SPEECH_CHUNK_SIZE before the first audio goes out."""
    produced: Final[list[bytes]] = []
    first, second = b"a" * (AUDIO_SPEECH_CHUNK_SIZE // 8), b"b" * AUDIO_SPEECH_CHUNK_SIZE
    stream: Final = _RecordingAudioStream([first, second], produced)
    response: Final = HttpxBinaryResponseContent(
        httpx.Response(status_code=200, headers={"content-type": "audio/mpeg"}, stream=stream)
    )

    chunks: Final = proxy_server._audio_speech_chunk_generator(
        response, on_upstream_error=AsyncMock(), on_complete=AsyncMock()
    )

    assert await anext(chunks) == first
    assert produced == [first]
    assert b"".join([chunk async for chunk in chunks]) == second
    assert stream.closed is True


def _speech_request(payload: Mapping[str, str | bool]) -> Request:
    body: Final = meteorjson.dumps(payload)

    async def _receive() -> Message:
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/audio/speech",
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
        },
        receive=_receive,
    )


def _audio_response(stream: httpx.AsyncByteStream) -> HttpxBinaryResponseContent:
    return HttpxBinaryResponseContent(
        httpx.Response(status_code=200, headers={"content-type": "audio/mpeg"}, stream=stream)
    )


async def _serve_until_disconnect(response: StreamingResponse) -> None:
    """Drive the response through one ASGI cycle where the client drops at the first chunk."""

    async def _send(message):
        if message["type"] == "http.response.body":
            raise OSError("client gone")

    async def _receive():
        return {"type": "http.disconnect"}

    with contextlib.suppress(Exception):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, _receive, _send)


def _route_speech_to(
    monkeypatch: pytest.MonkeyPatch,
    response: HttpxBinaryResponseContent,
    response_headers_hook: Callable[..., Awaitable[dict[str, str]]] | None = None,
) -> AsyncMock:
    failure_hook: Final = AsyncMock()
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        MagicMock(
            pre_call_hook=AsyncMock(side_effect=lambda **kw: kw["data"]),
            post_call_failure_hook=failure_hook,
            post_call_response_headers_hook=response_headers_hook or AsyncMock(return_value={}),
            update_request_status=AsyncMock(),
            arelease_max_parallel_requests=AsyncMock(),
        ),
    )

    async def _add_data(data: dict[str, object], **kwargs: object) -> dict[str, object]:
        return data

    monkeypatch.setattr(proxy_server, "add_litellm_data_to_request", _add_data)

    async def _llm_call() -> HttpxBinaryResponseContent:
        return response

    async def _fake_route_request(*args: object, **kwargs: object) -> Awaitable[HttpxBinaryResponseContent]:
        return _llm_call()

    monkeypatch.setattr(proxy_server, "route_request", _fake_route_request)
    return failure_hook


@pytest.fixture
def patched_streaming_speech(monkeypatch):
    """Route /v1/audio/speech to an upstream whose audio body is left unread."""
    stream: Final = _RecordingAudioStream([b"a" * AUDIO_SPEECH_CHUNK_SIZE], [])
    _route_speech_to(monkeypatch, _audio_response(stream))
    yield stream


@pytest.mark.asyncio
async def test_audio_speech_releases_its_upstream_when_the_client_walks_away():
    """A client that drops mid-clip still has its upstream connection released. Starlette
    raises ClientDisconnect out of the response before any background task runs, so the
    body iterator's own cleanup is what has to cover this."""
    stream: Final = _RecordingAudioStream([b"a" * AUDIO_SPEECH_CHUNK_SIZE] * 3, [])
    response: Final = _audio_response(stream)

    await _serve_until_disconnect(
        StreamingResponse(
            proxy_server._audio_speech_chunk_generator(
                response, on_upstream_error=AsyncMock(), on_complete=AsyncMock()
            ),
            media_type="audio/mpeg",
            background=BackgroundTask(proxy_server._close_audio_speech_response, response),
        )
    )
    # The abandoned iterator is suspended mid-yield; it runs its cleanup once dropped.
    gc.collect()
    await asyncio.sleep(0.1)

    assert stream.closed is True


class _SilentAfterFirstChunkStream(httpx.AsyncByteStream):
    def __init__(self, first: bytes) -> None:
        self._first: Final = first
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._first
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        await anyio.lowlevel.checkpoint()
        self.closed = True


@pytest.mark.asyncio
async def test_audio_speech_frees_its_upstream_when_the_client_hangs_up_while_the_provider_is_silent():
    stream: Final = _SilentAfterFirstChunkStream(b"a" * AUDIO_SPEECH_CHUNK_SIZE)
    first_chunk_sent: Final = asyncio.Event()

    async def _send(message: Mapping[str, object]) -> None:
        if message["type"] == "http.response.body" and message.get("body"):
            first_chunk_sent.set()

    async def _receive() -> dict[str, str]:
        await first_chunk_sent.wait()
        return {"type": "http.disconnect"}

    await StreamingResponse(
        proxy_server._audio_speech_chunk_generator(
            _audio_response(stream), on_upstream_error=AsyncMock(), on_complete=AsyncMock()
        ),
        media_type="audio/mpeg",
    )({"type": "http", "asgi": {"spec_version": "2.3"}}, _receive, _send)

    assert stream.closed is True


@pytest.mark.asyncio
async def test_audio_speech_route_frees_the_key_slot_before_the_caller_sees_the_clip_end(monkeypatch):
    """A caller may send its next clip to another instance the moment this one ends, so the key's
    max_parallel_requests slot has to be free by then, not whenever a logging task gets to it."""
    events: Final[list[str]] = []
    _route_speech_to(monkeypatch, _audio_response(_RecordingAudioStream([b"a" * AUDIO_SPEECH_CHUNK_SIZE], [])))
    release: Final = proxy_server.proxy_logging_obj.arelease_max_parallel_requests
    release.side_effect = lambda _key: events.append("slot released")
    caller: Final = UserAPIKeyAuth(api_key="sk-test", max_parallel_requests=1)

    response: Final = await proxy_server.audio_speech(
        request=_speech_request({"model": "tts-1", "input": "Hi", "voice": "alloy", "stream": True}),
        fastapi_response=Response(),
        user_api_key_dict=caller,
    )

    async def _send(message):
        if message["type"] == "http.response.body" and not message.get("more_body", False):
            events.append("clip end sent")

    async def _receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    await response({"type": "http", "asgi": {"spec_version": "2.4"}}, _receive, _send)

    assert events == ["slot released", "clip end sent"]
    release.assert_awaited_once_with(caller)


@pytest.mark.asyncio
async def test_audio_speech_route_releases_an_upstream_whose_body_is_never_read(monkeypatch, patched_streaming_speech):
    """A response the server never iterates leaves the body iterator's cleanup unrun and
    out of reach of GC, so the route itself has to arm the release."""
    stream: Final = patched_streaming_speech
    captured: Final[list[StreamingResponse]] = []

    original: Final = proxy_server.StreamingResponse

    def _capture(*args, **kwargs):
        response: Final = original(*args, **kwargs)
        captured.append(response)
        return response

    monkeypatch.setattr(proxy_server, "StreamingResponse", _capture)

    request: Final = _speech_request({"model": "tts-1", "input": "Hi", "voice": "alloy", "stream": True})
    await proxy_server.audio_speech(
        request=request, fastapi_response=Response(), user_api_key_dict=UserAPIKeyAuth(api_key="sk-test")
    )

    assert len(captured) == 1
    assert stream.closed is False

    await captured[0].background()

    assert stream.closed is True


def _elevenlabs_client(stream: httpx.AsyncByteStream) -> litellm.AsyncHTTPHandler:
    return litellm.AsyncHTTPHandler(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, headers={"content-type": "audio/mpeg"}, stream=stream)
        )
    )


async def _headers_from_the_audio_body(*, response: HttpxBinaryResponseContent, **_: object) -> dict[str, str]:
    return {"x-audio-bytes": str(len(response.content))}


@pytest.mark.asyncio
async def test_audio_speech_route_frees_the_deployment_slot_when_a_response_hook_fails(
    monkeypatch: pytest.MonkeyPatch,
):
    """A response hook that fails before any audio is sent must not keep the deployment's only
    slot, or every later clip on max_parallel_requests: 1 is turned away."""
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[
            {
                "model_name": "tts",
                "litellm_params": {
                    "model": "elevenlabs/eleven_multilingual_v2",
                    "api_key": "fake-key",
                    "max_parallel_requests": 1,
                },
            }
        ]
    )
    first_upstream: Final = _RecordingAudioStream([b"audio"], [])
    first_clip: Final = await router.aspeech(
        model="tts", input="hello", voice="voice-id", client=_elevenlabs_client(first_upstream), stream=True
    )
    _route_speech_to(monkeypatch, first_clip, response_headers_hook=_headers_from_the_audio_body)

    with pytest.raises(ProxyException):
        await proxy_server.audio_speech(
            request=_speech_request({"model": "tts", "input": "hello", "voice": "voice-id", "stream": True}),
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )

    next_clip: Final = await router.aspeech(
        model="tts",
        input="hello",
        voice="voice-id",
        client=_elevenlabs_client(_RecordingAudioStream([b"audio"], [])),
        stream=True,
    )
    await next_clip.aclose()
    assert first_upstream.closed is True


@pytest.mark.asyncio
async def test_audio_speech_route_ends_the_audio_as_failed_when_a_response_hook_fails(
    monkeypatch: pytest.MonkeyPatch,
):
    """A route error before any audio is sent is a failure, not a caller hang-up, through every
    wrapper the router and the SDK put around the audio."""
    upstream: Final = _RecordingAudioStream([b"audio"], [])
    ends: Final[list[tuple[str, StreamEnd]]] = []

    async def _record(layer: str, end: StreamEnd) -> None:
        ends.append((layer, end))

    sdk_stream: Final = OnEndAsyncByteStream(upstream, map_error=lambda e: e, on_end=partial(_record, "sdk"))
    router_stream: Final = OnEndAsyncByteStream(sdk_stream, map_error=lambda e: e, on_end=partial(_record, "router"))
    _route_speech_to(monkeypatch, _audio_response(router_stream), response_headers_hook=_headers_from_the_audio_body)

    with pytest.raises(ProxyException):
        await proxy_server.audio_speech(
            request=_speech_request({"model": "tts-1", "input": "Hi", "voice": "alloy", "stream": True}),
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )

    assert [(layer, type(end)) for layer, end in ends] == [("sdk", StreamFailed), ("router", StreamFailed)]
    assert upstream.closed is True


class _BreaksMidClipAudioStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"a" * AUDIO_SPEECH_CHUNK_SIZE
        raise httpx.ReadError("upstream reset")


@pytest.mark.asyncio
async def test_audio_speech_bills_a_clip_whose_upstream_breaks_mid_stream(monkeypatch: pytest.MonkeyPatch):
    response: Final = HttpxBinaryResponseContent(
        httpx.Response(status_code=200, headers={"content-type": "audio/mpeg"}, stream=_BreaksMidClipAudioStream())
    )
    response.hidden_params = {"response_cost": 0.25}
    failure_hook: Final = _route_speech_to(monkeypatch, response)

    request: Final = _speech_request({"model": "tts-1", "input": "Hi", "voice": "alloy", "stream": True})
    streaming: Final = await proxy_server.audio_speech(
        request=request, fastapi_response=Response(), user_api_key_dict=UserAPIKeyAuth(api_key="sk-test")
    )
    assert isinstance(streaming, StreamingResponse)
    body: Final = aiter(streaming.body_iterator)
    assert await anext(body) == b"a" * AUDIO_SPEECH_CHUNK_SIZE
    with pytest.raises(proxy_server.AudioSpeechStreamCutOff) as cut_off:
        await anext(body)

    assert PrismaDBExceptionHandler.is_database_service_unavailable_error_in_chain(cut_off.value) is False
    failure_hook.assert_awaited_once()
    assert failure_hook.await_args is not None
    assert isinstance(failure_hook.await_args.kwargs["original_exception"], httpx.ReadError)
    assert failure_hook.await_args.kwargs["request_data"]["response_cost"] == 0.25


@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/audio/transcriptions"])
def test_audio_transcription_stream_returns_sse(client, auth_as, patched_transcription_stream, path):
    files = {"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")}
    data = {"model": "gpt-transcribe", "stream": "true"}
    with auth_as():
        response = client.post(path, files=files, data=data)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text == 'data: {"type":"transcript.text.done","text":"hello world"}\n\ndata: [DONE]\n\n'
    assert patched_transcription_stream.closed is True


@pytest.mark.usefixtures("patched_transcription_stream")
@pytest.mark.parametrize("configuration", ["default", "policy"])
def test_streaming_transcription_keeps_streaming_with_output_guardrails(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    configuration: str,
) -> None:
    guardrail: Final = CustomGuardrail(
        guardrail_name="transcription-output",
        event_hook=GuardrailEventHooks.post_call,
        default_on=configuration == "default",
    )
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    if configuration == "policy":
        pipeline: Final = GuardrailPipeline(mode="post_call", steps=[PipelineStep(guardrail="transcription-output")])
        proxy_server.proxy_logging_obj.pre_call_hook.side_effect = lambda **kwargs: {
            **kwargs["data"],
            "metadata": {"_guardrail_pipelines": [("transcription-policy", pipeline)]},
        }

    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", b"audio", "audio/wav")},
            data={"model": "gpt-transcribe", "stream": "true"},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"text":"hello world"' in response.text


@pytest.mark.usefixtures("patched_transcription_stream")
def test_streamed_transcription_returns_the_litellm_call_and_model_headers(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = AsyncOpenAI(
        api_key="sk-test",
        base_url="https://upstream.example/v1",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    content=b'data: {"type":"transcript.text.done","text":"hello world"}\n\n',
                    headers={"content-type": "text/event-stream"},
                )
            )
        ),
    )

    async def route_to_the_sdk(
        data: Mapping[str, object], route_type: str, llm_router: object, user_model: object
    ) -> object:
        return litellm.atranscription(
            model="openai/gpt-transcribe",
            file=data["file"],
            stream=True,
            client=upstream,
            litellm_call_id=data["litellm_call_id"],
            model_info={"id": "transcription-deployment"},
        )

    monkeypatch.setattr(proxy_server, "route_request", route_to_the_sdk)

    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", b"audio", "audio/wav")},
            data={"model": "gpt-transcribe", "stream": "true"},
            headers={"x-litellm-call-id": "streamed-transcription-call"},
        )

    assert response.status_code == 200
    assert '"text":"hello world"' in response.text
    assert response.headers["x-litellm-call-id"] == "streamed-transcription-call"
    assert response.headers["x-litellm-model-id"] == "transcription-deployment"
    assert [name for name in response.headers if name.startswith("x-litellm-response-cost")] == []
    proxy_server.proxy_logging_obj.update_request_status.assert_called_once_with(
        litellm_call_id="streamed-transcription-call", status="success"
    )


class _TranscriptRedactor(CustomGuardrail):
    def __init__(self, stream_scope: GuardrailStreamScope = "both") -> None:
        super().__init__(
            guardrail_name="transcript-redactor", event_hook=GuardrailEventHooks.post_call, stream_scope=stream_scope
        )

    async def async_post_call_success_hook(
        self, data: dict[str, object], user_api_key_dict: object, response: object
    ) -> None:
        if isinstance(response, TranscriptionResponse):
            response.text = "[REDACTED]"


def _streams_when_asked(request: httpx.Request) -> httpx.Response:
    if b'name="stream"' in request.content:
        return httpx.Response(
            200,
            content=b'data: {"type":"transcript.text.done","text":"my pin is 1234"}\n\n',
            headers={"content-type": "text/event-stream"},
        )
    return httpx.Response(200, json={"text": "my pin is 1234", "usage": {"type": "duration", "seconds": 2}})


def _sse_events(body: str) -> tuple[object, ...]:
    assert body.endswith("data: [DONE]\n\n")
    return tuple(
        json.loads(frame.removeprefix("data: "))
        for frame in body.removesuffix("data: [DONE]\n\n").split("\n\n")
        if frame
    )


@pytest.mark.usefixtures("patched_transcription_stream")
@pytest.mark.parametrize("deployment_guardrails", (["transcript-redactor"], None))
def test_streamed_transcription_honors_a_deployment_post_call_guardrail(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_guardrails: list[str] | None,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_TranscriptRedactor()])
    respx_mock.post("https://transcribe-upstream.example/v1/audio/transcriptions").mock(side_effect=_streams_when_asked)
    deployment_params: Final = {
        "model": "openai/gpt-transcribe",
        "api_key": "sk-test",
        "api_base": "https://transcribe-upstream.example/v1",
    }
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "gpt-transcribe",
                    "litellm_params": (
                        {**deployment_params, "guardrails": deployment_guardrails}
                        if deployment_guardrails
                        else deployment_params
                    ),
                }
            ]
        ),
    )
    monkeypatch.setattr(proxy_server, "route_request", route_request)

    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", b"audio", "audio/wav")},
            data={"model": "gpt-transcribe", "stream": "true"},
        )

    assert response.status_code == 200
    if deployment_guardrails:
        assert response.headers["content-type"].startswith("text/event-stream")
        assert _sse_events(response.text) == (
            {"type": "transcript.text.delta", "delta": "[REDACTED]"},
            {"type": "transcript.text.done", "text": "[REDACTED]", "usage": {"type": "duration", "seconds": 2}},
        )
    else:
        assert response.headers["content-type"].startswith("text/event-stream")
        assert '"text":"my pin is 1234"' in response.text


@pytest.mark.usefixtures("patched_transcription_stream")
@pytest.mark.parametrize(
    "stream_scope,upstream_streamed,expected_text",
    [("streaming", False, "[REDACTED]"), ("non_streaming", True, "my pin is 1234")],
)
def test_streamed_transcription_applies_a_deployment_guardrail_only_in_its_stream_scope(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    stream_scope: GuardrailStreamScope,
    upstream_streamed: bool,
    expected_text: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_TranscriptRedactor(stream_scope=stream_scope)])
    upstream_route: Final = respx_mock.post("https://transcribe-upstream.example/v1/audio/transcriptions").mock(
        side_effect=_streams_when_asked
    )
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "gpt-transcribe",
                    "litellm_params": {
                        "model": "openai/gpt-transcribe",
                        "api_key": "sk-test",
                        "api_base": "https://transcribe-upstream.example/v1",
                        "guardrails": ["transcript-redactor"],
                    },
                }
            ]
        ),
    )
    monkeypatch.setattr(proxy_server, "route_request", route_request)

    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", b"audio", "audio/wav")},
            data={"model": "gpt-transcribe", "stream": "true"},
        )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    assert (b'name="stream"' in upstream_route.calls.last.request.content) is upstream_streamed
    assert _sse_events(response.text)[-1]["text"] == expected_text


async def _form_without_stream_field(request: object) -> FormData:
    return FormData(
        [("file", UploadFile(filename="sample.wav", file=io.BytesIO(b"audio"))), ("model", "gpt-transcribe")]
    )


@pytest.mark.usefixtures("patched_transcription")
@pytest.mark.parametrize("deployment_guardrails", (["transcript-redactor"], None))
def test_a_deployment_that_streams_transcription_answers_sse_to_a_client_that_sent_no_stream_field(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_guardrails: list[str] | None,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_TranscriptRedactor()])
    monkeypatch.setattr(proxy_server, "get_form_data", _form_without_stream_field)
    respx_mock.post("https://transcribe-upstream.example/v1/audio/transcriptions").mock(side_effect=_streams_when_asked)
    deployment_params: Final = {
        "model": "openai/gpt-transcribe",
        "api_key": "sk-test",
        "api_base": "https://transcribe-upstream.example/v1",
        "stream": True,
    }
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "gpt-transcribe",
                    "litellm_params": (
                        {**deployment_params, "guardrails": deployment_guardrails}
                        if deployment_guardrails
                        else deployment_params
                    ),
                }
            ]
        ),
    )
    monkeypatch.setattr(proxy_server, "route_request", route_request)

    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", b"audio", "audio/wav")},
            data={"model": "gpt-transcribe"},
        )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    assert _sse_events(response.text)[-1]["text"] == ("[REDACTED]" if deployment_guardrails else "my pin is 1234")
    header_hook_response: Final = proxy_server.proxy_logging_obj.post_call_response_headers_hook.await_args.kwargs[
        "response"
    ]
    if deployment_guardrails:
        assert isinstance(header_hook_response, TranscriptionResponse)
        assert header_hook_response.text == "[REDACTED]"


@pytest.mark.usefixtures("patched_transcription_stream")
def test_cached_guarded_transcription_still_streams_to_a_stream_client(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_TranscriptRedactor()])
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    upstream_route: Final = respx_mock.post("https://transcribe-upstream.example/v1/audio/transcriptions").mock(
        side_effect=_streams_when_asked
    )
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "gpt-transcribe",
                    "litellm_params": {
                        "model": "openai/gpt-transcribe",
                        "api_key": "sk-test",
                        "api_base": "https://transcribe-upstream.example/v1",
                        "guardrails": ["transcript-redactor"],
                    },
                }
            ],
            cache_responses=True,
        ),
    )
    monkeypatch.setattr(proxy_server, "route_request", route_request)

    with auth_as():
        responses: Final = [
            client.post(
                "/v1/audio/transcriptions",
                files={"file": ("sample.wav", b"audio", "audio/wav")},
                data={"model": "gpt-transcribe", "stream": "true"},
            )
            for _ in range(2)
        ]

    assert upstream_route.call_count == 1
    assert [response.headers["content-type"].split(";")[0] for response in responses] == ["text/event-stream"] * 2
    assert _sse_events(responses[1].text)[-1] == {
        "type": "transcript.text.done",
        "text": "[REDACTED]",
        "usage": {"type": "duration", "seconds": 2},
    }


@pytest.mark.usefixtures("patched_transcription_stream")
def test_streamed_transcription_frames_keep_the_provider_event_shape(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_events: Final = (
        {"type": "transcript.text.delta", "delta": "hello"},
        {"type": "transcript.text.done", "text": "hello", "usage": {"type": "duration", "seconds": 2}},
    )
    upstream: Final = AsyncOpenAI(
        api_key="sk-test",
        base_url="https://upstream.example/v1",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    content="".join(f"data: {json.dumps(event)}\n\n" for event in provider_events).encode(),
                    headers={"content-type": "text/event-stream"},
                )
            )
        ),
    )

    async def route_to_the_sdk(
        data: Mapping[str, object], route_type: str, llm_router: object, user_model: object
    ) -> object:
        return litellm.atranscription(
            model="openai/gpt-transcribe", file=data["file"], stream=data["stream"], client=upstream
        )

    monkeypatch.setattr(proxy_server, "route_request", route_to_the_sdk)

    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", b"audio", "audio/wav")},
            data={"model": "gpt-transcribe", "stream": "true"},
        )

    assert response.status_code == 200
    assert _sse_events(response.text) == provider_events


class _FirstDeltaThenReset(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'data: {"type":"transcript.text.delta","delta":"Good"}\n\n'
        raise httpx.ReadError("connection reset")


def _silent_wav(seconds: int) -> bytes:
    buffer: Final = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(b"\x00\x00" * 16_000 * seconds)
    return buffer.getvalue()


@pytest.mark.usefixtures("patched_transcription")
def test_a_streamed_transcription_that_fails_mid_transcript_bills_the_uploaded_seconds(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = AsyncOpenAI(
        api_key="sk-test",
        base_url="https://upstream.example/v1",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, stream=_FirstDeltaThenReset()
                )
            )
        ),
    )

    async def route_to_the_sdk(
        data: Mapping[str, object], route_type: str, llm_router: object, user_model: object
    ) -> object:
        return litellm.atranscription(model="openai/gpt-transcribe", file=data["file"], stream=True, client=upstream)

    four_second_upload: Final = _silent_wav(4)

    async def stream_form(request: object) -> FormData:
        return FormData(
            [
                ("file", UploadFile(filename="sample.wav", file=io.BytesIO(four_second_upload))),
                ("model", "gpt-transcribe"),
                ("stream", "true"),
            ]
        )

    monkeypatch.setattr(proxy_server, "get_form_data", stream_form)
    monkeypatch.setattr(proxy_server, "route_request", route_to_the_sdk)

    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", four_second_upload, "audio/wav")},
            data={"model": "gpt-transcribe", "stream": "true"},
        )

    assert response.status_code == 200
    assert '"error"' in response.text
    failure_request: Final = proxy_server.proxy_logging_obj.post_call_failure_hook.await_args.kwargs["request_data"]
    billed_cost: Final = _failure_fields_to_lift(failure_request)["response_cost"]
    assert isinstance(billed_cost, float)
    assert math.isclose(billed_cost, 4 * litellm.model_cost["gpt-transcribe"]["input_cost_per_second"])


async def _scribe_stream_form(request: object) -> FormData:
    return FormData(
        [
            ("file", UploadFile(filename="sample.wav", file=io.BytesIO(b"audio"))),
            ("model", "scribe"),
            ("stream", "true"),
        ]
    )


@pytest.mark.usefixtures("patched_transcription")
def test_transcription_stream_form_field_reaches_other_providers_as_sent(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post("https://elevenlabs.example/v1/speech-to-text").mock(
        return_value=httpx.Response(200, json={"text": "hello world", "language_code": "en"})
    )
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "scribe",
                    "litellm_params": {
                        "model": "elevenlabs/scribe_v1",
                        "api_key": "sk-test",
                        "api_base": "https://elevenlabs.example",
                    },
                }
            ]
        ),
    )
    monkeypatch.setattr(proxy_server, "route_request", route_request)
    monkeypatch.setattr(proxy_server, "get_form_data", _scribe_stream_form)

    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", b"audio", "audio/wav")},
            data={"model": "scribe", "stream": "true"},
        )

    assert response.status_code == 200
    assert response.json()["text"] == "hello world"
    assert b'name="stream"\r\n\r\ntrue\r\n' in upstream.calls.last.request.content


def _streams_chat_and_transcription(request: httpx.Request) -> httpx.Response:
    sse_body: Final = (
        b'data: {"id":"chat-1","object":"chat.completion.chunk","created":0,"model":"gpt-4o",'
        b'"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        if request.url.path.endswith("/chat/completions")
        else b'data: {"type":"transcript.text.done","text":"hello world"}\n\n'
    )
    return httpx.Response(
        200,
        content=sse_body,
        headers={"content-type": "text/event-stream", "x-ratelimit-remaining-requests": "99"},
    )


def _litellm_header_names(response: httpx.Response) -> frozenset[str]:
    return frozenset(
        name
        for name in response.headers
        if name.startswith("x-litellm-") and not name.startswith("x-litellm-response-cost")
    )


def test_streamed_transcription_carries_the_headers_a_streamed_chat_completion_carries(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.route(host="stream-upstream.example").mock(side_effect=_streams_chat_and_transcription)
    upstream: Final = {"api_key": "sk-test", "api_base": "https://stream-upstream.example/v1"}
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {"model_name": "gpt-4o", "litellm_params": {"model": "openai/gpt-4o", **upstream}},
                {"model_name": "gpt-transcribe", "litellm_params": {"model": "openai/gpt-transcribe", **upstream}},
            ]
        ),
    )

    with auth_as():
        chat: Final = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        transcription: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", b"audio", "audio/wav")},
            data={"model": "gpt-transcribe", "stream": "true"},
        )

    assert chat.status_code == 200
    assert transcription.status_code == 200
    assert transcription.headers["content-type"].startswith("text/event-stream")
    assert _litellm_header_names(chat) - _litellm_header_names(transcription) <= {"x-litellm-overhead-duration-ms"}
    assert transcription.headers["x-litellm-model-name"] == "openai/gpt-transcribe"
    assert transcription.headers["llm_provider-x-ratelimit-remaining-requests"] == "99"
    assert [name for name in transcription.headers if name.startswith("x-litellm-response-cost")] == []


class _FailsAfterTwoDeltas(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'data: {"type":"transcript.text.delta","delta":"hello "}\n\n'
        yield b'data: {"type":"transcript.text.delta","delta":"world"}\n\n'
        raise httpx.ReadError("upstream connection dropped at /srv/app/stt_stream.py via stt.internal.corp")


@pytest.mark.usefixtures("patched_transcription_stream")
def test_streamed_transcription_error_mid_stream_ends_with_an_error_event_and_runs_the_failure_hook(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = AsyncOpenAI(
        api_key="sk-test",
        base_url="https://upstream.example/v1",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200, stream=_FailsAfterTwoDeltas(), headers={"content-type": "text/event-stream"}
                )
            )
        ),
    )

    async def route_to_the_sdk(
        data: Mapping[str, object], route_type: str, llm_router: object, user_model: object
    ) -> object:
        return litellm.atranscription(model="openai/gpt-transcribe", file=data["file"], stream=True, client=upstream)

    failure_hook: Final = AsyncMock(return_value=None)
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "post_call_failure_hook", failure_hook)
    monkeypatch.setattr(proxy_server, "route_request", route_to_the_sdk)

    with auth_as():
        response: Final = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", b"audio", "audio/wav")},
            data={"model": "gpt-transcribe", "stream": "true"},
        )

    data_lines: Final = tuple(
        line.removeprefix("data: ") for line in response.text.splitlines() if line.startswith("data: ")
    )
    frames: Final = tuple(json.loads(line) for line in data_lines[:-1])
    assert response.status_code == 200
    assert tuple(frame.get("delta") for frame in frames[:2]) == ("hello ", "world")
    assert len(frames) == 3
    assert data_lines[-1] == "[DONE]"
    assert "upstream connection dropped" in frames[2]["error"]["message"]
    assert "/srv/app/stt_stream.py" not in frames[2]["error"]["message"]
    assert "stt.internal.corp" not in frames[2]["error"]["message"]
    assert set(frames[2]["error"]) == {"message", "type", "param", "code"}
    assert (frames[2]["error"]["type"], frames[2]["error"]["param"], frames[2]["error"]["code"]) == (
        "internal_server_error",
        None,
        "500",
    )
    failure_hook.assert_awaited_once()
    assert isinstance(failure_hook.await_args.kwargs["original_exception"], litellm.APIConnectionError)


def _post_speech(client: TestClient) -> httpx.Response:
    return client.post("/v1/audio/speech", json={"model": "tts-1", "input": "Hi", "voice": "alloy"})


def _post_transcription(client: TestClient) -> httpx.Response:
    return client.post(
        "/v1/audio/transcriptions",
        files={"file": ("audio.mp3", b"\x00\x01\x02", "audio/mpeg")},
        data={"model": "whisper-1"},
    )


@pytest.mark.parametrize(
    ("send", "call_type"),
    [(_post_speech, "aspeech"), (_post_transcription, "atranscription")],
)
def test_a_provider_rejection_logs_the_audio_endpoint_call_type(
    client: TestClient,
    auth_as: Callable[..., contextlib.AbstractContextManager[object]],
    failed_spend_row: Callable[[], tuple[str, str]],
    send: Callable[[TestClient], httpx.Response],
    call_type: str,
) -> None:
    with auth_as():
        response: Final = send(client)
    assert response.status_code == 400, response.text
    assert failed_spend_row() == ("failure", call_type)
