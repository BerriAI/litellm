import json
from typing import Final

import httpx
import pytest

import litellm
from tests.test_litellm_rust.decisions.data import Format, call
from tests.test_litellm_rust.support.recording_server import RecordingServer, ResponseSpec

pytestmark = pytest.mark.requires_rust_extension


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True), ids=("sync", "async"))
@pytest.mark.parametrize(
    ("status", "public"),
    (
        (400, litellm.BadRequestError),
        (401, litellm.AuthenticationError),
        (429, litellm.RateLimitError),
        (500, litellm.InternalServerError),
    ),
)
async def test_a_provider_error_keeps_its_status_body_and_headers(
    server: RecordingServer, request_format: Format, asynchronous: bool, status: int, public: type[Exception]
) -> None:
    payload: Final = {"error": {"message": "the provider's reason"}}
    server.enqueue(ResponseSpec(body=payload, status=status, headers={"Retry-After": "17"}))

    with pytest.raises(public, match="the provider's reason") as caught:
        await call(server, request_format, asynchronous=asynchronous, num_retries=0)

    response: Final = getattr(caught.value, "response", None)
    assert isinstance(response, httpx.Response)
    assert response.status_code == status
    assert response.content == json.dumps(payload).encode()
    assert getattr(caught.value, "litellm_response_headers")["retry-after"] == "17"  # noqa: B009  # set on every mapped provider error


@pytest.mark.asyncio
async def test_a_reply_that_is_not_a_decision_is_a_server_error(
    server: RecordingServer, request_format: Format
) -> None:
    server.enqueue(ResponseSpec(body={"answers": 1}))

    with pytest.raises(litellm.InternalServerError, match="unexpected response"):
        await call(server, request_format, asynchronous=True, num_retries=0)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True), ids=("sync", "async"))
async def test_a_slow_provider_times_out(server: RecordingServer, request_format: Format, asynchronous: bool) -> None:
    server.enqueue(ResponseSpec(body={}, delay=1))

    with pytest.raises(litellm.Timeout) as caught:
        await call(server, request_format, asynchronous=asynchronous, timeout=0.1, num_retries=0)

    assert caught.value.status_code == 408


@pytest.mark.asyncio
async def test_a_refused_param_never_reaches_the_provider(server: RecordingServer, request_format: Format) -> None:
    server.expected_requests = 0

    with pytest.raises(litellm.UnsupportedParamsError, match="audio"):
        await call(server, request_format, asynchronous=True, audio=["data:audio/wav;base64,YQ=="])

    assert server.requests == []


@pytest.mark.asyncio
async def test_a_missing_key_never_reaches_the_provider(
    server: RecordingServer, request_format: Format, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.expected_requests = 0
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)

    with pytest.raises(litellm.AuthenticationError):
        await call(server, request_format, asynchronous=True, api_key=None)

    assert server.requests == []
