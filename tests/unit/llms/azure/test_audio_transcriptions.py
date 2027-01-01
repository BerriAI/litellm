import asyncio
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import httpx
import pytest
import respx
from openai import AsyncAzureOpenAI, AzureOpenAI, RateLimitError

import litellm
from litellm.constants import DEFAULT_MAX_RETRIES
from litellm.cost.entry import completion_cost
from litellm.litellm_core_utils.audio_utils.utils import calculate_request_duration

AUDIO_FILE: Final = Path(__file__).parents[3] / "gettysburg.wav"
WHISPER_COST_PER_SECOND: Final = 0.0001


def _audio_file() -> tuple[str, bytes, str]:
    return ("gettysburg.wav", AUDIO_FILE.read_bytes(), "audio/wav")


def _transcription_client() -> AzureOpenAI:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "Four score and seven years ago"})

    return AzureOpenAI(
        api_key="test-key",
        api_version="2024-06-01",
        azure_endpoint="https://example.cognitiveservices.azure.com",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_azure_transcription_keeps_the_azure_provider():
    with AUDIO_FILE.open("rb") as audio:
        response = litellm.transcription(
            model="azure/whisper-1",
            file=audio,
            api_base="https://example.openai.azure.com",
            api_key="test-key",
            api_version="2024-06-01",
            client=_transcription_client(),
        )

    assert response._hidden_params["custom_llm_provider"] == "azure"
    assert json.loads(response.model_dump_json())["text"] == "Four score and seven years ago"


@pytest.mark.asyncio
async def test_azure_transcribe_model_mapping():
    """
    Test that Azure transcription models are correctly mapped and not hardcoded to whisper-1.
    This test validates that the request body contains the correct model parameter.
    """
    from unittest.mock import AsyncMock, MagicMock, patch

    from openai import AsyncAzureOpenAI
    from pydantic import BaseModel as PydanticBaseModel

    class MockTranscriptionResponse(PydanticBaseModel):
        text: str

    mock_transcription_response = MockTranscriptionResponse(text="This is a test transcription")

    mock_raw_response = MagicMock()
    mock_raw_response.headers = {"content-type": "application/json"}
    mock_raw_response.parse = MagicMock(return_value=mock_transcription_response)

    mock_azure_client = MagicMock(spec=AsyncAzureOpenAI)
    mock_azure_client.audio.transcriptions.with_raw_response.create = AsyncMock(return_value=mock_raw_response)
    mock_azure_client.api_key = "test-api-key"
    mock_azure_client._base_url = MagicMock()
    mock_azure_client._base_url._uri_reference = "https://my-endpoint-europe-berri-992.openai.azure.com/"

    with patch(
        "litellm.llms.azure.audio_transcriptions.AzureAudioTranscription.get_azure_openai_client",
        return_value=mock_azure_client,
    ):
        response = await litellm.atranscription(
            model="azure/whisper-1",
            file=_audio_file(),
            response_format="json",
            api_key="test-api-key",
            api_base="https://my-endpoint-europe-berri-992.openai.azure.com/",
            api_version="2024-02-15-preview",
            drop_params=True,
        )

        mock_azure_client.audio.transcriptions.with_raw_response.create.assert_called_once()

        call_kwargs = mock_azure_client.audio.transcriptions.with_raw_response.create.call_args.kwargs

        assert call_kwargs["model"] == "whisper-1", f"Expected model 'whisper-1', got {call_kwargs['model']}"
        assert "file" in call_kwargs
        assert call_kwargs["response_format"] == "json"

        assert response._hidden_params is not None
        assert response._hidden_params["model"] == "whisper-1"
        assert response._hidden_params["custom_llm_provider"] == "azure"
        assert response.text is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response_format", "body", "content_type", "expected_text"),
    [
        ("json", b'{"text":"Four score and seven years ago"}', "application/json", "Four score and seven years ago"),
        (
            "vtt",
            b"WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nFour score and seven years ago",
            "text/vtt",
            "WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nFour score and seven years ago",
        ),
        (
            "verbose_json",
            b'{"task":"transcribe","language":"English","duration":2.0,"text":"Four score and seven years ago"}',
            "application/json",
            "Four score and seven years ago",
        ),
    ],
)
async def test_azure_transcription_parses_response_formats(
    response_format: str,
    body: bytes,
    content_type: str,
    expected_text: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            content=body,
            headers={"content-type": content_type},
        )

    async with AsyncAzureOpenAI(
        api_key="test-key",
        api_version="2024-06-01",
        azure_endpoint="https://example.cognitiveservices.azure.com",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    ) as client:
        response = await litellm.atranscription(
            model="azure/whisper-1",
            file=_audio_file(),
            api_base="https://example.openai.azure.com",
            api_key="test-key",
            api_version="2024-06-01",
            response_format=response_format,
            timestamp_granularities=["word"] if response_format == "verbose_json" else None,
            client=client,
            drop_params=True,
        )

    assert response.text == expected_text


@pytest.mark.parametrize(
    ("api_version", "expected_api_version"),
    [
        ("2024-06-01", "2024-06-01"),
        ("2025-03-01-preview", "2025-03-01-preview"),
        ("v1", litellm.AZURE_DEFAULT_API_VERSION),
        ("latest", litellm.AZURE_DEFAULT_API_VERSION),
        ("preview", litellm.AZURE_DEFAULT_API_VERSION),
        ("none", litellm.AZURE_DEFAULT_API_VERSION),
        ("V1", litellm.AZURE_DEFAULT_API_VERSION),
        ("Latest", litellm.AZURE_DEFAULT_API_VERSION),
        ("NONE", litellm.AZURE_DEFAULT_API_VERSION),
    ],
)
async def test_azure_router_transcription_sends_the_deployment_api_version(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    api_version: str,
    expected_api_version: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("AZURE_API_VERSION", raising=False)
    route: Final = respx_mock.route(host="transcribe-route.openai.azure.com").mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "transcriber",
                "litellm_params": {
                    "model": "azure/gpt-transcribe",
                    "api_key": "test-key",
                    "api_base": "https://transcribe-route.openai.azure.com",
                    "api_version": api_version,
                },
            }
        ]
    )

    response: Final = await router.atranscription(model="transcriber", file=_audio_file())

    sent_url: Final = route.calls.last.request.url
    assert sent_url.path == "/openai/deployments/gpt-transcribe/audio/transcriptions"
    assert sent_url.params.get("api-version") == expected_api_version
    assert response.text == "hello"


@pytest.mark.parametrize(
    ("api_version", "expected_api_version"),
    [
        ("v1", litellm.AZURE_DEFAULT_API_VERSION),
        ("latest", litellm.AZURE_DEFAULT_API_VERSION),
        ("preview", litellm.AZURE_DEFAULT_API_VERSION),
        ("none", litellm.AZURE_DEFAULT_API_VERSION),
        ("Preview", litellm.AZURE_DEFAULT_API_VERSION),
        ("2025-03-01-preview", "2025-03-01-preview"),
    ],
)
def test_azure_sync_transcription_uses_the_deployments_route(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    api_version: str,
    expected_api_version: str,
) -> None:
    monkeypatch.delenv("AZURE_API_VERSION", raising=False)
    route: Final = respx_mock.route(host="transcribe-route.openai.azure.com").mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )

    response: Final = litellm.transcription(
        model="azure/gpt-transcribe",
        file=_audio_file(),
        api_key="test-key",
        api_base="https://transcribe-route.openai.azure.com",
        api_version=api_version,
    )

    sent_url: Final = route.calls.last.request.url
    assert sent_url.path == "/openai/deployments/gpt-transcribe/audio/transcriptions"
    assert sent_url.params.get("api-version") == expected_api_version
    assert response.text == "hello"


def test_azure_transcription_sends_the_entra_token_only_as_the_bearer_header(
    respx_mock: respx.MockRouter, no_ambient_azure_credentials: None
) -> None:
    """regression for #62079: Azure answers 400 Unknown parameter when azure_ad_token is a form field."""
    route: Final = respx_mock.route(host="transcribe-route.openai.azure.com").mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )

    response: Final = litellm.transcription(
        model="azure/gpt-transcribe",
        file=_audio_file(),
        api_base="https://transcribe-route.openai.azure.com",
        api_version="2024-06-01",
        azure_ad_token="test-entra-token",
    )

    request: Final = route.calls.last.request
    sent_fields: Final = re.findall(rb'Content-Disposition: form-data; name="([^"]+)"', request.content)
    assert request.headers["Authorization"] == "Bearer test-entra-token"
    assert b"azure_ad_token" not in sent_fields
    assert b"file" in sent_fields
    assert response.text == "hello"


@pytest.mark.parametrize(
    ("deployment_api_version", "request_params", "expected_api_version"),
    [
        (None, {}, "2024-10-21"),
        ("2025-03-01-preview", {}, "2025-03-01-preview"),
        ("2025-03-01-preview", {"api_version": "2024-12-01-preview"}, "2024-12-01-preview"),
        ("v1", {}, "2024-06-01"),
    ],
)
async def test_azure_router_transcription_api_version_precedence(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    deployment_api_version: str | None,
    request_params: Mapping[str, str],
    expected_api_version: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "api_version", "2024-10-21")
    monkeypatch.setenv("AZURE_API_VERSION", "2024-06-01")
    route: Final = respx_mock.route(host="transcribe-route.openai.azure.com").mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "transcriber",
                "litellm_params": {
                    "model": "azure/gpt-transcribe",
                    "api_key": "test-key",
                    "api_base": "https://transcribe-route.openai.azure.com",
                    "api_version": deployment_api_version,
                },
            }
        ]
    )

    response: Final = await router.atranscription(model="transcriber", file=_audio_file(), **request_params)

    assert route.calls.last.request.url.params.get("api-version") == expected_api_version
    assert response.text == "hello"


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("response_format", "body", "content_type"),
    [
        ("text", b"Four score\n", "text/plain"),
        ("srt", b"1\n00:00:00,000 --> 00:00:02,000\nFour score\n", "text/plain"),
        ("json", b'{"text":"Four score"}', "application/json"),
        ("verbose_json", b'{"text":"Four score","duration":17.5}', "application/json"),
    ],
)
@pytest.mark.asyncio
async def test_azure_transcription_reports_the_clip_duration_when_the_provider_sends_no_usage(
    use_async: bool, response_format: str, body: bytes, content_type: str
) -> None:
    transport: Final = httpx.MockTransport(
        lambda request: httpx.Response(200, content=body, headers={"content-type": content_type})
    )
    client_kwargs: Final = {
        "api_key": "test-key",
        "api_version": "2024-06-01",
        "azure_endpoint": "https://example.cognitiveservices.azure.com",
    }
    call_kwargs: Final = {
        "model": "azure/whisper-1",
        "file": _audio_file(),
        "api_base": "https://example.openai.azure.com",
        "api_key": "test-key",
        "api_version": "2024-06-01",
        "response_format": response_format,
    }
    if use_async:
        async with AsyncAzureOpenAI(**client_kwargs, http_client=httpx.AsyncClient(transport=transport)) as client:
            response = await litellm.atranscription(**call_kwargs, client=client)
    else:
        with AzureOpenAI(**client_kwargs, http_client=httpx.Client(transport=transport)) as client:
            response = litellm.transcription(**call_kwargs, client=client)

    expected_seconds: Final = 17.5 if response_format == "verbose_json" else calculate_request_duration(_audio_file())
    assert response.usage.type == "duration"
    assert response.usage.seconds == pytest.approx(expected_seconds)


def _rate_limited() -> httpx.Response:
    return httpx.Response(429, headers={"retry-after": "0"}, json={"error": {"code": "429", "message": "Rate limit"}})


@pytest.mark.parametrize(
    ("call_params", "expected_requests"),
    [({}, 1), ({"max_retries": 0}, 1), ({"max_retries": 1}, 2)],
    ids=["unset", "0", "1"],
)
@pytest.mark.asyncio
async def test_azure_router_transcription_with_num_retries_zero_retries_only_when_the_caller_sets_max_retries(
    call_params: dict[str, int],
    expected_requests: int,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.route(host="transcribe-no-retries.openai.azure.com").mock(return_value=_rate_limited())
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "transcriber",
                "litellm_params": {
                    "model": "azure/whisper",
                    "api_key": "test-key",
                    "api_base": "https://transcribe-no-retries.openai.azure.com",
                    "api_version": "2024-06-01",
                },
            }
        ],
        num_retries=0,
    )

    with pytest.raises(litellm.RateLimitError):
        await router.atranscription(model="transcriber", file=_audio_file(), **call_params)

    assert route.call_count == expected_requests


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_azure_transcription_retries_max_retries_times_on_new_and_cached_clients(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    use_async: bool,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    host: Final = f"transcribe-max-retries-{'async' if use_async else 'sync'}.openai.azure.com"
    route: Final = respx_mock.route(host=host).mock(return_value=_rate_limited())
    params: Final = {
        "model": "azure/whisper",
        "file": _audio_file(),
        "api_key": "test-key",
        "api_base": f"https://{host}",
        "api_version": "2024-06-01",
    }

    async def transcribe(max_retries: int) -> None:
        if use_async:
            await litellm.atranscription(**params, max_retries=max_retries)
        else:
            litellm.transcription(**params, max_retries=max_retries)

    for max_retries in (0, 1, 0):
        route.reset()
        with pytest.raises(RateLimitError):
            await transcribe(max_retries)
        assert route.call_count == max_retries + 1


@pytest.mark.asyncio
async def test_azure_direct_transcription_with_router_style_metadata_keeps_its_max_retries(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    host: Final = "transcribe-tagged-direct.openai.azure.com"
    route: Final = respx_mock.route(host=host).mock(return_value=_rate_limited())

    with pytest.raises(RateLimitError):
        await litellm.atranscription(
            model="azure/whisper",
            file=_audio_file(),
            api_key="test-key",
            api_base=f"https://{host}",
            api_version="2024-06-01",
            metadata={"model_group": "my-logging-tag", "deployment": "azure/whisper"},
            max_retries=1,
        )

    assert route.call_count == 2


@pytest.mark.parametrize("max_retries", ["abc", "3", True, 4.0], ids=["abc", "numeric-string", "bool", "float"])
@pytest.mark.asyncio
async def test_azure_direct_transcription_ignores_a_max_retries_that_is_not_an_int(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    max_retries: object,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    host: Final = "transcribe-unreadable-retries.openai.azure.com"
    route: Final = respx_mock.route(host=host).mock(return_value=_rate_limited())

    with pytest.raises(RateLimitError):
        await litellm.atranscription(
            model="azure/whisper",
            file=_audio_file(),
            api_key="test-key",
            api_base=f"https://{host}",
            api_version="2024-06-01",
            max_retries=max_retries,
        )

    assert route.call_count == 1 + DEFAULT_MAX_RETRIES


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_azure_transcription_without_max_retries_uses_the_configured_default(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    use_async: bool,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr("litellm.llms.azure.common_utils.DEFAULT_MAX_RETRIES", 1)
    host: Final = f"transcribe-default-retries-{'async' if use_async else 'sync'}.openai.azure.com"
    route: Final = respx_mock.route(host=host).mock(return_value=_rate_limited())
    params: Final = {
        "model": "azure/whisper",
        "file": _audio_file(),
        "api_key": "test-key",
        "api_base": f"https://{host}",
        "api_version": "2024-06-01",
    }

    with pytest.raises(RateLimitError):
        await (litellm.atranscription(**params) if use_async else asyncio.to_thread(litellm.transcription, **params))

    assert route.call_count == 2
