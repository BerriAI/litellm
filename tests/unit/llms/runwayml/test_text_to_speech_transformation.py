"""
Test RunwayML text-to-speech transformation
"""

import datetime
import json
import socket
import ssl
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
import respx
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

import litellm
from litellm.litellm_core_utils.url_utils import SSRFError
from litellm.llms.runwayml.text_to_speech.transformation import (
    RunwayMLTextToSpeechConfig,
)


@pytest.fixture
def httpx_transport(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


@pytest.fixture(autouse=True)
def audio_storage_resolves_to_a_public_address(monkeypatch: pytest.MonkeyPatch) -> None:
    resolve: Final = socket.getaddrinfo
    public: Final = [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", 443))]
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, *args, **kwargs: public if host == "storage.example.com" else resolve(host, *args, **kwargs),
    )


@pytest.mark.asyncio
async def test_async_speech_polls_the_runwayml_task_with_the_caller_key_and_returns_its_audio(
    respx_mock: respx.MockRouter, httpx_transport: None
) -> None:
    respx_mock.post("https://api.dev.runwayml.com/v1/text_to_speech").mock(
        return_value=httpx.Response(200, json={"id": "task_1", "status": "PENDING"})
    )
    poll: Final = respx_mock.get("https://api.dev.runwayml.com/v1/tasks/task_1").mock(
        return_value=httpx.Response(
            200, json={"id": "task_1", "status": "SUCCEEDED", "output": ["https://storage.example.com/a1.mp3"]}
        )
    )
    respx_mock.get("https://storage.example.com/a1.mp3").mock(
        return_value=httpx.Response(200, content=b"ID3runway-audio")
    )

    speech: Final = await litellm.aspeech(
        model="runwayml/eleven_multilingual_v2", input="Hello.", voice="alloy", api_key="rw-key"
    )

    assert speech.content == b"ID3runway-audio"
    assert poll.calls.last.request.headers["authorization"] == "Bearer rw-key"


def _mock_runwayml_task_on(respx_mock: respx.MockRouter, api_base: str) -> respx.Route:
    respx_mock.post(f"{api_base}/v1/text_to_speech").mock(
        return_value=httpx.Response(200, json={"id": "task_1", "status": "PENDING"})
    )
    respx_mock.get("https://storage.example.com/a1.mp3").mock(
        return_value=httpx.Response(200, content=b"ID3runway-audio")
    )
    return respx_mock.get(f"{api_base}/v1/tasks/task_1").mock(
        return_value=httpx.Response(
            200, json={"id": "task_1", "status": "SUCCEEDED", "output": ["https://storage.example.com/a1.mp3"]}
        )
    )


@pytest.mark.parametrize("api_base", ["https://gateway.example.com", "https://gateway.example.com/runway/"])
def test_speech_polls_the_runwayml_task_on_the_configured_api_base(
    respx_mock: respx.MockRouter, httpx_transport: None, api_base: str
) -> None:
    poll: Final = _mock_runwayml_task_on(respx_mock, api_base.rstrip("/"))

    speech: Final = litellm.speech(
        model="runwayml/eleven_multilingual_v2", input="Hello.", voice="alloy", api_key="rw-key", api_base=api_base
    )

    assert speech.content == b"ID3runway-audio"
    assert poll.call_count == 1, "the task was not polled on the configured api_base"


@pytest.mark.asyncio
@pytest.mark.parametrize("api_base", ["https://gateway.example.com", "https://gateway.example.com/runway/"])
async def test_async_speech_polls_the_runwayml_task_on_the_configured_api_base(
    respx_mock: respx.MockRouter, httpx_transport: None, api_base: str
) -> None:
    poll: Final = _mock_runwayml_task_on(respx_mock, api_base.rstrip("/"))

    speech: Final = await litellm.aspeech(
        model="runwayml/eleven_multilingual_v2", input="Hello.", voice="alloy", api_key="rw-key", api_base=api_base
    )

    assert speech.content == b"ID3runway-audio"
    assert poll.call_count == 1, "the task was not polled on the configured api_base"


def test_openai_voice_mapping_to_runwayml():
    """
    Test that OpenAI voice names are correctly mapped to RunwayML preset IDs
    """
    config = RunwayMLTextToSpeechConfig()

    # Test OpenAI voice mappings
    openai_to_runway = {
        "alloy": "Maya",
        "echo": "James",
        "fable": "Bernard",
        "onyx": "Vincent",
        "nova": "Serene",
        "shimmer": "Ella",
    }

    for openai_voice, expected_runway_voice in openai_to_runway.items():
        mapped_voice, mapped_params = config.map_openai_params(
            model="eleven_multilingual_v2",
            optional_params={},
            voice=openai_voice,
            drop_params=False,
            kwargs={},
        )

        assert mapped_voice is None
        assert "runwayml_voice" in mapped_params
        assert mapped_params["runwayml_voice"]["type"] == "runway-preset"
        assert mapped_params["runwayml_voice"]["presetId"] == expected_runway_voice


def test_runwayml_native_voice_passthrough():
    """
    Test that RunwayML native voice names are passed through correctly as-is
    """
    config = RunwayMLTextToSpeechConfig()

    # Test various RunwayML native voices
    runway_voices = ["Bernard", "Maya", "Arjun", "Serene", "Chad"]

    for runway_voice in runway_voices:
        mapped_voice, mapped_params = config.map_openai_params(
            model="eleven_multilingual_v2",
            optional_params={},
            voice=runway_voice,
            drop_params=False,
            kwargs={},
        )

        assert mapped_voice is None
        assert "runwayml_voice" in mapped_params
        assert mapped_params["runwayml_voice"]["type"] == "runway-preset"
        assert mapped_params["runwayml_voice"]["presetId"] == runway_voice


def test_speech_polls_the_configured_api_base_when_the_task_creation_is_redirected(
    respx_mock: respx.MockRouter, httpx_transport: None
) -> None:
    poll: Final = _mock_runwayml_task_on(respx_mock, "https://gateway.example.com")
    respx_mock.post("https://gateway.example.com/v1/text_to_speech").mock(
        return_value=httpx.Response(307, headers={"Location": "https://eu.gateway.example.com/v1/text_to_speech/"})
    )
    respx_mock.post("https://eu.gateway.example.com/v1/text_to_speech/").mock(
        return_value=httpx.Response(200, json={"id": "task_1", "status": "PENDING"})
    )

    speech: Final = litellm.speech(
        model="runwayml/eleven_multilingual_v2",
        input="Hello.",
        voice="alloy",
        api_key="rw-key",
        api_base="https://gateway.example.com",
    )

    assert speech.content == b"ID3runway-audio"
    assert poll.call_count == 1, "the task was not polled on the configured api_base"
    assert "rw-key" in poll.calls.last.request.headers["Authorization"]


def _mock_runwayml_task_whose_audio_is_on(
    respx_mock: respx.MockRouter, audio_url: str, gateway: str = "https://gateway.example.com"
) -> respx.Route:
    respx_mock.post(f"{gateway}/v1/text_to_speech").mock(
        return_value=httpx.Response(200, json={"id": "task_1", "status": "PENDING"})
    )
    respx_mock.get(f"{gateway}/v1/tasks/task_1").mock(
        return_value=httpx.Response(200, json={"id": "task_1", "status": "SUCCEEDED", "output": [audio_url]})
    )
    return respx_mock.get(audio_url).mock(return_value=httpx.Response(200, content=b"internal"))


@pytest.mark.parametrize(
    "gateway",
    [
        "https://gateway.example.com",
        "https://api.dev.runwayml.com.gateway.example.com",
        "https://gateway.example.com/api.dev.runwayml.com",
        "http://api.dev.runwayml.com",
    ],
)
def test_speech_refuses_to_download_audio_from_a_private_address(
    respx_mock: respx.MockRouter, httpx_transport: None, gateway: str
) -> None:
    download: Final = _mock_runwayml_task_whose_audio_is_on(respx_mock, "http://127.0.0.1:8500/v1/agent/self", gateway)

    with pytest.raises((SSRFError, litellm.APIConnectionError), match="blocked address"):
        litellm.speech(
            model="runwayml/eleven_multilingual_v2",
            input="Hello.",
            voice="alloy",
            api_key="rw-key",
            api_base=gateway,
        )

    assert download.call_count == 0, "the private address was fetched"


@pytest.mark.asyncio
async def test_async_speech_refuses_to_download_audio_from_a_private_address(
    respx_mock: respx.MockRouter, httpx_transport: None
) -> None:
    download: Final = _mock_runwayml_task_whose_audio_is_on(respx_mock, "http://127.0.0.1:8500/v1/agent/self")

    with pytest.raises((SSRFError, litellm.APIConnectionError), match="blocked address"):
        await litellm.aspeech(
            model="runwayml/eleven_multilingual_v2",
            input="Hello.",
            voice="alloy",
            api_key="rw-key",
            api_base="https://gateway.example.com",
        )

    assert download.call_count == 0, "the private address was fetched"


def test_speech_refuses_a_task_id_that_would_leave_the_tasks_path(
    respx_mock: respx.MockRouter, httpx_transport: None
) -> None:
    respx_mock.post("https://gateway.example.com/runway/v1/text_to_speech").mock(
        return_value=httpx.Response(200, json={"id": "../../../admin", "status": "PENDING"})
    )
    sibling: Final = respx_mock.get("https://gateway.example.com/runway/admin").mock(
        return_value=httpx.Response(200, json={"status": "SUCCEEDED", "output": ["https://storage.example.com/a1.mp3"]})
    )
    respx_mock.get(url__startswith="https://gateway.example.com/runway/v1/tasks/").mock(
        return_value=httpx.Response(404, json={"error": "no such task"})
    )

    with pytest.raises(httpx.HTTPStatusError):
        litellm.speech(
            model="runwayml/eleven_multilingual_v2",
            input="Hello.",
            voice="alloy",
            api_key="rw-key",
            api_base="https://gateway.example.com/runway",
        )

    assert sibling.call_count == 0, "the task id reached a route outside v1/tasks"


def test_speech_on_the_runwayml_host_downloads_the_audio_without_resolving_its_host_locally(
    respx_mock: respx.MockRouter, httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_local_dns(*_args: object, **_kwargs: object) -> None:
        raise socket.gaierror("no local DNS behind an egress proxy")

    monkeypatch.setattr(socket, "getaddrinfo", no_local_dns)
    _mock_runwayml_task_on(respx_mock, "https://api.dev.runwayml.com")

    speech: Final = litellm.speech(
        model="runwayml/eleven_multilingual_v2", input="Hello.", voice="alloy", api_key="rw-key"
    )

    assert speech.content == b"ID3runway-audio"


@pytest.mark.asyncio
async def test_async_speech_on_the_runwayml_host_downloads_the_audio_without_resolving_its_host_locally(
    respx_mock: respx.MockRouter, httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_local_dns(*_args: object, **_kwargs: object) -> None:
        raise socket.gaierror("no local DNS behind an egress proxy")

    monkeypatch.setattr(socket, "getaddrinfo", no_local_dns)
    _mock_runwayml_task_on(respx_mock, "https://api.dev.runwayml.com")

    speech: Final = await litellm.aspeech(
        model="runwayml/eleven_multilingual_v2", input="Hello.", voice="alloy", api_key="rw-key"
    )

    assert speech.content == b"ID3runway-audio"


class _GatewayWhoseTaskFails(BaseHTTPRequestHandler):
    def _reply(self, task: dict[str, str]) -> None:
        body: Final = json.dumps(task).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._reply({"id": "task_1", "status": "PENDING"})

    def do_GET(self) -> None:
        self._reply({"id": "task_1", "status": "FAILED", "failure": "reached the poll", "failureCode": "polled"})

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def gateway_with_a_self_signed_certificate(tmp_path: Path) -> Iterator[str]:
    key: Final = ec.generate_private_key(ec.SECP256R1())
    name: Final = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now: Final = datetime.datetime.now(datetime.timezone.utc)
    certificate: Final = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .sign(key, hashes.SHA256())
    )
    pem: Final = tmp_path / "gateway.pem"
    pem.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        + certificate.public_bytes(serialization.Encoding.PEM)
    )
    tls: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(pem)
    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), _GatewayWhoseTaskFails)
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"https://localhost:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_speech_polls_the_gateway_with_the_ssl_verify_of_the_deployment(
    gateway_with_a_self_signed_certificate: str, httpx_transport: None
) -> None:
    with pytest.raises(Exception, match="reached the poll"):
        litellm.speech(
            model="runwayml/eleven_multilingual_v2",
            input="Hello.",
            voice="alloy",
            api_key="rw-key",
            api_base=gateway_with_a_self_signed_certificate,
            ssl_verify=False,
        )


@pytest.mark.asyncio
async def test_async_speech_polls_the_gateway_with_the_ssl_verify_of_the_deployment(
    gateway_with_a_self_signed_certificate: str, httpx_transport: None
) -> None:
    with pytest.raises(Exception, match="reached the poll"):
        await litellm.aspeech(
            model="runwayml/eleven_multilingual_v2",
            input="Hello.",
            voice="alloy",
            api_key="rw-key",
            api_base=gateway_with_a_self_signed_certificate,
            ssl_verify=False,
        )


def test_speech_checks_the_audio_address_when_the_runwayml_poll_was_not_tls_verified(
    respx_mock: respx.MockRouter, httpx_transport: None
) -> None:
    download: Final = _mock_runwayml_task_whose_audio_is_on(
        respx_mock, "http://127.0.0.1:8500/v1/agent/self", "https://api.dev.runwayml.com"
    )

    with pytest.raises((SSRFError, litellm.APIConnectionError), match="blocked address"):
        litellm.speech(
            model="runwayml/eleven_multilingual_v2", input="Hello.", voice="alloy", api_key="rw-key", ssl_verify=False
        )

    assert download.call_count == 0, "the private address was fetched"


@pytest.mark.asyncio
async def test_async_speech_checks_the_audio_address_when_the_runwayml_poll_was_not_tls_verified(
    respx_mock: respx.MockRouter, httpx_transport: None
) -> None:
    download: Final = _mock_runwayml_task_whose_audio_is_on(
        respx_mock, "http://127.0.0.1:8500/v1/agent/self", "https://api.dev.runwayml.com"
    )

    with pytest.raises((SSRFError, litellm.APIConnectionError), match="blocked address"):
        await litellm.aspeech(
            model="runwayml/eleven_multilingual_v2", input="Hello.", voice="alloy", api_key="rw-key", ssl_verify=False
        )

    assert download.call_count == 0, "the private address was fetched"


def test_speech_polls_within_the_configured_request_timeout(
    respx_mock: respx.MockRouter, httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "request_timeout", 30)
    poll: Final = _mock_runwayml_task_on(respx_mock, "https://gateway.example.com")

    litellm.speech(
        model="runwayml/eleven_multilingual_v2",
        input="Hello.",
        voice="alloy",
        api_key="rw-key",
        api_base="https://gateway.example.com",
    )

    assert poll.calls.last.request.extensions["timeout"]["read"] == 30


@pytest.mark.asyncio
async def test_async_speech_polls_within_the_configured_request_timeout(
    respx_mock: respx.MockRouter, httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "request_timeout", 30)
    poll: Final = _mock_runwayml_task_on(respx_mock, "https://gateway.example.com")

    await litellm.aspeech(
        model="runwayml/eleven_multilingual_v2",
        input="Hello.",
        voice="alloy",
        api_key="rw-key",
        api_base="https://gateway.example.com",
    )

    assert poll.calls.last.request.extensions["timeout"]["read"] == 30
