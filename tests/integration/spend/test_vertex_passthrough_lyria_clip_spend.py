import base64
import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

import pytest
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.forward_proxy import tunnelling_forward_proxy
from integration._support.process import graceful_stop_seconds, owned_proxy
from integration._support.tls import server_context, write_self_signed_cert
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 120)

_MODEL: Final = "lyria-3-clip-preview"
_PROJECT: Final = "caller-project"
_HOST: Final = "aiplatform.googleapis.com"
_SILENT_PROMPT: Final = "return no audio"
_COST_MAP: Final = Path("litellm/model_prices_and_context_window_backup.json")
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_CLIP: Final = base64.b64encode(b"ID3 scripted mp3 frames").decode()
_CAPTION: Final = {"text": "Caption: a short scripted acoustic guitar piece.\nBPM: 90.0"}


def _generate_content_reply(prompt_is_silent: bool) -> bytes:
    audio: Final = [] if prompt_is_silent else [{"inlineData": {"mimeType": "audio/mpeg", "data": _CLIP}}]
    return json.dumps(
        {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "<instrumental>"}, _CAPTION, *audio]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "candidatesTokenCount": 533,
                "totalTokenCount": 533,
                "trafficType": "ON_DEMAND",
                "candidatesTokensDetails": [{"modality": "AUDIO", "tokenCount": 533}],
            },
            "modelVersion": _MODEL,
            "createTime": "2026-12-02T19:48:12.070676Z",
            "responseId": "scripted-lyria-response",
        }
    ).encode()


def _interactions_reply(prompt_is_silent: bool) -> bytes:
    audio: Final = [] if prompt_is_silent else [{"data": _CLIP, "mime_type": "audio/mpeg", "type": "audio"}]
    return json.dumps(
        {
            "status": "completed",
            "outputs": [{"text": "[0.0:] scripted lyrics", "type": "text"}, {**_CAPTION, "type": "text"}, *audio],
            "role": "model",
            "created": "2026-12-02T19:48:32Z",
            "updated": "2026-12-02T19:48:32Z",
            "service_tier": "standard",
            "object": "interaction",
            "model": _MODEL,
        }
    ).encode()


def _vertex(request: Request) -> Reply:
    silent: Final = _SILENT_PROMPT.encode() in request.body
    if request.target == f"/v1beta1/projects/{_PROJECT}/locations/global/interactions":
        return Reply(body=_interactions_reply(silent))
    generate_content: Final = f"/v1/projects/{_PROJECT}/locations/global/publishers/google/models/{_MODEL}"
    assert request.target == f"{generate_content}:generateContent", request.target
    return Reply(body=_generate_content_reply(silent))


def _port(url: str) -> int:
    port: Final = urlsplit(url).port
    assert port is not None, url
    return port


def _clip_price() -> float:
    row: Final = _JSON_OBJECT.validate_python(_JSON_OBJECT.validate_json(_COST_MAP.read_bytes())[f"vertex_ai/{_MODEL}"])
    price: Final = row.get("output_cost_per_image")
    assert isinstance(price, int | float) and price > 0, row
    return float(price)


@pytest.fixture(scope="module")
def proxy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("vertex-passthrough-lyria")
    certificate: Final = write_self_signed_cert(directory, (_HOST,))
    with (
        wire_server(_vertex, tls=server_context(*certificate)) as vertex,
        tunnelling_forward_proxy(_port(vertex.url)) as tunnel,
        gateway_from_environment() as base,
        owned_proxy(
            base,
            directory,
            {
                "HTTPS_PROXY": tunnel.url,
                "NO_PROXY": "127.0.0.1,localhost",
                "AIOHTTP_TRUST_ENV": "True",
                "SSL_VERIFY": "False",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            },
            workers=2,
        ) as proxy,
    ):
        yield proxy


def _generate_content(prompt: str) -> tuple[str, Mapping[str, JsonValue]]:
    return (
        f"/vertex_ai/v1/projects/{_PROJECT}/locations/global/publishers/google/models/{_MODEL}:generateContent",
        {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["AUDIO", "TEXT"]},
        },
    )


def _interaction(prompt: str) -> tuple[str, Mapping[str, JsonValue]]:
    return f"/vertex_ai/v1beta1/projects/{_PROJECT}/locations/global/interactions", {"model": _MODEL, "input": prompt}


def _spend_row(proxy: Gateway, key: str, path: str, body: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    response: Final = proxy.client.post(
        path, json=body, headers={"x-litellm-api-key": f"Bearer {key}", "Authorization": "Bearer caller-google-token"}
    )
    assert response.status_code == 200, response.text
    assert _CLIP in response.text or _SILENT_PROMPT in json.dumps(body), response.text
    rows: Final = eventually(
        lambda: proxy.rows(
            'SELECT spend, model, custom_llm_provider FROM "LiteLLM_SpendLogs" WHERE request_id=%s',
            (response.headers["x-litellm-call-id"],),
        ),
        lambda found: len(found) == 1,
        seconds=70,
    )
    return rows[0]


@pytest.mark.parametrize("request_for", [_generate_content, _interaction], ids=["generateContent", "interactions"])
def test_vertex_passthrough_lyria_bills_the_registered_price_per_clip_returned(
    proxy: Gateway, request_for: Callable[[str], tuple[str, Mapping[str, JsonValue]]]
) -> None:
    with proxy.scenario() as scenario:
        key: Final = scenario.key()
        with_clip: Final = _spend_row(proxy, key, *request_for("A short instrumental acoustic guitar piece."))
        without_clip: Final = _spend_row(proxy, key, *request_for(_SILENT_PROMPT))
    assert with_clip == {
        "spend": pytest.approx(_clip_price()),
        "model": _MODEL,
        "custom_llm_provider": "vertex_ai",
    }
    assert without_clip["spend"] == 0
