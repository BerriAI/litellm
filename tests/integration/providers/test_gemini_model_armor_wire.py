import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from integration._support.client import JSON_OBJECT, Gateway, gateway_from_environment
from integration._support.process import graceful_stop_seconds, owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 120)

_MODEL: Final = "gemini-3.8-flash"
_PROMPT: Final = "Explain why the sky appears blue in two short sentences."
_BLOCK_INPUT: Final = "Synthetic input that the test policy blocks."
_BLOCK_OUTPUT: Final = "Synthetic output that the test policy blocks."
_REPLY: Final = (
    "Air scatters sunlight.",
    " Blue light scatters more readily than red light.",
)
_PROJECT: Final = "synthetic-project"
_TEMPLATE_PATH: Final = f"/v1/projects/{_PROJECT}/locations/us-central1/templates/synthetic"


@dataclass(frozen=True, slots=True)
class _Rig:
    proxy: Gateway
    armor: Wire
    gemini: Wire


def _armor(request: Request) -> Reply:
    if request.target == "/token":
        return Reply(body=b'{"access_token":"synthetic-token","expires_in":3600,"token_type":"Bearer"}')
    assert request.headers["authorization"] == "Bearer synthetic-token"
    payload: Final = JSON_OBJECT.validate_json(request.body)
    if any(
        payload.get(key) == {"text": text}
        for key, text in (("userPromptData", _BLOCK_INPUT), ("modelResponseData", _BLOCK_OUTPUT))
    ):
        return Reply(
            body=b'{"sanitizationResult":{"filterResults":{"rai":{"raiFilterResult":{"matchState":"MATCH_FOUND"}}}}}'
        )
    return Reply(body=b'{"sanitizationResult":{"filterMatchState":"NO_MATCH_FOUND"}}')


def _document(texts: tuple[str, ...]) -> dict[str, JsonValue]:
    return {"candidates": [{"index": 0, "content": {"role": "model", "parts": [{"text": text} for text in texts]}}]}


def _gemini(request: Request) -> Reply:
    contents: Final = JSON_OBJECT.validate_json(request.body).get("contents")
    texts: Final = (_BLOCK_OUTPUT,) if contents == _prompt("Request a policy-blocked output.") else _REPLY
    assert ":streamGenerateContent" in request.target
    return Reply(
        content_type="text/event-stream",
        chunks=tuple(f"data: {json.dumps(_document((text,)))}\n\n".encode() for text in texts),
    )


def _prompt(text: str) -> list[JsonValue]:
    return [{"role": "user", "parts": [{"text": text}]}]


def _config(directory: Path, armor: Wire, gemini: Wire) -> Path:
    private_key: Final = (
        rsa.generate_private_key(public_exponent=65537, key_size=2048)
        .private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        .decode()
    )
    armor_settings: Final = {
        "guardrail": "model_armor",
        "default_on": True,
        "project_id": _PROJECT,
        "location": "us-central1",
        "template_id": "synthetic",
        "api_endpoint": armor.url,
        "credentials": json.dumps(
            {
                "type": "service_account",
                "client_email": f"synthetic@{_PROJECT}.iam.gserviceaccount.com",
                "private_key": private_key,
                "token_uri": f"{armor.url}/token",
            }
        ),
    }
    stock: Final = JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final = directory / "gemini-model-armor.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                **stock,
                "model_list": [
                    {
                        "model_name": _MODEL,
                        "litellm_params": {
                            "model": f"gemini/{_MODEL}",
                            "api_base": gemini.url,
                            "api_key": "synthetic-provider-key",
                        },
                    }
                ],
                "guardrails": [
                    {
                        "guardrail_name": name,
                        "litellm_params": {**armor_settings, "mode": mode},
                    }
                    for name, mode in (("Model Armor Input", "pre_call"), ("Model Armor Output", "post_call"))
                ],
            }
        )
    )
    return config


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("gemini-model-armor")
    with (
        gateway_from_environment() as gateway,
        wire_server(_armor) as armor,
        wire_server(_gemini) as gemini,
        owned_proxy(gateway, directory, {}, config=_config(directory, armor, gemini), workers=2) as proxy,
    ):
        yield _Rig(proxy, armor, gemini)


def test_model_armor_scans_both_directions_on_native_gemini_stream(rig: _Rig) -> None:
    prompt: Final = _prompt(_PROMPT)
    response: Final = rig.proxy.request(
        "POST", f"/v1beta/models/{_MODEL}:streamGenerateContent?alt=sse", {"contents": prompt}
    )
    requests: Final = rig.gemini.drain()
    scans: Final = tuple(request for request in rig.armor.drain() if request.target != "/token")
    assert len(requests) == 1, (requests, response.text)
    assert JSON_OBJECT.validate_json(requests[0].body)["contents"] == prompt
    assert response.status_code == 200, response.text
    assert tuple(request.target for request in scans) == (
        f"{_TEMPLATE_PATH}:sanitizeUserPrompt",
        f"{_TEMPLATE_PATH}:sanitizeModelResponse",
    )
    inputs, outputs = (JSON_OBJECT.validate_json(request.body) for request in scans)
    assert inputs == {"userPromptData": {"text": _PROMPT}}
    assert outputs == {"modelResponseData": {"text": "".join(_REPLY)}}
    assert tuple(
        JSON_OBJECT.validate_json(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ) == tuple(_document((text,)) for text in _REPLY)


def test_native_gemini_stream_model_armor_returns_google_errors_without_forwarding_blocked_content(rig: _Rig) -> None:
    path: Final = f"/v1beta/models/{_MODEL}:streamGenerateContent?alt=sse"
    input_block: Final = rig.proxy.request("POST", path, {"contents": _prompt(_BLOCK_INPUT)})
    output_prompt: Final = _prompt("Request a policy-blocked output.")
    output_block: Final = rig.proxy.request("POST", path, {"contents": output_prompt})
    (upstream,) = rig.gemini.drain()
    assert JSON_OBJECT.validate_json(upstream.body)["contents"] == output_prompt
    for response, message in (
        (input_block, "Content blocked by Model Armor"),
        (output_block, "Streaming response blocked by Model Armor"),
    ):
        assert response.status_code == 400, response.text
        assert response.json() == {"error": {"code": 400, "message": message, "status": "INVALID_ARGUMENT"}}
    assert tuple(scan.target for scan in rig.armor.drain() if scan.target != "/token") == (
        f"{_TEMPLATE_PATH}:sanitizeUserPrompt",
        f"{_TEMPLATE_PATH}:sanitizeUserPrompt",
        f"{_TEMPLATE_PATH}:sanitizeModelResponse",
    )
