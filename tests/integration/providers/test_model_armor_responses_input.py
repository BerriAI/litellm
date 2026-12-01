import base64
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from integration._support.client import Gateway, gateway_from_environment
from integration._support.process import graceful_stop_seconds, owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from integration.providers._cache_control_marks_support import anthropic_deployment, anthropic_peer
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_GUARDRAIL: Final = "responses-model-armor-input"
_TOKEN: Final = "/token"
_SCAN: Final = "/v1/projects/synthetic/locations/us/templates/responses:sanitizeUserPrompt"
_MODEL: Final = "model-armor-responses"
_TEXT: Final = "What makes a rainbow?"
_FLAGGED_TEXT: Final = "A prompt flagged by the test template"
_FLAGGED_FILE: Final = base64.b64encode(_FLAGGED_TEXT.encode()).decode()
_FLAGGED_FILE_SCAN: Final = {"userPromptData": {"byteItem": {"byteDataType": "TXT", "byteData": _FLAGGED_FILE}}}


@dataclass(frozen=True, slots=True)
class _Rig:
    gateway: Gateway
    armor: Wire


def _armor_peer(request: Request) -> Reply:
    if request.target == _TOKEN:
        return Reply(body=b'{"access_token":"synthetic-google-token","expires_in":3600,"token_type":"Bearer"}')
    if request.target == _SCAN:
        if _OBJECT.validate_json(request.body) in ({"userPromptData": {"text": _FLAGGED_TEXT}}, _FLAGGED_FILE_SCAN):
            return Reply(
                body=b'{"sanitizationResult":{"filterMatchState":"MATCH_FOUND","filterResults":'
                b'{"piAndJailbreak":{"piAndJailbreakFilterResult":{"matchState":"MATCH_FOUND"}}}}}'
            )
        return Reply(body=b'{"sanitizationResult":{"filterMatchState":"NO_MATCH_FOUND"}}')
    return Reply(status=404)


def _config(directory: Path, provider_url: str, armor_url: str) -> Path:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    credentials: Final = json.dumps(
        {
            "type": "service_account",
            "client_email": "synthetic@synthetic.iam.gserviceaccount.com",
            "private_key": private_key.decode(),
            "token_uri": armor_url + _TOKEN,
        }
    )
    stock: Final = _OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final = {
        **stock,
        "model_list": [anthropic_deployment(_MODEL, provider_url)],
        "guardrails": [
            {
                "guardrail_name": _GUARDRAIL,
                "litellm_params": {
                    "guardrail": "model_armor",
                    "mode": "pre_call",
                    "default_on": True,
                    "project_id": "synthetic",
                    "location": "us",
                    "template_id": "responses",
                    "api_endpoint": armor_url,
                    "credentials": credentials,
                },
            }
        ],
    }
    path: Final = directory / "model-armor-responses.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture(scope="module")
def model_armor_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("model-armor-responses")
    with (
        wire_server(anthropic_peer) as provider,
        wire_server(_armor_peer) as armor,
        gateway_from_environment() as gateway,
    ):
        with owned_proxy(
            gateway, directory, {}, config=_config(directory, provider.url, armor.url), workers=2
        ) as owned:
            yield _Rig(owned, armor)


@pytest.mark.parametrize("stream", (False, True), ids=("json", "stream"))
@pytest.mark.parametrize("shape", ("string", "item", "text_part"))
@pytest.mark.parametrize("text, expected_status", ((_TEXT, 200), (_FLAGGED_TEXT, 400)), ids=("clean", "flagged"))
def test_model_armor_scans_responses_input(
    model_armor_rig: _Rig, shape: Literal["string", "item", "text_part"], stream: bool, text: str, expected_status: int
) -> None:
    inputs: Final[dict[str, JsonValue]] = {
        "string": text,
        "item": [{"role": "user", "content": text}],
        "text_part": [{"role": "user", "content": [{"type": "input_text", "text": text}]}],
    }
    gateway: Final = model_armor_rig.gateway
    response: Final = gateway.request(
        "POST",
        "/v1/responses",
        {"model": _MODEL, "input": inputs[shape], "stream": stream, "max_output_tokens": 64},
    )

    assert [_OBJECT.validate_json(r.body) for r in model_armor_rig.armor.drain() if r.target == _SCAN] == [
        {"userPromptData": {"text": text}}
    ]
    assert response.status_code == expected_status, response.text
    assert response.headers.get("x-litellm-applied-guardrails") == _GUARDRAIL


@pytest.mark.parametrize("stream", (False, True), ids=("json", "stream"))
def test_model_armor_blocks_flagged_responses_file(model_armor_rig: _Rig, stream: bool) -> None:
    part: Final = {
        "type": "input_file",
        "filename": "prompt.txt",
        "file_data": f"data:text/plain;base64,{_FLAGGED_FILE}",
    }
    response: Final = model_armor_rig.gateway.request(
        "POST",
        "/v1/responses",
        {"model": _MODEL, "input": [{"role": "user", "content": [part]}], "stream": stream, "max_output_tokens": 64},
    )

    assert [_OBJECT.validate_json(r.body) for r in model_armor_rig.armor.drain() if r.target == _SCAN] == [
        _FLAGGED_FILE_SCAN
    ]
    assert response.status_code == 400, response.text
    assert response.headers.get("x-litellm-applied-guardrails") == _GUARDRAIL
