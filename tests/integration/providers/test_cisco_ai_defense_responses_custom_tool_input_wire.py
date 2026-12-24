import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, gateway_from_environment, object_value
from integration._support.process import graceful_stop_seconds, owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 120)

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_MODEL: Final = "custom-tool-guarded"
_SENSITIVE: Final = "alice@example.com"
_CALL: Final[dict[str, JsonValue]] = {
    "type": "custom_tool_call",
    "id": "ctc_1",
    "call_id": "call_1",
    "name": "exec",
    "input": f"mail {_SENSITIVE}",
    "status": "completed",
}
_MESSAGE: Final[dict[str, JsonValue]] = {
    "type": "message",
    "id": "msg_1",
    "status": "completed",
    "role": "assistant",
    "content": [{"type": "output_text", "text": "Running it.", "annotations": []}],
}
_RESPONSE: Final[dict[str, JsonValue]] = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "model": "gpt-4.1",
    "status": "completed",
    "output": [_MESSAGE, _CALL],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}


@dataclass(frozen=True, slots=True)
class _Rig:
    gateway: Gateway
    vendor: Wire


def _provider_peer(_request: Request) -> Reply:
    return Reply(body=json.dumps(_RESPONSE).encode())


def _vendor_peer(request: Request) -> Reply:
    if _SENSITIVE not in request.body.decode():
        return Reply(body=json.dumps({"is_safe": True, "classifications": [], "severity": "NONE_SEVERITY"}).encode())
    verdict: Final = {
        "is_safe": False,
        "classifications": ["PRIVACY_VIOLATION"],
        "severity": "HIGH",
        "rules": [{"rule_name": "PII"}],
        "action": "redact",
        "sanitized_text": "mail [REDACTED]",
    }
    return Reply(body=json.dumps(verdict).encode())


def _config(directory: Path, provider_url: str, vendor_url: str) -> Path:
    stock: Final = _JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final[dict[str, JsonValue]] = {
        **stock,
        "model_list": [
            {
                "model_name": _MODEL,
                "litellm_params": {
                    "model": "openai/gpt-4.1",
                    "api_key": "synthetic-provider-key",
                    "api_base": f"{provider_url}/v1",
                },
            }
        ],
        "guardrails": [
            {
                "guardrail_name": "scan-replies",
                "litellm_params": {
                    "mode": "post_call",
                    "default_on": True,
                    "guardrail": "cisco_ai_defense",
                    "api_base": vendor_url,
                    "api_key": "synthetic-guardrail-key",
                },
            }
        ],
    }
    path: Final = directory / "custom-tool-guarded.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture(scope="module")
def guarded(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("custom-tool-guarded")
    with (
        wire_server(_provider_peer) as provider,
        wire_server(_vendor_peer) as vendor,
        gateway_from_environment() as gateway,
    ):
        config: Final = _config(directory, provider.url, vendor.url)
        with owned_proxy(gateway, directory, {}, config=config, workers=2) as owned:
            yield _Rig(owned, vendor)


def test_custom_tool_input_in_a_responses_reply_carries_the_cisco_redaction(guarded: _Rig) -> None:
    guarded.vendor.drain()
    body: Final[dict[str, JsonValue]] = {
        "model": _MODEL,
        "input": "mail the customer",
        "tools": [{"type": "custom", "name": "exec", "description": "Run a shell command."}],
    }
    headers: Final = {"Authorization": f"Bearer {guarded.gateway.key}"}
    response: Final = guarded.gateway.client.post("/v1/responses", json=body, headers=headers)
    assert response.status_code == 200, response.text
    scans: Final = [_JSON_OBJECT.validate_json(request.body)["messages"] for request in guarded.vendor.drain()]
    assert scans == [
        [{"role": "assistant", "content": _CALL["input"]}],
        [{"role": "user", "content": "mail the customer"}, {"role": "assistant", "content": "Running it."}],
    ]
    output: Final = _JSON_OBJECT.validate_json(response.content)["output"]
    assert isinstance(output, list), output
    message, call = (object_value(item) for item in output)
    assert object_value(message["content"][0])["text"] == "Running it."
    assert (call["type"], call["input"]) == ("custom_tool_call", "mail [REDACTED]")
