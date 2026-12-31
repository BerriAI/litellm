import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, gateway_from_environment
from integration._support.forward_proxy import tunnelling_forward_proxy
from integration._support.process import graceful_stop_seconds, owned_proxy
from integration._support.tls import server_context, write_self_signed_cert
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
_RESPONSE: Final[dict[str, JsonValue]] = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "model": "gpt-4.1",
    "status": "completed",
    "output": [_CALL],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}


@dataclass(frozen=True, slots=True)
class _Rig:
    gateway: Gateway
    vendor: Wire


def _provider_peer(request: Request) -> Reply:
    if _JSON_OBJECT.validate_json(request.body).get("stream") is not True:
        return Reply(body=json.dumps(_RESPONSE).encode())
    event: Final = {"type": "response.completed", "sequence_number": 1, "response": _RESPONSE}
    return Reply(
        body=f"event: response.completed\ndata: {json.dumps(event)}\n\n".encode(), content_type="text/event-stream"
    )


def _vendor_peer(request: Request) -> Reply:
    if request.target.endswith("/oauth2/v2.0/token"):
        return Reply(body=json.dumps({"access_token": "synthetic-token", "expires_in": 3599}).encode())
    if _SENSITIVE not in request.body.decode():
        return Reply(body=json.dumps({"value": [], "policyActions": []}).encode())
    block: Final = {"@odata.type": "#microsoft.graph.restrictAccessAction", "restrictionAction": "block"}
    return Reply(body=json.dumps({"protectionScopeState": "notModified", "policyActions": [block]}).encode())


def _config(directory: Path, provider_url: str) -> Path:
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
                    "guardrail": "microsoft_purview",
                    "tenant_id": "synthetic-tenant",
                    "client_id": "synthetic-client",
                    "client_secret": "synthetic-client-secret",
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
    cert, key = write_self_signed_cert(directory, ("login.microsoftonline.com", "graph.microsoft.com"))
    with (
        wire_server(_provider_peer) as provider,
        wire_server(_vendor_peer, tls=server_context(cert, key)) as vendor,
        tunnelling_forward_proxy(int(vendor.url.rsplit(":", 1)[1])) as tunnel,
        gateway_from_environment() as gateway,
    ):
        environment: Final = {
            "HTTPS_PROXY": tunnel.url,
            "NO_PROXY": "127.0.0.1,localhost",
            "SSL_CERT_FILE": str(cert),
        }
        config: Final = _config(directory, provider.url)
        with owned_proxy(gateway, directory, environment, config=config, workers=2) as owned:
            yield _Rig(owned, vendor)


@pytest.mark.parametrize("stream", (False, True), ids=("non-streaming", "streaming"))
def test_custom_tool_input_in_a_responses_reply_is_withheld_when_purview_blocks_it(guarded: _Rig, stream: bool) -> None:
    guarded.vendor.drain()
    body: Final[dict[str, JsonValue]] = {
        "model": _MODEL,
        "input": "mail the customer",
        "tools": [{"type": "custom", "name": "exec", "description": "Run a shell command."}],
        "stream": stream,
    }
    headers: Final = {"Authorization": f"Bearer {guarded.gateway.key}"}
    response: Final = guarded.gateway.client.post("/v1/responses", json=body, headers=headers)
    assert _SENSITIVE not in response.text
    assert "Content blocked by policy" in response.text
    scans: Final = [request for request in guarded.vendor.drain() if request.target.endswith("/processContent")]
    assert len(scans) == 1 and _SENSITIVE in scans[0].body.decode(), scans
