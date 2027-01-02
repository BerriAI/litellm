import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final
from urllib.parse import urlsplit

import httpx
import pytest
import yaml
from integration._support.client import Gateway, gateway_from_environment, list_value, object_value
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_MODEL: Final = "batch-model"


def _scanner_reply(request: Request) -> Reply:
    if b"scanner-outage" in request.body:
        return Reply(status=503, body=b"{}")
    if b"forbidden" in request.body:
        return Reply(body=b'{"action": "BLOCKED", "blocked_reason": "synthetic batch block"}')
    return Reply(body=b'{"action": "NONE"}')


def _provider_reply(_request: Request) -> Reply:
    uploaded: Final = {
        "id": "file-synthetic",
        "object": "file",
        "bytes": 1,
        "created_at": 1700000000,
        "filename": "input.jsonl",
        "purpose": "batch",
        "status": "processed",
    }
    return Reply(body=json.dumps(uploaded).encode())


@dataclass(frozen=True, slots=True)
class _Rig:
    proxy: Gateway
    provider: Wire


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("batch-upload-guardrail")
    config: Final = directory / "config.yaml"
    with wire_server(_scanner_reply) as scanner, wire_server(_provider_reply) as provider:
        config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [
                        {
                            "model_name": _MODEL,
                            "litellm_params": {
                                "model": "openai/gpt-5.4-mini",
                                "api_base": f"{provider.url}/v1",
                                "api_key": "synthetic-provider-key",
                            },
                        }
                    ],
                    "general_settings": {"master_key": "os.environ/LITELLM_MASTER_KEY"},
                    "router_settings": {"num_retries": 0, "disable_cooldowns": True},
                    "guardrails": [
                        {
                            "guardrail_name": "batch-scanner",
                            "litellm_params": {
                                "guardrail": "generic_guardrail_api",
                                "mode": "pre_call",
                                "default_on": True,
                                "api_base": scanner.url,
                                "api_key": "synthetic-scanner-key",
                            },
                        }
                    ],
                }
            )
        )
        with gateway_from_environment() as shared, owned_proxy(shared, directory, {}, config=config) as proxy:
            yield _Rig(proxy, provider)


def _record(custom_id: str, text: str) -> bytes:
    body: Final = {"model": _MODEL, "messages": [{"role": "user", "content": text}]}
    record: Final = {"custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": body}
    return json.dumps(record).encode() + b"\n"


def _upload(rig: _Rig, *records: bytes) -> tuple[httpx.Response, tuple[bytes, ...]]:
    rig.provider.drain()
    response: Final = rig.proxy.request_multipart(
        "/v1/files",
        {"purpose": "batch", "target_model_names": _MODEL},
        {"file": ("input.jsonl", b"".join(records), "application/jsonl")},
    )
    sent: Final = tuple(
        request.body
        for request in rig.provider.drain()
        if (request.method, urlsplit(request.target).path) == ("POST", "/v1/files")
    )
    return response, sent


def test_a_blocked_batch_record_is_dropped_and_the_rest_is_submitted(rig: _Rig) -> None:
    response, sent = _upload(rig, _record("clean", "hello"), _record("blocked", "forbidden words"))
    assert response.status_code == 200, response.text
    report: Final = object_value(_JSON_OBJECT.validate_json(response.content)["litellm_batch_guardrail"])
    (dropped,) = map(object_value, list_value(report["modified_records"]))
    assert (report["submitted_records"], dropped["custom_id"], dropped["action"]) == (1, "blocked", "dropped"), report
    (submitted,) = sent
    assert b"hello" in submitted and b"forbidden" not in submitted


def test_a_batch_upload_the_guardrail_could_not_check_is_not_submitted(rig: _Rig) -> None:
    response, sent = _upload(rig, _record("clean", "hello"), _record("unchecked", "scanner-outage"))
    assert response.status_code == 500, response.text
    assert sent == ()
