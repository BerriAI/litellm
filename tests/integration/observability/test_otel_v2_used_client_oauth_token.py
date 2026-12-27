import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment, list_value, object_value
from integration._support.otlp_sink import Span, owned_sinks, recorded_spans
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.shares_worker_state

CLIENT_OAUTH_TOKEN: Final = "-".join(("sk", "ant", "oat01", "integration-otel-span-credential"))
DEPLOYMENT_API_KEY: Final = "integration-anthropic-key"
ATTRIBUTE: Final = "litellm.used_client_oauth_token"


def _anthropic_message(_: Request) -> Reply:
    return Reply(
        body=json.dumps(
            {
                "id": f"msg_{uuid.uuid4().hex}",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-4-7",
                "content": [{"type": "text", "text": "credential attribution"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 5, "output_tokens": 3},
            }
        ).encode()
    )


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    sink: str
    model: str
    upstream: Wire


def _config(upstream: Wire, sink: str, model: str) -> dict[str, JsonValue]:
    base: Final = object_value(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    return {
        **base,
        "model_list": [
            *list_value(base.get("model_list") or []),
            {
                "model_name": model,
                "litellm_params": {
                    "model": "anthropic/claude-opus-4-7",
                    "api_key": DEPLOYMENT_API_KEY,
                    "api_base": upstream.url,
                },
            },
        ],
        "general_settings": {**object_value(base["general_settings"]), "forward_client_headers_to_llm_api": True},
        "litellm_settings": {**object_value(base["litellm_settings"]), "cache": False, "callbacks": ["otel"]},
        "callback_settings": {"otel": {"exporter": "http/json", "endpoint": sink, "use_simple_processor": True}},
    }


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("otel-v2-used-client-oauth-token")
    model: Final = "oauth-attribution-" + uuid.uuid4().hex[:12]
    with wire_server(_anthropic_message) as upstream, owned_sinks(directory / "sinks") as sinks:
        path: Final = directory / "config.yaml"
        path.write_text(yaml.safe_dump(_config(upstream, sinks.operator, model)))
        with (
            gateway_from_environment() as gateway,
            owned_proxy_process(gateway, directory, {"LITELLM_OTEL_V2": "1"}, config=path, workers=2) as owned,
        ):
            yield Rig(owned.gateway, sinks.operator, model, upstream)


def _generation_span(rig: Rig, call_id: str) -> Span:
    found: Final = eventually(
        lambda: tuple(
            span
            for span in recorded_spans(rig.sink)[1]
            if span["attributes"].get("litellm.call_id") == call_id and "gen_ai.operation.name" in span["attributes"]
        ),
        lambda spans: len(spans) >= 1,
        seconds=30,
    )
    assert len(found) == 1, found
    return found[0]


@pytest.mark.parametrize("client_oauth", (True, False), ids=("client_oauth_token", "deployment_api_key"))
def test_a_v2_generation_span_says_whether_the_call_used_the_client_oauth_token(rig: Rig, client_oauth: bool) -> None:
    rig.upstream.drain()
    response: Final = rig.proxy.request(
        "POST",
        "/v1/messages",
        {"model": rig.model, "max_tokens": 16, "messages": [{"role": "user", "content": "who pays for this call"}]},
        headers={
            "anthropic-version": "2023-06-01",
            **(
                {"x-litellm-api-key": f"Bearer {rig.proxy.key}", "Authorization": f"Bearer {CLIENT_OAUTH_TOKEN}"}
                if client_oauth
                else {}
            ),
        },
    )
    assert response.status_code == 200, response.text

    (sent,) = rig.upstream.drain()
    if client_oauth:
        assert sent.headers.get("authorization") == f"Bearer {CLIENT_OAUTH_TOKEN}", dict(sent.headers)
    else:
        assert sent.headers.get("x-api-key") == DEPLOYMENT_API_KEY, dict(sent.headers)

    span: Final = _generation_span(rig, response.headers["x-litellm-call-id"])
    assert span["attributes"].get(ATTRIBUTE) is client_oauth, span
