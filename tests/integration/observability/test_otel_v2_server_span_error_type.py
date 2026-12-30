import json
import time
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment, list_value, object_value
from integration._support.otlp_sink import Span, owned_sinks, recorded_spans
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.shares_worker_state

_SERVER: Final = 2
_ERROR: Final = 2
_SLOW: Final = "slow"
_UPSTREAM_STATUSES: Final = (400, 429, 500)
_MESSAGES: Final[JsonValue] = [{"role": "user", "content": "fail upstream"}]
_CHAT: Final[Mapping[str, JsonValue]] = {"messages": _MESSAGES}


def _fail(request: Request) -> Reply:
    model: Final = json.loads(request.body)["model"]
    if model == _SLOW:
        time.sleep(3)
        return Reply(status=500)
    status: Final = int(model.removeprefix("status-"))
    return Reply(status=status, body=json.dumps({"error": {"message": f"upstream said {status}"}}).encode())


_REPLACED: Final = "replace-this-error"
_REPLACE_ERROR_CALLBACK: Final = f"""
from fastapi import HTTPException
from litellm.integrations.custom_logger import CustomLogger

class ReplaceError(CustomLogger):
    async def async_post_call_failure_hook(self, request_data, original_exception, user_api_key_dict, traceback_str=None):
        if "{_REPLACED}" in str(request_data):
            return HTTPException(400, "Request blocked by policy")

hook = ReplaceError()
"""


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    sink: str


def _config(upstream: str, sink: str) -> dict[str, JsonValue]:
    base: Final = object_value(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    return {
        **base,
        "model_list": [
            *list_value(base.get("model_list") or []),
            *(
                {
                    "model_name": name,
                    "litellm_params": {
                        "model": f"openai/{name}",
                        "api_key": "synthetic-openai-key",
                        "api_base": f"{upstream}/v1",
                        "timeout": 1 if name == _SLOW else 30,
                    },
                }
                for name in (_SLOW, *(f"status-{status}" for status in _UPSTREAM_STATUSES))
            ),
        ],
        "router_settings": {
            **object_value(base.get("router_settings") or {}),
            "num_retries": 0,
            "disable_cooldowns": True,
        },
        "litellm_settings": {
            **object_value(base["litellm_settings"]),
            "cache": False,
            "callbacks": ["otel", "replace_error.hook"],
        },
        "guardrails": [
            {
                "guardrail_name": "tripwire-filter",
                "litellm_params": {
                    "guardrail": "litellm_content_filter",
                    "mode": "pre_call",
                    "default_on": True,
                    "blocked_words": [{"keyword": "tripwire", "action": "BLOCK"}],
                },
            }
        ],
        "callback_settings": {"otel": {"exporter": "http/json", "endpoint": sink, "use_simple_processor": True}},
    }


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("otel-v2-server-span-error-type")
    with wire_server(_fail) as upstream, owned_sinks(directory / "sinks") as sinks:
        config: Final = directory / "config.yaml"
        config.write_text(yaml.safe_dump(_config(upstream.url, sinks.operator)))
        (directory / "replace_error.py").write_text(_REPLACE_ERROR_CALLBACK)
        with (
            gateway_from_environment() as gateway,
            owned_proxy(gateway, directory, {"LITELLM_OTEL_V2": "1"}, config=config, workers=2) as proxy,
        ):
            yield Rig(proxy, sinks.operator)


def _trace_headers(trace_id: str) -> dict[str, str]:
    return {"traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01"}


def _spans(sink: str, trace_id: str) -> tuple[Span, ...]:
    return tuple(span for span in recorded_spans(sink)[1] if span["trace_id"] == trace_id)


def _server_span(spans: tuple[Span, ...]) -> Span:
    (server,) = (span for span in spans if span["kind"] == _SERVER)
    return server


@pytest.mark.parametrize(
    ("path", "model", "body", "error_type"),
    (
        pytest.param("/v1/chat/completions", "status-429", _CHAT, "RateLimitError", id="chat-429"),
        pytest.param("/v1/chat/completions", "status-500", _CHAT, "InternalServerError", id="chat-500"),
        pytest.param("/v1/chat/completions", "status-400", _CHAT, "BadRequestError", id="chat-400"),
        pytest.param("/v1/chat/completions", _SLOW, _CHAT, "Timeout", id="chat-timeout"),
        pytest.param("/v1/chat/completions", "status-429", {**_CHAT, "stream": True}, "RateLimitError", id="stream"),
        pytest.param("/v1/messages", "status-429", {**_CHAT, "max_tokens": 16}, "RateLimitError", id="messages"),
        pytest.param("/v1/responses", "status-429", {"input": "fail upstream"}, "RateLimitError", id="responses"),
        pytest.param("/v1/moderations", "status-429", {"input": "fail upstream"}, "RateLimitError", id="moderations"),
    ),
)
def test_server_span_keeps_the_provider_error_class(
    rig: Rig, path: str, model: str, body: Mapping[str, JsonValue], error_type: str
) -> None:
    trace_id: Final = uuid.uuid4().hex
    response: Final = rig.proxy.request("POST", path, {"model": model, **body}, headers=_trace_headers(trace_id))
    assert response.status_code >= 400, response.text
    spans: Final = eventually(
        lambda: _spans(rig.sink, trace_id),
        lambda found: (
            any(span["kind"] == _SERVER for span in found)
            and any("gen_ai.operation.name" in span["attributes"] for span in found)
        ),
        seconds=30,
    )
    server: Final = _server_span(spans)
    llm: Final = next(span for span in spans if "gen_ai.operation.name" in span["attributes"])
    assert (server["attributes"].get("error.type"), llm["attributes"].get("error.type")) == (error_type, error_type)
    assert server["attributes"]["litellm.provider.error.code"] == str(response.status_code)
    assert server.get("status_code") == _ERROR


@pytest.mark.parametrize(
    ("refused", "reason"),
    (("spent-key", "Budget has been exceeded"), ("malformed-body", "JSON")),
)
def test_server_span_of_a_request_that_failed_auth_or_parsing_stays_a_proxy_exception(
    rig: Rig, refused: str, reason: str
) -> None:
    trace_id: Final = uuid.uuid4().hex
    key: Final = (
        str(rig.proxy.post("/key/generate", {"max_budget": 0})["key"]) if refused == "spent-key" else rig.proxy.key
    )
    response: Final = rig.proxy.client.post(
        "/v1/chat/completions",
        content="{" if refused == "malformed-body" else json.dumps({"model": "status-429", **_CHAT}),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", **_trace_headers(trace_id)},
    )
    assert response.status_code >= 400, response.text
    assert reason in response.text
    server: Final = _server_span(
        eventually(
            lambda: _spans(rig.sink, trace_id),
            lambda found: any(span["kind"] == _SERVER for span in found),
            seconds=30,
        )
    )
    assert server["attributes"]["error.type"] == "ProxyException", response.text
    assert server["attributes"]["error.message"] == response.json()["error"]["message"]
    assert server["attributes"]["litellm.provider.error.code"] == str(response.status_code)
    assert server.get("status_code") == _ERROR


def _prompt(path: str, text: str) -> Mapping[str, JsonValue]:
    if path == "/v1/responses":
        return {"input": text}
    return {"messages": [{"role": "user", "content": text}], "max_tokens": 16}


def _assert_server_span_describes_the_response(
    rig: Rig, path: str, body: Mapping[str, JsonValue], client_message: str
) -> None:
    trace_id: Final = uuid.uuid4().hex
    response: Final = rig.proxy.request("POST", path, body, headers=_trace_headers(trace_id))
    assert response.status_code == 400, response.text
    assert client_message in response.json()["error"]["message"]
    server: Final = _server_span(
        eventually(
            lambda: _spans(rig.sink, trace_id),
            lambda found: any(span["kind"] == _SERVER for span in found),
            seconds=30,
        )
    )
    assert server["attributes"]["error.type"] == "ProxyException"
    assert server["attributes"]["error.message"] == response.json()["error"]["message"]
    assert server["attributes"]["litellm.provider.error.code"] == "400"
    assert server.get("status_code") == _ERROR


@pytest.mark.parametrize("path", ("/v1/chat/completions", "/v1/messages", "/v1/responses"))
@pytest.mark.parametrize(
    ("model", "text", "client_message"),
    (
        pytest.param("status-429", "say tripwire", "tripwire", id="guardrail"),
        pytest.param("no-such-model", "hi", "no-such-model", id="unknown-model"),
    ),
)
def test_server_span_of_a_proxy_refusal_describes_what_the_client_got(
    rig: Rig, path: str, model: str, text: str, client_message: str
) -> None:
    _assert_server_span_describes_the_response(rig, path, {"model": model, **_prompt(path, text)}, client_message)


@pytest.mark.parametrize("path", ("/v1/chat/completions", "/v1/responses"))
def test_server_span_of_an_error_a_callback_replaced_describes_what_the_client_got(rig: Rig, path: str) -> None:
    body: Final[Mapping[str, JsonValue]] = {"model": "status-429", **_prompt(path, _REPLACED)}
    _assert_server_span_describes_the_response(rig, path, body, "Request blocked by policy")


def test_server_span_of_a_request_litellm_refused_before_the_provider_does_not_blame_the_provider(rig: Rig) -> None:
    body: Final[Mapping[str, JsonValue]] = {"model": "status-429", "messages": [{"content": "no role"}]}
    _assert_server_span_describes_the_response(rig, "/v1/chat/completions", body, "role")
