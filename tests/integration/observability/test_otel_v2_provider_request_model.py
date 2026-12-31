import json
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.otlp_sink import SpanSinks, recorded_spans
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.timeout(300)

DISPATCHED: Final = {
    "openai": "gpt-4o-mini",
    "azure": "my-azure-deployment",
    "bedrock": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
}
ANTHROPIC_SENT: Final = "claude-haiku-4-5"
GEMINI_SENT: Final = "gemini-flash-latest"
USAGE: Final = {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    sink: str
    groups: Mapping[str, str]
    enabled: bool


def _upstream(request: Request) -> Reply:
    if b"fail-this-call" in request.body:
        return Reply(status=400, body=json.dumps({"error": {"message": "bad request", "code": "400"}}).encode())
    if "/converse" in request.target:
        return Reply(
            body=json.dumps(
                {
                    "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 5, "outputTokens": 1, "totalTokens": 6},
                    "metrics": {"latencyMs": 1},
                }
            ).encode()
        )
    if request.target.startswith("/v1/messages"):
        return Reply(
            body=json.dumps(
                {
                    "id": "msg_" + uuid.uuid4().hex,
                    "type": "message",
                    "role": "assistant",
                    "model": f"{ANTHROPIC_SENT}-20251001",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 5, "output_tokens": 1},
                }
            ).encode()
        )
    if ":generateContent" in request.target:
        candidate: Final = {"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}
        return Reply(
            body=json.dumps(
                {
                    "candidates": [candidate],
                    "modelVersion": "gemini-3.8-flash",
                    "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 1, "totalTokenCount": 6},
                }
            ).encode()
        )
    if request.target.partition("?")[0].endswith("/responses"):
        message: Final = {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
        }
        return Reply(
            body=json.dumps(
                {
                    "id": "resp_" + uuid.uuid4().hex,
                    "object": "response",
                    "created_at": 1,
                    "status": "completed",
                    "model": "gpt-4o-mini-2024-07-18",
                    "output": [message],
                    "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
                }
            ).encode()
        )
    head: Final = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": 1, "model": "gpt-4o-mini-2024-07-18"}
    if json.loads(request.body or b"{}").get("stream") is not True:
        choice: Final = {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        return Reply(
            body=json.dumps({**head, "object": "chat.completion", "choices": [choice], "usage": USAGE}).encode()
        )
    chunks: Final = (
        {**head, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "ok"}}]},
        {
            **head,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": USAGE,
        },
    )
    return Reply(
        content_type="text/event-stream",
        chunks=(*(f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks), b"data: [DONE]\n\n"),
    )


@pytest.fixture(scope="module", params=[False, True], ids=["default", "enabled"])
def rig(
    request: pytest.FixtureRequest, audit_sinks: SpanSinks, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Rig]:
    enabled: Final = request.param is True
    directory: Final = tmp_path_factory.mktemp("otel-provider-request-model")
    groups: Final = {provider: f"{provider}-group-{uuid.uuid4().hex[:8]}" for provider in DISPATCHED}
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    with wire_server(_upstream) as provider, gateway_from_environment() as gateway:
        credentials: Final = {
            "openai": {"api_base": provider.url, "api_key": "synthetic"},
            "azure": {"api_base": provider.url, "api_key": "synthetic", "api_version": "2024-10-21"},
            "bedrock": {
                "aws_bedrock_runtime_endpoint": provider.url,
                "aws_access_key_id": "synthetic",
                "aws_secret_access_key": "synthetic",
                "aws_region_name": "us-east-1",
            },
        }
        config["litellm_settings"] = {**config.get("litellm_settings", {}), "cache": False, "callbacks": ["otel"]}
        config["callback_settings"] = {
            "otel": {
                "exporter": "http/json",
                "endpoint": audit_sinks.operator,
                "use_simple_processor": True,
                **({"provider_model_as_request_model": True} if enabled else {}),
            }
        }
        config["model_list"] = [
            {
                "model_name": groups[name],
                "litellm_params": {"model": f"{name}/{model}", "max_retries": 0, **credentials[name]},
            }
            for name, model in DISPATCHED.items()
        ]
        path: Final = directory / "config.yaml"
        path.write_text(yaml.safe_dump(config))
        environment: Final = {
            "LITELLM_OTEL_V2": "1",
            "ANTHROPIC_API_BASE": provider.url,
            "ANTHROPIC_API_KEY": "synthetic",
            "GEMINI_API_BASE": provider.url,
            "GEMINI_API_KEY": "synthetic",
            "AZURE_API_BASE": provider.url,
            "AZURE_API_KEY": "synthetic",
        }
        with owned_proxy(gateway, directory, environment, config=path) as proxy:
            yield Rig(proxy=proxy, sink=audit_sinks.operator, groups=groups, enabled=enabled)


def _llm_span(rig: Rig, start: int, call_id: str) -> Mapping[str, JsonValue]:
    def find() -> Mapping[str, JsonValue] | None:
        return next(
            (
                span["attributes"]
                for span in recorded_spans(rig.sink, start)[1]
                if span["attributes"].get("litellm.call_id") == call_id
                and "gen_ai.operation.name" in span["attributes"]
            ),
            None,
        )

    attributes: Final = eventually(find, lambda found: found is not None, seconds=60)
    assert attributes is not None
    return attributes


@pytest.mark.parametrize(
    ("provider", "route", "stream", "status"),
    [
        ("openai", "/v1/chat/completions", False, 200),
        ("openai", "/v1/chat/completions", True, 200),
        ("openai", "/v1/messages", False, 200),
        ("openai", "/v1/responses", False, 200),
        ("openai", "/v1/chat/completions", False, 400),
        ("azure", "/v1/chat/completions", False, 200),
        ("bedrock", "/v1/chat/completions", False, 200),
    ],
    ids=["chat", "chat-stream", "messages", "responses", "provider-error", "azure", "bedrock"],
)
def test_llm_span_request_model_follows_the_setting(
    rig: Rig, provider: str, route: str, stream: bool, status: int
) -> None:
    group: Final = rig.groups[provider]
    prompt: Final = "fail-this-call" if status == 400 else "hi"
    body: Final[dict[str, JsonValue]] = {
        "model": group,
        "stream": stream,
        **({"input": prompt} if route == "/v1/responses" else {"messages": [{"role": "user", "content": prompt}]}),
        **({"max_tokens": 16} if route == "/v1/messages" else {}),
    }
    start, _ = recorded_spans(rig.sink)
    response: Final = rig.proxy.request("POST", route, body)
    assert response.status_code == status, response.text
    attributes: Final = _llm_span(rig, start, response.headers["x-litellm-call-id"])
    observed: Final = (attributes["gen_ai.request.model"], attributes.get("litellm.model_group"))
    assert observed == ((DISPATCHED[provider], group) if rig.enabled else (group, None)), attributes


@pytest.mark.parametrize(
    ("route", "body", "sent", "group"),
    [
        (
            "/anthropic/v1/messages",
            {"model": ANTHROPIC_SENT, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
            ANTHROPIC_SENT,
            ANTHROPIC_SENT,
        ),
        (
            f"/gemini/v1beta/models/{GEMINI_SENT}:generateContent",
            {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
            GEMINI_SENT,
            GEMINI_SENT,
        ),
        (
            f"/azure/openai/deployments/{DISPATCHED['azure']}/chat/completions?api-version=2024-10-21",
            {"messages": [{"role": "user", "content": "hi"}]},
            DISPATCHED["azure"],
            None,
        ),
    ],
    ids=["anthropic", "gemini", "azure"],
)
def test_pass_through_llm_span_names_the_model_that_was_sent(
    rig: Rig, route: str, body: dict[str, JsonValue], sent: str, group: str | None
) -> None:
    start, _ = recorded_spans(rig.sink)
    response: Final = rig.proxy.request("POST", route, body, headers={"x-goog-api-key": rig.proxy.key})
    assert response.status_code == 200, response.text
    attributes: Final = _llm_span(rig, start, response.headers["x-litellm-call-id"])
    observed: Final = (attributes["gen_ai.request.model"], attributes.get("litellm.model_group"))
    assert observed == ((sent, group) if rig.enabled else (group or "unknown", None)), attributes
