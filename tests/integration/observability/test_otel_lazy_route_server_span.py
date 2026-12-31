"""OTel v2 names the server span of the first call to a lazily registered route like every later call."""

import json
import uuid
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

import anthropic
import pytest
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.otlp_sink import Span, SpanSinks, recorded_spans, spans_for_trace
from integration._support.process import owned_proxy
from pydantic import JsonValue
from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect

AuditConfigWriter = Callable[[Path, Mapping[str, JsonValue]], Path]
SERVER: Final = 2
OTEL_V2: Final = {"LITELLM_OTEL_V2": "1", "OTEL_BSP_SCHEDULE_DELAY": "300"}
LAZY: Final = ("LITELLM_DISABLE_LAZY_ROUTES",)


@pytest.fixture(scope="module")
def gateway(audit_sinks: SpanSinks) -> Iterator[Gateway]:
    with gateway_from_environment() as base:
        yield base


@pytest.fixture(scope="module")
def proxy(
    gateway: Gateway, otel_audit_config: AuditConfigWriter, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("lazy-route-span")
    with owned_proxy(
        gateway, directory, OTEL_V2, config=otel_audit_config(directory, {}), remove_environment=LAZY
    ) as candidate:
        yield candidate


def _traceparent(trace_id: str) -> Mapping[str, str]:
    return {"traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01"}


def _server_span(sinks: SpanSinks, trace_id: str) -> tuple[str, JsonValue]:
    def found() -> tuple[Span, ...]:
        spans: Final = spans_for_trace(recorded_spans(sinks.operator)[1], trace_id)
        return tuple(span for span in spans if span["kind"] == SERVER)

    (span,) = eventually(found, lambda spans: len(spans) == 1, seconds=60)
    return span["name"], span["attributes"].get("http.route")


@pytest.mark.parametrize(
    ("method", "path", "named"),
    (
        ("GET", "/v1/skills/skill_1", ("GET /v1/skills/{skill_id}", "/v1/skills/{skill_id}")),
        ("GET", "/guardrails/list", ("GET /guardrails/list", "/guardrails/list")),
        (
            "GET",
            "/v1/vector_stores/vs_1",
            ("GET /v1/vector_stores/{vector_store_id}", "/v1/vector_stores/{vector_store_id}"),
        ),
        ("GET", "/mcp-rest/tools/list", ("GET /mcp-rest/tools/list", "/mcp-rest/tools/list")),
        ("GET", "/openai/v1/files", ("GET /openai/v1/files", "/openai/v1/files")),
    ),
)
def test_the_first_call_to_a_lazy_route_is_named_like_the_second(
    proxy: Gateway, audit_sinks: SpanSinks, method: str, path: str, named: tuple[str, str]
) -> None:
    calls: Final = (uuid.uuid4().hex, uuid.uuid4().hex)
    for trace_id in calls:
        proxy.request(method, path, headers=_traceparent(trace_id))
    assert tuple(_server_span(audit_sinks, trace_id) for trace_id in calls) == (named, named)


def test_the_first_websocket_to_a_lazy_route_is_named_like_the_second(proxy: Gateway, audit_sinks: SpanSinks) -> None:
    calls: Final = (uuid.uuid4().hex, uuid.uuid4().hex)
    url: Final = str(proxy.client.base_url).rstrip("/").replace("http", "ws", 1) + "/v1/live/sessions/live_1/attach"
    for trace_id in calls:
        with pytest.raises(InvalidStatus), connect(url, additional_headers=_traceparent(trace_id)):
            pass
    route: Final = "/v1/live/sessions/{session_id}/attach"
    assert [_server_span(audit_sinks, trace_id)[1] for trace_id in calls] == [route, route]


@pytest.mark.parametrize("authorized", (True, False))
def test_every_messages_call_in_the_first_burst_after_startup_names_its_route(
    gateway: Gateway, audit_sinks: SpanSinks, otel_audit_config: AuditConfigWriter, tmp_path: Path, authorized: bool
) -> None:
    with (
        owned_proxy(
            gateway, tmp_path, OTEL_V2, config=otel_audit_config(tmp_path, {}), remove_environment=LAZY, workers=2
        ) as candidate,
        candidate.scenario() as scenario,
    ):
        model: Final = scenario.model(model="hosted_vllm/gpt-4o-mini")
        client: Final = anthropic.Anthropic(
            base_url=str(candidate.client.base_url),
            api_key=candidate.key if authorized else "sk-not-a-key",
            max_retries=0,
        )

        def send(trace_id: str) -> int:
            try:
                return client.messages.with_raw_response.create(
                    model=model,
                    max_tokens=16,
                    messages=[{"role": "user", "content": json.dumps({"trace": trace_id})}],
                    extra_headers=_traceparent(trace_id),
                ).status_code
            except anthropic.APIStatusError as refused:
                return refused.status_code

        calls: Final = tuple(uuid.uuid4().hex for _ in range(12))
        with ThreadPoolExecutor(len(calls)) as pool:
            statuses: Final = tuple(pool.map(send, calls))
        assert set(statuses) == {200 if authorized else 401}, statuses
        assert {_server_span(audit_sinks, trace_id) for trace_id in calls} == {("POST /v1/messages", "/v1/messages")}
