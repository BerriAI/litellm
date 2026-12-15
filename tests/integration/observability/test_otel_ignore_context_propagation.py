import uuid
from collections.abc import Iterator
from typing import Final

import pytest
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.otlp_sink import AuditConfigWriter, Span, SpanSinks, recorded_spans, spans_for_trace
from integration._support.process import owned_proxy

pytestmark: Final = pytest.mark.timeout(180)

SERVER: Final = 2


@pytest.fixture(scope="module")
def ignoring(
    audit_sinks: SpanSinks, otel_audit_config: AuditConfigWriter, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("ignoring")
    with (
        gateway_from_environment() as base,
        owned_proxy(
            base,
            directory,
            {"LITELLM_OTEL_V2": "true", "OTEL_IGNORE_CONTEXT_PROPAGATION": "true"},
            config=otel_audit_config(directory, {}),
        ) as proxy,
    ):
        yield proxy


def _is_model_call(span: Span) -> bool:
    return span["attributes"].get("gen_ai.operation.name") == "chat"


def _request_spans(spans: tuple[Span, ...], call_id: str) -> tuple[Span, ...]:
    """Every span in the trace of the server span that answered ``call_id``."""
    servers: Final = tuple(
        span for span in spans if span["kind"] == SERVER and span["attributes"].get("litellm.call_id") == call_id
    )
    return spans_for_trace(spans, servers[0]["trace_id"]) if servers else ()


def test_a_proxy_told_to_ignore_propagation_starts_its_own_trace_for_a_request_with_a_traceparent(
    ignoring: Gateway, audit_sinks: SpanSinks
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    with ignoring.scenario() as scenario:
        model: Final = scenario.model()
        start, _ = recorded_spans(audit_sinks.operator)
        response: Final = ignoring.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": f"whose trace {uuid.uuid4().hex}"}]},
            headers={"traceparent": f"00-{caller_trace_id}-{uuid.uuid4().hex[:16]}-01"},
        )
        assert response.status_code == 200, response.text
        call_id: Final = response.headers["x-litellm-call-id"]
        spans: Final = eventually(
            lambda: recorded_spans(audit_sinks.operator, start)[1],
            lambda seen: any(_is_model_call(span) for span in _request_spans(seen, call_id)),
            seconds=60,
            return_last_on_timeout=True,
        )

    request_spans: Final = _request_spans(spans, call_id)
    names: Final = sorted(span["name"] for span in request_spans)
    (server,) = (span for span in request_spans if span["kind"] == SERVER)
    assert server["parent_span_id"] == "", server
    assert server["trace_id"] != caller_trace_id
    assert any(_is_model_call(span) for span in request_spans), names
    assert spans_for_trace(spans, caller_trace_id) == (), names
