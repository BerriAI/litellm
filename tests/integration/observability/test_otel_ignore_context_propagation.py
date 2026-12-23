import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.otlp_sink import (
    AuditConfigWriter,
    Span,
    SpanSinks,
    langfuse_callback_variables,
    recorded_spans,
    spans_for_trace,
)
from integration._support.process import owned_proxy
from pydantic import JsonValue

pytestmark: Final = pytest.mark.timeout(180)

SERVER: Final = 2
CALLER_SPAN: Final = "00f067aa0ba902b7"


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    ignores: bool


def _with_environment_variables(config: Path, environment_variables: Mapping[str, str]) -> Path:
    settings: Final = yaml.safe_load(config.read_text())
    variables: Final = {**settings.get("environment_variables", {}), **environment_variables}
    config.write_text(yaml.safe_dump({**settings, "environment_variables": variables}))
    return config


@pytest.fixture(
    scope="module",
    params=[("true", "environment"), ("false", "environment"), ("true", "config")],
    ids=["ignoring", "propagating", "ignoring-from-config"],
)
def rig(
    request: pytest.FixtureRequest,
    otel_audit_config: AuditConfigWriter,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Rig]:
    setting, source = request.param
    flag: Final = {"OTEL_IGNORE_CONTEXT_PROPAGATION": setting}
    directory: Final = tmp_path_factory.mktemp("context-propagation")
    with gateway_from_environment() as base:
        environment: Final = {"LITELLM_OTEL_V2": "true", **(flag if source == "environment" else {})}
        config: Final = _with_environment_variables(
            otel_audit_config(directory, {}), flag if source == "config" else {}
        )
        with owned_proxy(base, directory, environment, remove_environment=tuple(flag), config=config) as proxy:
            yield Rig(proxy, setting == "true")


def _caller_traceparent(trace_id: str) -> str:
    return f"00-{trace_id}-{CALLER_SPAN}-01"


def _is_model_call(span: Span) -> bool:
    return span["attributes"].get("gen_ai.operation.name") == "chat"


def _request_spans(spans: tuple[Span, ...], call_id: str) -> tuple[Span, ...]:
    """Every span in the trace of the server span that answered ``call_id``."""
    servers: Final = tuple(
        span for span in spans if span["kind"] == SERVER and span["attributes"].get("litellm.call_id") == call_id
    )
    return spans_for_trace(spans, servers[0]["trace_id"]) if servers else ()


def test_a_proxy_ignoring_propagation_starts_its_own_trace_for_a_request_with_a_traceparent(
    rig: Rig, audit_sinks: SpanSinks
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model()
        start, _ = recorded_spans(audit_sinks.operator)
        response: Final = rig.proxy.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": f"whose trace {uuid.uuid4().hex}"}]},
            headers={"traceparent": _caller_traceparent(caller_trace_id)},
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
    assert (server["parent_span_id"] == "") is rig.ignores, server
    assert (server["trace_id"] == caller_trace_id) is not rig.ignores, server
    assert any(_is_model_call(span) for span in request_spans), names
    assert (spans_for_trace(spans, caller_trace_id) == ()) is rig.ignores, names
    assert response.headers["traceresponse"].split("-")[1] == server["trace_id"], response.headers["traceresponse"]


# A /v1/messages call on a chat-completions provider reaches the upstream double's chat route.
CHAT_PROVIDER: Final[dict[str, JsonValue]] = {"model": "hosted_vllm/gpt-4o-mini"}


@pytest.mark.parametrize(
    "path, extra, flags, provider",
    [
        ("/v1/chat/completions", {"stream": True}, "01", {}),
        ("/v1/messages", {"max_tokens": 16}, "01", CHAT_PROVIDER),
        ("/v1/messages", {"max_tokens": 16, "stream": True}, "01", CHAT_PROVIDER),
        ("/v1/chat/completions", {}, "00", {}),
    ],
    ids=["chat-stream", "messages", "messages-stream", "unsampled-caller"],
)
def test_a_proxy_ignoring_propagation_roots_each_route_and_an_unsampled_caller_in_its_own_trace(
    rig: Rig,
    audit_sinks: SpanSinks,
    path: str,
    extra: Mapping[str, JsonValue],
    flags: str,
    provider: Mapping[str, JsonValue],
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(**provider)
        start, _ = recorded_spans(audit_sinks.operator)
        with rig.proxy.client.stream(
            "POST",
            path,
            json={"model": model, "messages": [{"role": "user", "content": f"route {uuid.uuid4().hex}"}], **extra},
            headers={
                "Authorization": f"Bearer {rig.proxy.key}",
                "traceparent": f"00-{caller_trace_id}-{CALLER_SPAN}-{flags}",
            },
        ) as response:
            body: Final = response.read().decode()
        assert response.status_code == 200, body
        call_id: Final = response.headers["x-litellm-call-id"]
        if not rig.ignores and flags == "00":
            assert "traceresponse" not in response.headers, response.headers
            return
        spans: Final = eventually(
            lambda: recorded_spans(audit_sinks.operator, start)[1],
            lambda seen: any(_is_model_call(span) for span in _request_spans(seen, call_id)),
            seconds=60,
            return_last_on_timeout=True,
        )

    request_spans: Final = _request_spans(spans, call_id)
    (server,) = (span for span in request_spans if span["kind"] == SERVER)
    assert (server["parent_span_id"] == "") is rig.ignores, server
    assert (server["trace_id"] == caller_trace_id) is not rig.ignores, server
    assert any(_is_model_call(span) for span in request_spans), sorted(span["name"] for span in request_spans)
    assert (spans_for_trace(spans, caller_trace_id) == ()) is rig.ignores, sorted(span["name"] for span in spans)
    assert response.headers["traceresponse"].split("-")[1] == server["trace_id"], response.headers["traceresponse"]


def test_the_callers_traceparent_and_baggage_still_set_the_session_while_ignoring_propagation(
    rig: Rig, audit_sinks: SpanSinks
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    caller_session: Final = "session-from-caller-" + uuid.uuid4().hex
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model()
        start, _ = recorded_spans(audit_sinks.operator)
        responses: Final = [
            rig.proxy.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": f"whose session {uuid.uuid4().hex}"}]},
                headers=headers,
            )
            for headers in (
                {"traceparent": _caller_traceparent(caller_trace_id)},
                {"baggage": f"session.id={caller_session}"},
            )
        ]
        assert [response.status_code for response in responses] == [200, 200], [r.text for r in responses]
        call_ids: Final = [response.headers["x-litellm-call-id"] for response in responses]
        sessions: Final = eventually(
            lambda: rig.proxy.rows(
                'SELECT litellm_call_id, session_id FROM "LiteLLM_SpendLogs" WHERE litellm_call_id IN (%s, %s)',
                (call_ids[0], call_ids[1]),
            ),
            lambda rows: len(rows) == 2,
            seconds=70,
        )
        spans: Final = eventually(
            lambda: recorded_spans(audit_sinks.operator, start)[1],
            lambda seen: any(_is_model_call(span) for span in _request_spans(seen, call_ids[1])),
            seconds=60,
            return_last_on_timeout=True,
        )

    by_call: Final = {row["litellm_call_id"]: row["session_id"] for row in sessions}
    assert by_call == {call_ids[0]: caller_trace_id, call_ids[1]: caller_session}, by_call
    conversations: Final = {
        span["attributes"].get("gen_ai.conversation.id")
        for span in _request_spans(spans, call_ids[1])
        if _is_model_call(span)
    }
    assert conversations == {caller_session}, conversations


def test_a_metadata_trace_id_names_the_langfuse_trace_of_a_request_with_a_traceparent_when_ignoring_propagation(
    rig: Rig, audit_sinks: SpanSinks
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    named: Final = uuid.uuid4()
    logging: Final[list[JsonValue]] = [
        {
            "callback_name": "langfuse_otel",
            "callback_type": "success",
            "callback_vars": langfuse_callback_variables(audit_sinks),
        }
    ]
    expected: Final = named.hex if rig.ignores else caller_trace_id
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model()
        key: Final = scenario.key(metadata={"logging": logging})
        start, _ = recorded_spans(audit_sinks.tenant)
        response: Final = rig.proxy.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"named {uuid.uuid4().hex}"}],
                "metadata": {"trace_id": str(named)},
            },
            key=key,
            headers={"traceparent": _caller_traceparent(caller_trace_id)},
        )
        assert response.status_code == 200, response.text
        spans: Final = eventually(
            lambda: recorded_spans(audit_sinks.tenant, start)[1],
            lambda seen: any(_is_model_call(span) for span in spans_for_trace(seen, expected)),
            seconds=60,
            return_last_on_timeout=True,
        )

    in_trace: Final = spans_for_trace(spans, expected)
    assert any(_is_model_call(span) for span in in_trace), sorted(span["name"] for span in in_trace)
    assert any(span["kind"] == SERVER for span in in_trace), sorted(span["name"] for span in in_trace)
