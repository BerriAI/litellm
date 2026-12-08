from datetime import datetime, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from litellm.integrations.lens import gateway_callback
from litellm.integrations.lens.collection import CollectionDecision, LensSubject, resolve_collection
from litellm.integrations.lens.gateway_callback import GatewayLensLogger
from litellm.integrations.lens.policy import LENS_LOGGING_POLICY_PARAM, LensLoggingPolicy
from litellm.integrations.lens.remote import LensConnection


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ((False, True, True, True), (False, "key")),
        ((None, False, True, True), (False, "user")),
        ((None, None, False, True), (False, "team")),
        ((None, None, None, True), (True, "organization")),
        ((None, None, None, None), (False, "gateway")),
    ],
)
def test_selected_collection_uses_the_closest_rule(overrides, expected):
    result: Final = resolve_collection("selected", *overrides)
    assert (result.enabled, result.source) == expected


@pytest.mark.parametrize(("excluded", "opted_out"), [(True, False), (False, True), (True, True)])
def test_individual_privacy_wins_over_explicit_enrollment(excluded: bool, opted_out: bool) -> None:
    assert not resolve_collection("everyone", True, True, True, True, excluded, opted_out).enabled
    assert not resolve_collection("paused", True, True, True, True).enabled


@pytest.mark.asyncio
async def test_gateway_keeps_each_turn_as_a_root_even_if_an_unrelated_tracer_is_active(monkeypatch):
    subject: Final = LensSubject(key_id="example-key-hash", user_id="owner")
    allowed: Final = CollectionDecision(enabled=True, source="user", message_content=True)
    monkeypatch.setattr(gateway_callback, "managed_decisions", AsyncMock(return_value={subject: allowed}))
    provider: Final = TracerProvider()
    recorded: Final = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(recorded))
    logger: Final = GatewayLensLogger(LensConnection("https://lens.example", "example"), {})
    otel: Final = MagicMock()
    otel.tracer = provider.get_tracer("lens")
    otel._to_ns.return_value = None
    monkeypatch.setattr(logger, "_otel", otel)
    now: Final = datetime.now(timezone.utc)
    messages: Final = [
        {"role": "user", "content": "First turn"},
        {"role": "assistant", "content": "First reply"},
        {"role": "user", "content": "Second turn"},
    ]
    with trace.use_span(otel.tracer.start_span("unexported parent")):
        for model in ("first-model", "second-model"):
            await logger.async_log_success_event(
                {
                    "call_type": "acompletion",
                    "litellm_params": {
                        "litellm_session_id": "conversation",
                        LENS_LOGGING_POLICY_PARAM: LensLoggingPolicy(True, "owner", subject, allowed),
                    },
                    "standard_logging_object": {
                        "model": model,
                        "call_type": "acompletion",
                        "session_id": "",
                        "messages": messages,
                        "response": {
                            "id": model,
                            "model": model,
                            "choices": [{"message": {"role": "assistant", "content": "A reply"}}],
                        },
                        "prompt_tokens": 3,
                        "completion_tokens": 2,
                    },
                },
                None,
                now,
                now,
            )
    spans: Final = recorded.get_finished_spans()
    assert len(spans) == 2
    assert all(span.parent is None for span in spans)
    assert len({span.context.trace_id for span in spans}) == 2
    assert [span.attributes["session.id"] for span in spans] == ["conversation", "conversation"]
    assert [span.attributes["gen_ai.response.model"] for span in spans] == ["first-model", "second-model"]
    assert "Second turn" in spans[-1].attributes["gen_ai.input.messages"]
    assert "First turn" not in spans[-1].attributes["gen_ai.input.messages"]


@pytest.mark.asyncio
async def test_reenabling_collection_does_not_export_requests_that_started_while_off(monkeypatch):
    subject = LensSubject(user_id="owner")
    allowed = CollectionDecision(enabled=True, source="user")
    denied = CollectionDecision(enabled=False, source="key")
    monkeypatch.setattr(gateway_callback, "managed_decisions", AsyncMock(return_value={subject: allowed}))
    logger = GatewayLensLogger(LensConnection("https://lens.example", "example"), {})
    otel = MagicMock()
    monkeypatch.setattr(logger, "_otel", otel)
    await logger.async_log_success_event(
        {
            "call_type": "acompletion",
            "litellm_params": {LENS_LOGGING_POLICY_PARAM: LensLoggingPolicy(True, "owner", subject, denied)},
            "standard_logging_object": {"model": "model", "call_type": "acompletion"},
        },
        None,
        None,
        None,
    )
    otel.tracer.start_span.assert_not_called()
