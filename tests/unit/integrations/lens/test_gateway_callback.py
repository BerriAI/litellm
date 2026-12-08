import asyncio
import json
from datetime import datetime, timezone
from typing import Final
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.trace import NonRecordingSpan, SpanContext, use_span

import litellm
from litellm.integrations.lens.collection import CollectionDecision, LensSubject, resolve_collection
from litellm.integrations.lens.gateway_callback import GatewayLensLogger, default_gateway_message_content
from litellm.integrations.lens.policy import LENS_LOGGING_POLICY_PARAM, LensLoggingPolicy, lens_policy_for_auth
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth, hash_token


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
def test_selected_collection_uses_the_closest_rule(
    overrides: tuple[bool | None, bool | None, bool | None, bool | None], expected: tuple[bool, str]
) -> None:
    result: Final = resolve_collection("selected", *overrides)
    assert (result.enabled, result.source) == expected


@pytest.mark.parametrize(("excluded", "opted_out"), [(True, False), (False, True), (True, True)])
def test_individual_privacy_wins_over_explicit_enrollment(excluded: bool, opted_out: bool) -> None:
    assert not resolve_collection("everyone", True, True, True, True, excluded, opted_out).enabled
    assert not resolve_collection("paused", True, True, True, True).enabled


def test_nonvirtual_credentials_are_hashed_regardless_of_their_format() -> None:
    opaque: Final = "a" * 64
    auth: Final = UserAPIKeyAuth(api_key=opaque, user_id="owner")
    subject: Final = lens_policy_for_auth(auth).subject
    assert subject is not None and subject.key_id == hash_token(opaque)
    virtual: Final = auth.model_copy(update={"via_virtual_key": True, "token": hash_token(opaque)})
    verified: Final = lens_policy_for_auth(virtual).subject
    assert verified is not None and verified.key_id == virtual.token


def test_dashboard_admission_uses_the_verified_billing_team() -> None:
    from litellm.constants import UI_SESSION_TOKEN_TEAM_ID

    session: Final = UserAPIKeyAuth(user_id="owner", team_id=UI_SESSION_TOKEN_TEAM_ID)
    session.bind_dashboard_session(session.model_copy())
    original: Final = lens_policy_for_auth(session).subject
    assert original is not None and original.billing_team_id is None
    billed: Final = session.model_copy(update={"team_id": "selected-team"})
    billed.bind_dashboard_session(session)
    subject: Final = lens_policy_for_auth(billed).subject
    assert subject is not None and subject.team_id == subject.billing_team_id == "selected-team"


@pytest.mark.parametrize(("mode", "included"), [("NO_CONTENT", False), ("true", False), ("SPAN_ONLY", True)])
def test_gateway_content_default_respects_the_deployment_span_capture_mode(
    mode: str, included: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", mode)
    assert default_gateway_message_content({"message_logging": True}) is included
    assert not default_gateway_message_content({"message_logging": False})


@pytest.mark.asyncio
async def test_gateway_exports_one_root_per_turn_and_records_only_acknowledged_delivery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subject: Final = LensSubject(key_id="example-key-hash", user_id="owner", team_id="team", org_id="organization")
    allowed: Final = CollectionDecision(
        enabled=True, source="user", message_content=True, organization_id="collection-org"
    )
    denied: Final = CollectionDecision(enabled=False, source="user")
    writer: Final = AsyncMock()
    recorder: Final = Mock(return_value=httpx.Response(200))
    authorize: Final = AsyncMock(return_value=allowed)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "X-Other-Collector=example")
    now: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    messages: Final = (
        {"role": "user", "content": "First turn"},
        {"role": "assistant", "content": "First reply"},
        {"role": "user", "content": "Second turn"},
    )

    def payload(model: str, decision: CollectionDecision) -> dict[str, object]:
        return {
            "call_type": "acompletion",
            "litellm_params": {
                "litellm_session_id": "conversation",
                LENS_LOGGING_POLICY_PARAM: LensLoggingPolicy(True, "owner", subject, decision),
            },
            "standard_logging_object": {
                "model": model,
                "call_type": "acompletion",
                "session_id": "",
                "messages": list(messages),
                "response": {
                    "id": model,
                    "model": model,
                    "choices": [{"message": {"role": "assistant", "content": "A reply"}}],
                },
                "prompt_tokens": 3,
                "completion_tokens": 2,
            },
        }

    async with httpx.AsyncClient(base_url="https://lens.example", transport=httpx.MockTransport(recorder)) as client:
        logger: Final = GatewayLensLogger(client, writer, {}, authorize)
        with use_span(NonRecordingSpan(SpanContext(1, 2, False))):
            for model in ("first-model", "second-model"):
                await logger.async_log_success_event(payload(model, allowed), None, now, now)
        await logger.async_log_success_event(payload("denied-model", denied), None, now, now)
        await logger.flush()
        assert recorder.call_count == 2 and writer.query_raw.await_count == 2
        requests: Final = tuple(c.args[0] for c in recorder.call_args_list)
        assert all("X-Other-Collector" not in req.headers for req in requests)
        spans: Final = tuple(
            ExportTraceServiceRequest.FromString(req.content).resource_spans[0].scope_spans[0].spans[0]
            for req in requests
        )
        assert all(not span.parent_span_id for span in spans)
        assert spans[0].trace_id != spans[1].trace_id
        attrs: Final = tuple({a.key: a.value.string_value for a in span.attributes} for span in spans)
        assert tuple(a["session.id"] for a in attrs) == ("conversation", "conversation")
        assert tuple(a["gen_ai.response.model"] for a in attrs) == ("first-model", "second-model")
        assert (
            "Second turn" in attrs[1]["gen_ai.input.messages"] and "First turn" not in attrs[1]["gen_ai.input.messages"]
        )
        identity_keys: Final = {
            "litellm.api_key.hash",
            "litellm.team.id",
            "litellm.metadata.user_api_key_user_id",
            "litellm.metadata.user_api_key_org_id",
        }
        assert identity_keys.issubset(attrs[1])
        assert attrs[1]["litellm.metadata.user_api_key_org_id"] == "collection-org"
        private: Final = {
            **payload("private", allowed),
            "litellm_params": {
                "no-log": True,
                LENS_LOGGING_POLICY_PARAM: LensLoggingPolicy(True, "owner", subject, allowed),
            },
        }
        dispatch: Final = Logging(
            model="private",
            messages=[],
            stream=False,
            call_type="acompletion",
            start_time=now,
            litellm_call_id="private",
            function_id="private",
        )
        assert dispatch.should_run_callback(logger, private["litellm_params"], "async_success_handler")
        await logger.async_log_success_event(private, None, now, now)
        await logger.flush()
        private_span: Final = ExportTraceServiceRequest.FromString(recorder.call_args.args[0].content)
        private_attrs: Final = {
            a.key: a.value for a in private_span.resource_spans[0].scope_spans[0].spans[0].attributes
        }
        assert private_attrs["gen_ai.response.model"].string_value == "private"
        assert private_attrs["gen_ai.usage.input_tokens"].int_value == 3
        assert not {"gen_ai.input.messages", "gen_ai.output.messages"}.intersection(private_attrs)
        monkeypatch.setattr(litellm, "redact_user_api_key_info", True)
        monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "NO_CONTENT")
        await logger.async_log_success_event(payload("redacted", allowed), None, now, now)
        await logger.flush()
        redacted: Final = ExportTraceServiceRequest.FromString(recorder.call_args.args[0].content)
        redacted_keys: Final = {a.key for a in redacted.resource_spans[0].scope_spans[0].spans[0].attributes}
        assert not redacted_keys.intersection(identity_keys | {"gen_ai.input.messages", "gen_ai.output.messages"})
        assert "gen_ai.usage.input_tokens" in redacted_keys
        recorder.return_value = httpx.Response(503)
        await logger.async_log_success_event(payload("unavailable", allowed), None, now, now)
        await logger.aclose()
        assert logger.dropped == 1
        assert writer.query_raw.await_count == 4


@pytest.mark.asyncio
async def test_delivery_releases_the_callback_and_rechecks_exclusions_before_sending() -> None:
    reading: Final = asyncio.Event()
    release: Final = asyncio.Event()
    admitted: Final = CollectionDecision(enabled=True, source="gateway")
    subject: Final = LensSubject(user_id="owner")

    async def authorize(_subject: LensSubject) -> CollectionDecision:
        reading.set()
        await release.wait()
        return CollectionDecision(enabled=False, source="excluded")

    data: Final = {
        "call_type": "acompletion",
        "litellm_params": {LENS_LOGGING_POLICY_PARAM: LensLoggingPolicy(True, "owner", subject, admitted)},
        "standard_logging_object": {"model": "example-model", "call_type": "acompletion", "prompt_tokens": 1},
    }
    received: Final = Mock(return_value=httpx.Response(200))
    async with httpx.AsyncClient(base_url="https://lens.example", transport=httpx.MockTransport(received)) as client:
        logger: Final = GatewayLensLogger(client, AsyncMock(), {}, authorize)
        first: Final = asyncio.create_task(logger.async_log_success_event(data, None, None, None))
        try:
            await reading.wait()
            assert first.done()
            for _ in range(40):
                await logger.async_log_success_event(data, None, None, None)
            assert 0 < logger.dropped < 40
        finally:
            release.set()
            await first
            await logger.aclose()
        received.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("decoded", (True, False))
async def test_compatible_passthrough_response_preserves_the_upstream_tokens_and_reply(decoded: bool) -> None:
    allowed: Final = CollectionDecision(enabled=True, source="gateway", message_content=True)
    native: Final = {
        "object": "response",
        "id": "response-id",
        "model": "returned-model",
        "status": "completed",
        "usage": {"input_tokens": 12, "output_tokens": 8, "total_tokens": 20},
        "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "The reply"}]}],
    }
    upstream: Final = {
        **native,
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "Original upstream reply"}]}],
    }
    data: Final = {
        "call_type": "pass_through_endpoint",
        "passthrough_logging_payload": {
            "request_method": "POST",
            "url": "https://upstream.example/v1/responses",
            "response_body": native,
        },
        "litellm_params": {
            LENS_LOGGING_POLICY_PARAM: LensLoggingPolicy(True, "owner", LensSubject(user_id="owner"), allowed)
        },
        "standard_logging_object": {
            "call_type": "pass_through_endpoint",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "response": {"response": upstream if decoded else json.dumps(upstream)},
        },
    }
    received: Final = Mock(return_value=httpx.Response(200))
    async with httpx.AsyncClient(base_url="https://lens.example", transport=httpx.MockTransport(received)) as client:
        logger: Final = GatewayLensLogger(client, AsyncMock(), {}, AsyncMock(return_value=allowed))
        await logger.async_log_success_event(data, None, None, None)
        await logger.aclose()
    trace: Final = ExportTraceServiceRequest.FromString(received.call_args.args[0].content)
    attrs: Final = {a.key: a.value for a in trace.resource_spans[0].scope_spans[0].spans[0].attributes}
    assert attrs["gen_ai.usage.input_tokens"].int_value == 12
    assert attrs["gen_ai.usage.output_tokens"].int_value == 8
    assert attrs["gen_ai.response.model"].string_value == "returned-model"
    assert "The reply" in attrs["gen_ai.output.messages"].string_value
    assert "Original upstream reply" not in attrs["gen_ai.output.messages"].string_value


@pytest.mark.parametrize("method,path", (("GET", "/v1/responses/stored"), ("POST", "/v1/responses/stored/cancel")))
def test_response_retrieval_keeps_the_gateway_usage(method: str, path: str) -> None:
    from litellm.integrations.lens.payload import lens_request_payload

    result: Final = {"object": "response", "usage": {"input_tokens": 23, "output_tokens": 8, "total_tokens": 31}}
    raw: Final = {
        "call_type": "pass_through_endpoint",
        "response": {"response": json.dumps(result)},
        "prompt_tokens": 0,
    }
    data: Final = {
        "standard_logging_object": raw,
        "passthrough_logging_payload": {
            "request_method": method,
            "url": "https://upstream.example" + path,
            "response_body": result,
        },
    }
    assert lens_request_payload(data, include_response=True) == {**raw, "response": {}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcomes", "saved"), [((TimeoutError(), ()), True), ((TimeoutError(), TimeoutError()), False)]
)
async def test_receipt_write_failure_does_not_resend_or_drop_an_accepted_trace(
    outcomes: tuple[object, ...], saved: bool
) -> None:
    decision: Final = CollectionDecision(enabled=True, source="gateway")
    data: Final = {
        "litellm_params": {
            LENS_LOGGING_POLICY_PARAM: LensLoggingPolicy(True, "owner", LensSubject(user_id="owner"), decision)
        },
        "standard_logging_object": {"model": "example-model", "call_type": "acompletion", "prompt_tokens": 3},
    }
    writer: Final = AsyncMock()
    writer.query_raw.side_effect = outcomes
    received: Final = Mock(return_value=httpx.Response(200))
    async with httpx.AsyncClient(base_url="https://lens.example", transport=httpx.MockTransport(received)) as client:
        logger: Final = GatewayLensLogger(client, writer, {}, AsyncMock(return_value=decision))
        await logger.async_log_success_event(data, None, None, None)
        await logger.aclose()
        assert (logger.dropped, logger.receipt_errors, received.call_count) == (0, 0 if saved else 1, 1)
        first, retry = writer.query_raw.await_args_list
        assert first == retry


def test_large_decoded_responses_keep_usage_without_recording_oversized_content() -> None:
    from litellm.integrations.lens.payload import MAX_EVENT_BYTES, lens_request_payload

    final: Final = {
        "object": "response",
        "id": "response-id",
        "model": "model",
        "usage": {"input_tokens": 12, "output_tokens": 8},
        "output": [{"text": "x" * (MAX_EVENT_BYTES + 1)}],
    }
    normalized: Final = lens_request_payload(
        {
            "standard_logging_object": {"call_type": "pass_through_endpoint", "response": {"response": final}},
            "passthrough_logging_payload": {
                "request_method": "POST",
                "url": "https://upstream.example/v1/responses",
                "response_body": final,
            },
        },
        include_response=True,
    )
    assert normalized == {
        "call_type": "pass_through_endpoint",
        "response": {"id": "response-id", "model": "model"},
        "prompt_tokens": 12,
        "completion_tokens": 8,
        "total_tokens": 20,
    }
