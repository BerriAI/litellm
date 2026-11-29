"""Cost parity for the Bedrock embeddings, Bedrock native passthrough and Bedrock
safety_identifier translation scenarios.

Each scenario mirrors the request shape and model of the baseline test(s) named in
its `sources`, at the backend's cost-map rates and at custom rates, judged by the
three separate checks in cost_parity.py. Embeddings and native passthrough rows
are filed under the x-litellm-call-id (their bodies carry no id the proxy keys on),
which is the contract test_key_attribution_e2e.py already relies on. Native Bedrock
bodies report input exclusive of cache reads and writes, like Anthropic Messages.
A request the provider refuses is a Rejected turn: one failure row, billed zero.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import Final

import openai
import pytest
from botocore.eventstream import EventStreamBuffer
from coverage_registry.schema import LlmCapability
from e2e_config import unique_marker
from e2e_http import BinaryStream, StreamingResponse
from e2e_metadata import Capability
from llm_translation.cost_oracle import Normalized, chat_usage, messages_usage
from llm_translation.cost_parity import (
    Clients,
    Deployment,
    Driver,
    Endpoint,
    Observation,
    Pricing,
    Rejected,
    Scenario,
    Sent,
    Streaming,
    Turn,
    assert_rollups_reconcile,
    assert_turns_attributed,
    assert_turns_billed_at_rates,
    chat_billed_usage,
    scenario_params,
    turn_rows,
)
from llm_translation.cost_parity_backends import (
    BEDROCK_HAIKU_NATIVE_CONVERSE,
    BEDROCK_HAIKU_NATIVE_INVOKE,
    BEDROCK_HAIKU_SAFETY_IDENTIFIER,
    BEDROCK_TITAN_EMBED,
)
from llm_translation.sdk_clients import NO_PROXY_CACHE, response_header
from models import ChatBody, ChatMessage, ChatResponse
from proxy_client import ProxyClient
from pydantic import BaseModel, Field
from quota_management.spend_tracking.spend_e2e_client import SpendClient

pytestmark = pytest.mark.e2e

EMBEDDINGS: Final = "llm_translation/test_embeddings_endpoint_e2e.py::TestEmbeddingsEndpoint"
NATIVE: Final = "llm_translation/test_bedrock_native_e2e.py::TestBedrockNative"
SAFETY: Final = (
    "llm_translation/test_responses_e2e.py::TestResponses"
    "::test_bedrock_forwards_allowed_safety_identifier_as_additional_model_request_field"
)
CALL_ID: Final = "x-litellm-call-id"
RESPONSE_COST: Final = "x-litellm-response-cost"
TOKENS_TEXT: Final = "The quick brown fox jumps over the lazy dog"
TOKENS: Final = (791, 4062, 14198, 39935, 35308, 927, 279, 16053, 5679)
INSTRUCTIONS: Final = "You are a helpful assistant"


class ConverseContent(BaseModel):
    text: str


class ConverseMessage(BaseModel):
    role: str
    content: list[ConverseContent]


class ConverseInferenceConfig(BaseModel):
    maxTokens: int = 50
    temperature: float = 0.5


class ConverseBody(BaseModel):
    messages: list[ConverseMessage] | None = None
    inferenceConfig: ConverseInferenceConfig | None = None


class InvokeMessage(BaseModel):
    role: str
    content: str


class InvokeBody(BaseModel):
    anthropic_version: str | None = None
    messages: list[InvokeMessage] | None = None
    max_tokens: int | None = None
    temperature: float | None = None


class ConverseUsage(BaseModel):
    inputTokens: int | None = None
    outputTokens: int | None = None
    cacheReadInputTokens: int | None = None
    cacheWriteInputTokens: int | None = None


class ConverseReply(BaseModel):
    usage: ConverseUsage | None = None


class InvokeUsage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None


class InvokeReply(BaseModel):
    usage: InvokeUsage | None = None


class FrameHeaders(BaseModel):
    message_type: str = Field(default="event", alias=":message-type")
    event_type: str = Field(default="", alias=":event-type")
    exception_type: str = Field(default="", alias=":exception-type")


class ConverseStreamMetadata(BaseModel):
    usage: ConverseUsage | None = None


class InvokeChunk(BaseModel):
    encoded: str = Field(alias="bytes")


class InvokeStreamMessage(BaseModel):
    usage: InvokeUsage | None = None


class InvokeStreamEvent(BaseModel):
    type: str
    message: InvokeStreamMessage | None = None
    usage: InvokeUsage | None = None


def event_frames(body: bytes) -> tuple[tuple[str, bytes], ...]:
    """The AWS event stream frames of a native streaming answer as (event type,
    payload), decoded with botocore; an exception frame fails the turn."""
    buffer: Final = EventStreamBuffer()
    buffer.add_data(body)
    frames: Final = tuple((FrameHeaders.model_validate(message.headers), message.payload) for message in buffer)
    errors: Final = tuple(
        (headers.exception_type, payload) for headers, payload in frames if headers.message_type != "event"
    )
    assert not errors, f"the native stream carried exception frames: {errors}"
    return tuple((headers.event_type, payload) for headers, payload in frames)


def converse_stream_usage(body: bytes) -> Normalized:
    """converse-stream reports the call's usage once, on its metadata event."""
    payloads: Final = tuple(payload for kind, payload in event_frames(body) if kind == "metadata")
    metadata: Final = tuple(ConverseStreamMetadata.model_validate_json(payload) for payload in payloads)
    usage: Final = metadata[-1].usage if metadata and metadata[-1].usage else ConverseUsage()
    return messages_usage(
        input_tokens=usage.inputTokens,
        output_tokens=usage.outputTokens,
        cache_read_input_tokens=usage.cacheReadInputTokens,
        cache_creation_input_tokens=usage.cacheWriteInputTokens,
    )


def _invoke_stream_events(body: bytes) -> tuple[InvokeStreamEvent, ...]:
    payloads: Final = tuple(payload for kind, payload in event_frames(body) if kind == "chunk")
    chunks: Final = tuple(InvokeChunk.model_validate_json(payload) for payload in payloads)
    return tuple(InvokeStreamEvent.model_validate_json(base64.b64decode(chunk.encoded)) for chunk in chunks)


def invoke_stream_usage(body: bytes) -> Normalized:
    """invoke-with-response-stream relays Anthropic's stream: the input and cache
    counts on message_start, the cumulative output count on the last message_delta."""
    events: Final = _invoke_stream_events(body)
    started: Final = next(
        (event.message.usage for event in events if event.type == "message_start" and event.message), None
    )
    deltas: Final = tuple(event.usage for event in events if event.type == "message_delta" and event.usage)
    return messages_usage(
        input_tokens=started.input_tokens if started else None,
        output_tokens=deltas[-1].output_tokens if deltas else None,
        cache_read_input_tokens=started.cache_read_input_tokens if started else None,
        cache_creation_input_tokens=started.cache_creation_input_tokens if started else None,
    )


def _native_stream(route: str, body: ConverseBody | InvokeBody, usage_of: Callable[[bytes], Normalized]) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Sent, ...]:
        path: Final = f"/bedrock/model/{model}/{route}"
        transport: Final = clients.proxy.transport
        sent: Final[BinaryStream] = transport.stream_binary(path, headers=transport.bearer(key), json=body)
        assert sent.ok, f"{path} answered {sent.status_code}: {sent.error_body}"
        assert sent.call_id, f"{path} answered without x-litellm-call-id"
        assert sent.chunk_count > 0, f"{path} streamed no bytes"
        return (Turn(request_id=sent.call_id, call_id=sent.call_id, usage=usage_of(sent.content), header_cost=None),)

    return drive


def _hello_converse() -> ConverseBody:
    return ConverseBody(
        messages=[ConverseMessage(role="user", content=[ConverseContent(text="Hello")])],
        inferenceConfig=ConverseInferenceConfig(),
    )


def _hello_invoke() -> InvokeBody:
    return InvokeBody(
        anthropic_version="bedrock-2023-05-31",
        messages=[InvokeMessage(role="user", content="Hello")],
        max_tokens=50,
        temperature=0.7,
    )


def _converse_usage(body: str) -> Normalized:
    usage: Final = ConverseReply.model_validate_json(body).usage or ConverseUsage()
    return messages_usage(
        input_tokens=usage.inputTokens,
        output_tokens=usage.outputTokens,
        cache_read_input_tokens=usage.cacheReadInputTokens,
        cache_creation_input_tokens=usage.cacheWriteInputTokens,
    )


def _invoke_usage(body: str) -> Normalized:
    usage: Final = InvokeReply.model_validate_json(body).usage or InvokeUsage()
    return messages_usage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_input_tokens=usage.cache_read_input_tokens,
        cache_creation_input_tokens=usage.cache_creation_input_tokens,
    )


def _native_sent(sent: StreamingResponse, path: str, usage_of: Callable[[str], Normalized]) -> Sent:
    assert sent.call_id, f"{path} answered {sent.status_code} without x-litellm-call-id"
    if not sent.ok:
        assert 400 <= sent.status_code < 500, f"{path} expected a 2xx or a provider 4xx: {sent.status_code}"
        return Rejected(call_id=sent.call_id, status_code=sent.status_code)
    return Turn(
        request_id=sent.call_id, call_id=sent.call_id, usage=usage_of(sent.body), header_cost=sent.response_cost
    )


def _native(route: str, body: ConverseBody | InvokeBody, *, rejected: bool) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Sent, ...]:
        path: Final = f"/bedrock/model/{model}/{route}"
        transport: Final = clients.proxy.transport
        sent: Final = _native_sent(
            transport.send(path, headers=transport.bearer(key), json=body),
            path,
            _converse_usage if route == "converse" else _invoke_usage,
        )
        assert isinstance(sent, Rejected) == rejected, f"{path}: baseline expects rejected={rejected}, got {sent}"
        return (sent,)

    return drive


def _unknown_model(clients: Clients, key: str, model: str) -> tuple[Sent, ...]:
    """The baseline sends a model id no deployment serves; the key allows every
    model so the rejection comes from the route, as with the baseline's open key."""
    path: Final = "/bedrock/model/does-not-exist/converse"
    transport: Final = clients.proxy.transport
    sent: Final = transport.send(path, headers=transport.bearer(key), json=_hello_converse())
    assert sent.status_code in (400, 404), f"{path} expected 400/404, got {sent.status_code}: {sent.body[:300]}"
    assert sent.call_id, f"{path} answered {sent.status_code} without x-litellm-call-id"
    return (Rejected(call_id=sent.call_id, status_code=sent.status_code),)


def _embedding_turns(*inputs: str | list[list[int]]) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Sent, ...]:
        return tuple(_embedding_turn(clients, key, model, value) for value in inputs)

    return drive


def _embedding_turn(clients: Clients, key: str, model: str, value: str | list[list[int]]) -> Turn:
    raw: Final = clients.sdk.openai(key).embeddings.with_raw_response.create(
        model=model, input=value, extra_body=NO_PROXY_CACHE
    )
    response: Final = raw.parse()
    call_id: Final = response_header(raw.headers, CALL_ID)
    cost: Final = response_header(raw.headers, RESPONSE_COST)
    assert call_id, f"/embeddings for {model} answered without x-litellm-call-id"
    return Turn(
        request_id=call_id,
        call_id=call_id,
        usage=chat_usage(
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=0,
            cached_tokens=None,
            cache_creation_tokens=None,
            reasoning_tokens=None,
        ),
        header_cost=None if cost is None else float(cost),
    )


def _safety_identifier_on_chat(clients: Clients, key: str, model: str) -> tuple[Sent, ...]:
    """The baseline only judges the forwarded Converse body, and Claude on Bedrock may
    refuse the field, so either a completion or a provider 4xx is a valid outcome
    and each is billed by its own rule."""
    transport: Final = clients.proxy.transport
    sent: Final = transport.send(
        "/chat/completions",
        headers=transport.bearer(key),
        json=ChatBody(
            model=model,
            messages=[ChatMessage(role="user", content="reply with one word")],
            safety_identifier=f"end-user-{unique_marker()}",
        ),
    )
    assert sent.call_id, f"/chat/completions answered {sent.status_code} without x-litellm-call-id"
    if not sent.ok:
        assert 400 <= sent.status_code < 500, f"/chat/completions expected a 2xx or 4xx: {sent.status_code}"
        return (Rejected(call_id=sent.call_id, status_code=sent.status_code),)
    response: Final = ChatResponse.model_validate_json(sent.body)
    assert response.id, f"/chat/completions answered without a response id: {sent.body[:300]}"
    return (
        Turn(
            request_id=response.id,
            call_id=sent.call_id,
            usage=chat_billed_usage(response.usage),
            header_cost=sent.response_cost,
        ),
    )


def _refusal(refused: openai.BadRequestError) -> Rejected:
    call_id: Final = response_header(refused.response.headers, CALL_ID)
    assert call_id, f"/v1/responses answered {refused.status_code} without x-litellm-call-id"
    return Rejected(call_id=call_id, status_code=refused.status_code)


def _safety_identifier_on_responses(clients: Clients, key: str, model: str) -> tuple[Sent, ...]:
    client: Final = clients.sdk.openai(key)
    try:
        raw: Final = client.responses.with_raw_response.create(
            model=model,
            input="reply with one word",
            instructions=INSTRUCTIONS,
            safety_identifier=f"end-user-{unique_marker()}",
            extra_body=NO_PROXY_CACHE,
        )
    except openai.BadRequestError as refused:
        return (_refusal(refused),)
    response: Final = raw.parse()
    answered_call_id: Final = response_header(raw.headers, CALL_ID)
    assert answered_call_id, "/v1/responses answered without x-litellm-call-id"
    usage: Final = response.usage
    cost: Final = response_header(raw.headers, RESPONSE_COST)
    return (
        Turn(
            request_id=response.id,
            call_id=answered_call_id,
            usage=chat_usage(
                prompt_tokens=usage.input_tokens if usage else None,
                completion_tokens=usage.output_tokens if usage else None,
                cached_tokens=usage.input_tokens_details.cached_tokens if usage else None,
                cache_creation_tokens=None,
                reasoning_tokens=usage.output_tokens_details.reasoning_tokens if usage else None,
            ),
            header_cost=None if cost is None else float(cost),
        ),
    )


def _both(
    deployment: Deployment,
    capability: LlmCapability,
    streaming: Streaming,
    sources: tuple[str, ...],
    drive: Driver,
    *,
    endpoint: Endpoint,
    variant: str = "",
    capabilities: tuple[Capability, ...] = (),
    names_no_deployment: bool = False,
) -> tuple[Scenario, Scenario]:
    def build(pricing: Pricing) -> Scenario:
        return Scenario(
            endpoint=endpoint,
            deployment=deployment,
            capability=capability,
            streaming=streaming,
            pricing=pricing,
            sources=sources,
            drive=drive,
            capabilities=capabilities,
            variant=variant,
            call_id_in_metadata=True,
            cost_header=endpoint != "bedrock_native",
            key_allows_every_model=names_no_deployment,
            model_group_in_row=not names_no_deployment,
            row_deployment="none" if names_no_deployment else "registered",
        )

    return build("default"), build("custom")


def _rejected_native(
    deployment: Deployment, route: str, body: ConverseBody | InvokeBody, test: str, variant: str
) -> tuple[Scenario, Scenario]:
    return _both(
        deployment,
        "input_validation",
        "nonstream",
        (f"{NATIVE}::{test}",),
        _native(route, body, rejected=True),
        endpoint="bedrock_native",
        variant=variant,
    )


SCENARIOS: Final = (
    *_both(
        BEDROCK_TITAN_EMBED,
        "basic",
        "nonstream",
        (f"{EMBEDDINGS}::test_bedrock_embeddings_returns_vector",),
        _embedding_turns("Say this is a test!"),
        endpoint="embeddings",
        variant="titan",
    ),
    *_both(
        BEDROCK_TITAN_EMBED,
        "basic",
        "nonstream",
        (f"{EMBEDDINGS}::test_bedrock_titan_embeds_token_array_input_as_its_decoded_text",),
        _embedding_turns([list(TOKENS)], TOKENS_TEXT),
        endpoint="embeddings",
        variant="titan_token_array_input",
    ),
    *_both(
        BEDROCK_HAIKU_NATIVE_CONVERSE,
        "basic",
        "nonstream",
        (f"{NATIVE}::test_converse_returns_assistant",),
        _native("converse", _hello_converse(), rejected=False),
        endpoint="bedrock_native",
    ),
    *_both(
        BEDROCK_HAIKU_NATIVE_INVOKE,
        "basic",
        "nonstream",
        (f"{NATIVE}::test_invoke_returns_message",),
        _native("invoke", _hello_invoke(), rejected=False),
        endpoint="bedrock_native",
    ),
    *_both(
        BEDROCK_HAIKU_NATIVE_CONVERSE,
        "basic",
        "stream",
        (f"{NATIVE}::test_converse_stream_returns_chunks",),
        _native_stream("converse-stream", _hello_converse(), converse_stream_usage),
        endpoint="bedrock_native",
    ),
    *_both(
        BEDROCK_HAIKU_NATIVE_INVOKE,
        "basic",
        "stream",
        (f"{NATIVE}::test_invoke_stream_returns_chunks",),
        _native_stream("invoke-with-response-stream", _hello_invoke(), invoke_stream_usage),
        endpoint="bedrock_native",
    ),
    *_rejected_native(
        BEDROCK_HAIKU_NATIVE_CONVERSE,
        "converse",
        ConverseBody(inferenceConfig=ConverseInferenceConfig()),
        "test_converse_missing_messages_returns_error",
        "missing_messages",
    ),
    *_rejected_native(
        BEDROCK_HAIKU_NATIVE_CONVERSE,
        "converse",
        ConverseBody(messages=[]),
        "test_converse_empty_messages_returns_client_error",
        "empty_messages",
    ),
    *_rejected_native(
        BEDROCK_HAIKU_NATIVE_INVOKE,
        "invoke",
        InvokeBody(anthropic_version="bedrock-2023-05-31", max_tokens=50),
        "test_invoke_missing_messages_returns_error",
        "missing_messages",
    ),
    *_rejected_native(
        BEDROCK_HAIKU_NATIVE_INVOKE,
        "invoke",
        InvokeBody(anthropic_version="bedrock-2023-05-31", messages=[InvokeMessage(role="user", content="Hello")]),
        "test_invoke_missing_max_tokens_returns_error",
        "missing_max_tokens",
    ),
    *_rejected_native(
        BEDROCK_HAIKU_NATIVE_INVOKE,
        "invoke",
        InvokeBody(
            anthropic_version="bedrock-2023-05-31",
            messages=[InvokeMessage(role="user", content="Hello")],
            max_tokens=50,
            temperature=5.0,
        ),
        "test_invoke_invalid_temperature_returns_client_error",
        "invalid_temperature",
    ),
    *_both(
        BEDROCK_HAIKU_NATIVE_CONVERSE,
        "input_validation",
        "nonstream",
        (f"{NATIVE}::test_converse_invalid_model_returns_error",),
        _unknown_model,
        endpoint="bedrock_native",
        variant="unknown_model",
        names_no_deployment=True,
    ),
    *_both(
        BEDROCK_HAIKU_SAFETY_IDENTIFIER,
        "basic",
        "nonstream",
        (f"{SAFETY}[/v1/chat/completions]",),
        _safety_identifier_on_chat,
        endpoint="chat_completions",
        variant="safety_identifier_chat",
    ),
    *_both(
        BEDROCK_HAIKU_SAFETY_IDENTIFIER,
        "basic",
        "nonstream",
        (f"{SAFETY}[/v1/responses]",),
        _safety_identifier_on_responses,
        endpoint="responses",
        variant="safety_identifier_responses",
    ),
)


class TestNativeAndEmbeddingsCostParity:
    @pytest.mark.parametrize("observed", scenario_params(SCENARIOS, "calculation"), indirect=True)
    def test_each_turn_is_billed_at_the_independent_price_of_its_usage(
        self, observed: Observation, proxy: ProxyClient
    ) -> None:
        assert_turns_billed_at_rates(observed, turn_rows(proxy, observed))

    @pytest.mark.parametrize("observed", scenario_params(SCENARIOS, "attribution"), indirect=True)
    def test_each_turn_has_one_spend_row_attributed_to_its_key_team_user_and_deployment(
        self, observed: Observation, proxy: ProxyClient
    ) -> None:
        assert_turns_attributed(proxy, observed, turn_rows(proxy, observed))

    @pytest.mark.parametrize("observed", scenario_params(SCENARIOS, "reconciliation"), indirect=True)
    def test_key_team_user_and_usage_export_spend_equal_the_spend_rows(
        self, observed: Observation, proxy: ProxyClient, spend: SpendClient
    ) -> None:
        assert_rollups_reconcile(spend, observed, turn_rows(proxy, observed))
