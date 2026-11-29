"""Cost parity for the /v1/messages translation scenarios on Bedrock (Converse,
Invoke, unprefixed) and Azure AI Foundry.

Each scenario mirrors the request shape and model of the baseline test(s) named in
its `sources`, at the backend's cost-map rates and at custom rates, judged by the
three separate checks in cost_parity.py. The baselines drive the Anthropic SDK, so
these do too. Messages usage reports input exclusive of cache reads and writes and
no reasoning subcount, so thinking is billed inside output tokens here and custom
pricing keeps the reasoning rate equal to the output rate.
"""

from __future__ import annotations

import base64
import io
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from itertools import chain, groupby
from typing import Final

import anthropic
import pytest
from anthropic.types import (
    DocumentBlockParam,
    Message,
    MessageDeltaUsage,
    MessageParam,
    RawMessageStreamEvent,
    TextBlockParam,
    ToolParam,
)
from coverage_registry.schema import LlmCapability
from e2e_config import unique_marker
from e2e_metadata import Capability
from llm_translation.cost_oracle import Normalized, messages_usage
from llm_translation.cost_parity import (
    Clients,
    Deployment,
    Driver,
    Interrupted,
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
    cache_read_tokens,
    cache_write_tokens,
    scenario_params,
    turn_rows,
    until_cache_read,
)
from llm_translation.cost_parity_backends import (
    BEDROCK_HAIKU_CUT_AFTER_CONTENT,
    BEDROCK_HAIKU_CUT_BEFORE_FIRST_BYTE,
    BEDROCK_CONVERSE_HAIKU,
    BEDROCK_FABLE_CONVERSE_US_EAST_1,
    BEDROCK_FABLE_INVOKE_US_EAST_1,
    BEDROCK_GPT_6_1_SOL,
    BEDROCK_HAIKU_5_5,
    BEDROCK_INVOKE_HAIKU_IN_REGION,
    BEDROCK_INVOKE_SONNET_5_IN_REGION,
    BEDROCK_KIMI_K3,
    BEDROCK_KIMI_K3_PLAIN,
    BEDROCK_NOVA_LITE,
    BEDROCK_OPUS_4_6_INVOKE,
    BEDROCK_OPUS_4_8_GLOBAL,
    BEDROCK_SONNET_4_5_CONVERSE,
    BEDROCK_SONNET_4_5_INVOKE,
    BEDROCK_SONNET_5_5_DEFAULT_ROUTE,
    FOUNDRY_FABLE_PLAIN,
    FOUNDRY_HAIKU,
    FOUNDRY_OPUS_4_7,
    FOUNDRY_OPUS_4_8,
    MANTLE_GPT_6_2_SOL,
    MANTLE_GPT_6_2_SOL_SKIP,
)
from llm_translation.cost_parity_bridge import (
    BRIDGE,
    QUESTIONS,
    STORES,
    TOOL_DESCRIPTION,
    TOOL_NAME,
    TOOL_PARAMETERS,
    system_prompt,
)
from llm_translation.sdk_clients import NO_PROXY_CACHE, response_header
from llm_translation.structured_output import SENTIMENT_OUTPUT_FORMAT, SENTIMENT_PROMPT
from proxy_client import ProxyClient
from models import AnthropicMessagesBody, ChatMessage
from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen.canvas import Canvas
from quota_management.spend_tracking.spend_e2e_client import SpendClient

pytestmark = pytest.mark.e2e

FOUNDRY: Final = "llm_translation/test_messages_azure_foundry_e2e.py::TestAzureFoundryMessages"
BEDROCK_MESSAGES: Final = "llm_translation/test_messages_bedrock_e2e.py::TestBedrockMessages"
KIMI: Final = "llm_translation/test_bedrock_kimi_k3_messages_e2e.py::TestBedrockKimiK3Messages"
REASONING_EFFORT: Final = "llm_translation/test_reasoning_effort_e2e.py::TestReasoningEffort"
CALL_ID: Final = "x-litellm-call-id"
RESPONSE_COST: Final = "x-litellm-response-cost"
PROMPT_CACHING: Final = (
    "llm_translation/test_messages_prompt_caching_and_tool_search_e2e.py::TestBedrockMessagesPromptCaching"
)
CACHED_DOCUMENT: Final = "This agreement describes payment terms, renewal dates, and service obligations. " * 120
COUNT_SOURCE: Final = "llm_translation/test_count_tokens_source_e2e.py"
CROSS_REGION_COUNT: Final = (
    "llm_translation/test_messages_count_tokens_bedrock_e2e.py::TestBedrockMessagesCountTokens"
    "::test_count_matches_billed_input_tokens_for_a_model_bedrock_runtime_cannot_count"
)
CLAUDE_COUNTS: Final = "TestBedrockClaudeCountsWithCostMapCountModel"
COUNT_MAX_TOKENS: Final = 16
PDF_LINES_PER_PAGE: Final = 45
LARGE_SYSTEM: Final = " ".join(
    f"Rule {n}: answer in plain English, cite clause {n} when it applies, and never invent a figure."
    for n in range(1, 301)
)
LARGE_TOOL: Final[ToolParam] = {
    "name": "search_orders",
    "description": " ".join(
        f"Filter {n} narrows the order search by the attribute recorded in field_{n}." for n in range(1, 151)
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            f"field_{n}": {"type": "string", "description": f"Order attribute number {n}, matched exactly."}
            for n in range(1, 61)
        },
        "required": ["field_1"],
    },
}
BETA_HEADERS: Final = (
    "llm_translation/test_messages_beta_headers_e2e.py::TestAnthropicBetaHeaders"
    "::test_every_mapped_beta_header_is_accepted_by_the_provider"
)
FORWARDED: Final = (
    "llm_translation/test_messages_prompt_caching_and_tool_search_e2e.py::TestBedrockInvokeForwardedHeaders"
    "::test_bedrock_invoke_messages_accepts_forwarded_headers"
)
FORWARDED_HEADERS: Final = {
    "x-forwarded-for": "10.11.232.194",
    "x-forwarded-port": "443",
    "x-forwarded-proto": "https",
    "x-app": "cli",
}
_BETA_CONFIG: Final = files("litellm").joinpath("anthropic_beta_headers_config.json")
_BETA_CONFIG_FILE: Final = TypeAdapter(dict[str, JsonValue])
_BETA_MAPPING: Final = TypeAdapter(dict[str, str | None])
MID_CONVERSATION_INVOKE: Final = (
    "llm_translation/test_messages_mid_conversation_system_e2e.py::TestBedrockInvokeMidConversationSystem"
)
MID_CONVERSATION_FOUNDRY: Final = (
    "llm_translation/test_messages_mid_conversation_system_native_providers_e2e.py"
    "::TestAzureFoundryMidConversationSystem"
)
SYSTEM_REMINDER: Final = "<system-reminder>Answer with exactly one word.</system-reminder>"
REMINDER_INVALIDATES_CACHE: Final = (
    "the baseline skips this: a mid-conversation system reminder invalidates the prompt cache on the "
    "bedrock_invoke and azure_ai Messages paths, a product bug"
)
TOOL_SEARCH: Final = "llm_translation/test_messages_prompt_caching_and_tool_search_e2e.py::TestAnthropicToolSearch"
TOOL_SEARCH_BETA: Final = "tool-search-tool-2025-10-19,advanced-tool-use-2025-11-20"
TOOL_SEARCH_TOOL: Final[ToolParam] = {
    "name": "ToolSearch",
    "description": "Find available tools by query.",
    "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
}
WEB_FETCH_TOOL: Final[ToolParam] = {
    "name": "WebFetch",
    "description": "Fetch a web page.",
    "input_schema": {
        "type": "object",
        "properties": {"url": {"type": "string"}, "prompt": {"type": "string"}},
        "required": ["url", "prompt"],
    },
}
WEB_SEARCH_TOOL: Final[ToolParam] = {
    "name": "WebSearch",
    "description": "Search the web.",
    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
}
KIMI_SYSTEM: Final = "You are Claude Code, an assistant for software development."
KIMI_BETA: Final = "prompt-caching-scope-2026-01-05,mid-conversation-system-2026-04-07"
WEATHER_TOOL: Final[ToolParam] = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}
NO_EXTRA: Final[Mapping[str, object]] = {}


def _billed(
    input_tokens: int | None, output_tokens: int | None, cache_read: int | None, cache_creation: int | None
) -> Normalized:
    return messages_usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_creation,
    )


def _message_turn(message: Message, call_id: str | None, header_cost: str | None) -> Turn:
    assert call_id, f"/v1/messages for {message.model} answered without x-litellm-call-id"
    usage: Final = message.usage
    return Turn(
        request_id=message.id,
        call_id=call_id,
        usage=_billed(
            usage.input_tokens, usage.output_tokens, usage.cache_read_input_tokens, usage.cache_creation_input_tokens
        ),
        header_cost=None if header_cost is None else float(header_cost),
    )


def _answered(message: Message, headers: Mapping[str, str]) -> Turn:
    return _message_turn(message, response_header(headers, CALL_ID), response_header(headers, RESPONSE_COST))


def _streamed_turn(events: Sequence[RawMessageStreamEvent], call_id: str | None) -> Turn:
    starts: Final = tuple(event.message for event in events if event.type == "message_start")
    deltas: Final[tuple[MessageDeltaUsage, ...]] = tuple(
        event.usage for event in events if event.type == "message_delta"
    )
    assert len(starts) == 1 and deltas, f"/v1/messages stream sent {len(starts)} message_start and {len(deltas)} deltas"
    assert call_id, f"/v1/messages stream for {starts[0].model} answered without x-litellm-call-id"
    opening: Final = starts[0].usage
    closing: Final = deltas[-1]
    return Turn(
        request_id=starts[0].id,
        call_id=call_id,
        usage=_billed(
            closing.input_tokens if closing.input_tokens is not None else opening.input_tokens,
            closing.output_tokens,
            closing.cache_read_input_tokens
            if closing.cache_read_input_tokens is not None
            else opening.cache_read_input_tokens,
            closing.cache_creation_input_tokens
            if closing.cache_creation_input_tokens is not None
            else opening.cache_creation_input_tokens,
        ),
        header_cost=None,
    )


CUT: Final = "llm_translation/test_messages_e2e.py::TestMessagesUpstreamStreamFailure"
CUT_PROMPT: Final = "Count from 1 to 100, one number per line."
SPURIOUS_WEB_SEARCH_FEE: Final = (
    "deferred outside this coverage PR: litellm adds a 0.01 web search fee to a tool_search answer that ran 0 web searches, "
    "because a reported web_search_requests of 0 still counts as a web search "
    "(tool_call_cost_tracking.response_object_includes_web_search_call), Bedrock has no web search calculator, "
    "and the per-call path floors to 1 call at the model's search_context_size_medium; the production fix is "
    "outside the coverage PR"
)


class FrameUsage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None


class FrameMessage(BaseModel):
    usage: FrameUsage | None = None


class FrameDelta(BaseModel):
    text: str | None = None


class StreamFrame(BaseModel):
    type: str = ""
    message: FrameMessage | None = None
    usage: FrameUsage | None = None
    delta: FrameDelta | None = None


COUNTING_TEXT: Final = frozenset("0123456789 \n")
TRACE_TEXT_LIMIT: Final = 300


def _counts(usage: FrameUsage | None) -> str:
    if usage is None:
        return "none"
    return (
        f"in={usage.input_tokens} out={usage.output_tokens} "
        f"cache_read={usage.cache_read_input_tokens} cache_write={usage.cache_creation_input_tokens}"
    )


def _runs(types: Sequence[str]) -> str:
    groups: Final = tuple((kind, len(tuple(run))) for kind, run in groupby(types))
    return ", ".join(kind if count == 1 else f"{kind}*{count}" for kind, count in groups)


def usage_trace(frames: Sequence[StreamFrame], *, unparsed: int = 0) -> str:
    """A sanitized account of a cut counting stream for its failure message: the event
    types in order, the usage counts on message_start and every message_delta, how
    many frames did not parse, and the delivered text reduced to the digits, spaces
    and newlines the count-to-100 fixture answers with. Nothing else of the stream is
    kept, so no key, header, error payload or free text reaches a log."""
    starts: Final = tuple(frame.message.usage for frame in frames if frame.type == "message_start" and frame.message)
    deltas: Final = tuple(_counts(frame.usage) for frame in frames if frame.type == "message_delta")
    text: Final = "".join(frame.delta.text or "" for frame in frames if frame.delta is not None)
    counting: Final = "".join(char for char in text if char in COUNTING_TEXT)[:TRACE_TEXT_LIMIT]
    return (
        f"types=[{_runs(tuple(frame.type for frame in frames))}] unparsed={unparsed} "
        f"message_start=[{', '.join(_counts(usage) for usage in starts)}] message_delta=[{', '.join(deltas)}] "
        f"text={counting!r}"
    )


def _frame(data: str) -> StreamFrame | None:
    try:
        return StreamFrame.model_validate_json(data)
    except ValidationError:
        return None


def _delivered_usage(frames: Sequence[StreamFrame]) -> Normalized:
    """The usage the events delivered before the cut reported: input and cache counts
    on message_start, output on the last message_delta if one arrived, else the
    message_start count, which is what the proxy rebuilds from the relayed chunks."""
    starts: Final = tuple(frame.message for frame in frames if frame.type == "message_start" and frame.message)
    opening: Final = starts[0].usage if starts else None
    closing: Final = tuple(frame.usage for frame in frames if frame.type == "message_delta" and frame.usage)
    output_from: Final = closing[-1] if closing else opening
    return messages_usage(
        input_tokens=opening.input_tokens if opening else None,
        output_tokens=output_from.output_tokens if output_from else None,
        cache_read_input_tokens=opening.cache_read_input_tokens if opening else None,
        cache_creation_input_tokens=opening.cache_creation_input_tokens if opening else None,
    )


def _drained(
    stream: Iterable[RawMessageStreamEvent],
) -> tuple[tuple[RawMessageStreamEvent, ...], anthropic.APIStatusError | None]:
    received: Final[list[RawMessageStreamEvent]] = []  # mutable-ok: events delivered before the stream raises
    try:
        for event in stream:
            received.append(event)
    except anthropic.APIStatusError as cut:
        return tuple(received), cut
    return tuple(received), None


def _cut_after_content_in_the_sdk(clients: Clients, key: str, model: str) -> tuple[Sent, ...]:
    raw: Final = clients.sdk.anthropic(key).messages.with_raw_response.create(
        model=model,
        max_tokens=300,
        stream=True,
        messages=[{"role": "user", "content": CUT_PROMPT}],
        extra_body=NO_PROXY_CACHE,
    )
    call_id: Final = response_header(raw.headers, CALL_ID)
    events, cut = _drained(raw.parse())
    assert events and events[0].type == "message_start", f"the stream did not open with message_start: {events[:1]}"
    assert cut is not None, "the edge cut the upstream, yet the SDK stream ended without raising"
    assert call_id, f"/v1/messages stream for {model} answered without x-litellm-call-id"
    frames: Final = tuple(StreamFrame.model_validate_json(event.model_dump_json()) for event in events)
    return (Interrupted(call_id=call_id, usage=_delivered_usage(frames), trace=usage_trace(frames)),)


def _cut_after_content_as_sse(clients: Clients, key: str, model: str) -> tuple[Sent, ...]:
    outcome: Final = clients.proxy.messages_stream(
        key,
        AnthropicMessagesBody(
            model=model, max_tokens=300, stream=True, messages=[ChatMessage(role="user", content=CUT_PROMPT)]
        ),
    )
    assert outcome.is_streaming and outcome.stream_error == "event: error", (
        f"the cut stream was not an SSE stream ending in an error event: {outcome.status_code} {outcome.stream_error}"
    )
    assert outcome.call_id, f"/v1/messages stream for {model} answered without x-litellm-call-id"
    parsed: Final = tuple(map(_frame, outcome.stream_events))
    frames: Final = tuple(frame for frame in parsed if frame is not None)
    trace: Final = usage_trace(frames, unparsed=len(parsed) - len(frames))
    return (Interrupted(call_id=outcome.call_id, usage=_delivered_usage(frames), trace=trace),)


def _refused_before_the_first_byte(error: anthropic.APIStatusError) -> Rejected:
    call_id: Final = response_header(error.response.headers, CALL_ID)
    assert 500 <= error.status_code < 600, f"a hang-up before the first byte answered {error.status_code}"
    assert call_id, f"the {error.status_code} answer carries no x-litellm-call-id"
    return Rejected(call_id=call_id, status_code=error.status_code)


def _cut_before_the_first_byte_in_the_sdk(clients: Clients, key: str, model: str) -> tuple[Sent, ...]:
    messages: Final = clients.sdk.anthropic(key).messages
    try:
        messages.create(
            model=model,
            max_tokens=300,
            stream=True,
            messages=[{"role": "user", "content": CUT_PROMPT}],
            extra_body=NO_PROXY_CACHE,
        )
    except anthropic.APIStatusError as error:
        return (_refused_before_the_first_byte(error),)
    return pytest.fail("the upstream hung up before its first byte, yet the SDK opened a stream")


def _cut_before_the_first_byte_as_json(clients: Clients, key: str, model: str) -> tuple[Sent, ...]:
    outcome: Final = clients.proxy.messages_stream(
        key,
        AnthropicMessagesBody(
            model=model, max_tokens=300, stream=True, messages=[ChatMessage(role="user", content=CUT_PROMPT)]
        ),
    )
    assert not outcome.is_streaming and 500 <= outcome.status_code < 600, (
        f"a hang-up before the first byte answered {outcome.status_code} streaming={outcome.is_streaming}"
    )
    assert outcome.call_id, f"the {outcome.status_code} answer carries no x-litellm-call-id"
    return (Rejected(call_id=outcome.call_id, status_code=outcome.status_code),)


def _ask(
    *,
    prompt: str,
    max_tokens: int,
    tools: list[ToolParam] | None = None,
    extra_body: Mapping[str, object] = NO_EXTRA,
    stream: bool = False,
) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        messages: Final = clients.sdk.anthropic(key).messages
        history: Final[list[MessageParam]] = [{"role": "user", "content": prompt}]
        body: Final = {**NO_PROXY_CACHE, **extra_body}
        tool_list: Final = anthropic.omit if tools is None else tools
        if stream:
            raw_stream: Final = messages.with_raw_response.create(
                model=model, max_tokens=max_tokens, messages=history, tools=tool_list, stream=True, extra_body=body
            )
            return (_streamed_turn(tuple(raw_stream.parse()), response_header(raw_stream.headers, CALL_ID)),)
        raw: Final = messages.with_raw_response.create(
            model=model, max_tokens=max_tokens, messages=history, tools=tool_list, extra_body=body
        )
        return (_answered(raw.parse(), raw.headers),)

    return drive


def _kimi_model_switch_probe(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    probe: Final[MessageParam] = {
        "role": "user",
        "content": [{"type": "text", "text": "Hi", "cache_control": {"type": "ephemeral"}}],
    }
    raw: Final = clients.sdk.anthropic(key).messages.with_raw_response.create(
        model=model,
        max_tokens=1,
        system=KIMI_SYSTEM,
        messages=[probe],
        extra_headers={"anthropic-beta": KIMI_BETA},
        extra_query={"beta": "true"},
        extra_body=NO_PROXY_CACHE,
    )
    return (_answered(raw.parse(), raw.headers),)


def _document_question(marker: str) -> list[MessageParam]:
    document: Final[TextBlockParam] = {
        "type": "text",
        "text": f"{marker} {CACHED_DOCUMENT}",
        "cache_control": {"type": "ephemeral"},
    }
    question: Final[TextBlockParam] = {"type": "text", "text": "What are the payment terms?"}
    return [{"role": "user", "content": [document, question]}]


def _document_turn(clients: Clients, key: str, model: str, marker: str) -> Turn:
    raw: Final = clients.sdk.anthropic(key).messages.with_raw_response.create(
        model=model, max_tokens=100, messages=_document_question(marker), extra_body=NO_PROXY_CACHE
    )
    return _answered(raw.parse(), raw.headers)


def _streamed_document_turn(clients: Clients, key: str, model: str, marker: str) -> Turn:
    raw: Final = clients.sdk.anthropic(key).messages.with_raw_response.create(
        model=model, max_tokens=100, messages=_document_question(marker), stream=True, extra_body=NO_PROXY_CACHE
    )
    return _streamed_turn(tuple(raw.parse()), response_header(raw.headers, CALL_ID))


def _creates_cache(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    written: Final = _document_turn(clients, key, model, unique_marker())
    assert cache_write_tokens(written) > 0, f"{model}: the cache-marked document wrote no cache: {written.usage}"
    return (written,)


def _reads_cache(*, stream: bool) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        marker: Final = unique_marker()
        written: Final = _document_turn(clients, key, model, marker)
        assert cache_write_tokens(written) > 0, f"{model}: the cache-marked document wrote no cache: {written.usage}"
        read: Final = _streamed_document_turn if stream else _document_turn
        return (written, *until_cache_read(lambda: read(clients, key, model, marker)))

    return drive


@dataclass(frozen=True, slots=True)
class CountedShape:
    """A prompt shape from the count-token baselines, whose billed /v1/messages call
    is the cost scenario (the count call next to it bills nothing)."""

    name: str
    system: str | None = None
    tool: ToolParam | None = None
    pdf_pages: int = 0


COUNTED_SHAPES: Final = (
    CountedShape(name="baseline"),
    CountedShape(name="large_system", system=LARGE_SYSTEM),
    CountedShape(name="large_tool", tool=LARGE_TOOL),
    CountedShape(name="system_and_tool", system=LARGE_SYSTEM, tool=LARGE_TOOL),
    CountedShape(name="pdf_1_page", pdf_pages=1),
    CountedShape(name="pdf_12_pages", pdf_pages=12),
)


def _pdf(pages: int) -> str:
    buffer: Final = io.BytesIO()
    canvas: Final = Canvas(buffer, pagesize=LETTER, invariant=True)
    for page in range(1, pages + 1):
        for line in range(1, PDF_LINES_PER_PAGE + 1):
            canvas.drawString(
                72, 740 - 14 * line, f"Page {page}, line {line}: revenue, costs and headcount for region {line}."
            )
        canvas.showPage()
    canvas.save()
    return base64.b64encode(buffer.getvalue()).decode()


def _counted_turn(shape: CountedShape) -> MessageParam:
    question: Final[TextBlockParam] = {"type": "text", "text": f"Reply with one word. {unique_marker()}"}
    if shape.pdf_pages == 0:
        return {"role": "user", "content": [question]}
    document: Final[DocumentBlockParam] = {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": _pdf(shape.pdf_pages)},
    }
    return {"role": "user", "content": [document, question]}


def _billed_like_the_count(shape: CountedShape) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        raw: Final = clients.sdk.anthropic(key).messages.with_raw_response.create(
            model=model,
            max_tokens=COUNT_MAX_TOKENS,
            messages=[_counted_turn(shape)],
            system=anthropic.omit if shape.system is None else shape.system,
            tools=anthropic.omit if shape.tool is None else [shape.tool],
            extra_body=NO_PROXY_CACHE,
        )
        return (_answered(raw.parse(), raw.headers),)

    return drive


def _billed_long_fox_prompt(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    prompt: Final = f"{unique_marker()} " + "The quick brown fox jumps over the lazy dog. " * 40
    raw: Final = clients.sdk.anthropic(key).messages.with_raw_response.create(
        model=model, max_tokens=1, messages=[{"role": "user", "content": prompt}], extra_body=NO_PROXY_CACHE
    )
    return (_answered(raw.parse(), raw.headers),)


def _counted_shapes(
    deployment: Deployment, tag: str, test: str, shapes: tuple[CountedShape, ...]
) -> tuple[Scenario, ...]:
    return tuple(
        chain.from_iterable(
            _both(
                deployment,
                "pdf_input" if shape.pdf_pages else "basic",
                "nonstream",
                (f"{COUNT_SOURCE}::{test}[{shape.name}]",),
                _billed_like_the_count(shape),
                capabilities=(Capability.PDF_INPUT,) if shape.pdf_pages else (),
                variant=f"billed_count_{tag}_{shape.name}",
            )
            for shape in shapes
        )
    )


BRIDGE_TOOL: Final[ToolParam] = {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "input_schema": TOOL_PARAMETERS}


def _bridge_history(answers: tuple[str, ...]) -> list[MessageParam]:
    earlier: Final = chain.from_iterable(
        (_user(question), _assistant(answer)) for question, answer in zip(QUESTIONS, answers, strict=False)
    )
    return [*earlier, _user(QUESTIONS[len(answers)])]


def _user(text: str) -> MessageParam:
    return {"role": "user", "content": text}


def _assistant(text: str) -> MessageParam:
    return {"role": "assistant", "content": text}


def _bridge_reply(
    clients: Clients, key: str, model: str, prompt: str, answers: tuple[str, ...], store: bool | None, stream: bool
) -> tuple[Turn, str]:
    messages: Final = clients.sdk.anthropic(key).messages
    extra_body: Final = {**NO_PROXY_CACHE, **({} if store is None else {"store": store})}
    if stream:
        streamed: Final = messages.with_raw_response.create(
            model=model,
            max_tokens=256,
            system=prompt,
            messages=_bridge_history(answers),
            tools=[BRIDGE_TOOL],
            tool_choice={"type": "none"},
            stream=True,
            extra_body=extra_body,
        )
        events: Final = tuple(streamed.parse())
        text: Final = "".join(
            event.delta.text
            for event in events
            if event.type == "content_block_delta" and event.delta.type == "text_delta"
        )
        return _streamed_turn(events, response_header(streamed.headers, CALL_ID)), text
    raw: Final = messages.with_raw_response.create(
        model=model,
        max_tokens=256,
        system=prompt,
        messages=_bridge_history(answers),
        tools=[BRIDGE_TOOL],
        tool_choice={"type": "none"},
        extra_body=extra_body,
    )
    message: Final = raw.parse()
    return _answered(message, raw.headers), "".join(block.text for block in message.content if block.type == "text")


def _bridged_conversation(*, store: bool | None, stream: bool) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        prompt: Final = system_prompt(unique_marker())

        def continue_from(so_far: tuple[tuple[Turn, str], ...]) -> tuple[tuple[Turn, str], ...]:
            if len(so_far) == len(QUESTIONS):
                return so_far
            answers: Final = tuple(text for _, text in so_far)
            return continue_from((*so_far, _bridge_reply(clients, key, model, prompt, answers, store, stream)))

        turns: Final = tuple(turn for turn, _ in continue_from(()))
        assert any(cache_read_tokens(turn) > 0 for turn in turns[1:]), (
            f"{model}: no continued turn read the cached system prompt: {[turn.usage for turn in turns]}"
        )
        return turns

    return drive


def _bridge(streaming: Streaming, test: str) -> tuple[Scenario, ...]:
    return tuple(
        chain.from_iterable(
            _both(
                MANTLE_GPT_6_2_SOL,
                "prompt_cache_5m",
                streaming,
                (f"{BRIDGE}::{test}[{store_id}-bedrock_mantle]",),
                _bridged_conversation(store=store, stream=streaming == "stream"),
                capabilities=CACHING,
                variant=f"bridge_{store_id}",
                skip_reason=MANTLE_GPT_6_2_SOL_SKIP,
            )
            for store, store_id in STORES
        )
    )


def _forwarded_headers(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    raw: Final = clients.sdk.anthropic(key).messages.with_raw_response.create(
        model=model,
        max_tokens=32,
        messages=[_user(f"Reply with one word. {unique_marker()}")],
        extra_headers=FORWARDED_HEADERS,
        extra_body=NO_PROXY_CACHE,
    )
    return (_answered(raw.parse(), raw.headers),)


def _mapped_beta_headers(provider: str) -> str:
    """Every beta header litellm maps for the provider, read from the mapping litellm
    ships, the same list the beta-header baseline sends."""
    config: Final = _BETA_CONFIG_FILE.validate_json(_BETA_CONFIG.read_text())
    mapping: Final = _BETA_MAPPING.validate_python(config[provider])
    header_only: Final = _BETA_MAPPING.validate_python(config.get(f"{provider}_header_only", {}))
    return ",".join(sorted(name for name, value in {**mapping, **header_only}.items() if value is not None))


def _every_mapped_beta_header(provider: str) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        raw: Final = clients.sdk.anthropic(key).messages.with_raw_response.create(
            model=model,
            max_tokens=64,
            messages=[_user("Say 'hello' and nothing else")],
            extra_headers={"anthropic-beta": _mapped_beta_headers(provider)},
            extra_body=NO_PROXY_CACHE,
        )
        return (_answered(raw.parse(), raw.headers),)

    return drive


def _cached_system_block(marker: str) -> TextBlockParam:
    text: Final = f"Run {marker}.\n" + " ".join(f"Reference paragraph {index}." for index in range(1500))
    return {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}


def _first_user_text(marker: str) -> str:
    notes: Final = " ".join(f"Session note {index}." for index in range(100))
    return f"Reply with one word. Attempt {marker}.\n{notes}"


def _cached_text(text: str) -> dict[str, object]:
    return {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}


def _system_turn(clients: Clients, key: str, model: str, marker: str, conversation: list[dict[str, object]]) -> Turn:
    """The conversation goes out as `extra_body` messages because a mid-conversation
    role="system" turn is outside the Anthropic SDK's message types."""
    raw: Final = clients.sdk.anthropic(key).messages.with_raw_response.create(
        model=model,
        max_tokens=64,
        system=[_cached_system_block(marker)],
        messages=[],
        extra_body={**NO_PROXY_CACHE, "messages": conversation},
    )
    return _answered(raw.parse(), raw.headers)


def _reminder_conversation(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    marker: Final = unique_marker()
    first: Final[dict[str, object]] = {"role": "user", "content": [_cached_text(_first_user_text(marker))]}
    opening: Final = _system_turn(clients, key, model, marker, [first])
    assert cache_write_tokens(opening) > 0, f"{model}: the cache-marked opening turn wrote no cache: {opening.usage}"
    reminder: Final[list[dict[str, object]]] = [
        first,
        {"role": "assistant", "content": [{"type": "text", "text": "OK."}]},
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_REMINDER}]},
        {"role": "user", "content": [_cached_text("Reply with one word again.")]},
    ]
    return (opening, *until_cache_read(lambda: _system_turn(clients, key, model, marker, reminder)))


def _deferred_tool(name: str, description: str, argument: str) -> dict[str, object]:
    return {
        "name": name,
        "description": description,
        "input_schema": {"type": "object", "properties": {argument: {"type": "string"}}, "required": [argument]},
        "defer_loading": True,
    }


DEFERRED_TOOLS: Final[list[dict[str, object]]] = [
    {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
    _deferred_tool("get_weather", "Get the current weather for a location", "location"),
    _deferred_tool("get_stock_price", "Get the current stock price for a ticker symbol", "ticker"),
]


def _tool_search(*, stream: bool) -> Driver:
    """The tool search and deferred tools go out as `extra_body` tools because
    `defer_loading` and the regex search tool are outside the SDK's tool types."""

    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        messages: Final = clients.sdk.anthropic(key).messages
        question: Final = [_user(f"Find the weather tool for Tokyo. {unique_marker()}")]
        body: Final = {**NO_PROXY_CACHE, "tools": DEFERRED_TOOLS}
        headers: Final = {"anthropic-beta": TOOL_SEARCH_BETA}
        if stream:
            streamed: Final = messages.with_raw_response.create(
                model=model, max_tokens=1024, messages=question, extra_headers=headers, extra_body=body, stream=True
            )
            return (_streamed_turn(tuple(streamed.parse()), response_header(streamed.headers, CALL_ID)),)
        raw: Final = messages.with_raw_response.create(
            model=model, max_tokens=1024, messages=question, extra_headers=headers, extra_body=body
        )
        return (_answered(raw.parse(), raw.headers),)

    return drive


def _tool_result_of_only_tool_references(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    """The tool_reference blocks go out as `extra_body` messages because they are
    outside the SDK's content block types."""
    conversation: Final[list[dict[str, object]]] = [
        {"role": "user", "content": "find web tools"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": "ToolSearch", "input": {"q": "web"}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": [
                        {"type": "tool_reference", "tool_name": "WebFetch"},
                        {"type": "tool_reference", "tool_name": "WebSearch"},
                    ],
                },
                {"type": "text", "text": "reply ok"},
            ],
        },
    ]
    raw: Final = (
        clients.sdk.anthropic(key)
        .with_options(timeout=180)
        .messages.with_raw_response.create(
            model=model,
            max_tokens=64,
            messages=[],
            tools=[TOOL_SEARCH_TOOL, WEB_FETCH_TOOL, WEB_SEARCH_TOOL],
            extra_body={**NO_PROXY_CACHE, "messages": conversation},
        )
    )
    return (_answered(raw.parse(), raw.headers),)


def _both(
    deployment: Deployment,
    capability: LlmCapability,
    streaming: Streaming,
    sources: tuple[str, ...],
    drive: Driver,
    *,
    capabilities: tuple[Capability, ...] = (),
    variant: str = "",
    skip_reason: str | None = None,
    edge_host: bool = False,
    default_calculation_deferred_reason: str | None = None,
) -> tuple[Scenario, Scenario]:
    def build(pricing: Pricing) -> Scenario:
        return Scenario(
            endpoint="messages",
            edge_host=edge_host,
            calculation_deferred_reason=default_calculation_deferred_reason if pricing == "default" else None,
            deployment=deployment,
            capability=capability,
            streaming=streaming,
            pricing=pricing,
            sources=sources,
            drive=drive,
            capabilities=capabilities,
            variant=variant,
            skip_reason=skip_reason,
        )

    return build("default"), build("custom")


TOOLS: Final = (Capability.FUNCTION_CALLING,)
CACHING: Final = (Capability.PROMPT_CACHING,)
WEATHER_PROMPT: Final = "What is the weather in Paris? Use the tool."

SCENARIOS: Final = (
    *_both(
        BEDROCK_HAIKU_CUT_AFTER_CONTENT,
        "upstream_stream_failure",
        "stream",
        (f"{CUT}::test_interrupted_upstream_stream_raises_in_the_anthropic_sdk[bedrock_at_a_frame_boundary]",),
        _cut_after_content_in_the_sdk,
        variant="cut_after_content_sdk",
        edge_host=True,
    ),
    *_both(
        BEDROCK_HAIKU_CUT_AFTER_CONTENT,
        "upstream_stream_failure",
        "stream",
        (f"{CUT}::test_interrupted_upstream_stream_is_an_anthropic_error_event[bedrock_at_a_frame_boundary]",),
        _cut_after_content_as_sse,
        variant="cut_after_content_sse",
        edge_host=True,
    ),
    *_both(
        BEDROCK_HAIKU_CUT_BEFORE_FIRST_BYTE,
        "upstream_stream_failure",
        "stream",
        (
            f"{CUT}::test_upstream_that_hangs_up_before_the_first_byte_raises_with_its_status_in_the_anthropic_sdk"
            "[bedrock_before_the_first_byte]",
        ),
        _cut_before_the_first_byte_in_the_sdk,
        variant="cut_before_first_byte_sdk",
        edge_host=True,
    ),
    *_both(
        BEDROCK_HAIKU_CUT_BEFORE_FIRST_BYTE,
        "upstream_stream_failure",
        "stream",
        (
            f"{CUT}::test_upstream_that_hangs_up_before_the_first_byte_is_a_json_error_with_its_status"
            "[bedrock_before_the_first_byte]",
        ),
        _cut_before_the_first_byte_as_json,
        variant="cut_before_first_byte_json",
        edge_host=True,
    ),
    *_both(
        FOUNDRY_HAIKU,
        "basic",
        "nonstream",
        (f"{FOUNDRY}::test_basic_nonstream",),
        _ask(prompt="Reply with one word.", max_tokens=64),
    ),
    *_both(
        FOUNDRY_HAIKU,
        "basic",
        "stream",
        (f"{FOUNDRY}::test_basic_stream",),
        _ask(prompt="Count from one to three.", max_tokens=64, stream=True),
    ),
    *_both(
        FOUNDRY_HAIKU,
        "tool_use",
        "nonstream",
        (f"{FOUNDRY}::test_tool_use_nonstream",),
        _ask(prompt=WEATHER_PROMPT, max_tokens=256, tools=[WEATHER_TOOL]),
        capabilities=TOOLS,
    ),
    *_both(
        FOUNDRY_HAIKU,
        "tool_use",
        "stream",
        (f"{FOUNDRY}::test_tool_use_stream",),
        _ask(prompt=WEATHER_PROMPT, max_tokens=256, tools=[WEATHER_TOOL], stream=True),
        capabilities=TOOLS,
    ),
    *_both(
        FOUNDRY_HAIKU,
        "structured_output",
        "nonstream",
        (f"{FOUNDRY}::test_output_format_returns_schema_json",),
        _ask(prompt=SENTIMENT_PROMPT, max_tokens=128, extra_body={"output_format": SENTIMENT_OUTPUT_FORMAT}),
        capabilities=(Capability.RESPONSE_SCHEMA,),
    ),
    *_both(
        BEDROCK_CONVERSE_HAIKU,
        "structured_output",
        "nonstream",
        (f"{BEDROCK_MESSAGES}::test_converse_output_format_returns_schema_json_text",),
        _ask(prompt=SENTIMENT_PROMPT, max_tokens=128, extra_body={"output_format": SENTIMENT_OUTPUT_FORMAT}),
        capabilities=(Capability.RESPONSE_SCHEMA,),
    ),
    *_both(
        BEDROCK_NOVA_LITE,
        "basic",
        "stream",
        (f"{BEDROCK_MESSAGES}::test_nova_stream_relays_text_usage_and_stop",),
        _ask(prompt="Say hello in one short sentence.", max_tokens=64, stream=True),
    ),
    *_both(
        BEDROCK_KIMI_K3,
        "basic",
        "nonstream",
        (f"{KIMI}::test_model_switch_probe_max_tokens_1_returns_message",),
        _kimi_model_switch_probe,
        variant="model_switch_probe",
    ),
    *_both(
        BEDROCK_OPUS_4_6_INVOKE,
        "thinking",
        "nonstream",
        (f"{REASONING_EFFORT}::test_bedrock_invoke_messages_returns_reasoning",),
        _ask(
            prompt="What is 47 times 53? Give a short answer.",
            max_tokens=1024,
            extra_body={"reasoning_effort": "high"},
        ),
        capabilities=(Capability.REASONING,),
        variant="reasoning_effort",
    ),
    *_counted_shapes(
        BEDROCK_SONNET_5_5_DEFAULT_ROUTE,
        "sonnet_5_5",
        f"{CLAUDE_COUNTS}::test_sonnet_count_names_the_count_model_and_matches_billed_input",
        COUNTED_SHAPES,
    ),
    *_counted_shapes(
        BEDROCK_HAIKU_5_5,
        "haiku_5_5",
        f"{CLAUDE_COUNTS}::test_haiku_count_names_the_count_model_and_matches_billed_input",
        COUNTED_SHAPES,
    ),
    *_counted_shapes(
        BEDROCK_KIMI_K3_PLAIN,
        "kimi_k3",
        "TestBedrockKimiCountsWithFramedLocalEstimate::test_text_estimate_matches_billed_input",
        COUNTED_SHAPES[:2],
    ),
    *_both(
        BEDROCK_OPUS_4_8_GLOBAL,
        "basic",
        "nonstream",
        (CROSS_REGION_COUNT,),
        _billed_long_fox_prompt,
        variant="billed_count_cross_region",
    ),
    *_both(
        BEDROCK_SONNET_4_5_INVOKE,
        "basic",
        "nonstream",
        (FORWARDED,),
        _forwarded_headers,
        variant="forwarded_headers",
    ),
    *_both(
        FOUNDRY_FABLE_PLAIN,
        "basic",
        "nonstream",
        (f"{BETA_HEADERS}[azure-ai]",),
        _every_mapped_beta_header("azure_ai"),
        variant="mapped_beta_headers",
    ),
    *_both(
        BEDROCK_FABLE_INVOKE_US_EAST_1,
        "basic",
        "nonstream",
        (f"{BETA_HEADERS}[bedrock-invoke]",),
        _every_mapped_beta_header("bedrock"),
        variant="mapped_beta_headers",
    ),
    *_both(
        BEDROCK_FABLE_CONVERSE_US_EAST_1,
        "basic",
        "nonstream",
        (f"{BETA_HEADERS}[bedrock-converse]",),
        _every_mapped_beta_header("bedrock_converse"),
        variant="mapped_beta_headers",
    ),
    *_both(
        BEDROCK_INVOKE_HAIKU_IN_REGION,
        "mid_conversation_system",
        "nonstream",
        (f"{MID_CONVERSATION_INVOKE}::test_unflagged_model_converts_system_reminder_and_succeeds",),
        _reminder_conversation,
        capabilities=(Capability.MID_CONVERSATION_SYSTEM, Capability.PROMPT_CACHING),
        variant="unflagged",
    ),
    *_both(
        BEDROCK_INVOKE_SONNET_5_IN_REGION,
        "mid_conversation_system",
        "nonstream",
        (f"{MID_CONVERSATION_INVOKE}::test_flagged_model_keeps_prompt_cache_across_system_reminder",),
        _reminder_conversation,
        capabilities=(Capability.MID_CONVERSATION_SYSTEM, Capability.PROMPT_CACHING),
        variant="flagged",
        skip_reason=REMINDER_INVALIDATES_CACHE,
    ),
    *_both(
        FOUNDRY_OPUS_4_7,
        "mid_conversation_system",
        "nonstream",
        (f"{MID_CONVERSATION_FOUNDRY}::test_unflagged_model_converts_system_reminder_and_succeeds",),
        _reminder_conversation,
        capabilities=(Capability.MID_CONVERSATION_SYSTEM, Capability.PROMPT_CACHING),
        variant="unflagged",
    ),
    *_both(
        FOUNDRY_OPUS_4_8,
        "mid_conversation_system",
        "nonstream",
        (f"{MID_CONVERSATION_FOUNDRY}::test_flagged_model_keeps_prompt_cache_across_system_reminder",),
        _reminder_conversation,
        capabilities=(Capability.MID_CONVERSATION_SYSTEM, Capability.PROMPT_CACHING),
        variant="flagged",
        skip_reason=REMINDER_INVALIDATES_CACHE,
    ),
    *_both(
        BEDROCK_SONNET_4_5_CONVERSE,
        "tool_search",
        "nonstream",
        (f"{TOOL_SEARCH}::test_anthropic_tool_search_returns_a_message[bedrock-converse]",),
        _tool_search(stream=False),
        capabilities=(Capability.TOOL_SEARCH,),
    ),
    *_both(
        BEDROCK_SONNET_4_5_CONVERSE,
        "tool_search",
        "stream",
        (f"{TOOL_SEARCH}::test_anthropic_tool_search_streaming_returns_a_message[bedrock-converse]",),
        _tool_search(stream=True),
        capabilities=(Capability.TOOL_SEARCH,),
    ),
    *_both(
        BEDROCK_SONNET_4_5_INVOKE,
        "tool_search",
        "nonstream",
        (f"{TOOL_SEARCH}::test_anthropic_tool_search_returns_a_message[bedrock-invoke]",),
        _tool_search(stream=False),
        capabilities=(Capability.TOOL_SEARCH,),
        default_calculation_deferred_reason=SPURIOUS_WEB_SEARCH_FEE,
    ),
    *_both(
        BEDROCK_SONNET_4_5_INVOKE,
        "tool_search",
        "stream",
        (f"{TOOL_SEARCH}::test_anthropic_tool_search_streaming_returns_a_message[bedrock-invoke]",),
        _tool_search(stream=True),
        capabilities=(Capability.TOOL_SEARCH,),
        default_calculation_deferred_reason=SPURIOUS_WEB_SEARCH_FEE,
    ),
    *_both(
        BEDROCK_GPT_6_1_SOL,
        "tool_search",
        "nonstream",
        (f"{BEDROCK_MESSAGES}::test_converse_tool_result_of_only_tool_references_is_accepted",),
        _tool_result_of_only_tool_references,
        capabilities=(Capability.TOOL_SEARCH,),
        variant="tool_reference_result",
    ),
    *_bridge("nonstream", "test_messages_conversation_caches_the_system_prompt_on_every_continued_turn"),
    *_bridge("stream", "test_streamed_messages_conversation_caches_the_system_prompt_on_every_continued_turn"),
    *_both(
        BEDROCK_SONNET_4_5_CONVERSE,
        "prompt_cache_5m",
        "nonstream",
        (f"{PROMPT_CACHING}::test_bedrock_messages_prompt_caching_creates_cache[bedrock-converse]",),
        _creates_cache,
        capabilities=CACHING,
        variant="creates_cache",
    ),
    *_both(
        BEDROCK_SONNET_4_5_CONVERSE,
        "prompt_cache_5m",
        "nonstream",
        (f"{PROMPT_CACHING}::test_bedrock_messages_prompt_caching_reads_cache_on_second_call[bedrock-converse]",),
        _reads_cache(stream=False),
        capabilities=CACHING,
        variant="reads_cache",
    ),
    *_both(
        BEDROCK_SONNET_4_5_CONVERSE,
        "prompt_cache_5m",
        "stream",
        (f"{PROMPT_CACHING}::test_bedrock_messages_streaming_prompt_caching_reads_cache[bedrock-converse]",),
        _reads_cache(stream=True),
        capabilities=CACHING,
        variant="reads_cache",
    ),
    *_both(
        BEDROCK_SONNET_4_5_INVOKE,
        "prompt_cache_5m",
        "nonstream",
        (f"{PROMPT_CACHING}::test_bedrock_messages_prompt_caching_creates_cache[bedrock-invoke]",),
        _creates_cache,
        capabilities=CACHING,
        variant="creates_cache",
    ),
    *_both(
        BEDROCK_SONNET_4_5_INVOKE,
        "prompt_cache_5m",
        "nonstream",
        (f"{PROMPT_CACHING}::test_bedrock_messages_prompt_caching_reads_cache_on_second_call[bedrock-invoke]",),
        _reads_cache(stream=False),
        capabilities=CACHING,
        variant="reads_cache",
    ),
    *_both(
        BEDROCK_SONNET_4_5_INVOKE,
        "prompt_cache_5m",
        "stream",
        (f"{PROMPT_CACHING}::test_bedrock_messages_streaming_prompt_caching_reads_cache[bedrock-invoke]",),
        _reads_cache(stream=True),
        capabilities=CACHING,
        variant="reads_cache",
    ),
)


class TestMessagesCostParity:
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
