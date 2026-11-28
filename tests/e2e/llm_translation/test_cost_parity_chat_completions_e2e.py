"""Cost parity for the /chat/completions translation scenarios on Gemini, Vertex
Gemini, Bedrock (Converse, Invoke, Mantle, unprefixed) and Azure (OpenAI, AI Foundry).

Each scenario mirrors the request shape and model of the baseline test(s) named in
its `sources`, once at the backend's cost-map rates and once at custom rates, and
is judged by three separate checks (see cost_parity.py). The chat baselines send
`ChatBody` over the shared transport, so these do too, which also keeps the
x-litellm-call-id and x-litellm-response-cost headers.
"""

from __future__ import annotations

import base64
import os
from itertools import chain
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from coverage_registry.schema import LlmCapability
from e2e_config import unique_marker
from e2e_metadata import Capability
from llm_translation.cost_parity import (
    Clients,
    Deployment,
    Driver,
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
    chat_billed_usage,
    scenario_params,
    turn_rows,
    until_cache_read,
)
from llm_translation.cost_parity_backends import (
    AZURE_NANO,
    BEDROCK_FABLE_CONVERSE,
    BEDROCK_GPT_6_SOL,
    BEDROCK_HAIKU,
    BEDROCK_HAIKU_BATCH_DEPLOYMENT,
    BEDROCK_INVOKE_HAIKU,
    BEDROCK_INVOKE_HAIKU_IN_REGION,
    BEDROCK_INVOKE_SONNET_5_IN_REGION,
    BEDROCK_NOVA_LITE,
    BEDROCK_OPUS_4_6_INVOKE,
    BEDROCK_SONNET_4_6,
    BEDROCK_SONNET_5_5,
    FOUNDRY_FABLE,
    FOUNDRY_HAIKU,
    FOUNDRY_HAIKU_CACHE_INJECTION,
    FOUNDRY_HAIKU_CACHE_MARKS,
    GEMINI_FLASH,
    GEMINI_FLASH_DROP_PARAMS,
    GEMINI_FLASH_GATEWAY_CONFIG,
    GEMINI_FLASH_LITE,
    GEMINI_FLASH_SHORT_TOOL_IDS,
    MANTLE_GPT_6_2_SOL,
    MANTLE_GPT_6_2_SOL_SKIP,
    MANTLE_OUTPUT_LIMIT_TOKENS,
    MANTLE_TERRA,
    MANTLE_TERRA_DEPLOYMENT_LIMIT,
    VERTEX_FLASH,
    VERTEX_FLASH_CREDENTIALED,
    VERTEX_FLASH_DROP_PARAMS,
    VERTEX_GEMINI_3_PREVIEW_MAPS,
    VERTEX_GEMINI_3_PREVIEW_SEARCH,
)
from llm_translation.cost_parity_bridge import BRIDGE, QUESTIONS, STORES, system_prompt
from llm_translation.cost_parity_bridge import CHAT_TOOL as BRIDGE_CHAT_TOOL
from models import (
    CacheControl,
    ChatAssistantTurn,
    ChatBody,
    ChatMessage,
    ChatResponse,
    ChatStreamOptions,
    ChatTool,
    ChatToolFunction,
    ChatToolResultTurn,
    ChatTurn,
    GeminiUrlContextTool,
    GoogleMapsTool,
    GoogleSearchTool,
    ImageContentPart,
    ImageUrl,
    TextContentPart,
    ThinkingParam,
    ToolCall,
    ToolCallFunction,
    Usage,
)
from proxy_client import ProxyClient
from pydantic import BaseModel, JsonValue
from quota_management.spend_tracking.spend_e2e_client import SpendClient

pytestmark = pytest.mark.e2e

REGRESSION: Final = "llm_translation/test_chat_completions_regression_e2e.py"
VERTEX_CAPABILITIES: Final = "llm_translation/test_vertex_capabilities_e2e.py::TestVertexCapabilities"
VERTEX_CACHE_TTL: Final = "300s"
VERTEX_COLD_ATTEMPTS: Final = 8
VERTEX_CACHE_REJECTION: Final = "minimum token count to start explicit caching"
URL_CONTEXT: Final = "llm_translation/test_gemini_url_context_e2e.py::TestGeminiUrlContext"
URL_CONTEXT_TARGET: Final = "https://www.iana.org/domains/reserved"
CUSTOM_PRICING: Final = (
    "llm_translation/test_custom_pricing_e2e.py::TestCustomPricing::test_custom_pricing_is_billed_at_configured_rate"
)
PROVIDER_MATRIX: Final = "llm_translation/test_bedrock_provider_matrix_e2e.py"
TOOL_ID_LENGTH: Final = "llm_translation/test_gemini_tool_call_id_length_e2e.py::TestGeminiToolCallIdLength"
TOOL_ROUND_TRIP: Final = "llm_translation/test_chat_tool_round_trip_e2e.py::TestChatToolResultRoundTrip"
MANTLE_OUTPUT_LIMIT: Final = "llm_translation/test_bedrock_mantle_output_limit_e2e.py::TestBedrockMantleChatOutputLimit"
BEDROCK_NATIVE: Final = "llm_translation/test_bedrock_native_e2e.py::TestBedrockNative"
CACHE_CONTROL: Final = "llm_translation/test_cache_control.py::TestCacheControl"
CACHE_INJECTION: Final = (
    "llm_translation/test_cache_control_injection_tool_calls_e2e.py::TestCacheControlInjectionToolCalls"
)
MID_CONVERSATION: Final = (
    "llm_translation/test_chat_mid_conversation_system_e2e.py::TestBedrockInvokeChatMidConversationSystem"
)
VALIDATED_TOOL_CHOICE: Final = (
    "llm_translation/test_gemini_validated_tool_choice_e2e.py::TestGeminiValidatedToolChoice"
    "::test_gemini_validated_tool_choice_permits_text_and_required_calls_a_tool"
)
REASONING_EFFORT: Final = (
    "llm_translation/test_reasoning_effort_e2e.py::TestReasoningEffort::test_chat_completion_returns_reasoning"
)

CAT_IMAGE: Final = Path(__file__).parent / "fixtures" / "cat.jpg"
PDF_DOCUMENT_URL: Final = (
    "https://cdn.jsdelivr.net/gh/BerriAI/litellm"
    "@d769e81c90d453240c61fc572cdb27fae06a89d0"
    "/tests/llm_translation/fixtures/dummy.pdf"
)
SHORT_OUTPUT: Final = 64
REGRESSION_OUTPUT: Final = 512
TOOL_OUTPUT: Final = 2048
THINKING: Final = ThinkingParam(type="enabled", budget_tokens=1024)
WEATHER_PROMPT: Final = "What is the weather in Paris? Use the get_weather tool."
TWO_CITY_PROMPT: Final = "What is the weather in Paris and in Tokyo? Use the get_weather tool for each city."
WEATHER_RESULT: Final = "22 degrees C and sunny"
THINKING_PROMPT: Final = "What is 17 times 23? Think it through step by step."
EVENTS_PROMPT: Final = "Create one event for the Apollo 11 launch in July 1969."
WEATHER_TOOL: Final = ChatTool(
    function=ChatToolFunction(
        name="get_weather",
        description="Get the current weather for a city",
        parameters={"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]},
    )
)
CITY_WEATHER_TOOL: Final = ChatTool(
    function=ChatToolFunction(
        name="get_weather",
        description="Return the weather for a city",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}},
    )
)
LOOKUP_WEATHER_TOOL: Final = ChatTool(
    function=ChatToolFunction(
        name="lookup_weather",
        description="Look up the weather in a city.",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    )
)
EVENTS_SCHEMA: Final[dict[str, object]] = {
    "type": "json_schema",
    "json_schema": {
        "name": "EventsList",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "events": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "date": {"type": "string"},
                            "participants": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["name", "date", "participants"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["events"],
            "additionalProperties": False,
        },
    },
}


class _ChunkDelta(BaseModel):
    content: str | None = None


class _ChunkChoice(BaseModel):
    delta: _ChunkDelta = _ChunkDelta()


class _ChatChunk(BaseModel):
    id: str | None = None
    usage: Usage | None = None
    choices: list[_ChunkChoice] = []


def _one_word() -> list[ChatTurn]:
    return [ChatMessage(role="user", content=f"Reply with one word. {unique_marker()}")]


def _cat_image() -> list[ChatTurn]:
    data_url: Final = "data:image/jpeg;base64," + base64.b64encode(CAT_IMAGE.read_bytes()).decode()
    return [
        ChatMessage(
            role="user",
            content=[
                TextContentPart(text="What animal is in this image? Answer in one word."),
                ImageContentPart(image_url=ImageUrl(url=data_url)),
            ],
        )
    ]


def _pdf_by_url() -> list[ChatTurn]:
    return [
        ChatMessage(
            role="user",
            content=[
                TextContentPart(text="What title text is in this document? Reply with it only."),
                ImageContentPart(image_url=ImageUrl(url=PDF_DOCUMENT_URL)),
            ],
        )
    ]


def _chat_turn(clients: Clients, key: str, body: ChatBody) -> tuple[Turn, ChatResponse]:
    transport: Final = clients.proxy.transport
    sent: Final = transport.send("/chat/completions", headers=transport.bearer(key), json=body)
    assert sent.ok, f"/chat/completions to {body.model} answered {sent.status_code}: {sent.body[:400]}"
    assert sent.call_id, f"/chat/completions to {body.model} answered without x-litellm-call-id"
    response: Final = ChatResponse.model_validate_json(sent.body)
    assert response.id, f"/chat/completions to {body.model} answered without a response id: {sent.body[:400]}"
    turn: Final = Turn(
        request_id=response.id,
        call_id=sent.call_id,
        usage=chat_billed_usage(response.usage),
        header_cost=sent.response_cost,
    )
    return turn, response


def _streamed_turn_and_text(clients: Clients, key: str, body: ChatBody) -> tuple[Turn, str]:
    sent: Final = clients.proxy.chat_stream(
        key, body.model_copy(update={"stream": True, "stream_options": ChatStreamOptions(include_usage=True)})
    )
    assert sent.ok and sent.stream_error is None, (
        f"stream to {body.model} failed: {sent.status_code} {sent.stream_error}"
    )
    assert sent.call_id, f"stream to {body.model} answered without x-litellm-call-id"
    chunks: Final = tuple(_ChatChunk.model_validate_json(event) for event in sent.stream_events)
    ids: Final = frozenset(chunk.id for chunk in chunks if chunk.id)
    assert len(ids) == 1, f"stream to {body.model} carried {len(ids)} completion ids: {sorted(ids)}"
    usages: Final = tuple(chunk.usage for chunk in chunks if chunk.usage is not None)
    turn: Final = Turn(
        request_id=next(iter(ids)),
        call_id=sent.call_id,
        usage=chat_billed_usage(usages[-1] if usages else None),
        header_cost=None,
    )
    text: Final = "".join(choice.delta.content or "" for choice in chain.from_iterable(c.choices for c in chunks))
    return turn, text


def _streamed_turn(clients: Clients, key: str, body: ChatBody) -> Turn:
    return _streamed_turn_and_text(clients, key, body)[0]


BodyFor = Callable[[str], ChatBody]


def _single(body_for: BodyFor) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        return (_chat_turn(clients, key, body_for(model))[0],)

    return drive


def _streamed(body_for: BodyFor) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        return (_streamed_turn(clients, key, body_for(model)),)

    return drive


def _one_word_body(model: str) -> ChatBody:
    return ChatBody(model=model, messages=_one_word(), max_tokens=SHORT_OUTPUT)


def _long_one_word_body(model: str) -> ChatBody:
    return ChatBody(model=model, messages=_one_word(), max_tokens=REGRESSION_OUTPUT)


def _weather_body(model: str) -> ChatBody:
    return ChatBody(
        model=model,
        messages=[ChatMessage(role="user", content=f"{WEATHER_PROMPT} {unique_marker()}")],
        tools=[WEATHER_TOOL],
        max_tokens=TOOL_OUTPUT,
    )


def _required_weather_body(model: str) -> ChatBody:
    return _weather_body(model).model_copy(update={"tool_choice": "required"})


def _thinking_body(model: str) -> ChatBody:
    return ChatBody(
        model=model,
        messages=[ChatMessage(role="user", content=f"{THINKING_PROMPT} {unique_marker()}")],
        thinking=THINKING,
        max_tokens=TOOL_OUTPUT,
    )


def _vision_body(model: str) -> ChatBody:
    return ChatBody(model=model, messages=_cat_image(), max_tokens=SHORT_OUTPUT)


def _pdf_body(model: str) -> ChatBody:
    return ChatBody(model=model, messages=_pdf_by_url(), max_tokens=SHORT_OUTPUT)


def _structured_body(model: str) -> ChatBody:
    return ChatBody(
        model=model,
        messages=[ChatMessage(role="user", content=f"{EVENTS_PROMPT} {unique_marker()}")],
        response_format=EVENTS_SCHEMA,
    )


def _mantle_max_tokens_body(model: str) -> ChatBody:
    return ChatBody(model=model, messages=_one_word(), max_tokens=MANTLE_OUTPUT_LIMIT_TOKENS)


def _mantle_max_completion_tokens_body(model: str) -> ChatBody:
    return ChatBody(model=model, messages=_one_word(), max_completion_tokens=MANTLE_OUTPUT_LIMIT_TOKENS)


def _mantle_tool_body(model: str) -> ChatBody:
    return ChatBody(
        model=model,
        messages=[ChatMessage(role="user", content=f"What is the weather in Paris? {unique_marker()}")],
        tools=[WEATHER_TOOL],
        tool_choice="required",
    )


def _tool_round_trip(
    *, prompt: str, first_choice: str | None, second_choice: str | None, thinking: ThinkingParam | None
) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        question: Final = ChatMessage(role="user", content=f"{prompt} {unique_marker()}")
        first, response = _chat_turn(
            clients,
            key,
            ChatBody(
                model=model,
                messages=[question],
                tools=[WEATHER_TOOL],
                tool_choice=first_choice,
                thinking=thinking,
                max_tokens=TOOL_OUTPUT,
            ),
        )
        message: Final = response.choices[0].message if response.choices else None
        calls: Final = tuple(message.tool_calls or ()) if message else ()
        assert message is not None and calls, f"{model} answered the tool turn without a tool call: {response}"
        second, _ = _chat_turn(
            clients,
            key,
            ChatBody(
                model=model,
                messages=[
                    question,
                    ChatAssistantTurn(
                        content=message.content, thinking_blocks=message.thinking_blocks, tool_calls=list(calls)
                    ),
                    *(ChatToolResultTurn(tool_call_id=call.id or "", content=WEATHER_RESULT) for call in calls),
                ],
                tools=[WEATHER_TOOL],
                tool_choice=second_choice,
                thinking=thinking,
                max_tokens=TOOL_OUTPUT,
            ),
        )
        return first, second

    return drive


MarkedBody = Callable[[str, str], ChatBody]


def _cache_write_then_read(opening: MarkedBody, reading: MarkedBody) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        marker: Final = unique_marker()
        first, _ = _chat_turn(clients, key, opening(model, marker))
        assert cache_write_tokens(first) > 0, f"{model}: the cache-marked opening turn wrote no cache: {first.usage}"
        return (first, *until_cache_read(lambda: _chat_turn(clients, key, reading(model, marker))[0]))

    return drive


def _cached_prefix(marker: str, paragraphs: int) -> str:
    return " ".join(f"Reference paragraph {index} for run {marker}." for index in range(paragraphs))


def _vertex_cache_body(model: str, prefix: str) -> ChatBody:
    return ChatBody(
        model=model,
        messages=[
            ChatMessage(
                role="system",
                content=[TextContentPart(text=prefix, cache_control=CacheControl(ttl=VERTEX_CACHE_TTL))],
            ),
            ChatMessage(role="user", content=[TextContentPart(text="Reply with one word.")]),
        ],
        max_tokens=SHORT_OUTPUT,
    )


def _vertex_cold_create(clients: Clients, key: str, model: str, prefix: str) -> Sent:
    """One cold explicit-cache call. Vertex refuses some cold creates with its
    minimum-token 400, which bills nothing and is kept as a rejected turn."""
    transport: Final = clients.proxy.transport
    sent: Final = transport.send(
        "/chat/completions", headers=transport.bearer(key), json=_vertex_cache_body(model, prefix)
    )
    assert sent.call_id, f"/chat/completions answered {sent.status_code} without x-litellm-call-id"
    if sent.status_code == 400 and VERTEX_CACHE_REJECTION in sent.body:
        return Rejected(call_id=sent.call_id, status_code=sent.status_code)
    assert sent.ok, f"/chat/completions to {model} answered {sent.status_code}: {sent.body[:400]}"
    response: Final = ChatResponse.model_validate_json(sent.body)
    assert response.id, f"/chat/completions answered without a response id: {sent.body[:400]}"
    return Turn(
        request_id=response.id,
        call_id=sent.call_id,
        usage=chat_billed_usage(response.usage),
        header_cost=sent.response_cost,
    )


def _engages_explicit_cache(sent: Sent) -> bool:
    return isinstance(sent, Turn) and cache_write_tokens(sent) > 0 and cache_read_tokens(sent) > 0


def _vertex_explicit_cache(clients: Clients, key: str, model: str) -> tuple[Sent, ...]:
    """Mirrors the baseline's requirements with observable counters instead of its
    sleeps: up to VERTEX_COLD_ATTEMPTS never-seen prefixes are sent back to back until
    one call both writes the cache and reads it, then that prefix is sent again and
    must read the cache without writing a new one. Every attempt, refused or billed,
    is a checked turn. A Vertex that never engages within the attempts fails setup
    with every attempt's outcome, which is an availability finding, not a pass."""

    def attempt(so_far: tuple[tuple[str, Sent], ...]) -> tuple[tuple[str, Sent], ...]:
        if so_far and _engages_explicit_cache(so_far[-1][1]):
            return so_far
        assert len(so_far) < VERTEX_COLD_ATTEMPTS, (
            f"{model}: none of {VERTEX_COLD_ATTEMPTS} cold explicit-cache calls wrote and read the cache: "
            f"{[sent for _, sent in so_far]}"
        )
        prefix: Final = _vertex_cacheable_prefix(unique_marker())
        return attempt((*so_far, (prefix, _vertex_cold_create(clients, key, model, prefix))))

    attempts: Final = attempt(())
    engaged_prefix: Final = attempts[-1][0]
    reuse: Final = _vertex_cold_create(clients, key, model, engaged_prefix)
    assert isinstance(reuse, Turn) and cache_read_tokens(reuse) > 0 and cache_write_tokens(reuse) == 0, (
        f"{model}: the identical second call did not reuse the cache without a new write: {reuse}"
    )
    return (*(sent for _, sent in attempts), reuse)


def _vertex_cacheable_prefix(marker: str) -> str:
    body: Final = " ".join(f"Cacheable reference paragraph {index} for run {marker}." for index in range(600))
    return f"{body}\nEnd of reference material {marker}."


def _bedrock_cache_body(model: str, marker: str) -> ChatBody:
    return ChatBody(
        model=model,
        messages=[
            ChatMessage(
                role="system",
                content=[TextContentPart(text=_cached_prefix(marker, 600), cache_control=CacheControl())],
            ),
            ChatMessage(role="user", content=[TextContentPart(text="Reply with one word.")]),
        ],
        max_tokens=SHORT_OUTPUT,
    )


def _reminder_system(marker: str) -> ChatMessage:
    return ChatMessage(
        role="system", content=[TextContentPart(text=_cached_prefix(marker, 300), cache_control=CacheControl())]
    )


def _first_user_turn(marker: str) -> ChatMessage:
    notes: Final = " ".join(f"Session note {index} for attempt {marker}." for index in range(100))
    return ChatMessage(
        role="user", content=[TextContentPart(text=f"Reply with one word.\n{notes}", cache_control=CacheControl())]
    )


def _mid_conversation_opening(model: str, marker: str) -> ChatBody:
    return ChatBody(model=model, messages=[_reminder_system(marker), _first_user_turn(marker)], max_tokens=SHORT_OUTPUT)


def _mid_conversation_reminder(model: str, marker: str) -> ChatBody:
    return ChatBody(
        model=model,
        messages=[
            _reminder_system(marker),
            _first_user_turn(marker),
            ChatMessage(role="assistant", content=[TextContentPart(text="OK.")]),
            ChatMessage(
                role="system",
                content=[TextContentPart(text="<system-reminder>Answer with exactly one word.</system-reminder>")],
            ),
            ChatMessage(
                role="user",
                content=[TextContentPart(text="Reply with one word again.", cache_control=CacheControl())],
            ),
        ],
        max_tokens=SHORT_OUTPUT,
    )


def _url_context(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    """Gemini bills the pages URL context retrieves as tool-use prompt tokens, which
    litellm folds into prompt_tokens, so the chat usage already carries them. The
    baseline skips without GEMINI_API_KEY in the test process, and so does this."""
    if not os.environ.get("GEMINI_API_KEY"):
        pytest.skip("GEMINI_API_KEY is required for Gemini URL-context provider access")
    body: Final = ChatBody(
        model=model,
        messages=[
            ChatMessage(
                role="user",
                content=f"Use URL context to identify the page title at {URL_CONTEXT_TARGET}. {unique_marker()}",
            )
        ],
        tools=[GeminiUrlContextTool()],
    )
    return (_chat_turn(clients, key, body)[0],)


def _maps_grounding(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    """Both Maps tool shapes the baseline sends: widget only, then widget with a location."""
    options: Final[tuple[dict[str, JsonValue], ...]] = (
        {"enableWidget": True},
        {"enableWidget": True, "latitude": 37.7749, "longitude": -122.4194, "languageCode": "en_US"},
    )
    return tuple(
        _chat_turn(
            clients,
            key,
            ChatBody(
                model=model,
                messages=[ChatMessage(role="user", content=f"What restaurants are nearby? {unique_marker()}")],
                tools=[GoogleMapsTool(googleMaps=option)],
            ),
        )[0]
        for option in options
    )


def _search_grounding_body(model: str) -> ChatBody:
    return ChatBody(
        model=model,
        messages=[ChatMessage(role="user", content=f"What is today's weather in San Francisco? {unique_marker()}")],
        tools=[GoogleSearchTool()],
    )


def _validated_then_required(*, stream: bool) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        prompt: Final = f"Reply with {unique_marker()}. No weather information is needed."
        bodies: Final = tuple(
            ChatBody(
                model=model,
                messages=[ChatMessage(role="user", content=prompt)],
                tools=[CITY_WEATHER_TOOL],
                tool_choice=choice,
            )
            for choice in ("validated", "required")
        )
        if stream:
            return tuple(_streamed_turn(clients, key, body) for body in bodies)
        return tuple(_chat_turn(clients, key, body)[0] for body in bodies)

    return drive


def _reasoning_effort_body(model: str) -> ChatBody:
    return ChatBody(
        model=model,
        messages=[ChatMessage(role="user", content="Step by step, calculate 47 * 53. Show your work.")],
        max_tokens=1024,
        reasoning_effort="high",
    )


def _cache_marked_tool_history_body(model: str) -> ChatBody:
    cities: Final = (("london", "London", "sunny"), ("paris", "Paris", "cloudy"), ("tokyo", "Tokyo", "rainy"))
    return ChatBody(
        model=model,
        messages=[
            ChatMessage(role="system", content="Use the provided tool results to answer the user."),
            ChatMessage(
                role="user",
                content=[
                    TextContentPart(
                        text="Look up the weather in London, Paris, and Tokyo.", cache_control=CacheControl()
                    )
                ],
            ),
            ChatAssistantTurn(
                content="",
                tool_calls=[
                    ToolCall(
                        id=f"call_weather_{slug}",
                        type="function",
                        function=ToolCallFunction(name="lookup_weather", arguments=f'{{"city":"{city}"}}'),
                        cache_control=CacheControl(),
                    )
                    for slug, city, _ in cities
                ],
            ),
            *(
                ChatToolResultTurn(tool_call_id=f"call_weather_{slug}", content=f"{city} is {weather}.")
                for slug, city, weather in cities
            ),
            ChatMessage(
                role="user",
                content=f"Summarize the results in one word and do not call another tool. {unique_marker()}",
            ),
        ],
        tools=[LOOKUP_WEATHER_TOOL],
        max_tokens=SHORT_OUTPUT,
    )


def _bridge_body(model: str, prompt: str, answers: tuple[str, ...], store: bool | None) -> ChatBody:
    earlier: Final = chain.from_iterable(
        (ChatMessage(role="user", content=question), ChatMessage(role="assistant", content=answer))
        for question, answer in zip(QUESTIONS, answers, strict=False)
    )
    return ChatBody(
        model=model,
        messages=[
            ChatMessage(role="system", content=prompt),
            *earlier,
            ChatMessage(role="user", content=QUESTIONS[len(answers)]),
        ],
        tools=[BRIDGE_CHAT_TOOL],
        tool_choice="none",
        reasoning_effort="low",
        store=store,
    )


def _bridge_turn(
    clients: Clients, key: str, model: str, prompt: str, answers: tuple[str, ...], store: bool | None, stream: bool
) -> tuple[Turn, str]:
    body: Final = _bridge_body(model, prompt, answers, store)
    if stream:
        return _streamed_turn_and_text(clients, key, body)
    turn, response = _chat_turn(clients, key, body)
    message: Final = response.choices[0].message if response.choices else None
    return turn, (message.content or "") if message else ""


def _bridged_conversation(*, store: bool | None, stream: bool) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        prompt: Final = system_prompt(unique_marker())

        def continue_from(so_far: tuple[tuple[Turn, str], ...]) -> tuple[tuple[Turn, str], ...]:
            if len(so_far) == len(QUESTIONS):
                return so_far
            answers: Final = tuple(text for _, text in so_far)
            return continue_from((*so_far, _bridge_turn(clients, key, model, prompt, answers, store, stream)))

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
                capabilities=(Capability.PROMPT_CACHING,),
                variant=f"bridge_{store_id}",
                skip_reason=MANTLE_GPT_6_2_SOL_SKIP,
            )
            for store, store_id in STORES
        )
    )


def _scenario(
    pricing: Pricing,
    deployment: Deployment,
    capability: LlmCapability,
    streaming: Streaming,
    sources: tuple[str, ...],
    drive: Driver,
    capabilities: tuple[Capability, ...],
    variant: str,
    skip_reason: str | None = None,
) -> Scenario:
    return Scenario(
        endpoint="chat_completions",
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
    custom_sources: tuple[str, ...] = (),
) -> tuple[Scenario, Scenario]:
    """`custom_sources` are baselines whose shape is this scenario at custom rates only."""
    return (
        _scenario("default", deployment, capability, streaming, sources, drive, capabilities, variant, skip_reason),
        _scenario(
            "custom",
            deployment,
            capability,
            streaming,
            (*sources, *custom_sources),
            drive,
            capabilities,
            variant,
            skip_reason,
        ),
    )


def _gateway_config(
    deployment: Deployment, capability: LlmCapability, sources: tuple[str, ...], drive: Driver, *, variant: str
) -> tuple[Scenario]:
    return (_scenario("default", deployment, capability, "nonstream", sources, drive, (), variant),)


TOOLS: Final = (Capability.FUNCTION_CALLING,)

SCENARIOS: Final = (
    *_both(
        GEMINI_FLASH,
        "basic",
        "nonstream",
        (f"{REGRESSION}::TestGeminiChatCompletions::test_gemini_chat_returns_content_and_logs_cost",),
        _single(_one_word_body),
        custom_sources=(CUSTOM_PRICING,),
    ),
    *_gateway_config(
        GEMINI_FLASH_GATEWAY_CONFIG,
        "basic",
        (f"{REGRESSION}::TestChatCompletionsRegression::test_chat_returns_real_completion[gemini-3.8-flash-gemini]",),
        _single(_long_one_word_body),
        variant="gateway_config",
    ),
    *_both(
        GEMINI_FLASH_SHORT_TOOL_IDS,
        "tool_use",
        "nonstream",
        (f"{TOOL_ID_LENGTH}::test_non_streaming_tool_call_id_fits_agentcore",),
        _single(_required_weather_body),
        capabilities=TOOLS,
    ),
    *_both(
        GEMINI_FLASH_SHORT_TOOL_IDS,
        "tool_use",
        "stream",
        (f"{TOOL_ID_LENGTH}::test_streaming_tool_call_id_fits_agentcore",),
        _streamed(_required_weather_body),
        capabilities=TOOLS,
    ),
    *_both(
        GEMINI_FLASH_SHORT_TOOL_IDS,
        "multi_turn",
        "nonstream",
        (f"{TOOL_ID_LENGTH}::test_tool_call_round_trip_succeeds",),
        _tool_round_trip(prompt=WEATHER_PROMPT, first_choice="required", second_choice="none", thinking=None),
        capabilities=TOOLS,
    ),
    *_both(
        GEMINI_FLASH_LITE,
        "multi_turn",
        "nonstream",
        (f"{TOOL_ROUND_TRIP}::test_gemini",),
        _tool_round_trip(prompt=TWO_CITY_PROMPT, first_choice="required", second_choice=None, thinking=None),
        capabilities=TOOLS,
        variant="flash_lite",
    ),
    *_both(
        VERTEX_FLASH,
        "basic",
        "nonstream",
        (f"{REGRESSION}::TestVertexChatCompletions::test_vertex_chat_returns_content",),
        _single(_one_word_body),
    ),
    *_both(
        VERTEX_FLASH,
        "basic",
        "stream",
        (f"{REGRESSION}::TestVertexChatCompletions::test_vertex_chat_streams_real_content",),
        _streamed(_one_word_body),
    ),
    *_both(
        VERTEX_FLASH,
        "tool_use",
        "nonstream",
        (f"{REGRESSION}::TestVertexChatCompletions::test_vertex_chat_returns_tool_call",),
        _single(_weather_body),
        capabilities=TOOLS,
    ),
    *_both(
        VERTEX_FLASH,
        "vision",
        "nonstream",
        (f"{REGRESSION}::TestVertexChatCompletions::test_vertex_chat_vision_describes_image",),
        _single(_vision_body),
        capabilities=(Capability.VISION,),
    ),
    *_both(
        AZURE_NANO,
        "basic",
        "nonstream",
        (f"{REGRESSION}::TestAzureOpenAIChatCompletions::test_azure_openai_chat_returns_content",),
        _single(_one_word_body),
    ),
    *_both(
        AZURE_NANO,
        "tool_use",
        "nonstream",
        (f"{REGRESSION}::TestAzureOpenAIChatCompletions::test_azure_openai_chat_returns_tool_call",),
        _single(_weather_body),
        capabilities=TOOLS,
    ),
    *_both(
        FOUNDRY_HAIKU,
        "basic",
        "nonstream",
        (f"{REGRESSION}::TestAzureFoundryChatCompletions::test_azure_foundry_chat_returns_content",),
        _single(_one_word_body),
    ),
    *_both(
        BEDROCK_HAIKU,
        "basic",
        "nonstream",
        (
            f"{REGRESSION}::TestBedrockConverseChatCompletions::test_bedrock_converse_chat_returns_content",
            f"{PROVIDER_MATRIX}::TestBedrockResponseHeaders::test_bedrock_request_id_header_surfaces",
        ),
        _single(_one_word_body),
    ),
    *_both(
        BEDROCK_HAIKU,
        "basic",
        "stream",
        (
            f"{REGRESSION}::TestBedrockConverseChatCompletions::test_bedrock_converse_chat_streams_real_content",
            f"{PROVIDER_MATRIX}::TestBedrockResponseHeaders::test_bedrock_request_id_header_surfaces_on_stream",
        ),
        _streamed(_one_word_body),
    ),
    *_both(
        BEDROCK_HAIKU,
        "tool_use",
        "nonstream",
        (f"{REGRESSION}::TestBedrockConverseChatCompletions::test_bedrock_converse_chat_returns_tool_call",),
        _single(_weather_body),
        capabilities=TOOLS,
    ),
    *_both(
        BEDROCK_HAIKU,
        "thinking",
        "nonstream",
        (f"{REGRESSION}::TestBedrockConverseChatCompletions::test_bedrock_converse_chat_returns_reasoning",),
        _single(_thinking_body),
        capabilities=(Capability.REASONING,),
    ),
    *_both(
        BEDROCK_HAIKU,
        "vision",
        "nonstream",
        (f"{REGRESSION}::TestBedrockConverseChatCompletions::test_bedrock_converse_chat_vision_describes_image",),
        _single(_vision_body),
        capabilities=(Capability.VISION,),
    ),
    *_both(
        BEDROCK_HAIKU,
        "structured_output",
        "nonstream",
        (f"{BEDROCK_NATIVE}::test_bedrock_chat_completion_pydantic_response",),
        _single(_structured_body),
        capabilities=(Capability.RESPONSE_SCHEMA,),
    ),
    *_both(
        BEDROCK_HAIKU_BATCH_DEPLOYMENT,
        "batch_deployment",
        "nonstream",
        (f"{PROVIDER_MATRIX}::TestBedrockBatchDeploymentServesChat::test_batch_s3_keys_do_not_break_chat",),
        _single(_one_word_body),
    ),
    *_both(
        BEDROCK_NOVA_LITE,
        "pdf_input",
        "nonstream",
        (f"{REGRESSION}::TestBedrockConverseChatCompletions::test_bedrock_converse_reads_a_pdf_sent_by_url",),
        _single(_pdf_body),
        capabilities=(Capability.PDF_INPUT,),
    ),
    *_both(
        BEDROCK_GPT_6_SOL,
        "basic",
        "nonstream",
        (
            f"{PROVIDER_MATRIX}::TestBedrockOpenAIFamilyDefaultRoute"
            "::test_openai_family_model_id_completes_with_max_tokens",
        ),
        _single(_one_word_body),
        variant="openai_family",
    ),
    *_both(
        BEDROCK_INVOKE_HAIKU,
        "basic",
        "nonstream",
        (f"{PROVIDER_MATRIX}::TestBedrockInvokeRegionalModelIds::test_invoke_regional_id_completes",),
        _single(_one_word_body),
    ),
    *_both(
        BEDROCK_INVOKE_HAIKU,
        "basic",
        "stream",
        (f"{PROVIDER_MATRIX}::TestBedrockInvokeRegionalModelIds::test_invoke_regional_id_streams",),
        _streamed(_one_word_body),
    ),
    *_both(
        BEDROCK_SONNET_5_5,
        "multi_turn",
        "nonstream",
        (f"{TOOL_ROUND_TRIP}::test_bedrock_converse",),
        _tool_round_trip(prompt=TWO_CITY_PROMPT, first_choice="required", second_choice=None, thinking=None),
        capabilities=TOOLS,
    ),
    *_both(
        BEDROCK_SONNET_4_6,
        "thinking_with_tool_use",
        "nonstream",
        (f"{TOOL_ROUND_TRIP}::test_bedrock_converse_with_extended_thinking",),
        _tool_round_trip(prompt=TWO_CITY_PROMPT, first_choice=None, second_choice=None, thinking=THINKING),
        capabilities=(Capability.FUNCTION_CALLING, Capability.REASONING),
    ),
    *_both(
        MANTLE_TERRA,
        "basic",
        "nonstream",
        (f"{MANTLE_OUTPUT_LIMIT}::test_client_max_tokens_returns_completion",),
        _single(_mantle_max_tokens_body),
        variant="client_max_tokens",
    ),
    *_both(
        MANTLE_TERRA,
        "basic",
        "nonstream",
        (f"{MANTLE_OUTPUT_LIMIT}::test_client_max_completion_tokens_returns_completion",),
        _single(_mantle_max_completion_tokens_body),
        variant="client_max_completion_tokens",
    ),
    *_both(
        MANTLE_TERRA_DEPLOYMENT_LIMIT,
        "tool_use",
        "stream",
        (f"{MANTLE_OUTPUT_LIMIT}::test_deployment_max_tokens_streams_tool_call_completion",),
        _streamed(_mantle_tool_body),
        capabilities=(Capability.FUNCTION_CALLING, Capability.TOOL_CHOICE),
        variant="deployment_max_tokens",
    ),

    *_both(
        BEDROCK_HAIKU,
        "prompt_cache_5m",
        "nonstream",
        (f"{CACHE_CONTROL}::test_bedrock_prompt_caching_reads_cache",),
        _cache_write_then_read(_bedrock_cache_body, _bedrock_cache_body),
        capabilities=(Capability.PROMPT_CACHING,),
    ),
    *_both(
        VERTEX_FLASH_CREDENTIALED,
        "prompt_cache_5m",
        "nonstream",
        (f"{CACHE_CONTROL}::test_vertex_prompt_caching_reads_cache",),
        _vertex_explicit_cache,
        capabilities=(Capability.PROMPT_CACHING,),
        variant="explicit_cache",
    ),
    *_both(
        BEDROCK_INVOKE_SONNET_5_IN_REGION,
        "mid_conversation_system",
        "nonstream",
        (f"{MID_CONVERSATION}::test_flagged_model_keeps_prompt_cache_across_system_reminder",),
        _cache_write_then_read(_mid_conversation_opening, _mid_conversation_reminder),
        capabilities=(Capability.MID_CONVERSATION_SYSTEM, Capability.PROMPT_CACHING),
        variant="flagged",
    ),
    *_both(
        BEDROCK_INVOKE_HAIKU_IN_REGION,
        "mid_conversation_system",
        "nonstream",
        (f"{MID_CONVERSATION}::test_unflagged_model_converts_system_reminder_and_succeeds",),
        _cache_write_then_read(_mid_conversation_opening, _mid_conversation_reminder),
        capabilities=(Capability.MID_CONVERSATION_SYSTEM, Capability.PROMPT_CACHING),
        variant="unflagged",
    ),
    *_both(
        FOUNDRY_HAIKU_CACHE_MARKS,
        "tool_use",
        "nonstream",
        (f"{CACHE_INJECTION}::test_client_tool_call_marks_work_without_injection_points[azure-foundry]",),
        _single(_cache_marked_tool_history_body),
        capabilities=(Capability.FUNCTION_CALLING, Capability.PROMPT_CACHING),
        variant="client_cache_marks",
    ),
    *_both(
        FOUNDRY_HAIKU_CACHE_INJECTION,
        "tool_use",
        "nonstream",
        (f"{CACHE_INJECTION}::test_injection_points_respect_cap_with_tool_call_marks[azure-foundry]",),
        _single(_cache_marked_tool_history_body),
        capabilities=(Capability.FUNCTION_CALLING, Capability.PROMPT_CACHING),
        variant="cache_injection_points",
    ),
    *_both(
        GEMINI_FLASH_DROP_PARAMS,
        "tool_use",
        "nonstream",
        (f"{VALIDATED_TOOL_CHOICE}[gemini-nonstream]",),
        _validated_then_required(stream=False),
        capabilities=(Capability.FUNCTION_CALLING, Capability.TOOL_CHOICE),
        variant="validated_tool_choice",
    ),
    *_both(
        GEMINI_FLASH_DROP_PARAMS,
        "tool_use",
        "stream",
        (f"{VALIDATED_TOOL_CHOICE}[gemini-stream]",),
        _validated_then_required(stream=True),
        capabilities=(Capability.FUNCTION_CALLING, Capability.TOOL_CHOICE),
        variant="validated_tool_choice",
    ),
    *_both(
        VERTEX_FLASH_DROP_PARAMS,
        "tool_use",
        "nonstream",
        (f"{VALIDATED_TOOL_CHOICE}[vertex-nonstream]",),
        _validated_then_required(stream=False),
        capabilities=(Capability.FUNCTION_CALLING, Capability.TOOL_CHOICE),
        variant="validated_tool_choice",
    ),
    *_both(
        VERTEX_FLASH_DROP_PARAMS,
        "tool_use",
        "stream",
        (f"{VALIDATED_TOOL_CHOICE}[vertex-stream]",),
        _validated_then_required(stream=True),
        capabilities=(Capability.FUNCTION_CALLING, Capability.TOOL_CHOICE),
        variant="validated_tool_choice",
    ),
    *_both(
        FOUNDRY_FABLE,
        "thinking",
        "nonstream",
        (f"{REASONING_EFFORT}[azure-ai]",),
        _single(_reasoning_effort_body),
        capabilities=(Capability.REASONING,),
        variant="reasoning_effort",
    ),
    *_both(
        BEDROCK_FABLE_CONVERSE,
        "thinking",
        "nonstream",
        (f"{REASONING_EFFORT}[bedrock-converse]",),
        _single(_reasoning_effort_body),
        capabilities=(Capability.REASONING,),
        variant="reasoning_effort",
    ),
    *_both(
        BEDROCK_OPUS_4_6_INVOKE,
        "thinking",
        "nonstream",
        (f"{REASONING_EFFORT}[bedrock-invoke-chat]",),
        _single(_reasoning_effort_body),
        capabilities=(Capability.REASONING,),
        variant="reasoning_effort",
    ),
    *_both(
        GEMINI_FLASH,
        "web_search",
        "nonstream",
        (f"{URL_CONTEXT}::test_url_context_metadata_is_returned",),
        _url_context,
        capabilities=(Capability.WEB_SEARCH,),
        variant="url_context",
    ),
    *_both(
        VERTEX_GEMINI_3_PREVIEW_MAPS,
        "tool_use",
        "nonstream",
        (f"{VERTEX_CAPABILITIES}::test_google_maps_tool_accepts_widget_and_location",),
        _maps_grounding,
        variant="google_maps_grounding",
    ),
    *_both(
        VERTEX_GEMINI_3_PREVIEW_SEARCH,
        "web_search",
        "stream",
        (f"{VERTEX_CAPABILITIES}::test_google_search_grounding_metadata_is_returned",),
        _streamed(_search_grounding_body),
        capabilities=(Capability.WEB_SEARCH,),
        variant="google_search_grounding",
    ),
    *_bridge("nonstream", "test_chat_conversation_caches_the_system_prompt_on_every_continued_turn"),
    *_bridge("stream", "test_streamed_chat_conversation_caches_the_system_prompt_on_every_continued_turn"),
)


class TestChatCompletionsCostParity:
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
