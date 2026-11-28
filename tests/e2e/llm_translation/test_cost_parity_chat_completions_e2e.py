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
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

import pytest
from e2e_config import unique_marker
from e2e_metadata import Capability, Provider
from lifecycle import ResourceManager
from llm_translation.cost_parity import (
    Clients,
    Deployment,
    Driver,
    Observation,
    Pricing,
    Scenario,
    Streaming,
    Turn,
    assert_rollups_reconcile,
    assert_turns_attributed,
    assert_turns_billed_at_rates,
    chat_billed_usage,
    observe,
    scenario_of,
    scenario_params,
    turn_rows,
)
from llm_translation.sdk_clients import SdkClients
from models import (
    ChatAssistantTurn,
    ChatBody,
    ChatMessage,
    ChatResponse,
    ChatStreamOptions,
    ChatTool,
    ChatToolFunction,
    ChatToolResultTurn,
    ChatTurn,
    ImageContentPart,
    ImageUrl,
    LiteLLMParamsBody,
    ModelInfoBody,
    TextContentPart,
    ThinkingParam,
    Usage,
)
from coverage_registry.schema import LlmCapability
from proxy_client import ProxyClient
from pydantic import BaseModel
from quota_management.spend_tracking.spend_e2e_client import SpendClient, build_client

pytestmark = pytest.mark.e2e

REGRESSION: Final = "llm_translation/test_chat_completions_regression_e2e.py"
PROVIDER_MATRIX: Final = "llm_translation/test_bedrock_provider_matrix_e2e.py"
TOOL_ID_LENGTH: Final = "llm_translation/test_gemini_tool_call_id_length_e2e.py::TestGeminiToolCallIdLength"
TOOL_ROUND_TRIP: Final = "llm_translation/test_chat_tool_round_trip_e2e.py::TestChatToolResultRoundTrip"
MANTLE_OUTPUT_LIMIT: Final = "llm_translation/test_bedrock_mantle_output_limit_e2e.py::TestBedrockMantleChatOutputLimit"
BEDROCK_NATIVE: Final = "llm_translation/test_bedrock_native_e2e.py::TestBedrockNative"

CAT_IMAGE: Final = Path(__file__).parent / "fixtures" / "cat.jpg"
PDF_DOCUMENT_URL: Final = (
    "https://cdn.jsdelivr.net/gh/BerriAI/litellm"
    "@d769e81c90d453240c61fc572cdb27fae06a89d0"
    "/tests/llm_translation/fixtures/dummy.pdf"
)
SHORT_OUTPUT: Final = 64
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


class _ChatChunk(BaseModel):
    id: str | None = None
    usage: Usage | None = None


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


def _streamed_turn(clients: Clients, key: str, body: ChatBody) -> Turn:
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
    return Turn(
        request_id=next(iter(ids)),
        call_id=sent.call_id,
        usage=chat_billed_usage(usages[-1] if usages else None),
        header_cost=None,
    )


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


def _both(
    deployment: Deployment,
    capability: LlmCapability,
    streaming: Streaming,
    sources: tuple[str, ...],
    drive: Driver,
    *,
    capabilities: tuple[Capability, ...] = (),
    variant: str = "",
) -> tuple[Scenario, Scenario]:
    def build(pricing: Pricing) -> Scenario:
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
            reasoning_split=deployment.provider in REPORTS_REASONING_SPLIT,
        )

    return build("default"), build("custom")



TOOLS: Final = (Capability.FUNCTION_CALLING,)

SCENARIOS: Final = (
    *_both(
        GEMINI_FLASH,
        "basic",
        "nonstream",
        (
            f"{REGRESSION}::TestGeminiChatCompletions::test_gemini_chat_returns_content_and_logs_cost",
            f"{REGRESSION}::TestChatCompletionsRegression::test_chat_returns_real_completion[gemini-3.8-flash-gemini]",
        ),
        _single(_one_word_body),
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
)


@pytest.fixture(scope="module")
def observed(
    request: pytest.FixtureRequest, proxy: ProxyClient, sdk: SdkClients, spend: SpendClient
) -> Iterator[Observation]:
    resources: Final = ResourceManager(client=proxy)
    try:
        yield observe(Clients(sdk=sdk, proxy=proxy), spend, resources, scenario_of(request))
    finally:
        resources.teardown()


@pytest.fixture(scope="session")
def spend(proxy: ProxyClient) -> SpendClient:
    return build_client(proxy)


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
