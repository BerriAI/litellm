"""Cost parity for the Bedrock redacted-thinking replay scenarios: a Claude turn that
answers with redacted thinking, replayed on the same route or on another Claude route
(Anthropic API, Bedrock Invoke, Bedrock Converse), and an OpenAI turn whose encrypted
reasoning is replayed to Claude on Converse.

Each scenario mirrors the request shapes and models of the baseline test named in its
`sources`, judged by the three checks in cost_parity.py. A scenario whose two turns
reach different deployments registers the replaying one as a leg, so each turn is
priced at, and attributed to, the deployment that served it. The baseline sends these
calls through provider edges only to read the wire body it then asserts on; an edge
forwards the request unchanged, so the cost cells reach the same providers directly.
"""

from __future__ import annotations

from itertools import chain
from types import MappingProxyType
from typing import Final

import pytest
from coverage_registry.schema import LlmCapability
from e2e_metadata import Capability
from llm_translation.cost_oracle import messages_usage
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
    scenario_params,
    turn_rows,
)
from llm_translation.cost_parity_backends import (
    ANTHROPIC_SONNET_4_6,
    BEDROCK_SONNET_4_6_CONVERSE_WEST,
    BEDROCK_SONNET_4_6_INVOKE_WEST,
    OPENAI_GPT_5_6,
)
from models import (
    AnthropicContentBlock,
    AnthropicMessagesBody,
    ChatAssistantTurn,
    ChatBody,
    ChatMessage,
    ChatResponse,
    ChatStreamOptions,
    ChatTool,
    ChatToolFunction,
    ChatToolResultTurn,
    OutMessage,
    ThinkingBlock,
    ThinkingParam,
    ToolCall,
    Usage,
)
from proxy_client import ProxyClient
from pydantic import BaseModel
from quota_management.spend_tracking.spend_e2e_client import SpendClient

pytestmark = pytest.mark.e2e

REPLAY: Final = (
    "llm_translation/test_bedrock_converse_redacted_thinking_e2e.py::TestBedrockConverseRedactedThinkingReplay"
)
REDACTED_THINKING_TRIGGER: Final = (
    "ANTHROPIC_MAGIC_STRING_TRIGGER_REDACTED_THINKING_46C9A13E193C177646C7398A98432ECCCE4C1253D5E2D82641AC0E52CC2876CB"
)
THINKING: Final = ThinkingParam(type="enabled", budget_tokens=1024)
OPENAI_THINKING: Final = ThinkingParam(type="enabled", budget_tokens=4096)
FOLLOW_UP: Final = "Reply with the single word ok."
ENCRYPTED_REASONING_PREFIX: Final = "litellm_encrypted_reasoning:"
PRIMES_QUESTION: Final = (
    "How many primes are there between 100 and 200? Think it through, then answer with just the number."
)
WEATHER_TOOL: Final = ChatTool(
    function=ChatToolFunction(
        name="get_weather",
        description="Get the current weather for a city",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    )
)
ROUTES: Final = MappingProxyType(
    {
        "anthropic": ANTHROPIC_SONNET_4_6,
        "invoke": BEDROCK_SONNET_4_6_INVOKE_WEST,
        "converse": BEDROCK_SONNET_4_6_CONVERSE_WEST,
    }
)


class _Delta(BaseModel):
    content: str | None = None
    thinking_blocks: list[ThinkingBlock] | None = None


class _StreamChoice(BaseModel):
    delta: _Delta


class _StreamChunk(BaseModel):
    id: str | None = None
    usage: Usage | None = None
    choices: list[_StreamChoice] = []


class MessagesUsage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None


class MessagesReply(BaseModel):
    id: str | None = None
    content: list[AnthropicContentBlock] = []
    usage: MessagesUsage | None = None


def _answered(clients: Clients, key: str, body: ChatBody, leg: int) -> tuple[Turn, OutMessage]:
    transport: Final = clients.proxy.transport
    sent: Final = transport.send("/chat/completions", headers=transport.bearer(key), json=body)
    assert sent.ok, f"/chat/completions to {body.model} answered {sent.status_code}: {sent.body[:400]}"
    assert sent.call_id, f"/chat/completions to {body.model} answered without x-litellm-call-id"
    response: Final = ChatResponse.model_validate_json(sent.body)
    message: Final = response.choices[0].message if response.choices else None
    assert response.id and message is not None, f"/chat/completions to {body.model} returned no message"
    turn: Final = Turn(
        request_id=response.id,
        call_id=sent.call_id,
        usage=chat_billed_usage(response.usage),
        header_cost=sent.response_cost,
        leg=leg,
    )
    return turn, message


def _streamed(clients: Clients, key: str, body: ChatBody, leg: int) -> tuple[Turn, OutMessage]:
    sent: Final = clients.proxy.chat_stream(
        key, body.model_copy(update={"stream": True, "stream_options": ChatStreamOptions(include_usage=True)})
    )
    assert sent.ok and sent.is_streaming and sent.stream_error is None, (
        f"stream to {body.model} failed: {sent.status_code} {sent.stream_error}"
    )
    assert sent.call_id, f"stream to {body.model} answered without x-litellm-call-id"
    chunks: Final = tuple(_StreamChunk.model_validate_json(event) for event in sent.stream_events)
    ids: Final = frozenset(chunk.id for chunk in chunks if chunk.id)
    assert len(ids) == 1, f"stream to {body.model} carried {len(ids)} completion ids: {sorted(ids)}"
    usages: Final = tuple(chunk.usage for chunk in chunks if chunk.usage is not None)
    deltas: Final = tuple(choice.delta for choice in chain.from_iterable(chunk.choices for chunk in chunks))
    message: Final = OutMessage(
        content="".join(delta.content or "" for delta in deltas),
        thinking_blocks=list(chain.from_iterable(delta.thinking_blocks or () for delta in deltas)),
    )
    turn: Final = Turn(
        request_id=next(iter(ids)),
        call_id=sent.call_id,
        usage=chat_billed_usage(usages[-1] if usages else None),
        header_cost=None,
        leg=leg,
    )
    return turn, message


def _redacted(message: OutMessage) -> OutMessage:
    data: Final = tuple(block.data for block in message.thinking_blocks or () if block.type == "redacted_thinking")
    assert data and all(data), f"turn 1 came back without redacted thinking: {message.thinking_blocks}"
    return message


def _replay(model: str, question: ChatMessage, first: OutMessage) -> ChatBody:
    return ChatBody(
        model=model,
        thinking=THINKING,
        max_tokens=2048,
        messages=[
            question,
            ChatAssistantTurn(content=first.content, thinking_blocks=first.thinking_blocks),
            ChatMessage(role="user", content=FOLLOW_UP),
        ],
    )


def _replayed_on_the_same_route(*, stream: bool) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        send: Final = _streamed if stream else _answered
        question: Final = ChatMessage(role="user", content=REDACTED_THINKING_TRIGGER)
        first, minted = send(
            clients, key, ChatBody(model=model, messages=[question], thinking=THINKING, max_tokens=2048), 0
        )
        second, answer = send(clients, key, _replay(model, question, _redacted(minted)), 0)
        assert (answer.content or "").strip(), f"Bedrock answered the replayed turn with no text: {answer}"
        return (first, second)

    return drive


def _replayed_with_a_tool_result(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    question: Final = ChatMessage(
        role="user", content=f"{REDACTED_THINKING_TRIGGER}\n\nWhat is the weather in Paris? Use the tool."
    )
    first, minted = _answered(
        clients,
        key,
        ChatBody(model=model, messages=[question], tools=[WEATHER_TOOL], thinking=THINKING, max_tokens=2048),
        0,
    )
    calls: Final[list[ToolCall]] = [call for call in _redacted(minted).tool_calls or () if call.id]
    assert calls, f"turn 1 did not call get_weather: {minted}"
    results: Final = tuple(
        ChatToolResultTurn(tool_call_id=call.id or "", content="18 degrees C and sunny") for call in calls
    )
    second, answer = _answered(
        clients,
        key,
        ChatBody(
            model=model,
            tools=[WEATHER_TOOL],
            thinking=THINKING,
            max_tokens=2048,
            messages=[
                question,
                ChatAssistantTurn(content=minted.content, thinking_blocks=minted.thinking_blocks, tool_calls=calls),
                *results,
            ],
        ),
        0,
    )
    assert (answer.content or "").strip(), f"Bedrock answered the tool result with no text: {answer}"
    return (first, second)


def _replayed_on_another_route(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    """Turn 1 mints the thinking on the scenario's own deployment, turn 2 replays it on
    its one leg, the destination route the baseline registers as a second deployment."""
    (destination,) = clients.leg_models
    question: Final = ChatMessage(role="user", content=REDACTED_THINKING_TRIGGER)
    first, minted = _answered(
        clients, key, ChatBody(model=model, messages=[question], thinking=THINKING, max_tokens=2048), 0
    )
    second, answer = _answered(clients, key, _replay(destination, question, _redacted(minted)), 1)
    assert (answer.content or "").strip(), f"Claude answered the replayed turn with no text: {answer}"
    return (first, second)


def _encrypted_reasoning_left_out(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    """Turn 1 asks the OpenAI leg on /v1/messages, whose answer carries its encrypted
    reasoning as thinking blocks; turn 2 replays that answer to Claude on Converse."""
    (gpt,) = clients.leg_models
    question: Final = ChatMessage(role="user", content=PRIMES_QUESTION)
    transport: Final = clients.proxy.transport
    sent: Final = transport.send(
        "/v1/messages",
        headers=transport.bearer(key),
        json=AnthropicMessagesBody(model=gpt, messages=[question], max_tokens=8192, thinking=OPENAI_THINKING),
    )
    assert sent.ok and sent.call_id, f"/v1/messages to {gpt} answered {sent.status_code}: {sent.body[:400]}"
    reply: Final = MessagesReply.model_validate_json(sent.body)
    assert reply.id, f"/v1/messages to {gpt} answered without an id: {sent.body[:400]}"
    blocks: Final = tuple(
        ThinkingBlock.model_validate_json(block.model_dump_json())
        for block in reply.content
        if block.type in ("thinking", "redacted_thinking")
    )
    encrypted: Final = tuple(
        block for block in blocks if (block.data or block.signature or "").startswith(ENCRYPTED_REASONING_PREFIX)
    )
    assert encrypted, f"turn 1 came back without encrypted reasoning: {reply.content}"
    usage: Final = reply.usage or MessagesUsage()
    first: Final = Turn(
        request_id=reply.id,
        call_id=sent.call_id,
        usage=messages_usage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_input_tokens=usage.cache_read_input_tokens,
            cache_creation_input_tokens=usage.cache_creation_input_tokens,
        ),
        header_cost=sent.response_cost,
        leg=1,
    )
    text: Final = "".join(block.text or "" for block in reply.content if block.type == "text")
    second, answer = _answered(
        clients, key, _replay(model, question, OutMessage(content=text, thinking_blocks=list(blocks))), 0
    )
    assert (answer.content or "").strip(), f"Claude answered the replayed turn with no text: {answer}"
    return (first, second)


def _both(
    deployment: Deployment,
    capability: LlmCapability,
    streaming: Streaming,
    sources: tuple[str, ...],
    drive: Driver,
    *,
    variant: str,
    capabilities: tuple[Capability, ...] = (Capability.REASONING,),
    legs: tuple[Deployment, ...] = (),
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
            legs=legs,
        )

    return build("default"), build("custom")


def _route_pair(origin: str, destination: str) -> tuple[Scenario, Scenario]:
    return _both(
        ROUTES[origin],
        "thinking",
        "nonstream",
        (f"{REPLAY}::test_redacted_thinking_minted_on_one_claude_route_replays_on_another[{origin}-to-{destination}]",),
        _replayed_on_another_route,
        variant=f"redacted_{origin}_to_{destination}",
        legs=(ROUTES[destination],),
    )


SCENARIOS: Final = (
    *_both(
        BEDROCK_SONNET_4_6_CONVERSE_WEST,
        "thinking",
        "nonstream",
        (f"{REPLAY}::test_redacted_thinking_is_sent_back_to_bedrock_on_the_next_turn[nonstream]",),
        _replayed_on_the_same_route(stream=False),
        variant="redacted_replay",
    ),
    *_both(
        BEDROCK_SONNET_4_6_CONVERSE_WEST,
        "thinking",
        "stream",
        (f"{REPLAY}::test_redacted_thinking_is_sent_back_to_bedrock_on_the_next_turn[stream]",),
        _replayed_on_the_same_route(stream=True),
        variant="redacted_replay",
    ),
    *_both(
        BEDROCK_SONNET_4_6_CONVERSE_WEST,
        "thinking_with_tool_use",
        "nonstream",
        (f"{REPLAY}::test_redacted_thinking_before_a_tool_call_is_sent_back_with_the_tool_result",),
        _replayed_with_a_tool_result,
        variant="redacted_replay",
        capabilities=(Capability.FUNCTION_CALLING, Capability.REASONING),
    ),
    *_route_pair("anthropic", "invoke"),
    *_route_pair("anthropic", "converse"),
    *_route_pair("invoke", "anthropic"),
    *_route_pair("invoke", "invoke"),
    *_route_pair("invoke", "converse"),
    *_route_pair("converse", "anthropic"),
    *_route_pair("converse", "invoke"),
    *_both(
        BEDROCK_SONNET_4_6_CONVERSE_WEST,
        "thinking",
        "nonstream",
        (f"{REPLAY}::test_openai_encrypted_reasoning_from_messages_is_not_sent_to_claude_on_converse",),
        _encrypted_reasoning_left_out,
        variant="openai_encrypted_reasoning",
        legs=(OPENAI_GPT_5_6,),
    ),
)


class TestRedactedThinkingCostParity:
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
