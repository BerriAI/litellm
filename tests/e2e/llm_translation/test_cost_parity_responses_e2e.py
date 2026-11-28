"""Cost parity for the /v1/responses translation scenarios on Gemini, Vertex Gemini,
Bedrock and Azure OpenAI.

Each scenario mirrors the request shape and model of the baseline test(s) named in
its `sources`, at the backend's cost-map rates and at custom rates, judged by the
three separate checks in cost_parity.py. The baselines drive the OpenAI SDK, so
these do too, reading x-litellm-call-id and x-litellm-response-cost from the raw
response. Responses usage reports cached input and reasoning output but no cache
write count, which none of these scenarios produce.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Final

import openai
import pytest
from coverage_registry.schema import LlmCapability
from e2e_config import unique_marker
from e2e_metadata import Capability
from llm_translation.cost_oracle import MissingUsage, Normalized, responses_usage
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
    scenario_params,
    turn_rows,
)
from llm_translation.cost_parity_backends import (
    AZURE_NANO,
    AZURE_NANO_DATED_GA_CHAT_API,
    AZURE_NANO_PREVIEW_API,
    AZURE_NANO_RESPONSES_API_OVERRIDE,
    BEDROCK_HAIKU,
    GEMINI_FLASH,
    VERTEX_FLASH,
)
from llm_translation.sdk_clients import NO_PROXY_CACHE, response_header
from openai.types.responses import (
    FunctionToolParam,
    Response,
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseInputParam,
    ResponseUsage,
)
from proxy_client import ProxyClient
from quota_management.spend_tracking.spend_e2e_client import SpendClient

pytestmark = pytest.mark.e2e

RESPONSES: Final = "llm_translation/test_responses_e2e.py::TestResponses"
RETRIEVE: Final = "llm_translation/test_responses_retrieve_e2e.py::TestStoredResponseLifecycle"
INSTRUCTIONS: Final = "You are a helpful assistant"
CALL_ID: Final = "x-litellm-call-id"
RESPONSE_COST: Final = "x-litellm-response-cost"
WEATHER_PROMPT: Final = "What is the weather in San Francisco? Use the get_weather tool."
WEATHER_TOOL: Final[FunctionToolParam] = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the weather for a location",
    "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]},
    "strict": False,
}
TEMPERATURE_TOOL: Final[FunctionToolParam] = {
    "type": "function",
    "name": "get_temperature",
    "description": "Get the current temperature for a location",
    "parameters": {
        "type": "object",
        "properties": {"location": {"type": "string"}},
        "required": ["location"],
        "additionalProperties": False,
    },
    "strict": False,
}


def _billed(usage: ResponseUsage | None) -> Normalized:
    if usage is None:
        return MissingUsage("usage")
    return responses_usage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cached_tokens=usage.input_tokens_details.cached_tokens,
        reasoning_tokens=usage.output_tokens_details.reasoning_tokens,
    )


def _turn(response: Response, call_id: str | None, header_cost: str | None) -> Turn:
    assert call_id, f"/v1/responses for {response.model} answered without x-litellm-call-id"
    return Turn(
        request_id=response.id,
        call_id=call_id,
        usage=_billed(response.usage),
        header_cost=None if header_cost is None else float(header_cost),
    )


def _respond(
    clients: Clients,
    key: str,
    model: str,
    *,
    request: str | ResponseInputParam,
    instructions: str | None,
    tools: list[FunctionToolParam] | None,
    truncation: bool,
    store: bool | None,
) -> Turn:
    raw: Final = clients.sdk.openai(key).responses.with_raw_response.create(
        model=model,
        input=request,
        instructions=openai.omit if instructions is None else instructions,
        tools=openai.omit if tools is None else tools,
        truncation="auto" if truncation else openai.omit,
        store=openai.omit if store is None else store,
        extra_body=NO_PROXY_CACHE,
    )
    return _turn(raw.parse(), response_header(raw.headers, CALL_ID), response_header(raw.headers, RESPONSE_COST))


def _respond_streamed(
    clients: Clients, key: str, model: str, *, request: str, instructions: str | None, store: bool | None
) -> Turn:
    raw: Final = clients.sdk.openai(key).responses.with_raw_response.create(
        model=model,
        input=request,
        instructions=openai.omit if instructions is None else instructions,
        store=openai.omit if store is None else store,
        stream=True,
        extra_body=NO_PROXY_CACHE,
    )
    events: Final = tuple(raw.parse())
    completed: Final = tuple(event for event in events if isinstance(event, ResponseCompletedEvent))
    assert len(completed) == 1, f"/v1/responses stream for {model} sent {len(completed)} response.completed events"
    return _turn(completed[0].response, response_header(raw.headers, CALL_ID), None)


def _one_word(*, truncation: bool = False) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        return (
            _respond(
                clients,
                key,
                model,
                request=f"Reply with one word. {unique_marker()}",
                instructions=INSTRUCTIONS,
                tools=None,
                truncation=truncation,
                store=None,
            ),
        )

    return drive


def _one_word_streamed() -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        return (
            _respond_streamed(
                clients,
                key,
                model,
                request=f"Reply with one word. {unique_marker()}",
                instructions=INSTRUCTIONS,
                store=None,
            ),
        )

    return drive


def _stored_turn(clients: Clients, key: str, model: str, request: str, created_ids: Callable[[str], None]) -> Turn:
    raw: Final = clients.sdk.openai(key).responses.with_raw_response.create(
        model=model, input=request, store=True, extra_body=NO_PROXY_CACHE
    )
    response: Final = raw.parse()
    created_ids(response.id)
    return _turn(response, response_header(raw.headers, CALL_ID), response_header(raw.headers, RESPONSE_COST))


def _streamed_stored_turn(
    clients: Clients, key: str, model: str, request: str, created_ids: Callable[[str], None]
) -> Turn:
    raw: Final = clients.sdk.openai(key).responses.with_raw_response.create(
        model=model, input=request, store=True, stream=True, extra_body=NO_PROXY_CACHE
    )
    events: Final = iter(raw.parse())
    opening: Final = next(events)
    assert isinstance(opening, ResponseCreatedEvent), f"stream for {model} opened with {opening.type}"
    created_ids(opening.response.id)
    completed: Final = tuple(event for event in events if isinstance(event, ResponseCompletedEvent))
    assert len(completed) == 1, f"/v1/responses stream for {model} sent {len(completed)} response.completed events"
    assert completed[0].response.id == opening.response.id, (
        f"stream for {model} completed {completed[0].response.id}, not the created {opening.response.id}"
    )
    return _turn(completed[0].response, response_header(raw.headers, CALL_ID), None)


def _stored_then_deleted(*, stream: bool) -> Driver:
    """Mirrors the stored-response lifecycle baselines: create with store=True, read
    it back by the id the create returned, delete it, and see it gone. The id is
    recorded the moment the provider hands it back (the response body, or the
    stream's response.created event), before any header or usage check, and the
    delete runs in `finally`, so no stored response outlives the scenario. The
    retrieve, delete and gone-check call ids ride on the turn as follow-up calls:
    each may log a row of its own, which attribution requires to bill 0 to the
    scenario's team and user, and no other row may appear on the key."""

    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        responses: Final = clients.sdk.openai(key).responses
        created: Final[list[str]] = []  # mutable-ok: holds the id the provider returned so `finally` can delete it
        followed_up: Final[list[str]] = []  # mutable-ok: follow-up call ids, known only once each call answers
        send: Final = _streamed_stored_turn if stream else _stored_turn
        try:
            turn: Final = send(clients, key, model, f"Reply with one word. {unique_marker()}", created.append)
            retrieved: Final = responses.with_raw_response.retrieve(turn.request_id)
            followed_up.append(response_header(retrieved.headers, CALL_ID) or "")
            assert retrieved.parse().status == "completed", f"stored response not retrievable: {retrieved.parse()!r}"
        finally:
            deletions: Final = tuple(responses.with_raw_response.delete(response_id) for response_id in created)
            followed_up.extend(response_header(deleted.headers, CALL_ID) or "" for deleted in deletions)
        with pytest.raises(openai.APIStatusError) as gone:
            responses.retrieve(turn.request_id)
        assert 400 <= gone.value.status_code < 500, f"retrieve after delete expected a 4xx: {gone.value!r}"
        followed_up.append(response_header(gone.value.response.headers, CALL_ID) or "")
        return (replace(turn, audit_call_ids=tuple(call_id for call_id in followed_up if call_id)),)

    return drive


def _weather_call(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    return (
        _respond(
            clients,
            key,
            model,
            request=f"{WEATHER_PROMPT} {unique_marker()}",
            instructions=INSTRUCTIONS,
            tools=[WEATHER_TOOL],
            truncation=False,
            store=None,
        ),
    )


def _legacy_function_call_replay(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    call_id: Final = f"fc_{unique_marker()}"
    history: Final[ResponseInputParam] = [
        {"type": "message", "role": "user", "content": "What is the temperature in Paris today?"},
        {
            "type": "function_call",
            "arguments": '{"location": "Paris, France"}',
            "call_id": call_id,
            "name": "get_temperature",
            "id": call_id,
            "status": "completed",
        },
        {"type": "function_call_output", "call_id": call_id, "output": "Temperature is exactly 31 Celsius."},
    ]
    return (
        _respond(
            clients,
            key,
            model,
            request=history,
            instructions=None,
            tools=[TEMPERATURE_TOOL],
            truncation=False,
            store=False,
        ),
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
) -> tuple[Scenario, Scenario]:
    def build(pricing: Pricing) -> Scenario:
        return Scenario(
            endpoint="responses",
            deployment=deployment,
            capability=capability,
            streaming=streaming,
            pricing=pricing,
            sources=sources,
            drive=drive,
            capabilities=capabilities,
            variant=variant,
        )

    return build("default"), build("custom")


TOOLS: Final = (Capability.FUNCTION_CALLING,)

SCENARIOS: Final = (
    *_both(
        GEMINI_FLASH, "basic", "nonstream", (f"{RESPONSES}::test_responses_gemini_returns_completion",), _one_word()
    ),
    *_both(
        GEMINI_FLASH,
        "basic",
        "stream",
        (f"{RESPONSES}::test_responses_gemini_streaming_returns_completion",),
        _one_word_streamed(),
    ),
    *_both(
        GEMINI_FLASH,
        "multi_turn",
        "nonstream",
        (f"{RESPONSES}::test_responses_gemini_replays_legacy_function_call_output",),
        _legacy_function_call_replay,
        capabilities=TOOLS,
        variant="legacy_function_call_output",
    ),
    *_both(
        BEDROCK_HAIKU, "basic", "nonstream", (f"{RESPONSES}::test_responses_bedrock_returns_completion",), _one_word()
    ),
    *_both(
        BEDROCK_HAIKU,
        "tool_use",
        "nonstream",
        (f"{RESPONSES}::test_responses_bedrock_returns_function_call",),
        _weather_call,
        capabilities=TOOLS,
    ),
    *_both(
        VERTEX_FLASH, "basic", "nonstream", (f"{RESPONSES}::test_responses_vertex_returns_completion",), _one_word()
    ),
    *_both(
        VERTEX_FLASH,
        "tool_use",
        "nonstream",
        (f"{RESPONSES}::test_responses_vertex_returns_function_call",),
        _weather_call,
        capabilities=TOOLS,
    ),
    *_both(
        AZURE_NANO, "basic", "nonstream", (f"{RESPONSES}::test_responses_azure_openai_returns_completion",), _one_word()
    ),
    *_both(
        AZURE_NANO,
        "basic",
        "stream",
        (f"{RESPONSES}::test_responses_azure_openai_streaming_returns_completion",),
        _one_word_streamed(),
    ),
    *_both(
        AZURE_NANO,
        "tool_use",
        "nonstream",
        (f"{RESPONSES}::test_responses_azure_openai_returns_function_call",),
        _weather_call,
        capabilities=TOOLS,
    ),
    *_both(
        AZURE_NANO_PREVIEW_API,
        "basic",
        "nonstream",
        (f"{RESPONSES}::test_responses_azure_openai_preview_api_version_accepts_truncation",),
        _one_word(truncation=True),
        variant="preview_api_version_truncation",
    ),
    *_both(
        AZURE_NANO_DATED_GA_CHAT_API,
        "basic",
        "nonstream",
        (f"{RESPONSES}::test_responses_azure_openai_dated_ga_chat_api_version_serves_responses",),
        _one_word(),
        variant="dated_ga_chat_api_version",
    ),
    *_both(
        AZURE_NANO_RESPONSES_API_OVERRIDE,
        "basic",
        "nonstream",
        (
            f"{RESPONSES}"
            "::test_responses_azure_openai_responses_api_version_overrides_a_pre_responses_api_version",
        ),
        _one_word(),
        variant="responses_api_version_override",
    ),
    *_both(
        AZURE_NANO,
        "basic",
        "nonstream",
        (f"{RETRIEVE}::test_deleted_response_is_no_longer_retrievable[azure]",),
        _stored_then_deleted(stream=False),
        variant="stored",
    ),
    *_both(
        AZURE_NANO,
        "basic",
        "stream",
        (f"{RETRIEVE}::test_streamed_response_can_be_deleted[azure]",),
        _stored_then_deleted(stream=True),
        variant="stored",
    ),
)


class TestResponsesCostParity:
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
