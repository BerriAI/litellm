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
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final

import base64
import binascii

import openai
import pytest
from coverage_registry.schema import LlmCapability
from e2e_config import REQUEST_TIMEOUT, unique_marker
from e2e_metadata import Capability
from llm_translation.cost_oracle import BilledUsage, MissingUsage, Normalized, responses_usage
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
    AZURE_NANO_CONTAINERS,
    AZURE_NANO_CONTAINERS_DECOY,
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
    ResponseCodeInterpreterToolCall,
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseInputParam,
    ResponseUsage,
)
from openai.types.responses.tool_param import CodeInterpreter
from proxy_client import ProxyClient
from quota_management.spend_tracking.spend_e2e_client import SpendClient

pytestmark = pytest.mark.e2e

RESPONSES: Final = "llm_translation/test_responses_e2e.py::TestResponses"
RETRIEVE: Final = "llm_translation/test_responses_retrieve_e2e.py::TestStoredResponseLifecycle"
CANCEL: Final = "llm_translation/test_responses_retrieve_e2e.py::TestBackgroundResponseCancel"
LONG_TASK: Final = "Write a numbered list counting from 1 to 400, one number per line, with a short word after each."
SETTLEMENT_SUFFIX: Final = "_background_cost"
CANCELLED_USAGE_UNOBSERVED: Final = (
    "blocked: the cancelled background response reports no usage (the cancel returns usage null), so the proxy "
    "settles it at 0 and the partial work the provider may charge for has no observable count to price"
)
CONTAINERS: Final = "llm_translation/test_containers_e2e.py::TestAzureContainerFiles"
CODE_INTERPRETER: Final[CodeInterpreter] = {"type": "code_interpreter", "container": {"type": "auto"}}
CODE_INTERPRETER_PROMPT: Final = "Use python to compute 6*7 and reply with just the number."
AZURE_PROVIDER_QUERY: Final = MappingProxyType({"custom_llm_provider": "azure"})
SESSION_FEE_DEFERRED: Final = (
    "deferred by the user: litellm bills the response's tokens but not the configured code_interpreter_cost_per_session "
    "fee of azure/container for the container session it opens, since nothing sets code_interpreter_sessions; the full "
    "price check runs again once this skip is removed with the production fix"
)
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
    """Looked up by its call id: /spend/logs matches a request id against the row's
    request_id or litellm_call_id column (spend_management_endpoints
    _request_id_or_call_id_clause), and a Responses row can be filed under the
    provider's id rather than the response id the client holds, which the stored
    lifecycle keeps for its own retrieve and delete."""
    assert call_id, f"/v1/responses for {response.model} answered without x-litellm-call-id"
    return Turn(
        request_id=call_id,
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


@dataclass(frozen=True, slots=True)
class StoredResponses:
    """The calls of a stored-response lifecycle, injected so its cleanup guarantee is
    checkable without a provider. `create` reports each id the provider hands back
    through the callback it is given; `retrieve` answers (status, call id); `delete`
    answers its call id; `retrieve_missing` answers (HTTP status, call id) for a
    response that should be gone."""

    create: Callable[[Callable[[str], None]], Turn]
    retrieve: Callable[[str], tuple[str, str | None]]
    delete: Callable[[str], str | None]
    retrieve_missing: Callable[[str], tuple[int, str | None]]


def stored_then_deleted(calls: StoredResponses) -> Turn:
    """Mirrors the stored-response lifecycle baselines: create with store=True, read
    it back by the id the create returned, delete it, and see it gone. The id is
    recorded the moment the provider hands it back, before any header or usage
    check, and the delete runs in `finally`, so no stored response outlives the
    scenario. The retrieve, delete and gone-check call ids ride on the turn as
    follow-up calls: each may log a row of its own, which attribution requires to
    bill 0 to the scenario's team and user, and no other row may appear on the key."""
    created: Final[list[str]] = []  # mutable-ok: holds the id the provider returned so `finally` can delete it
    followed_up: Final[list[str | None]] = []  # mutable-ok: follow-up call ids, known only once each call answers
    try:
        turn: Final = calls.create(created.append)
        assert created, "the create answered without handing back a response id"
        status, retrieve_call_id = calls.retrieve(created[-1])
        followed_up.append(retrieve_call_id)
        assert status == "completed", f"stored response {created[-1]} not retrievable: {status}"
    finally:
        followed_up.extend(calls.delete(response_id) for response_id in created)
    gone_status, gone_call_id = calls.retrieve_missing(created[-1])
    assert 400 <= gone_status < 500, f"retrieve after delete expected a 4xx, got {gone_status}"
    followed_up.append(gone_call_id)
    return replace(turn, audit_call_ids=tuple(call_id for call_id in followed_up if call_id))


def _sdk_stored_responses(clients: Clients, key: str, model: str, *, stream: bool) -> StoredResponses:
    responses: Final = clients.sdk.openai(key).responses
    send: Final = _streamed_stored_turn if stream else _stored_turn

    def retrieve(response_id: str) -> tuple[str, str | None]:
        raw: Final = responses.with_raw_response.retrieve(response_id)
        return raw.parse().status or "", response_header(raw.headers, CALL_ID)

    def delete(response_id: str) -> str | None:
        return response_header(responses.with_raw_response.delete(response_id).headers, CALL_ID)

    def retrieve_missing(response_id: str) -> tuple[int, str | None]:
        try:
            responses.retrieve(response_id)
        except openai.APIStatusError as gone:
            return gone.status_code, response_header(gone.response.headers, CALL_ID)
        return 200, None

    return StoredResponses(
        create=lambda record: send(clients, key, model, f"Reply with one word. {unique_marker()}", record),
        retrieve=retrieve,
        delete=delete,
        retrieve_missing=retrieve_missing,
    )


def _stored_then_deleted(*, stream: bool) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        return (stored_then_deleted(_sdk_stored_responses(clients, key, model, stream=stream)),)

    return drive


def _cancelled_background(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    """The baseline's background create and cancel. Both calls are free: the proxy
    prices a background create at nothing and a cancel as a read, and the first read
    that sees the response terminal, here the cancel itself, settles it once as a
    spend event filed under the client's id plus _background_cost, priced from the
    usage the cancelled response reports
    (proxy/response_api_endpoints/endpoints.py _bill_finished_background_response)."""
    responses: Final = clients.sdk.openai(key).responses
    created: Final = responses.with_raw_response.create(
        model=model, input=f"{LONG_TASK} {unique_marker()}", background=True, extra_body=NO_PROXY_CACHE
    )
    queued: Final = created.parse()
    assert queued.status in ("queued", "in_progress"), f"background response was not queued: {queued.status}"
    cancel: Final = responses.with_raw_response.cancel(queued.id)
    cancelled: Final = cancel.parse()
    assert cancelled.status == "cancelled", f"cancel did not stop the response: {cancelled.status}"
    follow_ups: Final = (response_header(created.headers, CALL_ID), response_header(cancel.headers, CALL_ID))
    return (
        Turn(
            request_id=f"{queued.id}{SETTLEMENT_SUFFIX}",
            call_id="",
            usage=_billed(cancelled.usage),
            header_cost=None,
            audit_call_ids=tuple(call_id for call_id in follow_ups if call_id),
        ),
    )


def _routing_envelope(container_id: str) -> str | None:
    try:
        envelope: Final = base64.b64decode(container_id.removeprefix("cntr_"), validate=True).decode()
    except (binascii.Error, UnicodeDecodeError):
        return None
    return envelope if envelope.startswith("litellm:") else None


def _native_container_id(container_id: str) -> str:
    envelope: Final = _routing_envelope(container_id)
    return container_id if envelope is None else envelope.rpartition("container_id:")[2]


def _code_interpreter_response(clients: Clients, key: str, model: str, *, stream: bool) -> tuple[Response, Turn]:
    responses: Final = clients.sdk.openai(key).with_options(timeout=3 * REQUEST_TIMEOUT).responses
    if not stream:
        raw: Final = responses.with_raw_response.create(
            model=model,
            input=CODE_INTERPRETER_PROMPT,
            tools=[CODE_INTERPRETER],
            tool_choice="required",
            extra_body=NO_PROXY_CACHE,
        )
        answered: Final = raw.parse()
        cost: Final = response_header(raw.headers, RESPONSE_COST)
        return answered, _turn(answered, response_header(raw.headers, CALL_ID), cost)
    streamed: Final = responses.with_raw_response.create(
        model=model,
        input=CODE_INTERPRETER_PROMPT,
        tools=[CODE_INTERPRETER],
        tool_choice="required",
        stream=True,
        extra_body=NO_PROXY_CACHE,
    )
    events: Final = tuple(streamed.parse())
    assert events and isinstance(events[-1], ResponseCompletedEvent), "the stream did not end with response.completed"
    completed: Final = events[-1].response
    return completed, _turn(completed, response_header(streamed.headers, CALL_ID), None)


def _with_sessions(usage: Normalized, sessions: int) -> Normalized:
    return replace(usage, code_interpreter_sessions=sessions) if isinstance(usage, BilledUsage) else usage


def _container_files(*, stream: bool) -> Driver:
    """The baseline's code_interpreter response and container file round trip on a
    service-account key, behind a decoy deployment. Every container the response
    opened is one code_interpreter session the response bills, and each is deleted in
    `finally`; the file upload, read and delete ride on the turn as follow-up calls."""

    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        response, turn = _code_interpreter_response(clients, key, model, stream=stream)
        calls: Final = tuple(item for item in response.output if isinstance(item, ResponseCodeInterpreterToolCall))
        containers: Final = tuple(sorted(frozenset(_native_container_id(call.container_id) for call in calls)))
        assert containers, f"no code_interpreter_call in the responses output: {response.output!r}"
        client: Final = clients.sdk.openai(key)
        followed_up: Final[list[str | None]] = []  # mutable-ok: follow-up call ids, known only once each call answers
        try:
            payload: Final = f"hello from {unique_marker()}\n".encode()
            uploaded: Final = client.containers.files.with_raw_response.create(
                containers[0], file=("cost-parity.txt", payload), extra_query=AZURE_PROVIDER_QUERY
            )
            followed_up.append(response_header(uploaded.headers, CALL_ID))
            fetched: Final = client.containers.files.content.with_raw_response.retrieve(
                uploaded.parse().id, container_id=containers[0], extra_query=AZURE_PROVIDER_QUERY
            )
            followed_up.append(response_header(fetched.headers, CALL_ID))
            assert fetched.content == payload, f"container file content differs from the upload: {fetched.content!r}"
        finally:
            deletions: Final = tuple(
                client.containers.with_raw_response.delete(container, extra_query=AZURE_PROVIDER_QUERY)
                for container in containers
            )
            followed_up.extend(response_header(deleted.headers, CALL_ID) for deleted in deletions)
        return (
            replace(
                turn,
                usage=_with_sessions(turn.usage, len(containers)),
                audit_call_ids=tuple(call_id for call_id in followed_up if call_id),
            ),
        )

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
    settled: bool = False,
    legs: tuple[Deployment, ...] = (),
    legs_on_key: bool = True,
    service_account_key: bool = False,
    calculation_deferred_reason: str | None = None,
    calculation_blocked_reason: str | None = None,
) -> tuple[Scenario, Scenario]:
    def build(pricing: Pricing) -> Scenario:
        return Scenario(
            endpoint="responses",
            legs=legs,
            legs_on_key=legs_on_key,
            calculation_deferred_reason=calculation_deferred_reason,
            calculation_blocked_reason=calculation_blocked_reason,
            service_account_key=service_account_key,
            call_id_in_metadata=not settled,
            cost_header=not settled,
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
        AZURE_NANO_CONTAINERS,
        "code_interpreter",
        "nonstream",
        (f"{CONTAINERS}::test_service_account_key_reads_container_file_by_native_id",),
        _container_files(stream=False),
        variant="container_files",
        legs=(AZURE_NANO_CONTAINERS_DECOY,),
        legs_on_key=False,
        service_account_key=True,
        calculation_deferred_reason=SESSION_FEE_DEFERRED,
    ),
    *_both(
        AZURE_NANO_CONTAINERS,
        "code_interpreter",
        "stream",
        (f"{CONTAINERS}::test_service_account_key_reads_container_file_created_by_a_streamed_response",),
        _container_files(stream=True),
        variant="container_files",
        legs=(AZURE_NANO_CONTAINERS_DECOY,),
        legs_on_key=False,
        service_account_key=True,
        calculation_deferred_reason=SESSION_FEE_DEFERRED,
    ),
    *_both(
        AZURE_NANO,
        "basic",
        "nonstream",
        (f"{CANCEL}::test_cancel_background_response[azure]",),
        _cancelled_background,
        variant="background_cancelled",
        settled=True,
        calculation_blocked_reason=CANCELLED_USAGE_UNOBSERVED,
    ),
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
        (f"{RESPONSES}::test_responses_azure_openai_responses_api_version_overrides_a_pre_responses_api_version",),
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
