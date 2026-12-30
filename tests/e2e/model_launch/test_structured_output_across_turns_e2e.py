"""Live e2e launch case: one turn answers in a JSON schema with tools still offered and thinking on, and the turns after
it ask plain questions again.

Claude serves the schema natively where the cost map says so and through a forced json tool elsewhere (Bedrock Converse
at least), so both paths replay a schema turn whose thinking LiteLLM moved or stripped."""

from __future__ import annotations

from types import MappingProxyType
from typing import Final

import pytest
from e2e_metadata import Capability
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import SUITE_TURNS, Stock, Transcript, Turn, assert_agent_finishes
from model_launch.launch_models import LaunchRoute
from model_launch.legs import (
    CHAT,
    CHAT_STREAM,
    MESSAGES_STREAM,
    RESPONSES,
    RESPONSES_PREVIOUS_ID,
    RESPONSES_STREAM,
    Leg,
    launch,
    launches,
)
from proxy_client import ProxyClient
from pydantic import BaseModel, ConfigDict, ValidationError

pytestmark = pytest.mark.e2e

CAPABILITIES: Final = (Capability.FUNCTION_CALLING, Capability.RESPONSE_SCHEMA, Capability.REASONING)


class StockAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    warehouse: str
    units: int
    reason: str


SCHEMA: Final = MappingProxyType(
    {
        "type": "object",
        "properties": {"warehouse": {"type": "string"}, "units": {"type": "integer"}, "reason": {"type": "string"}},
        "required": ["warehouse", "units", "reason"],
        "additionalProperties": False,
    }
)

TURNS: Final = (
    SUITE_TURNS[0],
    Turn(
        "Now answer only with JSON that matches the schema: the warehouse you checked, the units get_inventory reported "
        "for it, and why you checked it first.",
        answer_schema=SCHEMA,
    ),
    Turn("Which warehouse would you check next and why?"),
    SUITE_TURNS[3],
)


def _schema_answer(transcript: Transcript) -> StockAnswer:
    answer: Final = transcript.answer_to(1)
    try:
        return StockAnswer.model_validate_json(answer)
    except ValidationError as invalid:
        raise AssertionError(f"turn 2 asked for the schema and answered {answer!r}") from invalid


def _holds_structured_output(
    proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute, leg: Leg
) -> None:
    deployment: Final = launch(proxy, resources, sdk, model, provider_route)
    transcript: Final = assert_agent_finishes(lambda: deployment.hold(leg, TURNS, Stock.uniform()))
    answer: Final = _schema_answer(transcript)
    assert answer.units == transcript.stock.units["Linz"], (
        f"turn 2's JSON says {answer.units} units, but get_inventory reported {transcript.stock.units['Linz']}: {answer!r}"
    )


class TestStructuredOutputAcrossTurns:
    @launches(RESPONSES_STREAM, capabilities=CAPABILITIES)
    def test_structured_output_across_turns_on_streamed_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_structured_output(proxy, resources, sdk, model, provider_route, RESPONSES_STREAM)

    @launches(RESPONSES, capabilities=CAPABILITIES)
    def test_structured_output_across_turns_on_responses(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_structured_output(proxy, resources, sdk, model, provider_route, RESPONSES)

    @launches(RESPONSES_PREVIOUS_ID, capabilities=CAPABILITIES)
    def test_structured_output_across_turns_on_streamed_responses_previous_response_id(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_structured_output(proxy, resources, sdk, model, provider_route, RESPONSES_PREVIOUS_ID)

    @launches(CHAT_STREAM, capabilities=CAPABILITIES)
    def test_structured_output_across_turns_on_streamed_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_structured_output(proxy, resources, sdk, model, provider_route, CHAT_STREAM)

    @launches(CHAT, capabilities=CAPABILITIES)
    def test_structured_output_across_turns_on_chat(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_structured_output(proxy, resources, sdk, model, provider_route, CHAT)

    @launches(MESSAGES_STREAM, capabilities=CAPABILITIES)
    def test_structured_output_across_turns_on_streamed_messages(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, model: str, provider_route: LaunchRoute
    ) -> None:
        _holds_structured_output(proxy, resources, sdk, model, provider_route, MESSAGES_STREAM)
