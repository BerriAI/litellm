import json
from functools import reduce
from typing import Final, Literal

import pytest

import litellm
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.base_llm.guardrail_translation.utils import (
    apply_guardrail_payload_patch,
    blocked_response_usage,
    blocked_responses_stream_usage,
    effective_skip_system_message_for_guardrail,
    effective_skip_tool_message_for_guardrail,
    guardrail_payloads_equal,
)
from litellm.proxy.guardrails.guardrail_hooks.lakera_ai_v2 import LakeraAIGuardrail
from litellm.types.llms.openai import ResponseAPIUsage
from litellm.types.utils import GenericGuardrailAPIInputs


@pytest.mark.parametrize(("rewritten", "expected"), [(1, True), (True, False)])
def test_deep_tool_schemas_only_compare_equal_when_value_types_match(rewritten: int | bool, expected: bool) -> None:
    def schema(value: int | bool) -> object:
        return reduce(
            lambda nested, _: {"type": "array", "items": nested},
            range(DEFAULT_MAX_RECURSE_DEPTH + 1),
            {"enum": [value]},
        )

    assert guardrail_payloads_equal(schema(1), schema(rewritten)) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("before", "after"), [(1, True), (False, 0), (1, 1.0)])
async def test_guardrail_patch_keeps_type_only_tool_schema_edits(before: bool | int, after: bool | int | float) -> None:
    class RewriteSchema(CustomGuardrail):
        async def apply_guardrail(
            self,
            inputs: GenericGuardrailAPIInputs,
            request_data: dict[str, object],
            input_type: Literal["request", "response"],
            logging_obj: Logging | None = None,
        ) -> GenericGuardrailAPIInputs:
            inputs["tools"][0]["function"]["parameters"]["properties"]["value"]["enum"][0] = after
            return inputs

    stable: Final = {"type": "string"}
    properties: Final = {"value": {"enum": [before]}, "other": stable}
    inputs: Final = GenericGuardrailAPIInputs(
        tools=[{"type": "function", "function": {"name": "lookup", "parameters": {"properties": properties}}}]
    )

    result: Final = await apply_guardrail_payload_patch(
        RewriteSchema(), inputs=inputs, request_data={}, input_type="request", logging_obj=None
    )

    rewritten: Final = result.changes["tools"][0]["function"]["parameters"]["properties"]
    assert json.dumps(rewritten["value"]["enum"]) == json.dumps([after])
    assert rewritten["other"] is stable
    assert json.dumps(properties["value"]["enum"]) == json.dumps([before])


@pytest.mark.parametrize(
    ("per_guardrail", "global_default", "expected"),
    [
        (True, False, True),
        (False, True, False),
        (None, True, True),
        (None, False, False),
    ],
)
def test_a_per_guardrail_skip_flag_wins_over_the_global_setting(
    monkeypatch: pytest.MonkeyPatch, per_guardrail: bool | None, global_default: bool, expected: bool
):
    monkeypatch.setattr(litellm, "skip_system_message_in_guardrail", global_default)
    monkeypatch.setattr(litellm, "skip_tool_message_in_guardrail", global_default)
    guardrail: Final = LakeraAIGuardrail(
        api_key="lakera-test-key",
        skip_system_message_in_guardrail=per_guardrail,
        skip_tool_message_in_guardrail=per_guardrail,
    )

    assert effective_skip_system_message_for_guardrail(guardrail) is expected
    assert effective_skip_tool_message_for_guardrail(guardrail) is expected


def test_blocked_response_usage_reads_a_message_delta_whose_json_holds_unicode_line_separators() -> None:
    message_start: Final = {"type": "message_start", "message": {"usage": {"input_tokens": 11, "output_tokens": 1}}}
    message_delta: Final = {
        "type": "message_delta",
        "delta": {"stop_reason": "stop_sequence", "stop_sequence": "END\u2028OF\u2029TURN"},
        "usage": {"output_tokens": 7},
    }
    stream: Final = "".join(
        f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
        for event in (message_start, message_delta)
    ).encode()

    assert blocked_response_usage([stream]) == {"input_tokens": 11, "output_tokens": 7}


@pytest.mark.parametrize(
    "undecodable_payload",
    [b"9" * 5000, b"[" * 100_000 + b"]" * 100_000],
    ids=["huge-number", "deep-nesting"],
)
def test_blocked_response_usage_reads_usage_past_a_data_line_it_cannot_decode(undecodable_payload: bytes) -> None:
    message_start: Final = b'event: message_start\ndata: {"type": "message_start", "message": {"usage": {"input_tokens": 11, "output_tokens": 1}}}\n\n'
    message_delta: Final = b'event: message_delta\ndata: {"type": "message_delta", "usage": {"output_tokens": 7}}\n\n'

    stream: Final = message_start + b"event: ping\ndata: " + undecodable_payload + b"\n\n" + message_delta

    assert blocked_response_usage([stream]) == {"input_tokens": 11, "output_tokens": 7}


@pytest.mark.parametrize("terminal_event_type", ["response.completed", "response.incomplete"])
def test_blocked_responses_stream_usage_reads_the_terminal_event_of_a_blocked_stream(terminal_event_type: str) -> None:
    upstream_usage: Final = ResponseAPIUsage(input_tokens=14, output_tokens=20, total_tokens=34)
    events_before_the_block: Final = [
        {"type": "response.output_text.delta", "delta": "hi"},
        {"type": terminal_event_type, "response": {"usage": upstream_usage}},
    ]

    assert blocked_responses_stream_usage(events_before_the_block) == upstream_usage
