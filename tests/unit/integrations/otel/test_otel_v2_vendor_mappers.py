"""Tests for the vendor mappers (OpenInference, Langfuse, Weave, Langtrace).

Composition over inheritance: each vendor's vocabulary is a mapper. Layering
mappers on the same span carries multiple naming schemes for different
backends, so one trace lights up every configured destination.
"""

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from itertools import chain
from typing import Final

import pytest

from litellm.constants import REDACTED_BY_LITELLM
from litellm.integrations.otel import GenAIOperation
from litellm.integrations.otel.mappers import (
    GenAIMapper,
    LangfuseMapper,
    LangtraceMapper,
    MixpanelMapper,
    OpenInferenceMapper,
    WeaveMapper,
    resolve_mappers,
)
from litellm.integrations.otel.mappers.openinference import fit_indexed_messages
from litellm.integrations.otel.model.baggage import DEFAULT_BAGGAGE_METADATA_KEYS
from litellm.integrations.otel.model.payloads import (
    EmbeddingOutput,
    LLMCallSpanData,
    LLMRequestParams,
    LLMUsage,
    RequestIdentity,
    ServerInfo,
    ToolDefinition,
)
from litellm.integrations.otel.model.trace_controls import TraceControls
from litellm.types.utils import Message
from tests.unit.integrations.otel.test_otel_v2_sources_of_truth import _responses_payload


def _llm_call(**overrides):
    base = dict(
        operation=GenAIOperation.CHAT,
        provider="openai",
        request_model="gpt-4o",
        response_model="gpt-4o-2024",
        response_id="resp_1",
        request_params=LLMRequestParams(temperature=0.5, top_p=0.9, max_tokens=128),
        usage=LLMUsage(input_tokens=12, output_tokens=8, total_tokens=20),
        finish_reasons=("stop",),
        error=None,
        response_cost=0.001,
        server=ServerInfo("api.openai.com", 443),
        identity=RequestIdentity(call_id="c1", team_id="t1", team_alias="team one"),
        is_streaming=False,
        tools=(
            ToolDefinition(
                name="lookup_weather",
                description="Get weather",
                parameters_json='{"type":"object"}',
            ),
        ),
        messages_in=(
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "What's the weather?"},
        ),
        choices_out=(
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Sunny."},
            },
        ),
        system_fingerprint="fp_abc",
    )
    base.update(overrides)
    return LLMCallSpanData(**base)


# --------------------------------------------------------------------------- #
#  OpenInference (Arize + Phoenix shared vocabulary)
# --------------------------------------------------------------------------- #


def test_openinference_mapper_input_output_messages():
    attrs = OpenInferenceMapper().map(_llm_call())
    assert attrs["openinference.span.kind"] == "LLM"
    assert attrs["llm.model_name"] == "gpt-4o"
    assert attrs["llm.provider"] == "openai"
    assert attrs["llm.input_messages.0.message.role"] == "system"
    assert attrs["llm.input_messages.0.message.content"] == "Be concise."
    assert attrs["llm.input_messages.1.message.role"] == "user"
    assert attrs["llm.output_messages.0.message.role"] == "assistant"
    assert attrs["llm.output_messages.0.message.content"] == "Sunny."
    assert attrs["llm.token_count.prompt"] == 12
    assert attrs["llm.token_count.completion"] == 8
    assert attrs["llm.token_count.total"] == 20
    # tool definitions ride the OpenInference schema
    assert attrs["llm.tools.0.tool.name"] == "lookup_weather"
    # invocation_parameters is JSON-serialized
    params = json.loads(attrs["llm.invocation_parameters"])
    assert params["temperature"] == 0.5
    assert params["max_tokens"] == 128


_OPENINFERENCE_TOKEN_DETAIL_KEYS: Final = (
    "llm.token_count.prompt_details.cache_read",
    "llm.token_count.prompt_details.cache_write",
    "llm.token_count.completion_details.reasoning",
)


def test_openinference_mapper_emits_cache_and_reasoning_token_details():
    usage: Final = LLMUsage(
        input_tokens=120,
        output_tokens=40,
        total_tokens=160,
        cache_read_input_tokens=80,
        cache_creation_input_tokens=30,
        reasoning_tokens=25,
    )
    attrs: Final = OpenInferenceMapper().map(_llm_call(usage=usage))
    assert attrs["llm.token_count.prompt_details.cache_read"] == 80
    assert attrs["llm.token_count.prompt_details.cache_write"] == 30
    assert attrs["llm.token_count.completion_details.reasoning"] == 25


@pytest.mark.parametrize(
    "usage",
    [
        LLMUsage(input_tokens=12, output_tokens=8, total_tokens=20),
        LLMUsage(
            input_tokens=12,
            output_tokens=8,
            total_tokens=20,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
            reasoning_tokens=0,
        ),
    ],
    ids=["absent", "zero"],
)
def test_openinference_mapper_omits_missing_token_details(usage: LLMUsage):
    attrs: Final = OpenInferenceMapper().map(_llm_call(usage=usage))
    assert not set(_OPENINFERENCE_TOKEN_DETAIL_KEYS) & set(attrs)


def test_openinference_mapper_skips_non_llm_roles():
    from litellm.integrations.otel.model.payloads import GuardrailSpanData

    assert OpenInferenceMapper().map(GuardrailSpanData("presidio")) == {}


def test_openinference_multimodal_content_text_only():
    data = _llm_call(
        messages_in=(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hi "},
                    {"type": "image_url", "image_url": {"url": "x"}},
                    {"type": "text", "text": "there"},
                ],
            },
        )
    )
    attrs = OpenInferenceMapper().map(data)
    assert attrs["llm.input_messages.0.message.content"] == "hi there"


def test_openinference_output_tool_calls_preserve_calls_in_attributes_and_value():
    tool_calls: Final = [
        {
            "id": "call_paris",
            "type": "function",
            "function": {"name": "lookup_weather", "arguments": '{"city": "Paris"}'},
        },
        {
            "id": "call_search",
            "function": {"name": "search", "arguments": {"q": 1}},
            "index": 0,
        },
        "ignored",
    ]
    data: Final = _llm_call(
        choices_out=(
            {
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": tool_calls},
            },
        )
    )
    attrs: Final = OpenInferenceMapper().map(data)
    assert {key: value for key, value in attrs.items() if ".tool_calls." in key} == {
        "llm.output_messages.0.message.tool_calls.0.tool_call.id": "call_paris",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "lookup_weather",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": '{"city": "Paris"}',
        "llm.output_messages.0.message.tool_calls.1.tool_call.id": "call_search",
        "llm.output_messages.0.message.tool_calls.1.tool_call.function.name": "search",
        "llm.output_messages.0.message.tool_calls.1.tool_call.function.arguments": '{"q": 1}',
    }
    assert json.loads(attrs["output.value"]) == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_paris",
                    "type": "function",
                    "function": {"name": "lookup_weather", "arguments": '{"city": "Paris"}'},
                },
                {
                    "id": "call_search",
                    "type": "function",
                    "function": {"name": "search", "arguments": '{"q": 1}'},
                },
            ],
        }
    ]


def test_openinference_output_lists_claude_server_tool_calls_before_client_tool_calls():
    data: Final = _llm_call(
        choices_out=(
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_paris",
                            "type": "function",
                            "function": {"name": "lookup_weather", "arguments": '{"city": "Paris"}'},
                        }
                    ],
                    "provider_specific_fields": {
                        "server_tool_calls": [
                            {
                                "id": "srvtoolu_01Search",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": '{"query": "paris weather"}'},
                            }
                        ]
                    },
                },
            },
        )
    )
    attrs: Final = OpenInferenceMapper().map(data)
    assert {key: value for key, value in attrs.items() if ".tool_calls." in key} == {
        "llm.output_messages.0.message.tool_calls.0.tool_call.id": "srvtoolu_01Search",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "web_search",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": '{"query": "paris weather"}',
        "llm.output_messages.0.message.tool_calls.1.tool_call.id": "call_paris",
        "llm.output_messages.0.message.tool_calls.1.tool_call.function.name": "lookup_weather",
        "llm.output_messages.0.message.tool_calls.1.tool_call.function.arguments": '{"city": "Paris"}',
    }


def test_openinference_responses_tool_calls_are_emitted_as_output_attributes():
    data: Final = LLMCallSpanData.from_standard_logging_payload(
        _responses_payload(
            [
                {
                    "type": "function_call",
                    "call_id": "call_resp",
                    "name": "lookup_weather",
                    "arguments": '{"city": "Paris"}',
                }
            ]
        ),
        capture_content=True,
    )
    attrs: Final = OpenInferenceMapper().map(data)
    tool_call: Final = "llm.output_messages.0.message.tool_calls.0.tool_call."

    assert {key: value for key, value in attrs.items() if ".tool_calls." in key} == {
        tool_call + "id": "call_resp",
        tool_call + "function.name": "lookup_weather",
        tool_call + "function.arguments": '{"city": "Paris"}',
    }
    assert json.loads(attrs["output.value"]) == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_resp",
                    "type": "function",
                    "function": {"name": "lookup_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        }
    ]


def test_openinference_input_tool_calls_stay_in_value_only():
    data: Final = _llm_call(
        messages_in=(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_weather",
                        "type": "function",
                        "function": {"name": "lookup_weather", "arguments": '{"city": "Paris"}'},
                    }
                ],
            },
        )
    )
    attrs: Final = OpenInferenceMapper().map(data)
    assert all(".tool_calls." not in key for key in attrs)
    assert json.loads(attrs["input.value"]) == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_weather",
                    "type": "function",
                    "function": {"name": "lookup_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        }
    ]


def test_openinference_output_tool_calls_do_not_shed_input_roles_under_budget():
    message_groups: Final = tuple(
        (
            {"role": "user", "content": f"Question {index}"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{index}",
                        "type": "function",
                        "function": {"name": "lookup_weather", "arguments": '{"city": "Paris"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": f"call_{index}", "content": f"Result {index}"},
        )
        for index in range(13)
    )
    messages_in: Final = tuple(chain.from_iterable(message_groups)) + ({"role": "user", "content": "Final request"},)
    tools: Final = tuple(
        ToolDefinition(name=name, description="Tool", parameters_json='{"type":"object"}')
        for name in ("lookup_weather", "search", "get_location", "convert_units")
    )
    data: Final = _llm_call(
        messages_in=messages_in,
        tools=tools,
        choices_out=(
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_output",
                            "type": "function",
                            "function": {"name": "lookup_weather", "arguments": '{"city": "Paris"}'},
                        }
                    ],
                },
            },
        ),
    )
    attrs: Final = fit_indexed_messages(OpenInferenceMapper().map(data), 128)
    tool_call: Final = "llm.output_messages.0.message.tool_calls.0.tool_call."

    assert {
        f"llm.input_messages.{index}.message.role": attrs.get(f"llm.input_messages.{index}.message.role")
        for index in range(40)
    } == {f"llm.input_messages.{index}.message.role": message["role"] for index, message in enumerate(messages_in)}
    assert {key: value for key, value in attrs.items() if ".tool_calls." in key} == {
        tool_call + "id": "call_output",
        tool_call + "function.name": "lookup_weather",
        tool_call + "function.arguments": '{"city": "Paris"}',
    }


def test_openinference_budget_sheds_trailing_output_tool_calls_before_the_message():
    tool_calls: Final = tuple(
        {
            "id": f"call_{index}",
            "type": "function",
            "function": {
                "name": "lookup_weather",
                "arguments": f'{{"city": "C{index}"}}',
            },
        }
        for index in range(60)
    )
    data: Final = _llm_call(
        choices_out=(
            {
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": tool_calls},
            },
        )
    )
    mapped: Final = OpenInferenceMapper().map(data)
    attrs: Final = fit_indexed_messages(mapped, len(mapped) - 34)
    retained_tool_call_keys: Final = tuple(key for key in attrs if ".tool_calls." in key)
    retained_tool_call_indices: Final = frozenset(int(key.split(".")[5]) for key in retained_tool_call_keys)

    assert retained_tool_call_indices == frozenset(range(50))
    assert len(retained_tool_call_keys) == 150
    assert attrs["llm.output_messages.0.message.role"] == "assistant"
    assert not any(key.startswith("llm.input_messages.0.") for key in attrs)
    assert len(attrs) == len(mapped) - 34
    assert json.loads(attrs["output.value"]) == [{"role": "assistant", "content": None, "tool_calls": list(tool_calls)}]


def test_openinference_plain_output_messages_keep_the_existing_value_shape():
    attrs: Final = OpenInferenceMapper().map(_llm_call())
    assert all(".tool_calls." not in key for key in attrs)
    assert json.loads(attrs["output.value"]) == [{"role": "assistant", "content": "Sunny."}]


def test_openinference_metadata_contains_only_promoted_metadata():
    attrs: Final = OpenInferenceMapper().map(
        _llm_call(promoted_metadata={"trace_marker": "m", "user_api_key_alias": "k"})
    )
    assert json.loads(attrs["metadata"]) == {"trace_marker": "m", "user_api_key_alias": "k"}
    assert "metadata" not in OpenInferenceMapper().map(_llm_call())


def _long_prompt_messages(count: int) -> tuple[dict[str, str], ...]:
    return tuple({"role": "user" if i == 0 else "assistant", "content": f"turn {i}"} for i in range(count))


def _input_message_keys(attrs: Mapping[str, object]) -> frozenset[str]:
    return frozenset(key for key in attrs if key.startswith("llm.input_messages."))


def test_openinference_metadata_does_not_displace_indexed_messages_under_budget():
    """The ``metadata`` blob rides in reclaimed slots instead of evicting messages.

    ``metadata`` competes for the OTel 128-attribute span budget, and shedding
    happens before ``span.set_attribute``, so the SDK's dropped-attributes
    counter stays at zero — the eviction is invisible. The fit pins the
    metadata key behind every message group: a squeezed span keeps the message
    attributes it would keep without the metadata blob (at whole-group
    granularity, at most one group of headroom difference), and the metadata
    key survives alongside them.
    """
    messages: Final = _long_prompt_messages(62)

    def fitted(promoted: Mapping[str, str], budget: int | None = None):
        mapped: Final = OpenInferenceMapper().map(_llm_call(messages_in=messages, promoted_metadata=promoted))
        assert len(mapped) > 128, "fixture must squeeze the span attribute budget"
        return fit_indexed_messages(mapped, budget if budget is not None else len(mapped) - 5)

    without_metadata: Final = fitted({})
    with_metadata: Final = fitted({"user_api_key_alias": "edge-key"})
    assert "metadata" not in without_metadata
    assert json.loads(with_metadata["metadata"]) == {"user_api_key_alias": "edge-key"}
    assert _input_message_keys(with_metadata) == _input_message_keys(without_metadata)

    # Against the absolute span limit the displacement is bounded by the
    # whole-group shedding granularity: at most one message group.
    without_at_limit: Final = fitted({}, 128)
    with_at_limit: Final = fitted({"user_api_key_alias": "edge-key"}, 128)
    assert len(_input_message_keys(with_at_limit)) >= len(_input_message_keys(without_at_limit)) - 2
    assert "metadata" in with_at_limit


def test_openinference_metadata_sheds_only_after_every_indexed_message():
    """Metadata sheds last: only once every indexed message attribute is gone."""
    mapped: Final = OpenInferenceMapper().map(
        _llm_call(messages_in=_long_prompt_messages(6), promoted_metadata={"user_api_key_alias": "edge-key"})
    )
    message_keys: Final = frozenset(key for key in mapped if ".message." in key)
    # Budget too small for the message family alone: everything indexed goes,
    # and the metadata blob absorbs the residual shortfall with it.
    starved: Final = fit_indexed_messages(mapped, len(mapped) - len(message_keys) - 1)
    assert not any(key in starved for key in message_keys)
    assert "metadata" not in starved
    # One slot more and metadata survives alongside zero indexed messages.
    last_standing: Final = fit_indexed_messages(mapped, len(mapped) - len(message_keys))
    assert not any(key in last_standing for key in message_keys)
    assert "metadata" in last_standing


def test_openinference_raw_tool_arguments_fall_back_to_repr_instead_of_raising():
    """Malformed Python tool arguments must not lose the span.

    A plain ``Function()`` constructor JSON-serializes arguments, but provider
    adapters and ``model_construct`` responses hand over raw Python objects —
    tuple-keyed dicts and cycles that ``json.dumps`` raises on. The mapper
    serializes them with a ``repr`` fallback instead of letting the exception
    escape before the span is exported.
    """
    # rebind-ok: a self-referencing dict cannot be built in one shot — the cycle
    # only exists once the finished dict is inserted into itself.
    circular: dict[str, object] = {}
    circular["self"] = circular
    for label, raw_arguments in (("tuple-key", {(1, 2): "v"}), ("circular", circular)):
        data: Final = _llm_call(
            choices_out=(
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "tc1", "type": "function", "function": {"name": "f", "arguments": raw_arguments}}
                        ],
                    },
                },
            )
        )
        attrs: Final = OpenInferenceMapper().map(data)
        assert attrs["llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments"] == repr(
            raw_arguments
        ), label
        assert attrs["llm.output_messages.0.message.role"] == "assistant"


def test_openinference_payload_tool_arguments_with_raw_objects_map_without_raising():
    """The standard-logging payload path (provider adapter responses) survives raw argument objects too."""
    payload: Final = {
        "call_type": "acompletion",
        "custom_llm_provider": "openai",
        "model": "gpt-4o",
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
        "stream": False,
        "model_parameters": {},
        "response": {
            "id": "resp_bad",
            "model": "gpt-4o-2024",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "hi",
                        "tool_calls": [
                            {"id": "tc1", "type": "function", "function": {"name": "f", "arguments": {(1, 2): "v"}}}
                        ],
                    },
                }
            ],
        },
        "metadata": {"user_api_key_alias": "edge-key"},
        "status": "success",
        "litellm_call_id": "call_raw_args",
        "hidden_params": {},
    }
    data: Final = LLMCallSpanData.from_standard_logging_payload(
        payload, capture_content=True, metadata_keys=("user_api_key_alias",)
    )
    attrs: Final = OpenInferenceMapper().map(data)
    arguments: Final = attrs["llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments"]
    assert arguments == repr({(1, 2): "v"})
    assert json.loads(attrs["metadata"]) == {"user_api_key_alias": "edge-key"}


def test_openinference_attribute_fit_keeps_pinned_messages_on_long_prompts():
    messages: Final = _long_prompt_messages(4000)
    mapped: Final = OpenInferenceMapper().map(
        _llm_call(messages_in=messages, promoted_metadata={"user_api_key_alias": "k"})
    )
    fitted: Final = fit_indexed_messages(mapped, 128)

    assert len(fitted) <= 128
    assert fitted["llm.input_messages.0.message.role"] == "user"
    assert fitted["llm.input_messages.3999.message.role"] == "assistant"


# --------------------------------------------------------------------------- #
#  Langfuse
# --------------------------------------------------------------------------- #


def test_langfuse_mapper_observation_attrs():
    attrs = LangfuseMapper().map(_llm_call())
    assert attrs["langfuse.observation.type"] == "generation"
    assert attrs["langfuse.observation.model.name"] == "gpt-4o"
    assert attrs["langfuse.observation.metadata.provider"] == "openai"
    usage = json.loads(attrs["langfuse.observation.usage_details"])
    assert usage["input"] == 12 and usage["output"] == 8
    params = json.loads(attrs["langfuse.observation.model.parameters"])
    assert params["temperature"] == 0.5
    cost = json.loads(attrs["langfuse.observation.cost_details"])
    assert cost["total"] == 0.001
    assert attrs["langfuse.trace.metadata.team_id"] == "t1"


def test_langfuse_mapper_keeps_non_ascii_text_readable_and_leaves_the_genai_attributes_escaped():
    data: Final = _llm_call(
        messages_in=({"role": "user", "content": "Какая погода в Токио?"},),
        choices_out=({"finish_reason": "stop", "message": {"role": "assistant", "content": "half \ud83d 東京"}},),
    )

    attrs: Final = LangfuseMapper().map(data)

    assert attrs["langfuse.observation.input"] == '[{"role": "user", "content": "Какая погода в Токио?"}]'
    assert attrs["langfuse.observation.output"] == '[{"role": "assistant", "content": "half \\ud83d 東京"}]'
    assert str(attrs["langfuse.observation.output"]).encode("utf-8")
    assert GenAIMapper().map(data)["gen_ai.input.messages"] == json.dumps(
        [{"role": "user", "content": "Какая погода в Токио?"}]
    )


def _langfuse_usage_details(usage_object: Mapping[str, object]) -> dict[str, object]:
    payload: Final = {
        "call_type": "acompletion",
        "custom_llm_provider": "openai",
        "model": "gpt-4o",
        "prompt_tokens": usage_object["prompt_tokens"],
        "completion_tokens": usage_object["completion_tokens"],
        "total_tokens": usage_object["total_tokens"],
        "metadata": {"usage_object": usage_object},
    }
    attrs: Final = LangfuseMapper().map(LLMCallSpanData.from_standard_logging_payload(payload))
    return json.loads(attrs["langfuse.observation.usage_details"])


def test_langfuse_usage_details_split_openai_cached_and_reasoning_tokens():
    usage: Final = _langfuse_usage_details(
        {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "prompt_tokens_details": {"cached_tokens": 60},
            "completion_tokens_details": {"reasoning_tokens": 30},
        }
    )
    assert usage == {
        "input": 40,
        "input_cached_tokens": 60,
        "output": 20,
        "output_reasoning_tokens": 30,
        "total": 150,
    }


def test_langfuse_usage_details_split_anthropic_cache_read_and_creation_tokens():
    usage: Final = _langfuse_usage_details(
        {
            "prompt_tokens": 1000,
            "completion_tokens": 40,
            "total_tokens": 1040,
            "cache_read_input_tokens": 800,
            "cache_creation_input_tokens": 150,
            "prompt_tokens_details": {"cached_tokens": 800, "cache_creation_tokens": 150},
        }
    )
    assert usage == {
        "input": 50,
        "input_cached_tokens": 800,
        "input_cache_creation": 150,
        "output": 40,
        "total": 1040,
    }


def test_langfuse_usage_details_omit_zero_cache_and_reasoning_counts():
    usage: Final = _langfuse_usage_details(
        {
            "prompt_tokens": 12,
            "completion_tokens": 8,
            "total_tokens": 20,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0},
        }
    )
    assert usage == {"input": 12, "output": 8, "total": 20}


def _langfuse_payload() -> dict[str, object]:
    return {
        "call_type": "acompletion",
        "custom_llm_provider": "openai",
        "model": "gpt-4o",
        "completionStartTime": 1791547299.0,
    }


def test_langfuse_mapper_sends_the_completion_start_time_as_the_sdks_json_string():
    data: Final = LLMCallSpanData.from_standard_logging_payload(
        _langfuse_payload(), completion_start_seconds=1791547200.25
    )

    attrs: Final = LangfuseMapper().map(data)

    sent: Final = datetime.fromisoformat(json.loads(attrs["langfuse.observation.completion_start_time"]))
    assert sent == datetime(2026, 10, 9, 12, 0, 0, 250000, tzinfo=timezone.utc)


def test_langfuse_mapper_ignores_the_payloads_end_time_fallback_when_litellm_recorded_no_completion_start():
    attrs: Final = LangfuseMapper().map(LLMCallSpanData.from_standard_logging_payload(_langfuse_payload()))

    assert "langfuse.observation.completion_start_time" not in attrs


def test_langfuse_mapper_names_the_trace_from_the_caller():
    named = LangfuseMapper().map(_llm_call(trace=TraceControls(name="nightly-eval")))
    assert named["langfuse.trace.name"] == "nightly-eval"
    assert "langfuse.trace.name" not in LangfuseMapper().map(_llm_call(trace=TraceControls()))


def test_langfuse_mapper_carries_the_caller_user_session_and_tags():
    controls = TraceControls(user_id="u-42", session_id="s-7", tags=("prod", "eval", "nightly"))
    attrs = LangfuseMapper().map(_llm_call(trace=controls))

    assert attrs["user.id"] == "u-42"
    assert attrs["session.id"] == "s-7"
    assert attrs["langfuse.trace.tags"] == ("prod", "eval", "nightly")
    assert attrs["langfuse.trace.metadata.team_id"] == "t1"
    assert attrs["langfuse.trace.metadata.team_alias"] == "team one"


def test_langfuse_mapper_omits_unset_trace_controls():
    attrs = LangfuseMapper().map(_llm_call(trace=TraceControls(user_id="", session_id=None, tags=())))

    assert {"user.id", "session.id", "langfuse.trace.tags", "langfuse.trace.name"}.isdisjoint(attrs)


def test_langfuse_trace_attributes_match_between_root_and_generation():
    controls = TraceControls(name="n", user_id="u", session_id="s", tags=("t",))
    generation = LangfuseMapper().map(_llm_call(trace=controls))

    root = LangfuseMapper.trace_attributes(controls)
    assert root == {"langfuse.trace.name": "n", "user.id": "u", "session.id": "s", "langfuse.trace.tags": ("t",)}
    assert all(generation[key] == value for key, value in root.items())


def test_langfuse_mapper_sends_release_and_version_on_root_and_generation():
    controls: Final = TraceControls(release="commit-abc", version="v2")

    root: Final = LangfuseMapper.trace_attributes(controls)
    generation: Final = LangfuseMapper().map(_llm_call(trace=controls))

    assert root == {"langfuse.release": "commit-abc", "langfuse.version": "v2"}
    assert all(generation[key] == value for key, value in root.items())
    assert root.keys() <= LangfuseMapper.LLM_CALL_ATTRIBUTES
    assert root.keys().isdisjoint(LangfuseMapper().map(_llm_call(trace=TraceControls(release="", version=None))))


@pytest.mark.parametrize(
    ("controls", "masked"),
    [
        (TraceControls(mask_input=True), (True, False)),
        (TraceControls(mask_output=True), (False, True)),
        (TraceControls(mask_input=True, mask_output=True), (True, True)),
    ],
)
def test_langfuse_mapper_masks_the_generation_content_the_caller_asked_to_mask(
    controls: TraceControls, masked: tuple[bool, bool]
) -> None:
    keys: Final = ("langfuse.observation.input", "langfuse.observation.output")
    plain: Final = LangfuseMapper().map(_llm_call())
    attrs: Final = LangfuseMapper().map(_llm_call(trace=controls))
    assert tuple(attrs[key] for key in keys) == tuple(
        REDACTED_BY_LITELLM if mask else plain[key] for key, mask in zip(keys, masked)
    )
    assert "Sunny." in str(plain["langfuse.observation.output"])


def test_langfuse_mapper_masks_nothing_when_the_call_carries_no_content():
    controls: Final = TraceControls(mask_input=True, mask_output=True)
    attrs: Final = LangfuseMapper().map(_llm_call(messages_in=(), choices_out=(), trace=controls))
    assert "langfuse.observation.input" not in attrs
    assert "langfuse.observation.output" not in attrs


def test_langfuse_mapper_skips_when_no_messages():
    data = _llm_call(messages_in=(), choices_out=())
    attrs = LangfuseMapper().map(data)
    assert "langfuse.observation.input" not in attrs
    assert "langfuse.observation.output" not in attrs


def test_langfuse_mapper_renders_an_embedding_call_with_a_vector_summary_as_output():
    data = _llm_call(
        operation=GenAIOperation.EMBEDDINGS,
        request_model="text-embedding-3-small",
        messages_in=({"role": "user", "content": "hello"},),
        choices_out=(),
        finish_reasons=(),
        embedding_output=EmbeddingOutput(count=2, dimensions=1536),
    )
    attrs = LangfuseMapper().map(data)

    assert attrs["langfuse.observation.type"] == "generation"
    assert json.loads(attrs["langfuse.observation.output"]) == {"count": 2, "dimensions": 1536}
    assert json.loads(attrs["langfuse.observation.input"]) == [{"role": "user", "content": "hello"}]


def test_langfuse_mapper_keeps_chat_output_when_no_embedding_summary():
    attrs = LangfuseMapper().map(_llm_call(embedding_output=None))

    assert json.loads(attrs["langfuse.observation.output"]) == [{"role": "assistant", "content": "Sunny."}]


LITELLM_USER_MESSAGE: Final = Message(role="user", content="weather in sf?")
NOT_JSON_ENCODABLE: Final = object()


@pytest.mark.parametrize(
    ("message", "expected_prompt"),
    [
        ({"role": "user", "content": "weather in sf?"}, {"role": "user", "content": "weather in sf?"}),
        (
            {"role": "user", "content": "weather in sf?", 1: "one"},
            {"role": "user", "content": "weather in sf?", "1": "one"},
        ),
        (LITELLM_USER_MESSAGE, LITELLM_USER_MESSAGE.model_dump(mode="json")),
        (
            Message(role="user", content="weather in sf?", trace_handle=NOT_JSON_ENCODABLE),
            {**LITELLM_USER_MESSAGE.model_dump(mode="json"), "trace_handle": str(NOT_JSON_ENCODABLE)},
        ),
    ],
    ids=[
        "dict_message",
        "dict_message_with_int_key",
        "litellm_message_object",
        "litellm_message_with_value_json_cannot_encode",
    ],
)
def test_vendor_mappers_keep_the_prompt_of_litellm_message_objects(
    message: Mapping[str, object] | Message, expected_prompt: Mapping[str, object]
) -> None:
    payload: Final = {
        "call_type": "acompletion",
        "custom_llm_provider": "openai",
        "model": "gpt-5.4-nano",
        "messages": [message],
        "response": {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Sunny."}}]},
    }
    data: Final = LLMCallSpanData.from_standard_logging_payload(payload, capture_content=True)

    assert {
        "genai": json.loads(str(GenAIMapper().map(data)["gen_ai.input.messages"])),
        "langfuse": json.loads(str(LangfuseMapper().map(data)["langfuse.observation.input"])),
        "langtrace": json.loads(str(LangtraceMapper().map(data)["llm.prompts"])),
        "openinference": json.loads(str(OpenInferenceMapper().map(data)["input.value"])),
    } == {
        "genai": [expected_prompt],
        "langfuse": [expected_prompt],
        "langtrace": [expected_prompt],
        "openinference": [{"role": "user", "content": "weather in sf?"}],
    }


def test_vendor_mappers_keep_the_span_when_a_litellm_message_cannot_be_dumped() -> None:
    payload: Final = {
        "call_type": "acompletion",
        "custom_llm_provider": "openai",
        "model": "gpt-5.4-nano",
        "messages": [
            {"role": "system", "content": "be brief"},
            Message(role="user", content="weather in sf?", audio_bytes=b"\xff\xfe"),
        ],
        "response": {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Sunny."}}]},
    }
    attrs: Final = LangfuseMapper().map(LLMCallSpanData.from_standard_logging_payload(payload, capture_content=True))

    assert {
        "input": json.loads(str(attrs["langfuse.observation.input"])),
        "output": json.loads(str(attrs["langfuse.observation.output"])),
    } == {
        "input": [{"role": "system", "content": "be brief"}],
        "output": [{"role": "assistant", "content": "Sunny."}],
    }


def test_langfuse_mapper_renders_a_responses_api_call_from_the_standard_logging_payload():
    payload = {
        "call_type": "aresponses",
        "custom_llm_provider": "openai",
        "model": "gpt-5.4-nano",
        "messages": [{"role": "user", "content": "weather in sf?"}],
        "response": {
            "id": "resp_1",
            "status": "completed",
            "output": [
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Checking."}]},
                {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city": "sf"}'},
            ],
        },
    }
    data = LLMCallSpanData.from_standard_logging_payload(payload, capture_content=True)
    attrs = LangfuseMapper().map(data)

    assert json.loads(attrs["langfuse.observation.output"]) == [
        {
            "role": "assistant",
            "content": "Checking.",
            "refusal": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "sf"}'}}
            ],
        }
    ]
    assert attrs["langfuse.observation.type"] == "generation"


def test_langfuse_mapper_renders_an_ocr_call_with_the_page_markdown_as_output():
    payload = {
        "call_type": "aocr",
        "custom_llm_provider": "mistral",
        "model": "mistral-ocr-latest",
        "messages": None,
        "response": {
            "object": "ocr",
            "model": "mistral-ocr-latest",
            "pages": [{"index": 0, "markdown": "# Invoice"}, {"index": 1, "markdown": "Total: 42"}],
            "usage_info": {"pages_processed": 2},
        },
    }
    data = LLMCallSpanData.from_standard_logging_payload(payload, capture_content=True)
    attrs = LangfuseMapper().map(data)

    assert json.loads(attrs["langfuse.observation.output"]) == [
        {"role": "assistant", "content": "# Invoice\n\nTotal: 42", "refusal": None, "tool_calls": None}
    ]
    assert attrs["langfuse.observation.type"] == "generation"


@pytest.mark.parametrize(
    ("call_type", "response", "expected_content"),
    [
        ("atext_completion", {"choices": [{"text": "Paris.", "finish_reason": "stop"}]}, "Paris."),
        ("atranscription", {"text": "What is the weather like?"}, "What is the weather like?"),
        ("amoderation", {"results": [{"flagged": True, "categories": {"violence": True}}]}, "flagged: violence"),
        ("aimage_generation", {"data": [{"b64_json": "QUJDRA=="}]}, "b64_json image (4 bytes)"),
        ("aspeech", {"object": "binary", "content_type": "audio/mpeg", "num_bytes": 9}, "audio/mpeg (9 bytes)"),
    ],
)
def test_langfuse_mapper_renders_every_non_chat_route_output_as_an_assistant_message(
    call_type: str, response: Mapping[str, object], expected_content: str
) -> None:
    payload: Final[dict[str, object]] = {
        "call_type": call_type,
        "custom_llm_provider": "openai",
        "model": "m",
        "messages": None,
        "response": response,
    }
    attrs: Final = LangfuseMapper().map(LLMCallSpanData.from_standard_logging_payload(payload, capture_content=True))

    assert json.loads(attrs["langfuse.observation.output"]) == [
        {"role": "assistant", "content": expected_content, "refusal": None, "tool_calls": None}
    ]
    assert attrs["langfuse.observation.type"] == "generation"


# --------------------------------------------------------------------------- #
#  Weave
# --------------------------------------------------------------------------- #


def test_weave_mapper_display_and_output():
    attrs = WeaveMapper().map(_llm_call())
    assert attrs["weave.display_name"] == "chat gpt-4o"
    assert attrs["weave.call_id"] == "c1"
    decoded = json.loads(attrs["weave.output"])
    assert decoded[0]["message"]["content"] == "Sunny."


# --------------------------------------------------------------------------- #
#  Langtrace
# --------------------------------------------------------------------------- #


def test_langtrace_mapper_attrs():
    attrs = LangtraceMapper().map(_llm_call())
    assert attrs["gen_ai.operation.name"] == "chat"
    assert attrs["langtrace.service.name"] == "openai"
    assert attrs["llm.model"] == "gpt-4o"
    assert attrs["gen_ai.response.model"] == "gpt-4o-2024"
    assert attrs["gen_ai.system_fingerprint"] == "fp_abc"
    assert attrs["llm.temperature"] == 0.5
    assert attrs["llm.token.counts.total"] == 20


# --------------------------------------------------------------------------- #
#  Composition (the V2 punchline)
# --------------------------------------------------------------------------- #


def test_resolve_mappers_composition_layers_vocabularies():
    """One span, three vocabularies — Arize + Langfuse + canonical together."""
    chain = resolve_mappers(["genai", "openinference", "langfuse"])
    data = _llm_call()
    union: dict = {}
    for mapper in chain:
        union.update(mapper.map(data))
    # Canonical
    assert union["gen_ai.operation.name"] == "chat"
    # OpenInference
    assert union["llm.model_name"] == "gpt-4o"
    assert union["openinference.span.kind"] == "LLM"
    # Langfuse
    assert union["langfuse.observation.type"] == "generation"


def test_resolve_mappers_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown mapper name 'nope'"):
        resolve_mappers(["genai", "nope"])


def _langfuse_attrs(
    metadata: Mapping[str, object], metadata_keys: tuple[str, ...] = DEFAULT_BAGGAGE_METADATA_KEYS
) -> Mapping[str, object]:
    payload: Final[dict[str, object]] = {
        "call_type": "acompletion",
        "custom_llm_provider": "openai",
        "model": "gpt-4o",
        "metadata": metadata,
        "response": {},
    }
    return LangfuseMapper().map(LLMCallSpanData.from_standard_logging_payload(payload, metadata_keys=metadata_keys))


def test_langfuse_mapper_emits_request_metadata_and_identity():
    attrs: Final = _langfuse_attrs(
        {
            "user_api_key_alias": "prod-key",
            "user_api_key_user_id": "user-1",
            "user_api_key_end_user_id": "end-1",
            "user_api_key_team_id": "team-9",
            "user_api_key_team_alias": "team nine",
            "user_api_key_org_id": "org-3",
            "user_api_key_max_budget": None,
            "requester_ip_address": "10.0.0.1",
            "spend_logs_metadata": {"ticket": "LIT-8283"},
            "requester_metadata": {"headers": {"x-tenant": "acme"}},
        }
    )

    assert json.loads(attrs["langfuse.observation.metadata"]) == {
        "user_api_key_team_id": "team-9",
        "user_api_key_team_alias": "team nine",
        "user_api_key_user_id": "user-1",
        "user_api_key_alias": "prod-key",
        "user_api_key_end_user_id": "end-1",
        "user_api_key_org_id": "org-3",
    }
    assert attrs["langfuse.trace.metadata.user_api_key_alias"] == "prod-key"
    assert attrs["langfuse.trace.metadata.user_api_key_user_id"] == "user-1"
    assert attrs["langfuse.trace.metadata.user_api_key_end_user_id"] == "end-1"
    assert attrs["langfuse.trace.metadata.user_api_key_team_id"] == "team-9"
    assert attrs["langfuse.trace.metadata.user_api_key_team_alias"] == "team nine"
    assert attrs["langfuse.trace.metadata.user_api_key_org_id"] == "org-3"
    assert attrs["langfuse.trace.metadata.team_id"] == "team-9"
    assert attrs["langfuse.trace.metadata.team_alias"] == "team nine"
    assert attrs["langfuse.observation.metadata.provider"] == "openai"


def test_langfuse_mapper_exports_only_the_promoted_metadata_and_the_team():
    attrs: Final = _langfuse_attrs(
        {
            "user_api_key_alias": "prod-key",
            "user_api_key_team_id": "team-9",
            "requester_ip_address": "10.0.0.1",
            "user_api_key_user_email": "caller-email-secret",
            "user_api_key_auth_metadata": {"note": "auth-metadata-secret"},
            "user_agent": "user-agent-secret",
            "headers": {"x-tenant-secret": "header-secret"},
            "requester_custom_headers": {"x-tenant-secret": "custom-header-secret"},
            "requester_metadata": {"note": "requester-metadata-secret"},
            "spend_logs_metadata": {"note": "spend-logs-secret"},
            "prompt_management_metadata": {"prompt_variables": {"input": "prompt-variables-secret"}},
            "mcp_tool_call_metadata": {"arguments": {"location": "mcp-arguments-secret"}},
            "vector_store_request_metadata": [{"query": "vector-query-secret"}],
            "routing_decision": {"matched_keyword": "routing-prompt-secret"},
        }
    )

    assert "secret" not in json.dumps(attrs)
    assert json.loads(attrs["langfuse.observation.metadata"]) == {
        "user_api_key_team_id": "team-9",
        "user_api_key_alias": "prod-key",
    }


@pytest.mark.parametrize(
    ("metadata_keys", "expected"),
    [
        ((), {"user_api_key_team_id": "team-9"}),
        (("user_api_key_user_id",), {"user_api_key_team_id": "team-9", "user_api_key_user_id": "user-1"}),
        (("requester_metadata.trace_id", "requester_ip_address"), {"user_api_key_team_id": "team-9"}),
    ],
)
def test_langfuse_mapper_follows_the_operator_metadata_allowlist(
    metadata_keys: tuple[str, ...], expected: Mapping[str, str]
) -> None:
    attrs: Final = _langfuse_attrs(
        {
            "user_api_key_alias": "prod-key",
            "user_api_key_user_id": "user-1",
            "user_api_key_team_id": "team-9",
            "requester_ip_address": "10.0.0.1",
            "requester_metadata": {"trace_id": "trace-7", "note": "requester-metadata-secret"},
        },
        metadata_keys=metadata_keys,
    )

    assert json.loads(attrs["langfuse.observation.metadata"]) == expected
    assert {key for key in attrs if key.startswith("langfuse.trace.metadata.user_api_key_")} == {
        f"langfuse.trace.metadata.{key}" for key in expected if key.startswith("user_api_key_")
    }


def test_langfuse_mapper_skips_empty_identity_values():
    attrs: Final = _langfuse_attrs(
        {
            "user_api_key_alias": None,
            "user_api_key_user_id": "",
            "user_api_key_end_user_id": "end-1",
        }
    )

    assert "langfuse.trace.metadata.user_api_key_alias" not in attrs
    assert "langfuse.trace.metadata.user_api_key_user_id" not in attrs
    assert attrs["langfuse.trace.metadata.user_api_key_end_user_id"] == "end-1"


def test_langfuse_mapper_redacts_user_api_key_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm

    monkeypatch.setattr(litellm, "redact_user_api_key_info", True)
    attrs: Final = _langfuse_attrs(
        {
            "user_api_key_alias": "prod-key",
            "user_api_key_team_id": "team-9",
            "user_api_key_team_alias": "team nine",
            "requester_ip_address": "10.0.0.1",
        }
    )

    assert "langfuse.observation.metadata" not in attrs
    assert not [key for key in attrs if key.startswith("langfuse.trace.metadata.user_api_key_")]
    assert "langfuse.trace.metadata.team_id" not in attrs
    assert "langfuse.trace.metadata.team_alias" not in attrs


def test_langfuse_mapper_omits_observation_metadata_without_payload_metadata():
    attrs: Final = _langfuse_attrs({})

    assert "langfuse.observation.metadata" not in attrs


@pytest.mark.parametrize(
    "unexpected_shape",
    [
        {"prompt_management_metadata": {1: "one", "prompt_id": "prompt-1"}},
        {"mcp_tool_call_metadata": {1: "one", "name": "lookup_weather"}},
        {"vector_store_request_metadata": [{1: "one", "vector_store_id": "vs-1"}]},
        {"requester_metadata": 1},
        {"requester_metadata": True},
        {"requester_metadata": 1.5},
    ],
)
def test_span_data_builds_from_request_metadata_of_unexpected_shape(unexpected_shape: dict[str, object]) -> None:
    attrs: Final = _langfuse_attrs({**unexpected_shape, "user_api_key_alias": "prod-key"})

    assert json.loads(attrs["langfuse.observation.metadata"]) == {"user_api_key_alias": "prod-key"}


def test_langfuse_mapper_leaves_the_trace_name_off_an_unnamed_generation() -> None:
    attrs: Final = LangfuseMapper().map(_llm_call(call_type="acompletion", trace=TraceControls()))

    assert "langfuse.trace.name" not in attrs


def test_langfuse_mapper_carries_the_caller_trace_name_on_the_generation() -> None:
    attrs: Final = LangfuseMapper().map(_llm_call(call_type="acompletion", trace=TraceControls(name="caller-trace")))

    assert attrs["langfuse.trace.name"] == "caller-trace"


@pytest.mark.parametrize(
    ("trace", "call_type", "expected"),
    [
        (TraceControls(), "aresponses", {"langfuse.trace.name": "litellm-aresponses"}),
        (TraceControls(name="caller-trace"), "aresponses", {"langfuse.trace.name": "caller-trace"}),
        (TraceControls(), None, {}),
    ],
)
def test_langfuse_root_trace_attributes_derive_the_name_only_when_the_caller_gave_none(
    trace: TraceControls, call_type: str | None, expected: Mapping[str, object]
) -> None:
    assert LangfuseMapper.trace_attributes(trace, call_type) == expected


def test_mixpanel_mapper_stamps_user_id_and_omits_when_absent() -> None:
    from litellm.integrations.otel.model.payloads import MCPToolCallSpanData

    with_named_user: Final = _llm_call(identity=RequestIdentity(call_id="c1", user_id="user_123"))
    assert MixpanelMapper().map(with_named_user) == {"user.id": "user_123"}

    with_trace_user: Final = _llm_call(trace=TraceControls(user_id="trace_user_456"))
    assert MixpanelMapper().map(with_trace_user) == {"user.id": "trace_user_456"}

    mcp_span: Final = MCPToolCallSpanData(
        operation=GenAIOperation.EXECUTE_TOOL,
        method="tools/call",
        tool_name="search",
        server_name="srv",
        server_address=None,
        server_port=None,
        session_id=None,
        arguments_json=None,
        result_json=None,
        error=None,
        response_cost=None,
        identity=RequestIdentity(call_id="c2", user_id="mcp_user"),
    )
    assert MixpanelMapper().map(mcp_span) == {}
    assert MixpanelMapper().map(_llm_call()) == {}

    from litellm.integrations.otel.model.metadata import LLMCallEvent

    sdk_event: Final = LLMCallEvent.from_dict(
        {
            "litellm_params": {"metadata": {"user.id": "sdk_user_789", "ignored_key": "x"}},
            "standard_logging_object": {"id": "c3", "model": "gpt-4o", "metadata": {}},
        }
    )
    assert sdk_event.caller_user_id == "sdk_user_789"
    assert LLMCallEvent.from_dict({}).caller_user_id is None
