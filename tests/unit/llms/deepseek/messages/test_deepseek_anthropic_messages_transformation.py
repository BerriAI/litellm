from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final

import pytest
from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import ENCRYPTED_REASONING_SIGNATURE_PREFIX
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.anthropic.messages.native.transformation import (
    AnthropicMessagesConfig,
)
from litellm.llms.deepseek.messages.transformation import (
    DeepSeekAnthropicMessagesConfig,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.utils import (
    ModelInfoLookupMiss,
    ProviderConfigManager,
    is_known_non_reasoning_model,
    lookup_catalog_model_info,
)

_FIELDS: Final = TypeAdapter(dict[str, object])


def test_deepseek_provider_uses_anthropic_messages_config():
    config = ProviderConfigManager.get_provider_anthropic_messages_config(
        model="deepseek-v4-pro",
        provider=litellm.LlmProviders.DEEPSEEK,
    )

    assert isinstance(config, DeepSeekAnthropicMessagesConfig)
    assert config.custom_llm_provider == "deepseek"


def test_deepseek_anthropic_messages_config_defaults():
    config = DeepSeekAnthropicMessagesConfig()

    assert config.custom_llm_provider == "deepseek"
    assert config.get_api_base() == "https://api.deepseek.com/anthropic"


def test_anthropic_provider_keeps_default_config_for_deepseek_named_model():
    config = ProviderConfigManager.get_provider_anthropic_messages_config(
        model="deepseek-v4-pro",
        provider=litellm.LlmProviders.ANTHROPIC,
    )

    assert isinstance(config, AnthropicMessagesConfig)
    assert not isinstance(config, DeepSeekAnthropicMessagesConfig)


def test_deepseek_anthropic_messages_url_defaults_to_anthropic_endpoint():
    config = DeepSeekAnthropicMessagesConfig()

    assert (
        config.get_complete_url(
            api_base=None,
            api_key=None,
            model="deepseek-v4-pro",
            optional_params={},
            litellm_params={},
        )
        == "https://api.deepseek.com/anthropic/v1/messages"
    )
    assert (
        config.get_complete_url(
            api_base="https://api.deepseek.com/anthropic/v1",
            api_key=None,
            model="deepseek-v4-pro",
            optional_params={},
            litellm_params={},
        )
        == "https://api.deepseek.com/anthropic/v1/messages"
    )
    assert (
        config.get_complete_url(
            api_base="https://api.deepseek.com/anthropic",
            api_key=None,
            model="deepseek-v4-pro",
            optional_params={},
            litellm_params={},
        )
        == "https://api.deepseek.com/anthropic/v1/messages"
    )
    assert (
        config.get_complete_url(
            api_base="https://api.deepseek.com",
            api_key=None,
            model="deepseek-v4-pro",
            optional_params={},
            litellm_params={},
        )
        == "https://api.deepseek.com/anthropic/v1/messages"
    )
    assert (
        config.get_complete_url(
            api_base="https://api.deepseek.com/v1",
            api_key=None,
            model="deepseek-v4-pro",
            optional_params={},
            litellm_params={},
        )
        == "https://api.deepseek.com/anthropic/v1/messages"
    )
    assert (
        config.get_complete_url(
            api_base="https://api.deepseek.com/v1/messages",
            api_key=None,
            model="deepseek-v4-pro",
            optional_params={},
            litellm_params={},
        )
        == "https://api.deepseek.com/anthropic/v1/messages"
    )


def test_deepseek_anthropic_messages_headers_use_deepseek_key():
    config = DeepSeekAnthropicMessagesConfig()

    headers, api_base = config.validate_anthropic_messages_environment(
        headers={},
        model="deepseek-v4-pro",
        messages=[],
        optional_params={},
        litellm_params={},
        api_key="sk-deepseek",
        api_base="https://example.test/anthropic",
    )

    assert api_base == "https://example.test/anthropic"
    assert headers["x-api-key"] == "sk-deepseek"
    assert headers["anthropic-version"] == "2023-06-01"
    assert headers["content-type"] == "application/json"


@pytest.mark.parametrize("model", ["deepseek-v4-pro", "deepseek-chat"])
def test_deepseek_anthropic_messages_preserves_thinking_and_sanitizes_custom_tools(model: str) -> None:
    config = DeepSeekAnthropicMessagesConfig()
    messages = [
        {
            "role": "user",
            "content": "Use the tool.",
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I should call the tool.",
                    "signature": "sig",
                },
                {
                    "type": "tool_use",
                    "id": "toolu_123",
                    "name": "get_weather",
                    "input": {"city": "Sao Paulo"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_123",
                    "content": "Sunny",
                }
            ],
        },
    ]

    request = config.transform_anthropic_messages_request(
        model=model,
        messages=messages,
        anthropic_messages_optional_request_params={
            "max_tokens": 100,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "tools": [
                {
                    "type": "custom",
                    "name": "get_weather",
                    "description": "Get weather",
                    "input_schema": {"type": "object"},
                },
                {
                    "type": "web_search_20260209",
                    "name": "web_search",
                    "max_uses": 1,
                },
            ],
        },
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert request["messages"] == messages
    assert request["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert request["tools"][0] == {
        "name": "get_weather",
        "description": "Get weather",
        "input_schema": {"type": "object"},
    }
    assert request["tools"][1]["type"] == "web_search_20260209"


def _deepseek_messages_request(
    optional_params: Mapping[str, object], drop_params: bool | None = None, model: str = "deepseek-v4-pro"
) -> Mapping[str, object]:
    return DeepSeekAnthropicMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=[{"role": "user", "content": "Hi"}],
        anthropic_messages_optional_request_params={"max_tokens": 32000, **optional_params},
        litellm_params=GenericLiteLLMParams(drop_params=drop_params),
        headers={},
    )


@pytest.mark.parametrize("effort", ["max", "low", "none", "ultra"])
def test_deepseek_anthropic_messages_forwards_effort_as_sent(effort: str) -> None:
    request: Final = _deepseek_messages_request({"output_config": {"effort": effort}})

    assert request["output_config"] == {"effort": effort}
    assert "thinking" not in request


def test_deepseek_anthropic_messages_forwards_adaptive_thinking_with_effort() -> None:
    request: Final = _deepseek_messages_request({"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}})

    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"] == {"effort": "max"}


def test_deepseek_anthropic_messages_keeps_temperature_with_effort_none() -> None:
    request: Final = _deepseek_messages_request({"output_config": {"effort": "none"}, "temperature": 0})

    assert request["output_config"] == {"effort": "none"}
    assert request["temperature"] == 0


@pytest.mark.parametrize("effort", ["max", "none"])
def test_deepseek_anthropic_messages_sends_reasoning_effort_as_output_config_effort(effort: str) -> None:
    request: Final = _deepseek_messages_request({"reasoning_effort": effort})

    assert request["output_config"] == {"effort": effort}
    assert "reasoning_effort" not in request
    assert "thinking" not in request


def test_deepseek_anthropic_messages_prefers_output_config_effort_over_reasoning_effort() -> None:
    request: Final = _deepseek_messages_request({"output_config": {"effort": "low"}, "reasoning_effort": "max"})

    assert request["output_config"] == {"effort": "low"}
    assert "reasoning_effort" not in request


@pytest.mark.parametrize(
    ("optional_params", "field"),
    [
        ({"output_config": {"effort": "turbo"}}, "output_config.effort"),
        ({"reasoning_effort": "turbo"}, "reasoning_effort"),
        ({"output_config": {"effort": "high"}, "reasoning_effort": "turbo"}, "reasoning_effort"),
    ],
)
def test_deepseek_anthropic_messages_rejects_unknown_effort_with_400(
    optional_params: Mapping[str, object], field: str
) -> None:
    with pytest.raises(AnthropicError) as error:
        _deepseek_messages_request(optional_params)

    assert error.value.status_code == 400
    assert f"Invalid {field}: 'turbo'" in error.value.message


@pytest.mark.parametrize(
    "optional_params",
    [{"output_config": {"effort": "turbo"}}, {"reasoning_effort": "turbo"}],
)
def test_deepseek_anthropic_messages_drops_unknown_effort_under_drop_params(
    optional_params: Mapping[str, object],
) -> None:
    request: Final = _deepseek_messages_request(optional_params, drop_params=True)

    assert "output_config" not in request
    assert "reasoning_effort" not in request


@pytest.mark.parametrize(("drop_params", "sent_fallbacks"), [(True, None), (False, "default")])
def test_deepseek_anthropic_messages_drops_server_side_fallbacks_its_headers_do_not_unlock_only_under_drop_params(
    drop_params: bool, sent_fallbacks: object
) -> None:
    request: Final = _deepseek_messages_request({"fallbacks": "default"}, drop_params=drop_params)

    assert request.get("fallbacks") == sent_fallbacks


def test_deepseek_anthropic_messages_keeps_other_output_config_fields_when_dropping_effort() -> None:
    output_format: Final = {"type": "json_schema", "schema": {"type": "object"}}
    request: Final = _deepseek_messages_request(
        {"output_config": {"effort": "turbo", "format": output_format}}, drop_params=True
    )

    assert request["output_config"] == {"format": output_format}


def test_deepseek_anthropic_messages_adds_reasoning_effort_beside_other_output_config_fields() -> None:
    output_format: Final = {"type": "json_schema", "schema": {"type": "object"}}
    request: Final = _deepseek_messages_request({"output_config": {"format": output_format}, "reasoning_effort": "max"})

    assert request["output_config"] == {"format": output_format, "effort": "max"}


def test_deepseek_anthropic_messages_falls_back_to_reasoning_effort_when_dropping_unknown_effort() -> None:
    request: Final = _deepseek_messages_request(
        {"output_config": {"effort": "turbo"}, "reasoning_effort": "low"}, drop_params=True
    )

    assert request["output_config"] == {"effort": "low"}


@pytest.mark.parametrize("thinking", [{"type": "enabled", "budget_tokens": 1024}, {"type": "adaptive"}])
def test_deepseek_anthropic_messages_reasoning_effort_none_clears_thinking(thinking: Mapping[str, object]) -> None:
    request: Final = _deepseek_messages_request({"thinking": thinking, "reasoning_effort": "none"})

    assert request["output_config"] == {"effort": "none"}
    assert "thinking" not in request


def test_deepseek_anthropic_messages_keeps_thinking_with_output_config_effort_none() -> None:
    thinking: Final = {"type": "enabled", "budget_tokens": 1024}
    request: Final = _deepseek_messages_request(
        {"thinking": thinking, "output_config": {"effort": "none"}, "reasoning_effort": "none"}
    )

    assert request["output_config"] == {"effort": "none"}
    assert request["thinking"] == thinking


def test_deepseek_anthropic_messages_drops_unknown_reasoning_effort_but_keeps_output_config_effort() -> None:
    request: Final = _deepseek_messages_request(
        {"output_config": {"effort": "high"}, "reasoning_effort": "turbo"}, drop_params=True
    )

    assert request["output_config"] == {"effort": "high"}
    assert "reasoning_effort" not in request


def test_deepseek_anthropic_messages_forwards_non_object_output_config_unchanged() -> None:
    request: Final = _deepseek_messages_request({"output_config": "high", "reasoning_effort": "max"})

    assert request["output_config"] == "high"
    assert "reasoning_effort" not in request


def test_deepseek_anthropic_messages_drops_adaptive_thinking_for_model_without_reasoning() -> None:
    model: Final = "deepseek-chat"
    assert not litellm.supports_reasoning(model=model, custom_llm_provider="deepseek")

    request: Final = _deepseek_messages_request(
        {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}, model=model
    )

    assert "thinking" not in request
    assert "output_config" not in request


def test_deepseek_anthropic_messages_maps_reasoning_effort_to_thinking_for_model_without_reasoning() -> None:
    model: Final = "deepseek-chat"
    assert not litellm.supports_reasoning(model=model, custom_llm_provider="deepseek")

    request: Final = _deepseek_messages_request({"reasoning_effort": "high"}, model=model)

    assert _FIELDS.validate_python(request["thinking"])["type"] == "enabled"
    assert "reasoning_effort" not in request
    assert "output_config" not in request


def test_deepseek_anthropic_messages_drops_unknown_effort_for_model_without_reasoning() -> None:
    model: Final = "deepseek-chat"
    assert not litellm.supports_reasoning(model=model, custom_llm_provider="deepseek")

    request: Final = _deepseek_messages_request({"output_config": {"effort": "turbo"}}, model=model)

    assert "output_config" not in request


def test_deepseek_anthropic_messages_drops_temperature_under_thinking_for_model_without_reasoning() -> None:
    model: Final = "deepseek-chat"
    assert not litellm.supports_reasoning(model=model, custom_llm_provider="deepseek")

    request: Final = _deepseek_messages_request(
        {"temperature": 0, "thinking": {"type": "enabled", "budget_tokens": 1024}}, model=model
    )

    assert "temperature" not in request


def test_deepseek_anthropic_messages_forwards_thinking_for_model_missing_from_cost_map() -> None:
    model: Final = "deepseek-v99-not-in-cost-map"
    assert isinstance(lookup_catalog_model_info(model, "deepseek"), ModelInfoLookupMiss)

    request: Final = _deepseek_messages_request(
        {"thinking": {"type": "adaptive"}, "output_config": {"effort": "none"}}, model=model
    )

    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"] == {"effort": "none"}


def _register_deepseek_deployment(model: str, model_info: Mapping[str, object]) -> None:
    litellm.Router(
        model_list=[
            {
                "model_name": "deepseek-unlisted",
                "litellm_params": {"model": f"deepseek/{model}", "api_key": "sk-test"},
                "model_info": dict(model_info),
            }
        ]
    )


def test_deepseek_anthropic_messages_forwards_thinking_for_unlisted_model_served_by_a_router_deployment() -> None:
    model: Final = "deepseek-v99-not-in-cost-map"
    _register_deepseek_deployment(model, {})

    request: Final = _deepseek_messages_request(
        {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}, "temperature": 0}, model=model
    )

    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"] == {"effort": "max"}
    assert request["temperature"] == 0


def test_deepseek_anthropic_messages_keeps_base_handling_for_deployment_declared_without_reasoning() -> None:
    model: Final = "deepseek-v99-not-in-cost-map"
    _register_deepseek_deployment(model, {"supports_reasoning": False})

    request: Final = _deepseek_messages_request(
        {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}, model=model
    )

    assert "thinking" not in request
    assert "output_config" not in request


_EMPTY_THINKING: Final = {"type": "thinking", "thinking": ""}
_QUESTION: Final = {"role": "user", "content": "What is the weather in Paris and Rome?"}
_FOLLOW_UP: Final = {"role": "user", "content": "And in Berlin?"}
_ANSWER: Final = {"role": "assistant", "content": "Paris and Rome are sunny."}
_SYSTEM_REMINDER: Final = {"role": "system", "content": "<total_tokens>1000 tokens left</total_tokens>"}


def _tool_use_turn(tool_id: str, *leading: Mapping[str, object]) -> Mapping[str, object]:
    return {
        "role": "assistant",
        "content": [*leading, {"type": "tool_use", "id": tool_id, "name": "get_weather", "input": {"city": "Paris"}}],
    }


def _tool_result_turn(tool_id: str, *trailing: Mapping[str, object]) -> Mapping[str, object]:
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": "sunny"}, *trailing]}


def _outbound_messages(
    messages: Sequence[Mapping[str, object]],
    params: Mapping[str, object] = MappingProxyType({}),
    model: str = "deepseek-v4-flash",
) -> object:
    return DeepSeekAnthropicMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=[dict(message) for message in messages],
        anthropic_messages_optional_request_params={"max_tokens": 1024, **params},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )["messages"]


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        pytest.param(
            [_QUESTION, _tool_use_turn("toolu_1"), _tool_result_turn("toolu_1")],
            [_QUESTION, _tool_use_turn("toolu_1", _EMPTY_THINKING), _tool_result_turn("toolu_1")],
            id="open_loop_tool_use_turn",
        ),
        pytest.param(
            [
                _QUESTION,
                _tool_use_turn("toolu_1"),
                _tool_result_turn("toolu_1"),
                _tool_use_turn("toolu_2"),
                _tool_result_turn("toolu_2"),
            ],
            [
                _QUESTION,
                _tool_use_turn("toolu_1", _EMPTY_THINKING),
                _tool_result_turn("toolu_1"),
                _tool_use_turn("toolu_2", _EMPTY_THINKING),
                _tool_result_turn("toolu_2"),
            ],
            id="every_turn_of_the_open_loop",
        ),
        pytest.param(
            [
                _QUESTION,
                _tool_use_turn("toolu_1"),
                _tool_result_turn("toolu_1"),
                _ANSWER,
                _FOLLOW_UP,
                _tool_use_turn("toolu_2"),
                _tool_result_turn("toolu_2"),
            ],
            [
                _QUESTION,
                _tool_use_turn("toolu_1"),
                _tool_result_turn("toolu_1"),
                _ANSWER,
                _FOLLOW_UP,
                _tool_use_turn("toolu_2", _EMPTY_THINKING),
                _tool_result_turn("toolu_2"),
            ],
            id="only_the_loop_after_the_last_user_text_turn",
        ),
        pytest.param(
            [_QUESTION, _tool_use_turn("toolu_1"), _tool_result_turn("toolu_1"), {"role": "assistant", "content": "It"}],
            [
                _QUESTION,
                _tool_use_turn("toolu_1", _EMPTY_THINKING),
                _tool_result_turn("toolu_1"),
                {"role": "assistant", "content": [_EMPTY_THINKING, {"type": "text", "text": "It"}]},
            ],
            id="string_prefill",
        ),
        pytest.param(
            [
                _QUESTION,
                _tool_use_turn("toolu_1"),
                _tool_result_turn("toolu_1"),
                {"role": "assistant", "content": [{"type": "text", "text": "It"}]},
            ],
            [
                _QUESTION,
                _tool_use_turn("toolu_1", _EMPTY_THINKING),
                _tool_result_turn("toolu_1"),
                {"role": "assistant", "content": [_EMPTY_THINKING, {"type": "text", "text": "It"}]},
            ],
            id="list_prefill",
        ),
        pytest.param(
            [_QUESTION, _tool_use_turn("toolu_1"), _tool_result_turn("toolu_1"), {"role": "assistant", "content": None}],
            [
                _QUESTION,
                _tool_use_turn("toolu_1", _EMPTY_THINKING),
                _tool_result_turn("toolu_1"),
                {"role": "assistant", "content": None},
            ],
            id="prefill_without_content_is_sent_as_given",
        ),
        pytest.param(
            [_QUESTION, _tool_use_turn("toolu_1"), _tool_result_turn("toolu_1", {"type": "text", "text": "Go on."})],
            [_QUESTION, _tool_use_turn("toolu_1"), _tool_result_turn("toolu_1", {"type": "text", "text": "Go on."})],
            id="tool_result_with_text_closes_the_loop",
        ),
        pytest.param(
            [_QUESTION, _ANSWER, _FOLLOW_UP],
            [_QUESTION, _ANSWER, _FOLLOW_UP],
            id="plain_conversation",
        ),
        pytest.param(
            [_QUESTION, {"role": "assistant", "content": '{"color": "'}],
            [_QUESTION, {"role": "assistant", "content": '{"color": "'}],
            id="prefill_without_a_tool_result",
        ),
        pytest.param(
            [_QUESTION, _tool_use_turn("toolu_1"), _tool_result_turn("toolu_1"), _SYSTEM_REMINDER],
            [_QUESTION, _tool_use_turn("toolu_1", _EMPTY_THINKING), _tool_result_turn("toolu_1"), _SYSTEM_REMINDER],
            id="system_turn_after_the_tool_result",
        ),
    ],
)
def test_deepseek_anthropic_messages_adds_empty_thinking_to_open_tool_loop_turns(
    messages: Sequence[Mapping[str, object]], expected: Sequence[Mapping[str, object]]
) -> None:
    assert _outbound_messages(messages) == expected


@pytest.mark.parametrize(
    "thinking_block",
    [
        pytest.param({"type": "thinking", "thinking": "Call the tool.", "signature": "sig"}, id="signed"),
        pytest.param({"type": "thinking", "thinking": "Call the tool."}, id="unsigned"),
    ],
)
def test_deepseek_anthropic_messages_keeps_existing_thinking_in_the_open_tool_loop(
    thinking_block: Mapping[str, object],
) -> None:
    messages: Final = [_QUESTION, _tool_use_turn("toolu_1", thinking_block), _tool_result_turn("toolu_1")]

    assert _outbound_messages(messages) == messages


@pytest.mark.parametrize(
    ("params", "expected_tool_use_turn"),
    [
        pytest.param({"thinking": {"type": "disabled"}}, _tool_use_turn("toolu_1"), id="disabled"),
        pytest.param(
            {"thinking": {"type": "enabled", "budget_tokens": 1024}},
            _tool_use_turn("toolu_1", _EMPTY_THINKING),
            id="enabled",
        ),
        pytest.param({"thinking": {"type": "adaptive"}}, _tool_use_turn("toolu_1", _EMPTY_THINKING), id="adaptive"),
        pytest.param({"output_config": {"effort": "none"}}, _tool_use_turn("toolu_1"), id="output_config_effort_none"),
        pytest.param({"reasoning_effort": "none"}, _tool_use_turn("toolu_1"), id="reasoning_effort_none"),
        pytest.param(
            {"thinking": {"type": "enabled", "budget_tokens": 1024}, "output_config": {"effort": "none"}},
            _tool_use_turn("toolu_1", _EMPTY_THINKING),
            id="enabled_with_effort_none",
        ),
        pytest.param(
            {"thinking": {"type": "adaptive"}, "output_config": {"effort": "none"}},
            _tool_use_turn("toolu_1", _EMPTY_THINKING),
            id="adaptive_with_effort_none",
        ),
        pytest.param(
            {"output_config": {"effort": "high"}}, _tool_use_turn("toolu_1", _EMPTY_THINKING), id="effort_high"
        ),
    ],
)
def test_deepseek_anthropic_messages_adds_empty_thinking_unless_thinking_is_off(
    params: Mapping[str, object], expected_tool_use_turn: Mapping[str, object]
) -> None:
    outbound: Final = _outbound_messages([_QUESTION, _tool_use_turn("toolu_1"), _tool_result_turn("toolu_1")], params)

    assert outbound == [_QUESTION, expected_tool_use_turn, _tool_result_turn("toolu_1")]


@pytest.mark.parametrize(
    ("params", "expected_tool_use_turn"),
    [
        pytest.param({}, _tool_use_turn("toolu_1"), id="thinking_unset"),
        pytest.param(
            {"thinking": {"type": "enabled", "budget_tokens": 1024}},
            _tool_use_turn("toolu_1", _EMPTY_THINKING),
            id="enabled",
        ),
        pytest.param(
            {"reasoning_effort": "high", "max_tokens": 32000},
            _tool_use_turn("toolu_1", _EMPTY_THINKING),
            id="reasoning_effort",
        ),
    ],
)
def test_deepseek_anthropic_messages_adds_empty_thinking_for_model_without_reasoning_only_when_it_thinks(
    params: Mapping[str, object], expected_tool_use_turn: Mapping[str, object]
) -> None:
    model: Final = "deepseek-chat"
    assert is_known_non_reasoning_model(model, "deepseek")

    outbound: Final = _outbound_messages(
        [_QUESTION, _tool_use_turn("toolu_1"), _tool_result_turn("toolu_1")], params, model=model
    )

    assert outbound == [_QUESTION, expected_tool_use_turn, _tool_result_turn("toolu_1")]


def test_deepseek_anthropic_messages_adds_empty_thinking_for_model_missing_from_cost_map() -> None:
    model: Final = "deepseek-v99-not-in-cost-map"
    assert isinstance(lookup_catalog_model_info(model, "deepseek"), ModelInfoLookupMiss)

    outbound: Final = _outbound_messages(
        [_QUESTION, _tool_use_turn("toolu_1"), _tool_result_turn("toolu_1")], model=model
    )

    assert outbound == [_QUESTION, _tool_use_turn("toolu_1", _EMPTY_THINKING), _tool_result_turn("toolu_1")]


def test_deepseek_anthropic_messages_replaces_stripped_foreign_reasoning_with_empty_thinking() -> None:
    foreign_reasoning: Final = {
        "type": "thinking",
        "thinking": "Call the tool.",
        "signature": f"{ENCRYPTED_REASONING_SIGNATURE_PREFIX}gAAAA",
    }

    outbound: Final = _outbound_messages(
        [_QUESTION, _tool_use_turn("toolu_1", foreign_reasoning), _tool_result_turn("toolu_1")]
    )

    assert outbound == [_QUESTION, _tool_use_turn("toolu_1", _EMPTY_THINKING), _tool_result_turn("toolu_1")]
