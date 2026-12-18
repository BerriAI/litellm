from collections.abc import Iterator, Mapping
from typing import Final

import pytest

import litellm
from litellm.cost.row_configs import read_row_configs, with_row_configs
from litellm.litellm_core_utils.model_cost_table import publish

MODEL: Final = "anthropic/row-configs-test-model"


def test_a_value_written_in_a_config_object_wins_over_the_flat_field() -> None:
    row: Final = {"supports_vision": False, "anthropic_chat_model_config": {"supports_vision": True}}

    assert with_row_configs(row)["supports_vision"] is True


def test_a_null_written_in_a_config_object_reads_unset_over_the_flat_field_the_default_and_the_rule() -> None:
    row: Final = {"supports_reasoning": True, "anthropic_chat_model_config": {"supports_reasoning": None}}

    assert with_row_configs(row, rule_filled={"supports_reasoning": True})["supports_reasoning"] is None


def test_a_null_written_for_a_key_the_row_has_no_flat_field_for_leaves_the_key_out() -> None:
    row: Final = {"anthropic_chat_model_config": {"supports_reasoning": None}}

    assert "supports_reasoning" not in with_row_configs(row, rule_filled={"supports_reasoning": True})


def test_a_key_the_object_leaves_out_reads_the_flat_field_before_the_default() -> None:
    row: Final = {"supports_pdf_input": False, "anthropic_chat_model_config": {}}

    assert with_row_configs(row)["supports_pdf_input"] is False


def test_a_key_neither_the_object_nor_the_row_writes_reads_the_default_before_the_rule() -> None:
    row: Final = {"anthropic_chat_model_config": {}}

    assert with_row_configs(row, rule_filled={"supports_none_reasoning_effort": True}) == {
        **row,
        "supports_adaptive_thinking": True,
        "supports_function_calling": True,
        "supports_none_reasoning_effort": False,
        "supports_parallel_function_calling": True,
        "supports_pdf_input": True,
        "supports_per_turn_effort": True,
        "supports_reasoning": True,
        "supports_system_messages": True,
        "supports_vision": True,
        "supports_xhigh_reasoning_effort": True,
        "thinking_on_by_default": True,
    }


def test_a_row_with_no_config_object_reads_its_flat_fields_and_the_rule_for_what_it_leaves_out() -> None:
    row: Final = {"supports_vision": False, "mode": "chat"}

    assert with_row_configs(row, rule_filled={"supports_vision": True, "supports_reasoning": True}) == {
        "supports_vision": False,
        "supports_reasoning": True,
        "mode": "chat",
    }


def test_a_flat_field_register_model_wrote_wins_over_the_config_object() -> None:
    row: Final = {"supports_vision": False, "anthropic_chat_model_config": {"supports_vision": True}}

    assert with_row_configs(row, registered=frozenset({"supports_vision"}))["supports_vision"] is False


def test_a_price_is_read_from_the_flat_field_and_never_from_the_config_object() -> None:
    row: Final = {
        "input_cost_per_token": 3e-6,
        "anthropic_chat_model_config": {"input_cost_per_token": 9e-6, "output_cost_per_token": 9e-6},
        "openai_provider_config": {"fedramp_uplift_multiplier": 1.5},
        "bedrock_provider_config": {"guardrail_cost_per_unit": {"content_filter": 1e-4}, "cost_per_second": 1e-3},
    }

    read: Final = with_row_configs(row)

    assert (
        read["input_cost_per_token"],
        "output_cost_per_token" in read,
        "fedramp_uplift_multiplier" in read,
        "guardrail_cost_per_unit" in read,
        "cost_per_second" in read,
    ) == (3e-6, False, False, False, False)


@pytest.mark.parametrize(
    ("row_key", "key", "value", "flat_name"),
    [
        pytest.param("bedrock_provider_config", "supports_tool_cache_point", True, "supports_bedrock_tool_cache_point"),
        pytest.param(
            "bedrock_provider_config", "output_config_effort_ceiling", "high", "bedrock_output_config_effort_ceiling"
        ),
        pytest.param("bedrock_provider_config", "supports_compaction", True, "supports_anthropic_compaction"),
        pytest.param(
            "bedrock_provider_config", "supports_native_structured_output", True, "supports_native_structured_output"
        ),
        pytest.param("anthropic_provider_config", "supports_compaction", True, "supports_anthropic_compaction"),
        pytest.param("gemini_realtime_model_config", "native_audio", True, "gemini_native_audio"),
        pytest.param("gemini_chat_model_config", "supports_image_size", True, "supports_image_size"),
        pytest.param("vertex_ai_provider_config", "audio_api", "lyria_predict", "vertex_ai_audio_api"),
        pytest.param("openai_chat_model_config", "reasoning_modes", ["standard", "pro"], "reasoning_modes"),
        pytest.param(
            "bedrock_provider_config",
            "token_count_model",
            {"model": "claude-x", "region": "us-east-1"},
            "token_count_model",
        ),
    ],
)
def test_a_config_key_is_read_under_the_flat_name_the_rest_of_litellm_reads(
    row_key: str, key: str, value: object, flat_name: str
) -> None:
    assert with_row_configs({row_key: {key: value}})[flat_name] == value


def test_a_config_object_that_does_not_parse_is_ignored_and_the_flat_field_is_read() -> None:
    row: Final = {
        "supports_vision": False,
        "anthropic_chat_model_config": {"supports_vision": True, "a_key_this_release_does_not_know": True},
        "anthropic_provider_config": {"supports_tool_choice": False},
    }

    assert (
        tuple(read_row_configs(row)),
        with_row_configs(row)["supports_vision"],
        with_row_configs(row)["supports_tool_choice"],
        "supports_reasoning" in with_row_configs(row),
    ) == (("anthropic_provider_config",), False, False, False)


@pytest.fixture
def catalog_model() -> Iterator[str]:
    litellm.model_cost[MODEL] = {
        "litellm_provider": "anthropic",
        "mode": "chat",
        "max_input_tokens": 1000,
        "supports_vision": False,
        "supports_tool_choice": True,
        "supports_pdf_input": True,
        "anthropic_chat_model_config": {
            "supports_vision": True,
            "supports_pdf_input": None,
            "supports_output_config": True,
        },
        "anthropic_provider_config": {"supports_tool_choice": False},
    }
    publish(litellm.model_cost)
    yield MODEL
    litellm.model_cost.pop(MODEL, None)
    publish(litellm.model_cost)


def test_get_model_info_reads_a_catalog_rows_config_objects_over_its_flat_fields(catalog_model: str) -> None:
    read: Final = litellm.get_model_info(catalog_model)

    assert (
        read["supports_vision"],
        read["supports_tool_choice"],
        read["supports_pdf_input"],
        read["supports_function_calling"],
    ) == (True, False, None, True)


def test_the_supports_helpers_read_the_rows_config_object_over_its_flat_fields(catalog_model: str) -> None:
    assert (
        litellm.supports_vision(catalog_model, "anthropic"),
        litellm.utils.supports_pdf_input(catalog_model, "anthropic"),
    ) == (True, False)


@pytest.mark.parametrize(
    ("row", "flag", "supported"),
    [
        pytest.param({"supports_output_config": True}, "supports_output_config", True, id="flat field"),
        pytest.param(
            {"anthropic_chat_model_config": {"supports_output_config": True}},
            "supports_output_config",
            True,
            id="config object",
        ),
        pytest.param(
            {"supports_pdf_input": True, "anthropic_chat_model_config": {"supports_pdf_input": None}},
            "supports_pdf_input",
            False,
            id="null in the config object over a true flat field",
        ),
    ],
)
def test_a_supports_helper_reads_a_bare_keyed_rows_config_object_over_its_flat_field(
    row: Mapping[str, object], flag: str, supported: bool
) -> None:
    bare_key: Final = "row-configs-test-bare-model"
    litellm.model_cost[bare_key] = {"litellm_provider": "anthropic", "mode": "chat", **row}
    publish(litellm.model_cost)
    try:
        assert litellm.utils.supports_factory(bare_key, "anthropic", flag) is supported
    finally:
        litellm.model_cost.pop(bare_key, None)
        publish(litellm.model_cost)


def test_get_model_info_reads_a_flat_field_register_model_wrote_over_the_rows_config_object(catalog_model: str) -> None:
    litellm.register_model({catalog_model: {"supports_tool_choice": True, "litellm_provider": "anthropic"}})

    read: Final = litellm.get_model_info(catalog_model)

    assert (read["supports_vision"], read["supports_tool_choice"]) == (True, True)
