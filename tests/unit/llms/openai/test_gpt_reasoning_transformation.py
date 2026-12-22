import logging
import re
from collections.abc import Mapping
from typing import Final

import pytest

import litellm
import litellm.main as litellm_main
from litellm import Router
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap, get_model_cost_map
from litellm.llms.azure.chat.gpt_reasoning_transformation import AzureOpenAIGPT5Config
from litellm.llms.azure_ai.chat.transformation import AzureAIGPT5Config
from litellm.llms.openai.chat.gpt_reasoning_transformation import (
    OpenAIGPT5Config,
    refuses_tool_choice_when_listed_without_it,
)
from litellm.llms.openai.openai import OpenAIConfig
from litellm.types.utils import shared_backend_model_info
from litellm.utils import (
    is_explicitly_disabled_factory,
    peek_reasoning_summary_aliases,
    strip_reasoning_summary_aliases_from_optional_params,
)


@pytest.fixture()
def config() -> OpenAIConfig:
    return OpenAIConfig()


@pytest.fixture()
def gpt5_config() -> OpenAIGPT5Config:
    return OpenAIGPT5Config()


@pytest.fixture(autouse=True)
def use_local_model_cost_map(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(
        litellm, "model_cost", get_model_cost_map(url=litellm.model_cost_map_url)
    )
    litellm.add_known_models(model_cost_map=litellm.model_cost)


def test_gpt5_supports_reasoning_effort(config: OpenAIConfig):
    assert "reasoning_effort" in config.get_supported_openai_params(model="gpt-5")
    assert "reasoning_effort" in config.get_supported_openai_params(model="gpt-5-mini")




def test_gpt5_chat_supports_temperature(config: OpenAIConfig):
    params = config.map_openai_params(
        non_default_params={"temperature": 0.3},
        optional_params={},
        model="gpt-5-chat-latest",
        drop_params=False,
    )
    assert params["temperature"] == 0.3


def test_gpt5_maps_max_tokens(config: OpenAIConfig):
    params = config.map_openai_params(
        non_default_params={"max_tokens": 10},
        optional_params={},
        model="gpt-5",
        drop_params=False,
    )
    assert params["max_completion_tokens"] == 10
    assert "max_tokens" not in params


def test_gateway_path_naming_gpt5_keeps_another_models_temperature_and_max_tokens(config: OpenAIConfig):
    params: Final = config.map_openai_params(
        non_default_params={"temperature": 0.2, "max_tokens": 10},
        optional_params={},
        model="gpt-5-gateway/claude-3-5-sonnet",
        drop_params=False,
    )
    assert params == {"temperature": 0.2, "max_tokens": 10}


def test_gpt5_temperature_drop(config: OpenAIConfig):
    params = config.map_openai_params(
        non_default_params={"temperature": 0.2},
        optional_params={},
        model="gpt-5",
        drop_params=True,
    )
    assert "temperature" not in params


def test_gpt5_temperature_error(config: OpenAIConfig):
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={"temperature": 0.2},
            optional_params={},
            model="gpt-5",
            drop_params=False,
        )


def test_gpt5_unsupported_params_drop(config: OpenAIConfig):
    assert "top_p" not in config.get_supported_openai_params(model="gpt-5")
    params = config.map_openai_params(
        non_default_params={"top_p": 0.5},
        optional_params={},
        model="gpt-5",
        drop_params=True,
    )
    assert "top_p" not in params


@pytest.mark.parametrize(
    ("custom_llm_provider", "model"),
    [
        ("openai", "chat-latest"),
        ("openai", "openai/chat-latest"),
        ("azure", "chat-latest"),
        ("azure", "gpt-chat-latest"),
        ("azure", "gpt-chat-latest-gs"),
        ("azure_ai", "gpt-chat-latest"),
    ],
)
def test_chat_latest_aliases_take_the_gpt5_request_shape(custom_llm_provider: str, model: str):
    function_tool: Final = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
    }
    params: Final = litellm.get_optional_params(
        model=model,
        custom_llm_provider=custom_llm_provider,
        max_tokens=50,
        temperature=0.2,
        tools=[function_tool],
        tool_choice="auto",
        drop_params=True,
    )
    assert params["max_completion_tokens"] == 50
    assert "max_tokens" not in params
    assert "temperature" not in params
    assert params["tool_choice"] == "auto"


@pytest.mark.parametrize(
    ("custom_llm_provider", "model", "row_key"),
    [
        ("openai", "chat-latest", "chat-latest"),
        ("azure", "gpt-chat-latest", "azure/gpt-chat-latest"),
        ("azure_ai", "gpt-chat-latest", "azure_ai/gpt-chat-latest"),
        ("azure", "gpt-chat-latest-eastus", "chat-latest"),
        ("azure_ai", "gpt-chat-latest-2", "chat-latest"),
    ],
)
@pytest.mark.parametrize("level", ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
def test_chat_latest_forwards_only_the_effort_levels_its_row_lists(
    custom_llm_provider: str, model: str, row_key: str, level: str
):
    if level in litellm.model_cost[row_key]["reasoning_effort_levels"]:
        kept: Final = litellm.get_optional_params(
            model=model, custom_llm_provider=custom_llm_provider, reasoning_effort=level, drop_params=False
        )
        assert kept["reasoning_effort"] == level
        return
    dropped: Final = litellm.get_optional_params(
        model=model, custom_llm_provider=custom_llm_provider, reasoning_effort=level, drop_params=True
    )
    assert "reasoning_effort" not in dropped
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        litellm.get_optional_params(
            model=model, custom_llm_provider=custom_llm_provider, reasoning_effort=level, drop_params=False
        )


@pytest.mark.parametrize("custom_llm_provider", ["openai", "aihubmix"])
def test_gpt_chat_latest_keeps_tool_choice_on_providers_without_a_row_that_flags_it(custom_llm_provider: str):
    function_tool: Final = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
    }
    params: Final = litellm.get_optional_params(
        model="gpt-chat-latest",
        custom_llm_provider=custom_llm_provider,
        tools=[function_tool],
        tool_choice="required",
        drop_params=False,
    )
    assert params["tool_choice"] == "required"


def _forced_tool_call_params(model: str, custom_llm_provider: str = "openai") -> dict[str, object]:
    function_tool: Final = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
    }
    return litellm.get_optional_params(
        model=model,
        custom_llm_provider=custom_llm_provider,
        tools=[function_tool],
        tool_choice="required",
        drop_params=False,
    )


@pytest.mark.parametrize("model", ["gpt-5.9-preview", "gpt-6.7", "my-gpt-5-finetune"])
def test_gpt5_name_without_a_cost_map_row_keeps_tool_choice(model: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delitem(litellm.model_cost, model, raising=False)
    monkeypatch.delitem(litellm.model_cost, f"openai/{model}", raising=False)
    assert _forced_tool_call_params(model)["tool_choice"] == "required"


@pytest.mark.parametrize(
    "custom_llm_provider", ["github_copilot", "chatgpt", "ragflow", "azure_ai", "aiml", "lemonade", "xinference"]
)
def test_gpt5_name_without_a_cost_map_row_still_rejects_tool_choice_off_the_openai_provider(
    custom_llm_provider: str, monkeypatch: pytest.MonkeyPatch
):
    for row in ("gpt-5.9-preview", "openai/gpt-5.9-preview", f"{custom_llm_provider}/gpt-5.9-preview"):
        monkeypatch.delitem(litellm.model_cost, row, raising=False)
    with pytest.raises(litellm.utils.UnsupportedParamsError, match="tool_choice"):
        _forced_tool_call_params("gpt-5.9-preview", custom_llm_provider)


def test_gpt5_name_whose_published_row_does_not_declare_tool_choice_still_rejects_it(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delitem(litellm.model_cost, "openai/gpt-5.9-preview", raising=False)
    monkeypatch.setitem(litellm.model_cost, "gpt-5.9-preview", {"litellm_provider": "openai", "mode": "chat"})

    def refuses_tool_choice(model: str) -> bool:
        return refuses_tool_choice_when_listed_without_it(model, is_listed=lambda _model, _provider: True)

    supported_params: Final = OpenAIGPT5Config().supported_openai_params(
        "gpt-5.9-preview", refuses_tool_choice=refuses_tool_choice
    )
    assert "tool_choice" not in supported_params


def test_gpt5_name_without_a_cost_map_row_keeps_tool_choice_once_a_router_deployment_registers_it(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delitem(litellm.model_cost, "gpt-6.7", raising=False)
    monkeypatch.delitem(litellm.model_cost, "openai/gpt-6.7", raising=False)
    Router(
        model_list=[{"model_name": "next-gpt", "litellm_params": {"model": "openai/gpt-6.7", "api_key": "<API_KEY>"}}]
    )
    assert _forced_tool_call_params("gpt-6.7")["tool_choice"] == "required"


def test_gpt5_name_whose_row_disables_tool_choice_rejects_it(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(
        litellm.model_cost,
        "gpt-5.9-preview",
        {"litellm_provider": "openai", "mode": "chat", "supports_tool_choice": False},
    )
    with pytest.raises(litellm.utils.UnsupportedParamsError, match="tool_choice"):
        _forced_tool_call_params("gpt-5.9-preview")


def test_gpt5_provider_prefixed_row_overrides_a_bare_row_that_disables_tool_choice(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(
        litellm.model_cost,
        "gpt-5.9-preview",
        {"litellm_provider": "openai", "mode": "chat", "supports_tool_choice": False},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/gpt-5.9-preview",
        {"litellm_provider": "openai", "mode": "chat", "supports_tool_choice": True},
    )
    assert _forced_tool_call_params("gpt-5.9-preview")["tool_choice"] == "required"


@pytest.mark.parametrize(
    ("custom_llm_provider", "model"),
    [
        ("aiml", "openai/gpt-chat-latest"),
        ("crusoe", "gpt-chat-latest"),
        ("github_copilot", "chat-latest"),
        ("chatgpt", "gpt-chat-latest"),
        ("ragflow", "chat/assistant-1/gpt-chat-latest"),
        ("openai", "gpt-chat-latest"),
        ("openai", "openai/gpt-chat-latest"),
        ("openai", "my-gpt-chat-latest"),
    ],
)
def test_chat_latest_names_openai_azure_and_foundry_do_not_serve_keep_the_params_they_forwarded(
    custom_llm_provider: str, model: str
):
    params: Final = litellm.get_optional_params(
        model=model,
        custom_llm_provider=custom_llm_provider,
        max_tokens=50,
        stop=["END"],
        top_p=0.5,
        presence_penalty=0.1,
        drop_params=False,
    )
    assert params["max_tokens"] == 50
    assert params["stop"] == ["END"]
    assert params["top_p"] == 0.5
    assert params["presence_penalty"] == 0.1


@pytest.mark.parametrize("model", ["gpt-chat-latest", "openai/gpt-chat-latest", "my-gpt-chat-latest"])
def test_chat_latest_names_openai_does_not_serve_forward_the_effort_and_temperature_they_were_sent(model: str):
    params: Final = litellm.get_optional_params(
        model=model, custom_llm_provider="openai", reasoning_effort="high", temperature=0.2, drop_params=False
    )
    assert params["reasoning_effort"] == "high"
    assert params["temperature"] == 0.2


def test_a_deployments_declared_levels_do_not_gate_its_sibling_deployments():
    level: Final = next(
        level
        for level in ("none", "minimal", "low")
        if not OpenAIGPT5Config.refuses_reasoning_effort_level("gpt-5.1", level)
    )
    Router(
        model_list=[
            {
                "model_name": "capped",
                "litellm_params": {"model": "openai/gpt-5.1", "api_key": "sk-test"},
                "model_info": {"reasoning_effort_levels": ["medium", "high"]},
            },
            {"model_name": "uncapped", "litellm_params": {"model": "openai/gpt-5.1", "api_key": "sk-test"}},
        ]
    )
    chat: Final = litellm.get_optional_params(
        model="gpt-5.1", custom_llm_provider="openai", reasoning_effort=level, drop_params=False
    )
    assert chat["reasoning_effort"] == level
    assert not OpenAIGPT5Config.row_disables_reasoning_effort_level("gpt-5.1", level)


def test_a_deployments_declared_levels_outrank_the_levels_its_row_lists(gpt5_config: OpenAIGPT5Config):
    unlisted: Final = next(
        level
        for level in ("high", "low", "xhigh", "minimal")
        if level not in litellm.model_cost["chat-latest"]["reasoning_effort_levels"]
    )
    params: Final = gpt5_config.map_openai_params(
        non_default_params={"reasoning_effort": unlisted},
        optional_params={},
        model="chat-latest",
        drop_params=False,
        declared_reasoning_efforts=(unlisted,),
    )
    assert params["reasoning_effort"] == unlisted


# GPT-5-Codex specific tests
def test_gpt5_codex_model_detection(gpt5_config: OpenAIGPT5Config):
    """Test that GPT-5-Codex models are correctly detected as GPT-5 models."""
    assert gpt5_config.is_model_gpt_5_model("gpt-5-codex")
    assert gpt5_config.is_model_gpt_5_codex_model("gpt-5-codex")

    # Regular GPT-5 models should not be detected as codex
    assert not gpt5_config.is_model_gpt_5_codex_model("gpt-5")
    assert not gpt5_config.is_model_gpt_5_codex_model("gpt-5-mini")


def test_gpt5_codex_supports_reasoning_effort(config: OpenAIConfig):
    """Test that GPT-5-Codex supports reasoning_effort parameter."""
    assert "reasoning_effort" in config.get_supported_openai_params(model="gpt-5-codex")


def test_gpt5_codex_maps_max_tokens(config: OpenAIConfig):
    """Test that GPT-5-Codex correctly maps max_tokens to max_completion_tokens."""
    params = config.map_openai_params(
        non_default_params={"max_tokens": 100},
        optional_params={},
        model="gpt-5-codex",
        drop_params=False,
    )
    assert params["max_completion_tokens"] == 100
    assert "max_tokens" not in params


def test_gpt5_codex_temperature_drop(config: OpenAIConfig):
    """Test that GPT-5-Codex drops unsupported temperature values when drop_params=True."""
    params = config.map_openai_params(
        non_default_params={"temperature": 0.7},
        optional_params={},
        model="gpt-5-codex",
        drop_params=True,
    )
    assert "temperature" not in params


def test_gpt5_codex_temperature_error(config: OpenAIConfig):
    """Test that GPT-5-Codex raises error for unsupported temperature when drop_params=False."""
    with pytest.raises(
        litellm.utils.UnsupportedParamsError,
        match=re.escape("gpt-5-codex doesn't support temperature=0.7 while reasoning is active"),
    ):
        config.map_openai_params(
            non_default_params={"temperature": 0.7},
            optional_params={},
            model="gpt-5-codex",
            drop_params=False,
        )


def test_gpt5_codex_temperature_one_allowed(config: OpenAIConfig):
    """Test that GPT-5-Codex allows temperature=1."""
    params = config.map_openai_params(
        non_default_params={"temperature": 1.0},
        optional_params={},
        model="gpt-5-codex",
        drop_params=False,
    )
    assert params["temperature"] == 1.0


def test_gpt5_codex_unsupported_params_drop(config: OpenAIConfig):
    """Test that GPT-5-Codex drops unsupported parameters."""
    unsupported_params = [
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "logprobs",
        "top_logprobs",
    ]

    for param in unsupported_params:
        assert param not in config.get_supported_openai_params(model="gpt-5-codex")




def test_gpt5_codex_supports_function_calling(config: OpenAIConfig):
    """Test that GPT-5-Codex supports function calling parameters."""
    supported_params = config.get_supported_openai_params(model="gpt-5-codex")
    assert "functions" in supported_params
    assert "function_call" in supported_params
    assert "tools" in supported_params


def test_gpt5_verbosity_parameter(config: OpenAIConfig):
    """Test that verbosity parameter passes through correctly for GPT-5 models.

    The verbosity parameter controls output length and detail for GPT-5 family models.
    Supported values: 'low', 'medium', 'high'
    Supported models: gpt-5, gpt-5.1, gpt-5-mini, gpt-5-nano, gpt-5-codex, gpt-5-pro
    """
    # Test all valid verbosity values
    for verbosity_level in ["low", "medium", "high"]:
        params = config.map_openai_params(
            non_default_params={"verbosity": verbosity_level},
            optional_params={},
            model="gpt-5.1",
            drop_params=False,
        )
        assert params["verbosity"] == verbosity_level

    # Test with different GPT-5 models
    for model in ["gpt-5", "gpt-5.1", "gpt-5-mini", "gpt-5-nano", "gpt-5-codex"]:
        params = config.map_openai_params(
            non_default_params={"verbosity": "low"},
            optional_params={},
            model=model,
            drop_params=False,
        )
        assert params["verbosity"] == "low"


def test_gpt5_1_reasoning_effort_none(config: OpenAIConfig):
    """Test that GPT-5.1 supports reasoning_effort='none' parameter.

    Related issue: https://github.com/BerriAI/litellm/issues/16633
    GPT-5.1 introduced 'none' as the new default reasoning effort setting
    for faster, lower-latency responses.
    """
    # Test that reasoning_effort is a supported parameter
    assert "reasoning_effort" in config.get_supported_openai_params(model="gpt-5.1")

    # Test that reasoning_effort="none" passes through correctly
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "none"},
        optional_params={},
        model="gpt-5.1",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "none"

    # Test with other valid values for GPT-5.1
    for effort in ["low", "medium", "high"]:
        params = config.map_openai_params(
            non_default_params={"reasoning_effort": effort},
            optional_params={},
            model="gpt-5.1",
            drop_params=False,
        )
        assert params["reasoning_effort"] == effort




def test_gpt5_rejects_reasoning_effort_xhigh_for_other_models(config: OpenAIConfig):
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={"reasoning_effort": "xhigh"},
            optional_params={},
            model="gpt-5.1",
            drop_params=False,
        )


def test_gpt5_drops_reasoning_effort_xhigh_when_requested(config: OpenAIConfig):
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "xhigh"},
        optional_params={},
        model="gpt-5",
        drop_params=True,
    )
    assert "reasoning_effort" not in params


def test_gpt5_1_gpt5_2_gpt5_4_drop_minimal_reasoning_effort(config: OpenAIConfig):
    for model in ("gpt-5.1", "gpt-5.2", "gpt-5.4", "gpt-5.4-pro"):
        params = config.map_openai_params(
            non_default_params={"reasoning_effort": "minimal"},
            optional_params={},
            model=model,
            drop_params=True,
        )
        assert "reasoning_effort" not in params


# GPT-5.1 temperature handling tests


def test_gpt5_1_temperature_with_reasoning_effort_none(config: OpenAIConfig):
    """Test that GPT-5.1 supports any temperature when reasoning_effort='none'."""
    # Test various temperature values with reasoning_effort="none"
    for temp in [0.0, 0.2, 0.5, 0.7, 0.9, 1.0, 1.5, 2.0]:
        params = config.map_openai_params(
            non_default_params={"temperature": temp, "reasoning_effort": "none"},
            optional_params={},
            model="gpt-5.1",
            drop_params=False,
        )
        assert params["temperature"] == temp
        assert params["reasoning_effort"] == "none"


def test_gpt5_2_temperature_with_reasoning_effort_none(config: OpenAIConfig):
    """Test that GPT-5.2 aligns with GPT-5.1 temperature rules when effort='none'."""
    for temp in [0.0, 0.3, 0.7, 1.0, 1.5]:
        params = config.map_openai_params(
            non_default_params={"temperature": temp, "reasoning_effort": "none"},
            optional_params={},
            model="gpt-5.2",
            drop_params=False,
        )
        assert params["temperature"] == temp
        assert params["reasoning_effort"] == "none"


def test_gpt5_4_allows_reasoning_effort_xhigh(config: OpenAIConfig):
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "xhigh"},
        optional_params={},
        model="gpt-5.4",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "xhigh"


def test_gpt5_4_pro_allows_reasoning_effort_xhigh(config: OpenAIConfig):
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "xhigh"},
        optional_params={},
        model="gpt-5.4-pro",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "xhigh"


def test_gpt5_4_mini_allows_reasoning_effort_xhigh(config: OpenAIConfig):
    """gpt-5.4-mini supports reasoning_effort='xhigh'."""
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "xhigh"},
        optional_params={},
        model="gpt-5.4-mini",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "xhigh"


def test_gpt5_4_nano_allows_reasoning_effort_xhigh(config: OpenAIConfig):
    """gpt-5.4-nano supports reasoning_effort='xhigh'."""
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "xhigh"},
        optional_params={},
        model="gpt-5.4-nano",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "xhigh"


def test_gpt5_4_nano_allows_reasoning_effort_none(config: OpenAIConfig):
    """gpt-5.4-nano supports reasoning_effort='none'."""
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "none"},
        optional_params={},
        model="gpt-5.4-nano",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "none"


def test_gpt5_4_mini_allows_reasoning_effort_none(config: OpenAIConfig):
    """gpt-5.4-mini supports reasoning_effort='none'."""
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "none"},
        optional_params={},
        model="gpt-5.4-mini",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "none"


def test_gpt5_4_rejects_reasoning_effort_minimal(config: OpenAIConfig):
    """gpt-5.4 rejects reasoning_effort='minimal'."""
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={"reasoning_effort": "minimal"},
            optional_params={},
            model="gpt-5.4",
            drop_params=False,
        )


def test_gpt5_4_pro_rejects_reasoning_effort_minimal(config: OpenAIConfig):
    """gpt-5.4-pro rejects reasoning_effort='minimal'."""
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={"reasoning_effort": "minimal"},
            optional_params={},
            model="gpt-5.4-pro",
            drop_params=False,
        )


def test_gpt5_4_mini_rejects_reasoning_effort_minimal(config: OpenAIConfig):
    """gpt-5.4-mini does not support reasoning_effort='minimal'."""
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={"reasoning_effort": "minimal"},
            optional_params={},
            model="gpt-5.4-mini",
            drop_params=False,
        )


def test_gpt5_4_nano_rejects_reasoning_effort_minimal(config: OpenAIConfig):
    """gpt-5.4-nano does not support reasoning_effort='minimal'."""
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={"reasoning_effort": "minimal"},
            optional_params={},
            model="gpt-5.4-nano",
            drop_params=False,
        )


def test_gpt5_4_mini_provider_prefixed_rejects_minimal(config: OpenAIConfig):
    """openai/gpt-5.4-mini correctly rejects minimal (model lookup normalizes prefix)."""
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={"reasoning_effort": "minimal"},
            optional_params={},
            model="openai/gpt-5.4-mini",
            drop_params=False,
        )


def test_gpt5_drops_reasoning_effort_minimal_when_requested(config: OpenAIConfig):
    """reasoning_effort='minimal' is dropped for unsupported models when drop_params=True."""
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "minimal"},
        optional_params={},
        model="gpt-5.4-mini",
        drop_params=True,
    )
    assert "reasoning_effort" not in params


def _chat_row_forwards(row: Mapping[str, object], level: str) -> bool:
    """Chat polarity: max is never gated, xhigh needs an explicit true, every other level only has
    to not be false."""
    if level == "max":
        return True
    flag: Final = row.get(f"supports_{level}_reasoning_effort")
    return flag is True if level == "xhigh" else flag is not False


@pytest.mark.parametrize("level", ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
def test_gpt6_1_sol_forwards_exactly_the_effort_levels_its_map_row_allows(config: OpenAIConfig, level: str):
    """The map row is the whole contract, so a new GPT-6 model is gated by its row with no code
    change. gpt-6.1-sol's row turns none and minimal off: OpenAI lists low, medium, high, xhigh
    and max for it (https://developers.openai.com/api/docs/models/gpt-6.1-sol, via #43910), and a
    local proxy got OpenAI's 400 for none and minimal on both endpoints on 2026-09-30."""
    forwarded: Final = _chat_row_forwards(litellm.model_cost["gpt-6.1-sol"], level)
    dropped: Final = config.map_openai_params(
        non_default_params={"reasoning_effort": level},
        optional_params={},
        model="gpt-6.1-sol",
        drop_params=True,
    )
    assert ("reasoning_effort" in dropped) is forwarded
    if forwarded:
        kept: Final = config.map_openai_params(
            non_default_params={"reasoning_effort": level},
            optional_params={},
            model="gpt-6.1-sol",
            drop_params=False,
        )
        assert kept["reasoning_effort"] == level
    else:
        with pytest.raises(litellm.utils.UnsupportedParamsError):
            config.map_openai_params(
                non_default_params={"reasoning_effort": level},
                optional_params={},
                model="gpt-6.1-sol",
                drop_params=False,
            )


def test_gpt6_1_sol_row_turns_none_and_minimal_off():
    """Pinned on purpose so the row-derived test above cannot go vacuous: OpenAI lists low, medium,
    high, xhigh and max for gpt-6.1-sol and neither none nor minimal
    (https://developers.openai.com/api/docs/models/gpt-6.1-sol, read 2026-09-30 via #43910), and a
    local proxy got OpenAI's 400 for both on 2026-09-30. When OpenAI adds a level, flip the row and
    this assertion together."""
    row: Final = litellm.model_cost["gpt-6.1-sol"]
    assert row["supports_none_reasoning_effort"] is False
    assert row["supports_minimal_reasoning_effort"] is False


def _row_without_effort_flags(row: Mapping[str, object]) -> dict[str, object]:
    return {
        field: value
        for field, value in row.items()
        if not (field.startswith("supports_") and field.endswith("_reasoning_effort"))
    }


@pytest.mark.parametrize(
    ("flags", "level", "forwarded"),
    [
        ({}, "none", True),
        ({"supports_none_reasoning_effort": False}, "none", False),
        ({"supports_none_reasoning_effort": True}, "none", True),
        ({"supports_minimal_reasoning_effort": False}, "minimal", False),
        ({"supports_max_reasoning_effort": False}, "max", True),
        ({}, "max", True),
        ({}, "xhigh", False),
        ({"supports_xhigh_reasoning_effort": True}, "xhigh", True),
        ({"supports_none_reasoning_effort": False}, "medium", True),
    ],
)
def test_the_row_flags_alone_decide_whether_a_chat_level_is_forwarded(
    config: OpenAIConfig, monkeypatch: pytest.MonkeyPatch, flags: dict[str, bool], level: str, forwarded: bool
):
    """Same model name, rewritten row: the gate flips with the flags and nothing else, so breaking the
    gate fails here while the pinned test above catches the real row losing a flag."""
    monkeypatch.setitem(
        litellm.model_cost, "gpt-6.1-sol", {**_row_without_effort_flags(litellm.model_cost["gpt-6.1-sol"]), **flags}
    )
    dropped: Final = config.map_openai_params(
        non_default_params={"reasoning_effort": level},
        optional_params={},
        model="gpt-6.1-sol",
        drop_params=True,
    )
    assert ("reasoning_effort" in dropped) is forwarded
    if not forwarded:
        with pytest.raises(litellm.utils.UnsupportedParamsError):
            config.map_openai_params(
                non_default_params={"reasoning_effort": level},
                optional_params={},
                model="gpt-6.1-sol",
                drop_params=False,
            )


def test_gpt5_minimal_dict_triggers_validation(config: OpenAIConfig):
    """Dict with effort='minimal' triggers minimal model-support validation."""
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={
                "reasoning_effort": {"effort": "minimal", "summary": "detailed"}
            },
            optional_params={},
            model="gpt-5.4-mini",
            drop_params=False,
        )


def test_gpt5_minimal_dict_accepted_for_supported_model(config: OpenAIConfig):
    """Dict with effort='minimal' passes through for gpt-5."""
    params = config.map_openai_params(
        non_default_params={
            "reasoning_effort": {"effort": "minimal", "summary": "detailed"}
        },
        optional_params={},
        model="gpt-5",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "minimal"


def test_gpt5_minimal_explicitly_disabled_check(gpt5_config: OpenAIGPT5Config):
    """_is_reasoning_effort_level_explicitly_disabled returns True only for explicit False entries.

    Models with supports_minimal_reasoning_effort=false → disabled.
    Models with supports_minimal_reasoning_effort=true (or missing) → not disabled.
    Provider-prefixed models (openai/gpt-5.4-mini) are normalized before lookup.
    """
    assert gpt5_config._is_reasoning_effort_level_explicitly_disabled(
        "gpt-5.4-mini", "minimal"
    )
    assert gpt5_config._is_reasoning_effort_level_explicitly_disabled(
        "gpt-5.4-nano", "minimal"
    )
    assert gpt5_config._is_reasoning_effort_level_explicitly_disabled(
        "openai/gpt-5.4-mini", "minimal"
    )
    assert gpt5_config._is_reasoning_effort_level_explicitly_disabled(
        "gpt-5.4", "minimal"
    )
    assert gpt5_config._is_reasoning_effort_level_explicitly_disabled(
        "gpt-5.4-pro", "minimal"
    )


def test_is_explicitly_disabled_factory_minimal():
    """is_explicitly_disabled_factory returns True only for explicit False entries.

    Verifies the shared helper used by _is_reasoning_effort_level_explicitly_disabled
    directly — so future changes to the helper are caught without going through the
    method wrapper.
    """
    key = "supports_minimal_reasoning_effort"
    assert is_explicitly_disabled_factory("gpt-5.4-mini", None, key)
    assert is_explicitly_disabled_factory("gpt-5.4-nano", None, key)
    assert is_explicitly_disabled_factory("openai/gpt-5.4-mini", None, key)
    assert is_explicitly_disabled_factory("gpt-5.4", None, key)
    assert is_explicitly_disabled_factory("gpt-5.4-pro", None, key)
    assert not is_explicitly_disabled_factory("gpt-5.4-turbo-preview", None, key)


def test_gpt5_unknown_model_passes_through_minimal(config: OpenAIConfig):
    """Unknown/unlisted gpt-5 models should pass reasoning_effort='minimal' through.

    Missing supports_minimal_reasoning_effort key is treated as supported,
    not as unsupported, to avoid breaking custom or newly-announced models.
    """
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "minimal"},
        optional_params={},
        model="gpt-5.4-turbo-preview",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "minimal"


def test_gpt5_5_pro_rejects_reasoning_effort_low(config: OpenAIConfig):
    """gpt-5.5-pro only accepts {medium, high, xhigh} — 'low' must raise.

    Verified against OpenAI's live API: /v1/chat/completions with
    reasoning_effort='low' on gpt-5.5-pro returns HTTP 400.
    """
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={"reasoning_effort": "low"},
            optional_params={},
            model="gpt-5.5-pro",
            drop_params=False,
        )


def test_gpt5_5_pro_dated_rejects_reasoning_effort_low(config: OpenAIConfig):
    """Dated snapshot must inherit the base alias's low-rejection behavior."""
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={"reasoning_effort": "low"},
            optional_params={},
            model="gpt-5.5-pro-2026-04-23",
            drop_params=False,
        )


def test_gpt5_5_pro_drops_reasoning_effort_low_when_requested(config: OpenAIConfig):
    """drop_params=True silently strips 'low' instead of round-tripping a 400."""
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "low"},
        optional_params={},
        model="gpt-5.5-pro",
        drop_params=True,
    )
    assert "reasoning_effort" not in params


def test_gpt5_5_chat_allows_reasoning_effort_low(config: OpenAIConfig):
    """gpt-5.5 (chat) supports 'low'; flag absent → opt-out check passes."""
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "low"},
        optional_params={},
        model="gpt-5.5",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "low"


def test_gpt5_unknown_model_passes_through_low(config: OpenAIConfig):
    """Unknown gpt-5 models pass 'low' through (opt-out, not opt-in)."""
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "low"},
        optional_params={},
        model="gpt-5.4-turbo-preview",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "low"


def test_gpt5_low_explicitly_disabled_check(gpt5_config: OpenAIGPT5Config):
    """supports_low_reasoning_effort=false → disabled; missing/true → not disabled."""
    assert gpt5_config._is_reasoning_effort_level_explicitly_disabled(
        "gpt-5.5-pro", "low"
    )
    assert gpt5_config._is_reasoning_effort_level_explicitly_disabled(
        "gpt-5.5-pro-2026-04-23", "low"
    )
    assert not gpt5_config._is_reasoning_effort_level_explicitly_disabled(
        "gpt-5.5", "low"
    )
    assert not gpt5_config._is_reasoning_effort_level_explicitly_disabled(
        "gpt-5.4", "low"
    )


def test_gpt5_normalizes_reasoning_effort_dict_with_summary(config: OpenAIConfig):
    """Dict with summary/generate_summary is normalized for chat completions."""
    params = config.map_openai_params(
        non_default_params={
            "reasoning_effort": {"effort": "high", "summary": "detailed"}
        },
        optional_params={},
        model="gpt-5.4",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "high"


def test_gpt5_xhigh_dict_triggers_validation(config: OpenAIConfig):
    """Dict with effort='xhigh' triggers xhigh model-support validation.

    Regression: when reasoning_effort is a dict, effective_effort must be used for
    the xhigh guard so validation is not silently skipped.
    """
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={
                "reasoning_effort": {"effort": "xhigh", "summary": "detailed"}
            },
            optional_params={},
            model="gpt-5.1",
            drop_params=False,
        )


def test_gpt5_xhigh_dict_accepted_for_supported_model(config: OpenAIConfig):
    """Dict with effort='xhigh' passes through for gpt-5.4+."""
    params = config.map_openai_params(
        non_default_params={
            "reasoning_effort": {"effort": "xhigh", "summary": "detailed"}
        },
        optional_params={},
        model="gpt-5.4",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "xhigh"


def test_gpt5_none_dict_with_tools_no_tool_drop(config: OpenAIConfig):
    """Dict with effort='none' and tools: no tool-drop, reasoning_effort preserved.

    Regression: effective_effort='none' must be used for tool-drop guard so
    {"effort": "none", "summary": "detailed"} is not incorrectly treated as non-none.
    """
    tools = [{"type": "function", "function": {"name": "test", "description": "test"}}]
    params = config.map_openai_params(
        non_default_params={
            "reasoning_effort": {"effort": "none", "summary": "detailed"},
            "tools": tools,
        },
        optional_params={},
        model="gpt-5.4",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "none"
    assert params["tools"] == tools


def test_gpt5_none_dict_with_sampling_params_allowed(config: OpenAIConfig):
    """Dict with effort='none' allows logprobs/top_p/top_logprobs.

    Regression: effective_effort='none' must be used for sampling guard so
    {"effort": "none", "summary": "detailed"} does not incorrectly trigger sampling errors.
    """
    params = config.map_openai_params(
        non_default_params={
            "reasoning_effort": {"effort": "none", "summary": "detailed"},
            "logprobs": True,
            "top_p": 0.9,
        },
        optional_params={},
        model="gpt-5.1",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "none"
    assert params["logprobs"] is True
    assert params["top_p"] == 0.9


def test_gpt5_normalizes_reasoning_effort_dict_with_summary_from_optional_params(
    config: OpenAIConfig,
):
    """reasoning_effort dict with summary in optional_params is normalized."""
    params = config.map_openai_params(
        non_default_params={},
        optional_params={
            "reasoning_effort": {"effort": "medium", "summary": "detailed"}
        },
        model="gpt-5.4",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "medium"


def test_gpt5_4_passes_through_reasoning_effort_with_tools(config: OpenAIConfig):
    """gpt-5.4 with tools + reasoning_effort: map_openai_params passes through both.

    Routing to Responses API (which supports tools + reasoning) happens at completion()
    level (responses_api_bridge_check). See test_responses_api_bridge_check_gpt_5_4_tools_plus_reasoning_routes_to_responses.
    """
    tools = [{"type": "function", "function": {"name": "test", "description": "test"}}]
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "high", "tools": tools},
        optional_params={},
        model="gpt-5.4",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "high"
    assert params["tools"] == tools


def test_gpt5_4_keeps_reasoning_effort_when_no_tools(config: OpenAIConfig):
    """reasoning_effort is kept when tools are not present."""
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "high"},
        optional_params={},
        model="gpt-5.4",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "high"


def test_gpt5_4_keeps_reasoning_effort_none_with_tools(config: OpenAIConfig):
    """reasoning_effort='none' is kept when tools are present."""
    tools = [{"type": "function", "function": {"name": "test", "description": "test"}}]
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "none", "tools": tools},
        optional_params={},
        model="gpt-5.4",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "none"
    assert params["tools"] == tools


def test_gpt5_2_keeps_reasoning_effort_with_tools(config: OpenAIConfig):
    """gpt-5.2: reasoning_effort drop only applies to gpt-5.4, not gpt-5.2."""
    tools = [{"type": "function", "function": {"name": "test", "description": "test"}}]
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "high", "tools": tools},
        optional_params={},
        model="gpt-5.2",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "high"
    assert params["tools"] == tools


def test_gpt5_4_pro_rejects_non_default_temperature(config: OpenAIConfig):
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={"temperature": 0.5},
            optional_params={},
            model="gpt-5.4-pro",
            drop_params=False,
        )


def test_gpt5_1_temperature_without_reasoning_effort(config: OpenAIConfig):
    """Test that GPT-5.1 supports any temperature when reasoning_effort is not specified.

    When reasoning_effort is not provided, it defaults to "none" for gpt-5.1,
    so temperature should be allowed.
    """
    # Test various temperature values without reasoning_effort (defaults to "none")
    for temp in [0.0, 0.2, 0.5, 0.7, 0.9, 1.0, 1.5, 2.0]:
        params = config.map_openai_params(
            non_default_params={"temperature": temp},
            optional_params={},
            model="gpt-5.1",
            drop_params=False,
        )
        assert params["temperature"] == temp


def test_gpt5_1_temperature_with_reasoning_effort_other_values(config: OpenAIConfig):
    """Test that GPT-5.1 only allows temperature=1 when reasoning_effort is not 'none'."""
    # Test that temperature != 1 raises error when reasoning_effort is set to other values
    for effort in ["low", "medium", "high"]:
        with pytest.raises(litellm.utils.UnsupportedParamsError):
            config.map_openai_params(
                non_default_params={"temperature": 0.7, "reasoning_effort": effort},
                optional_params={},
                model="gpt-5.1",
                drop_params=False,
            )

    # Test that temperature=1 is allowed with other reasoning_effort values
    for effort in ["low", "medium", "high"]:
        params = config.map_openai_params(
            non_default_params={"temperature": 1.0, "reasoning_effort": effort},
            optional_params={},
            model="gpt-5.1",
            drop_params=False,
        )
        assert params["temperature"] == 1.0
        assert params["reasoning_effort"] == effort


def test_gpt5_1_temperature_with_reasoning_effort_in_optional_params(
    config: OpenAIConfig,
):
    """Test that reasoning_effort can be in optional_params and still work correctly."""
    # Test with reasoning_effort="none" in optional_params
    params = config.map_openai_params(
        non_default_params={"temperature": 0.5},
        optional_params={"reasoning_effort": "none"},
        model="gpt-5.1",
        drop_params=False,
    )
    assert params["temperature"] == 0.5

    # Test with reasoning_effort="low" in optional_params (should only allow temp=1)
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={"temperature": 0.5},
            optional_params={"reasoning_effort": "low"},
            model="gpt-5.1",
            drop_params=False,
        )


def test_gpt5_1_temperature_drop_when_not_none(config: OpenAIConfig):
    """Test that GPT-5.1 drops temperature when reasoning_effort != 'none' and drop_params=True."""
    params = config.map_openai_params(
        non_default_params={"temperature": 0.7, "reasoning_effort": "low"},
        optional_params={},
        model="gpt-5.1",
        drop_params=True,
    )
    assert "temperature" not in params
    assert params["reasoning_effort"] == "low"


def test_gpt5_temperature_still_restricted(config: OpenAIConfig):
    """Test that regular gpt-5 (not 5.1) still only allows temperature=1."""
    # Regular gpt-5 should still only allow temperature=1
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={"temperature": 0.7},
            optional_params={},
            model="gpt-5",
            drop_params=False,
        )

    # temperature=1 should still work for gpt-5
    params = config.map_openai_params(
        non_default_params={"temperature": 1.0},
        optional_params={},
        model="gpt-5",
        drop_params=False,
    )
    assert params["temperature"] == 1.0


def test_gpt5_2_chat_temperature_restricted(config: OpenAIConfig):
    """Test that gpt-5.2-chat only supports temperature=1, like base gpt-5.

    Regression test for https://github.com/BerriAI/litellm/issues/21911
    """
    # gpt-5.2-chat should reject non-1 temperature when drop_params=False
    for model in ["gpt-5.2-chat", "gpt-5.2-chat-latest"]:
        with pytest.raises(litellm.utils.UnsupportedParamsError):
            config.map_openai_params(
                non_default_params={"temperature": 0.7},
                optional_params={},
                model=model,
                drop_params=False,
            )

        # temperature=1 should still work
        params = config.map_openai_params(
            non_default_params={"temperature": 1.0},
            optional_params={},
            model=model,
            drop_params=False,
        )
        assert params["temperature"] == 1.0

        # drop_params=True should silently drop non-1 temperature
        params = config.map_openai_params(
            non_default_params={"temperature": 0.5},
            optional_params={},
            model=model,
            drop_params=True,
        )
        assert "temperature" not in params
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "xhigh"},
        optional_params={},
        model="gpt-5.2-pro",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "xhigh"


def test_gpt5_2_allows_reasoning_effort_xhigh(config: OpenAIConfig):
    """Test that gpt-5.2 (base model) also supports reasoning_effort='xhigh'."""
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "xhigh"},
        optional_params={},
        model="gpt-5.2",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "xhigh"


# GPT-5-Search specific tests
def test_gpt5_search_model_detection(gpt5_config: OpenAIGPT5Config):
    """Test that GPT-5 search models are correctly detected."""
    assert gpt5_config.is_model_gpt_5_search_model("gpt-5-search-api")
    assert gpt5_config.is_model_gpt_5_search_model("gpt-5-search-mini-api")

    assert not gpt5_config.is_model_gpt_5_search_model("gpt-5")
    assert not gpt5_config.is_model_gpt_5_search_model("gpt-5-codex")
    assert not gpt5_config.is_model_gpt_5_search_model("gpt-5-mini")


def test_gpt5_search_supported_params(gpt5_config: OpenAIGPT5Config):
    """Test that search models do NOT list reasoning/tool params as supported."""
    supported = gpt5_config.get_supported_openai_params(model="gpt-5-search-api")
    rejected = [
        "logit_bias",
        "modalities",
        "prediction",
        "n",
        "seed",
        "temperature",
        "tools",
        "tool_choice",
        "function_call",
        "functions",
        "parallel_tool_calls",
        "audio",
        "reasoning_effort",
    ]
    for param in rejected:
        assert (
            param not in supported
        ), f"{param} should not be supported for search models"


def test_gpt5_search_has_expected_params(gpt5_config: OpenAIGPT5Config):
    """Test that search models DO list the correct supported params."""
    supported = gpt5_config.get_supported_openai_params(model="gpt-5-search-api")
    expected = [
        "max_tokens",
        "max_completion_tokens",
        "stream",
        "stream_options",
        "web_search_options",
        "service_tier",
        "response_format",
        "user",
        "store",
        "verbosity",
        "extra_headers",
    ]
    for param in expected:
        assert param in supported, f"{param} should be supported for search models"


def test_gpt5_search_maps_max_tokens(config: OpenAIConfig):
    """Test that search models map max_tokens -> max_completion_tokens."""
    params = config.map_openai_params(
        non_default_params={"max_tokens": 200},
        optional_params={},
        model="gpt-5-search-api",
        drop_params=False,
    )
    assert params["max_completion_tokens"] == 200
    assert "max_tokens" not in params


def test_gpt5_search_drops_unsupported_params(config: OpenAIConfig):
    """Test that search models drop unsupported params via map_openai_params."""
    params = config.map_openai_params(
        non_default_params={
            "n": 2,
            "temperature": 0.7,
            "tools": [{"type": "function"}],
        },
        optional_params={},
        model="gpt-5-search-api",
        drop_params=True,
    )
    assert "n" not in params
    assert "temperature" not in params
    assert "tools" not in params


def test_gpt5_chat_strips_reasoning_summary_aliases_after_bridge_check(
    monkeypatch: pytest.MonkeyPatch,
):
    """Non-bridged GPT-5 chat calls strip Responses-only reasoning summary aliases."""
    captured_kwargs = {}

    def fake_openai_completion(**kwargs):
        captured_kwargs.update(kwargs)
        return {}

    monkeypatch.setattr(
        litellm_main.openai_chat_completions,
        "completion",
        fake_openai_completion,
    )

    litellm.completion(
        model="gpt-5",
        messages=[{"role": "user", "content": "ok"}],
        reasoningSummary="auto",
        extra_body={"reasoning_summary": "ignored", "metadata": "ok"},
        api_key="fake-key",
    )

    optional_params = captured_kwargs["optional_params"]
    assert "reasoningSummary" not in optional_params
    assert "reasoning_summary" not in optional_params
    assert optional_params["extra_body"] == {"metadata": "ok"}


def test_reasoning_summary_alias_helpers_preserve_falsy_and_strip_all_aliases():
    optional_params = {"reasoningSummary": False, "reasoning_summary": "ignored"}

    assert peek_reasoning_summary_aliases(optional_params) is False
    stripped, rs_val = strip_reasoning_summary_aliases_from_optional_params(
        optional_params
    )

    assert rs_val is False
    assert stripped == {}

    optional_params = {
        "extra_body": {"reasoningSummary": False, "reasoning_summary": "ignored"}
    }

    assert peek_reasoning_summary_aliases(optional_params) is False
    stripped, rs_val = strip_reasoning_summary_aliases_from_optional_params(
        optional_params
    )

    assert rs_val is False
    assert stripped == {}

    optional_params = {
        "extra_body": {
            "reasoningSummary": "auto",
            "reasoning_summary": "ignored",
            "metadata": "ok",
        }
    }

    assert peek_reasoning_summary_aliases(optional_params) == "auto"
    stripped, rs_val = strip_reasoning_summary_aliases_from_optional_params(
        optional_params
    )

    assert rs_val == "auto"
    assert stripped == {"extra_body": {"metadata": "ok"}}


# GPT-5 unsupported params audit (validated via direct API calls)
def test_gpt5_rejects_params_unsupported_by_openai(config: OpenAIConfig):
    """Params that OpenAI rejects for all GPT-5 reasoning models."""
    rejected_params = [
        "logit_bias",
        "modalities",
        "prediction",
        "audio",
        "web_search_options",
    ]
    for model in ["gpt-5", "gpt-5-mini", "gpt-5-codex", "gpt-5.1", "gpt-5.2"]:
        supported = config.get_supported_openai_params(model=model)
        for param in rejected_params:
            assert (
                param not in supported
            ), f"{param} should not be supported for {model}"


def test_gpt5_1_supports_logprobs_top_p(config: OpenAIConfig):
    """gpt-5.1/5.2 support logprobs, top_p, top_logprobs when reasoning_effort='none'."""
    for model in ["gpt-5.1", "gpt-5.2"]:
        supported = config.get_supported_openai_params(model=model)
        assert "logprobs" in supported, f"logprobs should be supported for {model}"
        assert "top_p" in supported, f"top_p should be supported for {model}"
        assert (
            "top_logprobs" in supported
        ), f"top_logprobs should be supported for {model}"


def test_gpt5_base_does_not_support_logprobs_top_p(config: OpenAIConfig):
    """Base gpt-5/gpt-5-mini do NOT support logprobs, top_p, top_logprobs."""
    for model in ["gpt-5", "gpt-5-mini", "gpt-5-codex"]:
        supported = config.get_supported_openai_params(model=model)
        assert (
            "logprobs" not in supported
        ), f"logprobs should not be supported for {model}"
        assert "top_p" not in supported, f"top_p should not be supported for {model}"
        assert (
            "top_logprobs" not in supported
        ), f"top_logprobs should not be supported for {model}"


def test_gpt5_1_logprobs_passthrough(config: OpenAIConfig):
    """Test that logprobs passes through for gpt-5.1."""
    params = config.map_openai_params(
        non_default_params={"logprobs": True, "top_logprobs": 3},
        optional_params={},
        model="gpt-5.1",
        drop_params=False,
    )
    assert params["logprobs"] is True
    assert params["top_logprobs"] == 3


def test_gpt5_1_top_p_passthrough(config: OpenAIConfig):
    """Test that top_p passes through for gpt-5.1."""
    params = config.map_openai_params(
        non_default_params={"top_p": 0.9},
        optional_params={},
        model="gpt-5.1",
        drop_params=False,
    )
    assert params["top_p"] == 0.9


def test_gpt5_1_logprobs_rejected_with_reasoning_effort(config: OpenAIConfig):
    """logprobs/top_p/top_logprobs are rejected when reasoning_effort != 'none'."""
    for effort in ["low", "medium", "high"]:
        with pytest.raises(litellm.utils.UnsupportedParamsError):
            config.map_openai_params(
                non_default_params={"logprobs": True, "reasoning_effort": effort},
                optional_params={},
                model="gpt-5.1",
                drop_params=False,
            )


def test_gpt5_1_top_p_rejected_with_reasoning_effort(config: OpenAIConfig):
    """top_p is rejected when reasoning_effort != 'none'."""
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={"top_p": 0.9, "reasoning_effort": "high"},
            optional_params={},
            model="gpt-5.1",
            drop_params=False,
        )


def test_gpt5_1_logprobs_dropped_with_reasoning_effort(config: OpenAIConfig):
    """logprobs/top_p are dropped when reasoning_effort != 'none' and drop_params=True."""
    params = config.map_openai_params(
        non_default_params={"logprobs": True, "top_p": 0.9, "reasoning_effort": "high"},
        optional_params={},
        model="gpt-5.1",
        drop_params=True,
    )
    assert "logprobs" not in params
    assert "top_p" not in params
    assert params["reasoning_effort"] == "high"


# ---------------------------------------------------------------------------
# Responses API: GPT-5 temperature validation (#16090)
# ---------------------------------------------------------------------------

from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams


@pytest.fixture()
def responses_config() -> OpenAIResponsesAPIConfig:
    return OpenAIResponsesAPIConfig()


def test_responses_gpt5_drop_temperature(
    responses_config: OpenAIResponsesAPIConfig,
):
    """drop_params=True should silently drop temperature!=1 for gpt-5."""
    params = responses_config.map_openai_params(
        response_api_optional_params=ResponsesAPIOptionalRequestParams(
            temperature=0.5,
        ),
        model="gpt-5",
        drop_params=True,
    )
    assert "temperature" not in params


def test_responses_gpt5_reject_temperature(
    responses_config: OpenAIResponsesAPIConfig,
):
    """Without drop_params, temperature!=1 should raise UnsupportedParamsError."""
    with pytest.raises(litellm.UnsupportedParamsError):
        responses_config.map_openai_params(
            response_api_optional_params=ResponsesAPIOptionalRequestParams(
                temperature=0.5,
            ),
            model="gpt-5",
            drop_params=False,
        )


def test_responses_gpt5_allow_temperature_1(
    responses_config: OpenAIResponsesAPIConfig,
):
    """temperature=1 should always be allowed for gpt-5."""
    params = responses_config.map_openai_params(
        response_api_optional_params=ResponsesAPIOptionalRequestParams(
            temperature=1,
        ),
        model="gpt-5",
        drop_params=False,
    )
    assert params["temperature"] == 1


def test_responses_gpt5_mini_drop_temperature(
    responses_config: OpenAIResponsesAPIConfig,
):
    """gpt-5-mini should also drop temperature!=1."""
    params = responses_config.map_openai_params(
        response_api_optional_params=ResponsesAPIOptionalRequestParams(
            temperature=0.7,
        ),
        model="gpt-5-mini",
        drop_params=True,
    )
    assert "temperature" not in params


def test_responses_gpt5_chat_allow_temperature(
    responses_config: OpenAIResponsesAPIConfig,
):
    """gpt-5-chat models should allow any temperature (not GPT-5 restricted)."""
    params = responses_config.map_openai_params(
        response_api_optional_params=ResponsesAPIOptionalRequestParams(
            temperature=0.3,
        ),
        model="gpt-5-chat-latest",
        drop_params=False,
    )
    assert params["temperature"] == 0.3


def test_responses_gpt51_allow_temperature_no_reasoning(
    responses_config: OpenAIResponsesAPIConfig,
):
    """gpt-5.1 supports reasoning_effort='none'; no reasoning defaults to 'none',
    so temperature should be allowed."""
    params = responses_config.map_openai_params(
        response_api_optional_params=ResponsesAPIOptionalRequestParams(
            temperature=0.5,
        ),
        model="gpt-5.1",
        drop_params=False,
    )
    assert params["temperature"] == 0.5


def test_responses_gpt51_drop_temperature_with_high_effort(
    responses_config: OpenAIResponsesAPIConfig,
):
    """gpt-5.1 with reasoning.effort='high' should drop temperature!=1."""
    params = responses_config.map_openai_params(
        response_api_optional_params=ResponsesAPIOptionalRequestParams(
            temperature=0.5,
            reasoning={"effort": "high"},
        ),
        model="gpt-5.1",
        drop_params=True,
    )
    assert "temperature" not in params


def test_responses_gpt54_allow_temperature_effort_none(
    responses_config: OpenAIResponsesAPIConfig,
):
    """gpt-5.4 with explicit reasoning.effort='none' should allow temperature."""
    params = responses_config.map_openai_params(
        response_api_optional_params=ResponsesAPIOptionalRequestParams(
            temperature=0.7,
            reasoning={"effort": "none"},
        ),
        model="gpt-5.4",
        drop_params=False,
    )
    assert params["temperature"] == 0.7


@pytest.mark.parametrize("model", ["gpt-5.6", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"])
def test_gpt5_6_forwards_reasoning_effort_max_for_the_responses_bridge(config: OpenAIConfig, model: str):
    """A chat request carrying tools or a reasoning summary is converted to /v1/responses further
    down main.py, and that surface accepts max. This runs before litellm has decided to bridge, so
    refusing max here would break the cursor thinking-max shape that works today. Plain chat
    completions still answer max with a provider 400, and the capability list below is what keeps
    the level out of the picker."""
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "max"},
        optional_params={},
        model=model,
        drop_params=False,
    )
    assert params["reasoning_effort"] == "max"


@pytest.mark.parametrize("model", ["gpt-5.6", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"])
def test_gpt5_6_never_advertises_reasoning_effort_max(model: str):
    """/v1/chat/completions answers max with "Unsupported value: 'reasoning_effort' does not support
    'max' with this model. Supported values are: 'none', 'low', 'medium', 'high', and 'xhigh'", so no
    gpt-5.6 entry asserts supports_max_reasoning_effort and the advertised set stops at xhigh."""
    from litellm.litellm_core_utils.reasoning_effort_capability import resolve_supported_reasoning_efforts

    resolved = resolve_supported_reasoning_efforts(litellm.get_model_info(model), deployment_is_mapped=True)
    assert resolved is not None
    assert "max" not in resolved
    assert "xhigh" in resolved


def test_gpt5_6_keeps_reasoning_effort_max_on_the_responses_api(
    responses_config: OpenAIResponsesAPIConfig,
):
    """/v1/responses accepts max for gpt-5.6, and that is the surface the cursor thinking-max
    variant resolves onto, so the responses path keeps carrying the level chat refuses."""
    params = responses_config.map_openai_params(
        response_api_optional_params=ResponsesAPIOptionalRequestParams(
            reasoning={"effort": "max"},
        ),
        model="gpt-5.6",
        drop_params=False,
    )
    assert params["reasoning"] == {"effort": "max"}


def test_gpt5_forwards_levels_the_chat_gate_does_not_own(config: OpenAIConfig):
    """Only xhigh is gated on this surface. max reaches the provider (or the responses bridge) and
    is answered there, which is what happened before per-group capabilities existed."""
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "max"},
        optional_params={},
        model="gpt-5.1",
        drop_params=False,
    )
    assert params["reasoning_effort"] == "max"


def test_gpt5_rejects_xhigh_for_models_without_the_flag(config: OpenAIConfig):
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        config.map_openai_params(
            non_default_params={"reasoning_effort": "xhigh"},
            optional_params={},
            model="gpt-5.1",
            drop_params=False,
        )


def test_gpt5_drops_xhigh_when_requested(config: OpenAIConfig):
    params = config.map_openai_params(
        non_default_params={"reasoning_effort": "xhigh"},
        optional_params={},
        model="gpt-5.1",
        drop_params=True,
    )
    assert "reasoning_effort" not in params


class TestDefaultReasoningEffortGatesSamplingParams:
    """A non-default temperature rides on the effort RESOLVING to "none", which for a request
    that omits reasoning_effort is the model's declared default_reasoning_effort - not on the
    model merely supporting "none". gpt-5.5 and gpt-5.6 support it and do not default to it,
    so reading one fact as the other forwarded temperature=0 and the provider rejected it.

    Every expectation below was measured against the live provider before being pinned here.
    """

    @pytest.mark.parametrize(
        "model, effort, temperature_survives",
        [
            # declares default_reasoning_effort="none": reasoning is off, sampling is free
            ("gpt-5.1", None, True),
            ("gpt-5.2", None, True),
            ("gpt-5.4", None, True),
            ("gpt-5.4-nano", None, True),
            # declares no default: reasoning is active, so the provider takes only temperature=1
            ("gpt-5.5", None, False),
            ("gpt-5.6", None, False),
            ("gpt-5.6-terra", None, False),
            ("gpt-5.6-sol", None, False),
            # an explicit effort always wins over the declared default, both ways
            ("gpt-5.6-terra", "none", True),
            ("gpt-5.6-terra", "medium", False),
            ("gpt-5.1", "medium", False),
        ],
    )
    def test_temperature_follows_the_resolved_effort(self, model, effort, temperature_survives):
        params = {"temperature": 0} if effort is None else {"temperature": 0, "reasoning_effort": effort}
        mapped = OpenAIGPT5Config().map_openai_params(
            non_default_params=params,
            optional_params={},
            model=model,
            drop_params=True,
        )
        assert ("temperature" in mapped) is temperature_survives

    @pytest.mark.parametrize("model, top_p_survives", [("gpt-5.1", True), ("gpt-5.6-terra", False)])
    def test_the_same_rule_gates_top_p(self, model, top_p_survives):
        """top_p/logprobs are gated by the identical condition, so they were identically wrong."""
        mapped = OpenAIGPT5Config().map_openai_params(
            non_default_params={"top_p": 0.5},
            optional_params={},
            model=model,
            drop_params=True,
        )
        assert ("top_p" in mapped) is top_p_survives

    def test_an_undeclared_model_is_refused_rather_than_forwarded(self):
        """Without drop_params the caller gets an actionable 400 naming the remedy, instead of
        the provider's own rejection arriving from an upstream it did not address."""
        with pytest.raises(litellm.utils.UnsupportedParamsError, match="default_reasoning_effort"):
            OpenAIGPT5Config().map_openai_params(
                non_default_params={"temperature": 0},
                optional_params={},
                model="gpt-5.6-terra",
                drop_params=False,
            )


class TestACatalogueOlderThanTheCodeDoesNotStripTemperature:
    """The cost map is fetched from the published branch at import time, so it can be OLDER than
    the code reading it. On such a map every model looks undeclared, and reading that as
    "reasoning is active" silently stripped temperature from the gpt-5.1/5.2/5.4 deployments that
    accept it - a regression caused by data lag rather than by anything about the model.

    Absence of the key only means something once the catalogue is known to carry it at all.
    """

    @staticmethod
    def _map_without_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
        stripped = {
            name: {k: v for k, v in entry.items() if k != "default_reasoning_effort"}
            if isinstance(entry, dict)
            else entry
            for name, entry in litellm.model_cost.items()
        }
        monkeypatch.setattr(litellm, "model_cost", stripped)

    @pytest.mark.parametrize("model", ["gpt-5.1", "gpt-5.2", "gpt-5.4", "gpt-5.4-nano"])
    def test_a_pre_feature_catalogue_keeps_the_answer_it_gave_before(self, monkeypatch, model):
        """These models accept temperature=0, verified against the provider. On a map that predates
        the key they must keep it, exactly as they did before this feature existed."""
        self._map_without_the_key(monkeypatch)

        mapped = OpenAIGPT5Config().map_openai_params(
            non_default_params={"temperature": 0},
            optional_params={},
            model=model,
            drop_params=True,
        )
        assert mapped.get("temperature") == 0

    @pytest.mark.parametrize("model", ["gpt-5.1", "gpt-5.4"])
    def test_the_same_holds_for_the_sampling_params(self, monkeypatch, model):
        self._map_without_the_key(monkeypatch)

        mapped = OpenAIGPT5Config().map_openai_params(
            non_default_params={"top_p": 0.5},
            optional_params={},
            model=model,
            drop_params=True,
        )
        assert mapped.get("top_p") == 0.5

    def test_once_the_catalogue_declares_the_key_the_conservative_answer_returns(self):
        """The bundled map DOES carry the key, so an undeclared model there is a real statement
        that its default is not none, and temperature is dropped."""
        mapped = OpenAIGPT5Config().map_openai_params(
            non_default_params={"temperature": 0},
            optional_params={},
            model="gpt-5.6-terra",
            drop_params=True,
        )
        assert "temperature" not in mapped


def test_gpt_6_astra_takes_the_reasoning_series_request_shape():
    params = litellm.get_optional_params(
        model="gpt-6-astra",
        custom_llm_provider="openai",
        max_tokens=100,
        reasoning_effort="max",
        verbosity="low",
    )
    assert params["max_completion_tokens"] == 100
    assert "max_tokens" not in params
    assert params["reasoning_effort"] == "max"
    assert params["verbosity"] == "low"


@pytest.mark.parametrize(
    ("custom_llm_provider", "level", "advice"),
    [
        ("azure", "none", frozenset(("model_info.reasoning_effort_levels", "model_info.base_model"))),
        ("azure", "xhigh", frozenset(("model_info.reasoning_effort_levels", "model_info.base_model"))),
        ("openai", "xhigh", frozenset(("model_info.reasoning_effort_levels",))),
        ("azure_ai", "xhigh", frozenset(("model_info.reasoning_effort_levels",))),
        ("github_copilot", "xhigh", frozenset()),
    ],
)
def test_a_reasoning_effort_the_level_gate_drops_logs_a_warning_naming_only_the_fixes_its_route_honors(
    caplog: pytest.LogCaptureFixture, custom_llm_provider: str, level: str, advice: frozenset[str]
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        params: Final = litellm.get_optional_params(
            model="gpt-5.6-terra-ptu",
            custom_llm_provider=custom_llm_provider,
            reasoning_effort=level,
            drop_params=True,
        )

    assert "reasoning_effort" not in params
    drop_warnings: Final = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "reasoning_effort" in record.getMessage()
    ]
    assert len(drop_warnings) == 1
    assert repr(level) in drop_warnings[0] and "gpt-5.6-terra-ptu" in drop_warnings[0]
    assert (
        frozenset(
            fragment
            for fragment in ("model_info.reasoning_effort_levels", "model_info.base_model")
            if fragment in drop_warnings[0]
        )
        == advice
    )


def test_a_reasoning_effort_the_level_gate_forwards_logs_no_drop_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        params: Final = litellm.get_optional_params(
            model="gpt-5.6-terra-ptu",
            custom_llm_provider="azure",
            reasoning_effort="medium",
            drop_params=True,
        )

    assert params["reasoning_effort"] == "medium"
    assert not [record for record in caplog.records if "reasoning_effort" in record.getMessage()]


@pytest.mark.parametrize(
    "model",
    ["gpt-7", "openai/gpt-7", "gpt-7-mini", "gpt-8", "gpt-9-pro", "gpt-7-chat-latest", "ft:gpt-7:org:custom:id"],
)
def test_a_gpt_name_the_name_check_does_not_know_sends_max_tokens_as_max_completion_tokens(model: str):
    params: Final = litellm.get_optional_params(model=model, custom_llm_provider="openai", max_tokens=100, stop=["END"])
    assert params["max_completion_tokens"] == 100
    assert "max_tokens" not in params
    assert params["stop"] == ["END"]


@pytest.mark.parametrize(
    "model", ["gpt-4o", "gpt-10", "gpt-35-turbo", "gpt-5-chat-latest", "gpt-chat-latest", "o9-mini"]
)
def test_a_name_outside_the_gpt_5_to_9_id_shape_keeps_max_tokens(model: str):
    params: Final = litellm.get_optional_params(model=model, custom_llm_provider="openai", max_tokens=100)
    assert params["max_tokens"] == 100
    assert "max_completion_tokens" not in params


@pytest.mark.parametrize(
    ("model", "deployment_flag", "sent", "not_sent"),
    [
        ("gpt-5.5", False, "max_completion_tokens", "max_tokens"),
        ("gpt-7", False, "max_completion_tokens", "max_tokens"),
        ("gpt-4o", True, "max_tokens", "max_completion_tokens"),
    ],
)
def test_one_deployments_max_tokens_rename_flag_does_not_change_the_request_of_other_callers(
    model: str, deployment_flag: bool, sent: str, not_sent: str
):
    another_teams_deployment: Final = {"id": "another-teams-deployment", "requires_max_completion_tokens": deployment_flag}
    litellm.register_model(
        {f"openai/{model}": {"litellm_provider": "openai", **shared_backend_model_info(another_teams_deployment)}}
    )

    params: Final = litellm.get_optional_params(model=model, custom_llm_provider="openai", max_tokens=100)

    assert params[sent] == 100, params
    assert not_sent not in params, params


class _ModelListAnswersEverything(OpenAIGPT5Config):
    @classmethod
    def _declared_flag(cls, model: str, key: str) -> bool | None:
        return True

    @classmethod
    def _declared_max_tokens_rename(cls, model: str) -> bool | None:
        return False


def test_model_list_answers_outrank_the_gpt_5_family_defaults():
    def mapped(config: OpenAIGPT5Config) -> dict[str, object]:
        return config.map_openai_params(
            non_default_params={
                "max_tokens": 100,
                "stop": ["END"],
                "logit_bias": {"1": 1},
                "top_p": 0.5,
                "temperature": 0.2,
            },
            optional_params={},
            model="gpt-5",
            drop_params=True,
        )

    assert mapped(OpenAIGPT5Config()) == {"max_completion_tokens": 100}
    assert mapped(_ModelListAnswersEverything()) == {
        "max_tokens": 100,
        "stop": ["END"],
        "logit_bias": {"1": 1},
        "top_p": 0.5,
        "temperature": 0.2,
    }


class _NameCheckOnly:
    @classmethod
    def _declared_flag(cls, model: str, key: str) -> bool | None:
        return None

    @classmethod
    def _declared_max_tokens_rename(cls, model: str) -> bool | None:
        return None


class _OpenAINameCheckOnly(_NameCheckOnly, OpenAIGPT5Config):
    pass


class _AzureNameCheckOnly(_NameCheckOnly, AzureOpenAIGPT5Config):
    pass


class _FoundryNameCheckOnly(_NameCheckOnly, AzureAIGPT5Config):
    pass


def _chat_answers(config: OpenAIGPT5Config, model: str) -> tuple[list[str], dict[str, object]]:
    return (
        sorted(config.get_supported_openai_params(model)),
        config.map_openai_params(
            non_default_params={
                "max_tokens": 100,
                "stop": ["END"],
                "logit_bias": {"1": 1},
                "top_p": 0.5,
                "temperature": 0.2,
                "logprobs": True,
                "top_logprobs": 2,
            },
            optional_params={},
            model=model,
            drop_params=True,
        ),
    )


@pytest.mark.parametrize(
    ("provider", "config", "name_check_only"),
    [
        ("openai", OpenAIGPT5Config(), _OpenAINameCheckOnly()),
        ("azure", AzureOpenAIGPT5Config(), _AzureNameCheckOnly()),
        ("azure_ai", AzureAIGPT5Config(), _FoundryNameCheckOnly()),
    ],
)
def test_model_list_flags_give_every_listed_gpt_5_and_gpt_6_name_the_answer_its_name_already_gave(
    provider: str, config: OpenAIGPT5Config, name_check_only: OpenAIGPT5Config
):
    listed: Final = tuple(
        key.removeprefix(f"{provider}/")
        for key, row in GetModelCostMap.loaded_model_cost_map().items()
        if row.get("litellm_provider") == provider and row.get("mode") in ("chat", "responses")
    )
    family: Final = tuple(name for name in listed if config.is_model_gpt_5_model(name))
    assert len(family) > 10
    assert [name for name in family if _chat_answers(config, name) != _chat_answers(name_check_only, name)] == []
