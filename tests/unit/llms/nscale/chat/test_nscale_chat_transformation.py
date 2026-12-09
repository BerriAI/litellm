import os
from typing import Final
from unittest.mock import patch

import pytest

import litellm
from litellm.llms.nscale.chat.transformation import NscaleConfig


class TestNscaleConfig:
    def setup_method(self):
        self.config = NscaleConfig()

    def test_custom_llm_provider(self):
        """Test that custom_llm_provider returns the correct value"""
        assert self.config.custom_llm_provider == "nscale"

    def test_get_api_key(self):
        """Test that get_api_key returns the correct API key"""
        # Test with provided API key
        assert self.config.get_api_key("test-key") == "test-key"

        # Test with environment variable
        with patch(
            "litellm.llms.nscale.chat.transformation.get_secret_str",
            return_value="env-key",
        ):
            assert self.config.get_api_key() == "env-key"

        # Test with patching environment variable
        with patch.dict(os.environ, {"NSCALE_API_KEY": "env-key"}):
            assert self.config.get_api_key() == "env-key"

    def test_get_api_base(self):
        """Test that get_api_base returns the correct API base URL"""
        # Test with provided API base
        assert self.config.get_api_base("https://custom-base.com") == "https://custom-base.com"

        # Test with environment variable
        with patch(
            "litellm.llms.nscale.chat.transformation.get_secret_str",
            return_value="https://env-base.com",
        ):
            assert self.config.get_api_base() == "https://env-base.com"

        # Test with default API base
        with patch("litellm.llms.nscale.chat.transformation.get_secret_str", return_value=None):
            assert self.config.get_api_base() == NscaleConfig.API_BASE_URL


def test_nscale_forwards_documented_tool_and_sampling_params() -> None:
    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }
    ]
    requested: Final = {
        "tools": tools,
        "tool_choice": "auto",
        "parallel_tool_calls": False,
        "max_completion_tokens": 64,
        "seed": 7,
        "stream_options": {"include_usage": True},
    }

    optional_params: Final = litellm.get_optional_params(
        model="Qwen/Qwen3.8-27B", custom_llm_provider="nscale", drop_params=True, **requested
    )

    forwarded: Final = {name: value for name, value in optional_params.items() if name in requested}
    assert forwarded == requested, f"nscale dropped or rewrote documented params: {optional_params}"


def test_nscale_still_rejects_params_missing_from_its_request_schema() -> None:
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.get_optional_params(
            model="Qwen/Qwen3.8-27B", custom_llm_provider="nscale", web_search_options={"search_context_size": "low"}
        )


_FUNCTION_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
}


@pytest.mark.parametrize(
    ("tools", "expected_tools"),
    [
        ([], None),
        ([{"type": "custom", "custom": {"name": "shell"}}], None),
        ([{"type": "web_search_preview"}, _FUNCTION_TOOL], [_FUNCTION_TOOL]),
    ],
)
def test_nscale_drop_params_keeps_only_function_tools(
    tools: list[dict[str, object]], expected_tools: list[dict[str, object]] | None
) -> None:
    optional_params: Final = litellm.get_optional_params(
        model="Qwen/Qwen3.8-27B",
        custom_llm_provider="nscale",
        drop_params=True,
        tools=tools,
        tool_choice="auto",
        parallel_tool_calls=False,
        seed=7,
    )

    assert optional_params.get("tools") == expected_tools
    assert ("tool_choice" in optional_params) == (expected_tools is not None)
    assert ("parallel_tool_calls" in optional_params) == (expected_tools is not None)
    assert optional_params["seed"] == 7


@pytest.mark.parametrize(
    "tools",
    [
        [],
        [{"type": "custom", "custom": {"name": "shell"}}],
        [{"function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}],
        [_FUNCTION_TOOL, {"type": "web_search_preview"}],
    ],
)
def test_nscale_rejects_tools_that_are_not_explicit_function_tools_without_drop_params(
    tools: list[dict[str, object]],
) -> None:
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.get_optional_params(model="Qwen/Qwen3.8-27B", custom_llm_provider="nscale", tools=tools)


def test_nscale_drop_params_drops_a_tool_with_no_type() -> None:
    untyped_tool: Final = {"function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}

    optional_params: Final = litellm.get_optional_params(
        model="Qwen/Qwen3.8-27B",
        custom_llm_provider="nscale",
        drop_params=True,
        tools=[untyped_tool, _FUNCTION_TOOL],
    )

    assert optional_params["tools"] == [_FUNCTION_TOOL]


@pytest.mark.parametrize("tool_choice", [{"type": "function", "function": {"name": "get_weather"}}, "required"])
def test_nscale_drop_params_keeps_a_choice_the_kept_tools_can_honor(tool_choice: str | dict[str, object]) -> None:
    optional_params: Final = litellm.get_optional_params(
        model="Qwen/Qwen3.8-27B",
        custom_llm_provider="nscale",
        drop_params=True,
        tools=[{"type": "custom", "custom": {"name": "shell"}}, _FUNCTION_TOOL],
        tool_choice=tool_choice,
    )

    assert optional_params["tools"] == [_FUNCTION_TOOL]
    assert optional_params["tool_choice"] == tool_choice


@pytest.mark.parametrize(
    "tool_choice",
    [{"type": "custom", "custom": {"name": "shell"}}, {"type": "function", "function": {"name": "shell"}}],
)
def test_nscale_drop_params_sends_no_tools_when_the_forced_tool_was_dropped(tool_choice: dict[str, object]) -> None:
    optional_params: Final = litellm.get_optional_params(
        model="Qwen/Qwen3.8-27B",
        custom_llm_provider="nscale",
        drop_params=True,
        tools=[{"type": "custom", "custom": {"name": "shell"}}, _FUNCTION_TOOL],
        tool_choice=tool_choice,
        parallel_tool_calls=False,
    )

    assert not {"tools", "tool_choice", "parallel_tool_calls"} & optional_params.keys()


def test_nscale_drop_params_sends_no_tools_when_the_forced_function_is_not_among_the_tools() -> None:
    optional_params: Final = litellm.get_optional_params(
        model="Qwen/Qwen3.8-27B",
        custom_llm_provider="nscale",
        drop_params=True,
        tools=[_FUNCTION_TOOL],
        tool_choice={"type": "function", "function": {"name": "not_a_tool"}},
        parallel_tool_calls=False,
    )

    assert not {"tools", "tool_choice", "parallel_tool_calls"} & optional_params.keys()


def test_nscale_forwards_a_forced_function_that_is_not_among_the_tools_without_drop_params() -> None:
    tool_choice: Final = {"type": "function", "function": {"name": "not_a_tool"}}
    optional_params: Final = litellm.get_optional_params(
        model="Qwen/Qwen3.8-27B",
        custom_llm_provider="nscale",
        tools=[_FUNCTION_TOOL],
        tool_choice=tool_choice,
    )

    assert optional_params["tools"] == [_FUNCTION_TOOL]
    assert optional_params["tool_choice"] == tool_choice


@pytest.mark.parametrize("tool_choice", ["", "get_weather"])
def test_nscale_drop_params_sends_no_tools_when_the_choice_is_not_one_nscale_accepts(tool_choice: str) -> None:
    optional_params: Final = litellm.get_optional_params(
        model="Qwen/Qwen3.8-27B",
        custom_llm_provider="nscale",
        drop_params=True,
        tools=[_FUNCTION_TOOL],
        tool_choice=tool_choice,
        max_tokens=100,
    )

    assert optional_params["max_tokens"] == 100
    assert not {"tools", "tool_choice", "parallel_tool_calls"} & optional_params.keys()


def test_nscale_drop_params_drops_a_function_tool_with_no_name() -> None:
    optional_params: Final = litellm.get_optional_params(
        model="Qwen/Qwen3.8-27B",
        custom_llm_provider="nscale",
        drop_params=True,
        tools=[{"type": "function", "function": {"parameters": {"type": "object", "properties": {}}}}, _FUNCTION_TOOL],
    )

    assert optional_params["tools"] == [_FUNCTION_TOOL]


def test_nscale_drop_params_drops_tool_settings_sent_without_tools() -> None:
    optional_params: Final = litellm.get_optional_params(
        model="Qwen/Qwen3.8-27B",
        custom_llm_provider="nscale",
        drop_params=True,
        tool_choice="auto",
        parallel_tool_calls=False,
        max_tokens=100,
    )

    assert optional_params["max_tokens"] == 100
    assert not {"tools", "tool_choice", "parallel_tool_calls"} & optional_params.keys()


@pytest.mark.parametrize(
    ("param", "value"),
    [
        ("seed", 7.5),
        ("seed", "7"),
        ("seed", True),
        ("max_completion_tokens", 0),
        ("max_completion_tokens", "5"),
        ("seed", 2**70),
        ("max_completion_tokens", 2**70),
        ("parallel_tool_calls", "yes"),
    ],
)
def test_nscale_drop_params_drops_a_value_nscale_rejects(param: str, value: object) -> None:
    optional_params: Final = litellm.get_optional_params(
        model="Qwen/Qwen3.8-27B", custom_llm_provider="nscale", drop_params=True, temperature=0.5, **{param: value}
    )

    assert param not in optional_params
    assert optional_params["temperature"] == 0.5


@pytest.mark.parametrize(("param", "value"), [("seed", 7.5), ("max_completion_tokens", 0)])
def test_nscale_forwards_a_value_nscale_rejects_without_drop_params(param: str, value: object) -> None:
    optional_params: Final = litellm.get_optional_params(
        model="Qwen/Qwen3.8-27B", custom_llm_provider="nscale", **{param: value}
    )

    assert optional_params[param] == value


@pytest.mark.parametrize(
    "function",
    [
        {"name": "get weather"},
        {"name": "a" * 65},
        {"name": "get_weather", "description": 5},
        {"name": "get_weather", "strict": "yes"},
    ],
)
def test_nscale_drop_params_drops_a_function_tool_nscale_rejects(function: dict[str, object]) -> None:
    optional_params: Final = litellm.get_optional_params(
        model="Qwen/Qwen3.8-27B",
        custom_llm_provider="nscale",
        drop_params=True,
        tools=[_FUNCTION_TOOL, {"type": "function", "function": function}],
    )

    assert optional_params["tools"] == [_FUNCTION_TOOL]
