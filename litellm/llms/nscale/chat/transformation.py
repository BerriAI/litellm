from collections.abc import Callable, Mapping
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, StrictBool, TypeAdapter, ValidationError

import litellm
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.allowed_tools_tool_choice import HostedMcpToolHandling
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.secret_managers.main import get_secret_str

_TOOL_PARAMS: Final = frozenset({"tools", "tool_choice", "parallel_tool_calls"})
_TOOLS_ADAPTER: Final = TypeAdapter(list[dict[str, object]])
_PARAMS_ADAPTER: Final = TypeAdapter(dict[str, object])


class _ForcedFunction(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str | None = None


class _ForcedChoice(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str | None = None
    function: _ForcedFunction | None = None


class _SendableFunction(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    description: str | None = None
    strict: StrictBool | None = None


class _SendableTool(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str
    function: _SendableFunction


_CHOICE_ADAPTER: Final = TypeAdapter(_ForcedChoice)
_SENDABLE_TOOL_ADAPTER: Final = TypeAdapter(_SendableTool)
_INT64_LIMIT: Final = 2**63
_UNFORCED_CHOICES: Final = frozenset({"auto", "none", "required"})


def _parsed_tools(raw: object) -> list[dict[str, object]] | None:  # mutable-ok: pydantic returns the parsed JSON array
    try:
        return _TOOLS_ADAPTER.validate_python(raw)
    except ValidationError:
        return None


def _forced_choice(tool_choice: object) -> _ForcedChoice | None:
    try:
        return _CHOICE_ADAPTER.validate_python(tool_choice)
    except ValidationError:
        return None


def _function_name(tool: Mapping[str, object]) -> str | None:
    """Name of a function tool every Nscale model accepts, None for any other tool."""
    try:
        parsed: Final = _SENDABLE_TOOL_ADAPTER.validate_python(tool)
    except ValidationError:
        return None
    return parsed.function.name if parsed.type == "function" else None


def _without_tool_params(params: Mapping[str, object]) -> dict[str, object]:  # mutable-ok: returned as optional_params
    return {name: value for name, value in params.items() if name not in _TOOL_PARAMS}


def _droppable_tool_params_dropped(
    params: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: returned as optional_params
    """Keep the tool params Nscale accepts and drop the rest, sending no tools when a forced choice cannot be honored."""
    named_tools: Final = [tool for tool in _parsed_tools(params.get("tools")) or () if _function_name(tool) is not None]
    if not named_tools:
        return _without_tool_params(params)
    kept: Final = {**params, "tools": named_tools}
    tool_choice: Final = params.get("tool_choice")
    if tool_choice is None or (isinstance(tool_choice, str) and tool_choice in _UNFORCED_CHOICES):
        return kept
    choice: Final = _forced_choice(tool_choice)
    if choice is None:
        return _without_tool_params(params)
    if choice.type == "mcp":
        return {name: value for name, value in kept.items() if name != "tool_choice"}
    forced_name: Final = choice.function.name if choice.type == "function" and choice.function is not None else None
    if forced_name is not None and forced_name in {_function_name(tool) for tool in named_tools}:
        return kept
    return _without_tool_params(params)


def _is_int64(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and -_INT64_LIMIT <= value < _INT64_LIMIT


def _is_positive_int64(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 < value < _INT64_LIMIT


def _is_boolean(value: object) -> bool:
    return isinstance(value, bool)


_ACCEPTED_VALUE: Final[Mapping[str, Callable[[object], bool]]] = {
    "seed": _is_int64,
    "max_completion_tokens": _is_positive_int64,
    "parallel_tool_calls": _is_boolean,
}


def _rejected_values_dropped(
    params: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: returned as optional_params
    """Drop the newly forwarded params whose value Nscale answers with a 400, as drop_params did before they were supported."""
    return {
        name: value for name, value in params.items() if name not in _ACCEPTED_VALUE or _ACCEPTED_VALUE[name](value)
    }


class NscaleConfig(OpenAIGPTConfig):
    """
    Reference: Nscale is OpenAI compatible.
    API Key: NSCALE_API_KEY
    Default API Base: https://inference.api.nscale.com/v1
    """

    API_BASE_URL = "https://inference.api.nscale.com/v1"

    @property
    def custom_llm_provider(self) -> str | None:
        return "nscale"

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        return api_key or get_secret_str("NSCALE_API_KEY")

    @staticmethod
    def get_api_base(api_base: str | None = None) -> str | None:
        return api_base or get_secret_str("NSCALE_API_BASE") or NscaleConfig.API_BASE_URL

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        # This method is called by get_llm_provider to resolve api_base and api_key
        resolved_api_base: Final = NscaleConfig.get_api_base(api_base)
        resolved_api_key: Final = NscaleConfig.get_api_key(api_key)
        return resolved_api_base, resolved_api_key

    def get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str | None, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key)

    def get_supported_openai_params(self, model: str) -> list[str]:
        return [
            "max_tokens",
            "max_completion_tokens",
            "n",
            "temperature",
            "top_p",
            "stream",
            "stream_options",
            "logprobs",
            "top_logprobs",
            "frequency_penalty",
            "presence_penalty",
            "response_format",
            "stop",
            "logit_bias",
            "seed",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
        ]

    def hosted_mcp_tool_handling(self, model: str) -> HostedMcpToolHandling:
        return "drops"

    def map_openai_params(
        self,
        non_default_params: dict[str, object],  # mutable-ok: must match the base class signature
        optional_params: dict[str, object],  # mutable-ok: must match the base class signature
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: must match the base class signature
        mapped: Final = _PARAMS_ADAPTER.validate_python(
            super().map_openai_params(  # pyright: ignore[reportUnknownMemberType]  # base class returns a bare dict
                non_default_params, optional_params, model, drop_params
            )
        )
        if litellm.drop_params is True or drop_params:
            return _droppable_tool_params_dropped(_rejected_values_dropped(mapped))
        if "tools" not in mapped:
            return mapped
        tools: Final = _parsed_tools(mapped["tools"])
        if tools and all(tool.get("type") == "function" for tool in tools):
            return mapped
        raise UnsupportedParamsError(
            message='nscale only supports a non-empty tools list where every tool has type "function". '
            "Set drop_params to true to drop the other tools.",
            model=model,
            llm_provider="nscale",
        )
