from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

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


_CHOICE_ADAPTER: Final = TypeAdapter(_ForcedChoice)
_KEPT_TOOLS_ADAPTER: Final = TypeAdapter(tuple[_ForcedChoice, ...])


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


def _names_a_kept_tool(choice: _ForcedChoice, function_tools: Sequence[Mapping[str, object]]) -> bool:
    try:
        kept: Final = _KEPT_TOOLS_ADAPTER.validate_python(function_tools)
    except ValidationError:
        return True
    kept_names: Final = frozenset(tool.function.name for tool in kept if tool.function is not None)
    return choice.type == "function" and choice.function is not None and choice.function.name in kept_names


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
        if "tools" not in mapped:
            return mapped
        tools: Final = _parsed_tools(mapped["tools"])
        function_tools: Final = [tool for tool in tools or () if tool.get("type") == "function"]
        only_function_tools: Final = tools is not None and len(function_tools) == len(tools) > 0
        if not (litellm.drop_params is True or drop_params):
            if only_function_tools:
                return mapped
            raise UnsupportedParamsError(
                message='nscale only supports a non-empty tools list where every tool has type "function". '
                "Set drop_params to true to drop the other tools.",
                model=model,
                llm_provider="nscale",
            )
        if not function_tools:
            return {name: value for name, value in mapped.items() if name not in _TOOL_PARAMS}
        choice: Final = _forced_choice(mapped.get("tool_choice"))
        if choice is None or _names_a_kept_tool(choice, function_tools):
            return {**mapped, "tools": function_tools}
        if choice.type == "mcp":
            return {
                name: function_tools if name == "tools" else value
                for name, value in mapped.items()
                if name != "tool_choice"
            }
        return {name: value for name, value in mapped.items() if name not in _TOOL_PARAMS}
