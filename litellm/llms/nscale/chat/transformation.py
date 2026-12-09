from typing import Final

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.secret_managers.main import get_secret_str

_TOOL_PARAMS: Final = frozenset({"tools", "tool_choice", "parallel_tool_calls"})
_TOOLS_ADAPTER: Final = TypeAdapter(list[dict[str, object]])
_PARAMS_ADAPTER: Final = TypeAdapter(dict[str, object])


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
        if "tools" not in mapped or not (litellm.drop_params is True or drop_params):
            return mapped
        try:
            tools: Final = _TOOLS_ADAPTER.validate_python(mapped["tools"])
        except ValidationError:
            return mapped
        function_tools: Final = [tool for tool in tools if tool.get("type") == "function"]
        dropped: Final = frozenset[str]() if function_tools else _TOOL_PARAMS
        kept: Final = {name: value for name, value in mapped.items() if name not in dropped}
        return {**kept, "tools": function_tools} if function_tools else kept
