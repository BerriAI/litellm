"""
Translate from OpenAI's `/v1/chat/completions` to SGLang's `/v1/chat/completions`
"""

from typing import Final

from litellm.litellm_core_utils.reasoning_effort_utils import reasoning_effort_from_thinking
from litellm.secret_managers.main import get_secret_str

from ...openai.chat.gpt_transformation import OpenAIGPTConfig

# `python -m sglang.launch_server` listens here unless told otherwise
_DEFAULT_API_BASE: Final = "http://127.0.0.1:30000/v1"


class SGLangChatConfig(OpenAIGPTConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: inherited contract
        return [*super().get_supported_openai_params(model), "reasoning_effort", "thinking"]

    def map_openai_params(
        self,
        non_default_params: dict[str, object],  # mutable-ok: inherited contract
        optional_params: dict[str, object],  # mutable-ok: inherited contract
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: inherited contract
        # SGLang takes `reasoning_effort`, not Anthropic's `thinking`
        params: Final = {key: value for key, value in non_default_params.items() if key != "thinking"}
        effort: Final = (
            None
            if "reasoning_effort" in params
            else reasoning_effort_from_thinking(
                non_default_params.get("thinking"), model=model, drop_params=drop_params
            )
        )
        return self._map_openai_params(
            non_default_params=params if effort is None else {**params, "reasoning_effort": effort},
            optional_params=optional_params,
            model=model,
            drop_params=drop_params,
        )

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        resolved_api_base: Final = api_base or get_secret_str("SGLANG_API_BASE") or _DEFAULT_API_BASE
        # SGLang does not require an API key unless the server was started with one
        dynamic_api_key: Final = api_key or get_secret_str("SGLANG_API_KEY") or "fake-api-key"
        return resolved_api_base, dynamic_api_key

    def get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key)
