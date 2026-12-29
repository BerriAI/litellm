"""
MiniMax OpenAI transformation config - extends OpenAI chat config for MiniMax's OpenAI-compatible API
"""

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Final

import httpx

import litellm
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import ChatCallTarget
from litellm.llms.minimax.common_utils import minimax_envelope_failure, raise_minimax_error
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolParam

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer
    from litellm.types.utils import ModelResponse


def _supports_reasoning(model: str) -> bool:
    try:
        return litellm.supports_reasoning(model=model, custom_llm_provider="minimax")
    except Exception:
        return False


class MinimaxChatConfig(OpenAIGPTConfig):
    """
    MiniMax OpenAI configuration that extends OpenAIGPTConfig.
    MiniMax provides an OpenAI-compatible API at:
    - International: https://api.minimax.io/v1
    - China: https://api.minimaxi.com/v1

    Supported models:
    - MiniMax-M2.1
    - MiniMax-M2.1-lightning
    - MiniMax-M2
    """

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        """
        Get MiniMax API key from environment or parameters.
        """
        return api_key or get_secret_str("MINIMAX_API_KEY") or litellm.api_key

    @staticmethod
    def get_api_base(
        api_base: str | None = None,
    ) -> str:
        """
        Get MiniMax API base URL.
        Defaults to international endpoint: https://api.minimax.io/v1
        For China, set to: https://api.minimaxi.com/v1
        """
        return api_base or get_secret_str("MINIMAX_API_BASE") or "https://api.minimax.io/v1"

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        """
        Get the complete URL for MiniMax OpenAI API.
        Override to ensure we use MiniMax's endpoint.
        """
        # Get the base URL (either provided or default MiniMax endpoint)
        base_url: Final = self.get_api_base(api_base=api_base).rstrip("/")

        # Ensure it ends with /chat/completions
        if base_url.endswith("/chat/completions"):
            return base_url
        if base_url.endswith("/v1"):
            return join_api_base(base_url, "chat/completions")
        return join_api_base(base_url, "v1/chat/completions")

    def remove_cache_control_flag_from_messages_and_tools(
        self,
        model: str,
        messages: list[AllMessageValues],
        tools: list[ChatCompletionToolParam] | None = None,
    ) -> tuple[list[AllMessageValues], list[ChatCompletionToolParam] | None]:
        """
        Override to preserve cache_control for MiniMax.
        MiniMax supports cache_control - don't strip it.
        """
        # MiniMax supports cache_control, so return messages and tools unchanged
        return messages, tools

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Get supported OpenAI parameters for MiniMax.
        Adds reasoning_split, plus thinking and reasoning_effort when the cost map, or its
        minimax/ fallback rule for unlisted models, says the model supports reasoning.
        """
        reasoning_params: Final = ("thinking", "reasoning_effort") if _supports_reasoning(model) else ()
        return [*super().get_supported_openai_params(model=model), "reasoning_split", *reasoning_params]

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return replace(
            target,
            api_key=target.api_key or get_secret_str("MINIMAX_API_KEY") or litellm.api_key,
            api_base=target.api_base
            or litellm.api_base
            or get_secret_str("MINIMAX_API_BASE")
            or "https://api.minimax.io/v1",
        )

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: "ModelResponse",
        logging_obj: "Logging",
        request_data: dict[str, object],  # mutable-ok: mirrors override contract
        messages: list[AllMessageValues],  # mutable-ok: mirrors override contract
        optional_params: dict[str, object],  # mutable-ok: mirrors override contract
        litellm_params: dict[str, object],  # mutable-ok: mirrors override contract
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> "ModelResponse":
        if raw_response.status_code == 200:
            failure: Final[tuple[int, str] | None] = minimax_envelope_failure(raw_response)
            if failure is not None:
                status_code, message = failure
                raise_minimax_error(status_code, message, model, raw_response)
        return super().transform_response(
            model=model,
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=request_data,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=encoding,
            api_key=api_key,
            json_mode=json_mode,
        )
