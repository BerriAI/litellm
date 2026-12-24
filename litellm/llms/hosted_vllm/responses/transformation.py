"""
Responses API transformation for Hosted VLLM provider.

vLLM natively supports the OpenAI-compatible /v1/responses endpoint,
so this config enables direct routing instead of falling back to
the chat completions → responses conversion pipeline.
"""

from collections.abc import Mapping
from typing import Final

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.responses.codex_compat import (
    has_encrypted_agent_messages,
    normalize_codex_input_items,
)
from litellm.llms.openai.responses.instruction_items import SystemItemPlacement
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import ResponseInputParam
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders
from litellm.utils import declares_system_first, deployment_model_info


class HostedVLLMResponsesAPIConfig(OpenAIResponsesAPIConfig):
    """
    Configuration for Hosted VLLM Responses API support.

    Extends OpenAI's config since vLLM follows OpenAI's API spec,
    but uses HOSTED_VLLM_API_BASE for the base URL and defaults
    to "fake-api-key" when no API key is provided (vLLM does not
    require authentication by default).
    """

    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.HOSTED_VLLM

    def validate_environment(
        self,
        headers: dict[str, str],
        model: str,
        litellm_params: GenericLiteLLMParams | None,
    ) -> dict[str, str]:
        litellm_params = litellm_params or GenericLiteLLMParams()
        api_key: Final = (
            litellm_params.api_key or get_secret_str("HOSTED_VLLM_API_KEY") or "fake-api-key"
        )  # vllm does not require an api key
        headers.update(
            {
                "Authorization": f"Bearer {api_key}",
            }
        )
        return headers

    def get_complete_url(
        self,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        api_base = api_base or get_secret_str("HOSTED_VLLM_API_BASE")

        if api_base is None:
            raise ValueError(
                "api_base not set for Hosted VLLM responses API. "
                "Set via api_base parameter or HOSTED_VLLM_API_BASE environment variable"
            )

        # Remove trailing slashes
        api_base = api_base.rstrip("/")

        # If api_base already ends with /v1, append /responses
        # Otherwise append /v1/responses
        if api_base.endswith("/v1"):
            return join_api_base(api_base, "responses")

        return join_api_base(api_base, "v1/responses")

    def _system_item_placement(
        self,
        model: str,
        input: str | ResponseInputParam,
        request_params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
    ) -> SystemItemPlacement | None:
        declared_system_first: Final = declares_system_first(
            model, self.custom_llm_provider.value, deployment_model_info(litellm_params)
        )
        return "instruction_items_into_instructions" if declared_system_first else None

    def supports_native_websocket(self) -> bool:
        """Hosted vLLM does not support native WebSocket for Responses API"""
        return False

    def transform_responses_api_request(
        self,
        model: str,
        input: "str | ResponseInputParam",
        response_api_optional_request_params: dict[str, object],  # mutable-ok: signature fixed by override contract
        litellm_params: GenericLiteLLMParams,
        headers: dict,  # mutable-ok: same
    ) -> dict[str, object]:  # mutable-ok: same
        if litellm_params.convert_agent_messages:
            if has_encrypted_agent_messages(input):
                import litellm

                raise litellm.BadRequestError(
                    message=(
                        "convert_agent_messages=True: input contains an agent_message item "
                        "with encrypted_content that cannot be forwarded to hosted_vllm. "
                        "Only plain-text agent_message items can be converted. "
                        "Remove the encrypted item or route this request to a backend that "
                        "natively supports the multi-agent Responses API."
                    ),
                    model=model,
                    llm_provider="hosted_vllm",
                )
            converted_input, rewritten_types = normalize_codex_input_items(
                input, keep_encrypted_agent_messages=False
            )
            if rewritten_types:
                verbose_logger.info(
                    "hosted_vllm: converted Responses API input item type(s) %s to standard messages.",
                    rewritten_types,
                )
            input = converted_input
        return super().transform_responses_api_request(
            model=model,
            input=input,
            response_api_optional_request_params=response_api_optional_request_params,
            litellm_params=litellm_params,
            headers=headers,
        )
