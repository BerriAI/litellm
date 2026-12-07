"""
OpenAI-like Responses API transformation.

Base class for JSON-declared providers that support the /v1/responses endpoint.
Inherits everything from OpenAIResponsesAPIConfig; subclasses only override
provider-specific resolution (slug, API key env var, base URL).
"""

from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.responses.codex_compat import (
    has_encrypted_agent_messages,
    normalize_codex_input_items,
)
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders

if TYPE_CHECKING:
    from litellm.types.llms.openai import ResponseInputParam


class OpenAILikeResponsesConfig(OpenAIResponsesAPIConfig):
    """
    Responses API config for OpenAI-compatible providers declared via JSON.

    Concrete per-provider classes are generated dynamically in dynamic_config.py.
    This base provides the three overridable hooks that the dynamic generator
    fills in: custom_llm_provider, validate_environment, get_complete_url.
    """

    @property
    def custom_llm_provider(self) -> str | LlmProviders:
        return "openai_like"

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        litellm_params: GenericLiteLLMParams | None,
    ) -> dict[str, object]:
        litellm_params = litellm_params or GenericLiteLLMParams()
        api_key: Final = litellm_params.api_key or get_secret_str("OPENAI_LIKE_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def get_complete_url(
        self,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        api_base = api_base or get_secret_str("OPENAI_LIKE_API_BASE")
        if not api_base:
            raise ValueError("api_base is required for openai_like provider")
        return join_api_base(api_base, "responses")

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
                        "with encrypted_content that cannot be forwarded to this OpenAI-compatible "
                        "backend. Only plain-text agent_message items can be converted. "
                        "Remove the encrypted item or route this request to a backend that "
                        "natively supports the multi-agent Responses API."
                    ),
                    model=model,
                    llm_provider=str(self.custom_llm_provider),
                )
            converted_input, rewritten_types = normalize_codex_input_items(
                input, keep_encrypted_agent_messages=False
            )
            if rewritten_types:
                verbose_logger.info(
                    "%s: converted Responses API input item type(s) %s to standard messages.",
                    self.custom_llm_provider,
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
