"""
Perplexity Responses API — OpenAI-compatible.

The only provider quirks:
- cost returned as dict → handled by ResponseAPIUsage.parse_cost validator
- preset models (preset/pro-search) → handled by transform_responses_api_request
- HTTP 200 with status:"failed" → raised as exception in transform_response_api_response

Ref: https://docs.perplexity.ai/api-reference/responses-post
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Final

import httpx
from pydantic import TypeAdapter

from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.responses.transformation import STANDARD_MODE_REASONING_FIELD_VALUES, ReasoningFieldValues
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig, drops_params
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import ResponseInputParam, ResponsesAPIResponse
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders

_DECODED_JSON: Final = TypeAdapter(object)
PERPLEXITY_REASONING_FIELD_VALUES: Final[ReasoningFieldValues] = MappingProxyType(
    {**STANDARD_MODE_REASONING_FIELD_VALUES, "context": frozenset({"auto", "current_turn", "all_turns"})}
)


def is_perplexity_agent_api_model(model: str) -> bool:
    """Agent API ids keep a vendor namespace after litellm's ``perplexity/`` prefix (``perplexity/sonar``,
    ``openai/gpt-5.2``, ``preset/pro-search``), while chat completions ids are one segment (``sonar``)."""
    return "/" in model


class PerplexityResponsesConfig(OpenAIResponsesAPIConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:
        """Ref: https://docs.perplexity.ai/api-reference/responses-post"""
        return [
            "max_output_tokens",
            "stream",
            "temperature",
            "top_p",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "reasoning",
            "instructions",
            "models",
        ]

    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.PERPLEXITY

    def starts_background_runs(self, model: str, api_base: str | None) -> bool:
        return True

    def validate_environment(
        self, headers: dict[str, object], model: str, litellm_params: GenericLiteLLMParams | None
    ) -> dict[str, object]:
        litellm_params = litellm_params or GenericLiteLLMParams()
        api_key: Final = (
            litellm_params.api_key or get_secret_str("PERPLEXITYAI_API_KEY") or get_secret_str("PERPLEXITY_API_KEY")
        )
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def get_complete_url(self, api_base: str | None, litellm_params: Mapping[str, object]) -> str:
        api_base = api_base or get_secret_str("PERPLEXITY_API_BASE") or "https://api.perplexity.ai"
        return join_api_base(api_base, "v1/responses")

    def _ensure_message_type(self, input: str | ResponseInputParam) -> str | ResponseInputParam:
        """Ensure list input items have type='message' (required by Perplexity)."""
        if isinstance(input, str):
            return input
        if isinstance(input, list):
            result: Final[list[Any]] = []
            for item in input:
                if isinstance(item, dict) and "type" not in item:
                    new_item = dict(item)  # convert to plain dict to avoid TypedDict checking
                    new_item["type"] = "message"
                    result.append(new_item)
                else:
                    result.append(item)
            return result
        return input

    def transform_responses_api_request(
        self,
        model: str,
        input: str | ResponseInputParam,
        response_api_optional_request_params: dict[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, object],
    ) -> dict[str, object]:
        """Handle preset/ model prefix: send as {"preset": name} instead of {"model": name}."""
        input = self._ensure_message_type(input)
        if model.startswith("preset/"):
            input = self._validate_input_param(
                self._drop_bridge_minted_items(input), drop_params=drops_params(litellm_params)
            )
            data: Final[dict[str, object]] = {
                "preset": model[len("preset/") :],
                "input": input,
            }
            data.update(response_api_optional_request_params)
            return data
        return super().transform_responses_api_request(
            model=model,
            input=input,
            response_api_optional_request_params=response_api_optional_request_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    def transform_response_api_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        """Check for Perplexity's status:'failed' on HTTP 200 before delegating to base."""
        try:
            raw_response_json = _DECODED_JSON.validate_python(raw_response.json())
        except Exception:
            raw_response_json = None

        if isinstance(raw_response_json, dict) and raw_response_json.get("status") == "failed":
            error: Final = raw_response_json.get("error", {})
            raise BaseLLMException(
                status_code=raw_response.status_code,
                message=error.get("message", "Unknown Perplexity error"),
            )

        return super().transform_response_api_response(
            model=model,
            raw_response=raw_response,
            logging_obj=logging_obj,
        )

    def supports_native_websocket(self) -> bool:
        """Perplexity does not support native WebSocket for Responses API"""
        return False

    def reasoning_field_values(self) -> ReasoningFieldValues:
        return PERPLEXITY_REASONING_FIELD_VALUES

    def ignores_unsupported_reasoning_fields(self) -> bool:
        return True
