"""
Support for OpenAI's `/v1/chat/completions` endpoint.

Calls done in OpenAI/openai.py as Vercel AI Gateway is openai-compatible.

Docs: https://vercel.com/docs/ai-gateway
"""

from collections.abc import Mapping, Sequence
from typing import Final

import httpx2 as httpx
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues

from ...openai.chat.gpt_transformation import OpenAIGPTConfig, names_claude
from ..common_utils import VercelAIGatewayException


class _VercelAIGatewayModel(TypedDict):
    id: ReadOnly[str]


class _VercelAIGatewayModelList(TypedDict):
    data: ReadOnly[Sequence[_VercelAIGatewayModel]]


class VercelAIGatewayConfig(OpenAIGPTConfig):
    @property
    def custom_llm_provider(self) -> str | None:
        return "vercel_ai_gateway"

    def get_supported_openai_params(self, model: str) -> list[str]:
        base_params: Final = super().get_supported_openai_params(model)
        if "extra_body" not in base_params:
            base_params.append("extra_body")
        return base_params

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        api_base = api_base or get_secret_str("VERCEL_AI_GATEWAY_API_BASE") or "https://ai-gateway.vercel.sh/v1"
        user_api_key = api_key or get_secret_str("VERCEL_AI_GATEWAY_API_KEY") or get_secret_str("VERCEL_OIDC_TOKEN")
        return api_base, user_api_key

    def get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str | None, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key)

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
    ) -> dict:
        mapped_openai_params: Final = super().map_openai_params(non_default_params, optional_params, model, drop_params)

        # Vercel AI Gateway-only parameters
        extra_body: Final = {}
        provider_options: Final = non_default_params.pop("providerOptions", None)

        if provider_options is not None:
            extra_body["providerOptions"] = provider_options

        mapped_openai_params["extra_body"] = extra_body  # openai client supports `extra_body` param
        return mapped_openai_params

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        headers: dict[str, object],
    ) -> dict:
        """
        Transform the overall request to be sent to the API.

        Returns:
            dict: The transformed request. Sent as the body of the API call.
        """
        return super().transform_request(model, messages, optional_params, litellm_params, headers)

    def translates_prompt_cache_breakpoint_to_cache_control(
        self, model: str, litellm_params: Mapping[str, object]
    ) -> bool:
        return names_claude(model, litellm_params)

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return VercelAIGatewayException(
            message=error_message,
            status_code=status_code,
            headers=headers,
        )

    def get_models(self, api_key: str | None = None, api_base: str | None = None) -> list[str]:
        api_base, _ = self._get_openai_compatible_provider_info(api_base, api_key)

        if api_base is None:
            api_base = "https://ai-gateway.vercel.sh/v1"

        models_url: Final = join_api_base(api_base, "models")
        response: Final = litellm.module_level_client.get(url=models_url)

        if response.status_code != 200:
            raise Exception(f"Failed to get models: {response.text}")

        models: Final[_VercelAIGatewayModelList] = response.json()
        return [model["id"] for model in models["data"]]
