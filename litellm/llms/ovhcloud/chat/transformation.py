"""
Support for OVHCloud AI Endpoints `/v1/chat/completions` endpoint.

Our unified API follows the OpenAI standard.
More information on our website: https://endpoints.ai.cloud.ovh.net
"""

from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import httpx2 as httpx

import litellm
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException, ChatCallTarget
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.llms.ovhcloud.utils import OVHCloudException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues


class OVHCloudChatConfig(OpenAIGPTConfig):
    @property
    def custom_llm_provider(self) -> str | None:
        return "ovhcloud"

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        base_url: Final = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1" if api_base is None else api_base
        return join_api_base(base_url, "chat/completions")

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return OVHCloudException(
            message=error_message,
            status_code=status_code,
            headers=headers,
        )

    def map_openai_params(
        self,
        non_default_params: dict[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        mapped_openai_params: Final = super().map_openai_params(non_default_params, optional_params, model, drop_params)
        return mapped_openai_params

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict[str, object]:
        extra_body: Final = optional_params.pop("extra_body", {})
        response: Final = super().transform_request(model, messages, optional_params, litellm_params, headers)
        response.update(extra_body)
        return response

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return replace(
            target,
            api_key=target.api_key or litellm.ovhcloud_key or get_secret_str("OVHCLOUD_API_KEY") or litellm.api_key,
            api_base=target.api_base
            or litellm.api_base
            or get_secret_str("OVHCLOUD_API_BASE")
            or "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
        )
