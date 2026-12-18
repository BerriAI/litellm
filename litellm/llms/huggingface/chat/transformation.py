import logging
import os
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final

import httpx

import litellm
from litellm.litellm_core_utils.prompt_templates.common_utils import tool_reference_parts_as_text_in_tool_messages
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import ChatCallTarget
from litellm.types.llms.openai import AllMessageValues, ChatCompletionRequest

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

    LoggingClass = LiteLLMLoggingObj
else:
    LoggingClass = Any

from litellm.llms.base_llm.chat.transformation import BaseLLMException

from ...openai.chat.gpt_transformation import OpenAIGPTConfig
from ..common_utils import HuggingFaceError, fetch_inference_provider_mapping

logger: Final = logging.getLogger(__name__)

BASE_URL: Final = "https://router.huggingface.co"


def _api_base_from_env() -> str | None:
    return os.getenv("HF_API_BASE") or os.getenv("HUGGINGFACE_API_BASE")


def _build_chat_completion_url(model_url: str) -> str:
    # Strip trailing /
    model_url = model_url.rstrip("/")

    # Append /chat/completions if not already present
    if model_url.endswith("/v1"):
        model_url = join_api_base(model_url, "chat/completions")

    # Append /v1/chat/completions if not already present
    if not model_url.endswith("/chat/completions"):
        model_url = join_api_base(model_url, "v1/chat/completions")

    return model_url


class HuggingFaceChatConfig(OpenAIGPTConfig):
    """
    Reference: https://huggingface.co/docs/huggingface_hub/guides/inference
    """

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        default_headers: Final = {
            "content-type": "application/json",
        }
        if api_key is not None:
            default_headers["Authorization"] = f"Bearer {api_key}"

        headers = {**headers, **default_headers}

        return headers

    def get_error_class(self, error_message: str, status_code: int, headers: dict | httpx.Headers) -> BaseLLMException:
        return HuggingFaceError(status_code=status_code, message=error_message, headers=headers)

    def get_base_url(self, model: str, base_url: str | None) -> str | None:
        """
        Get the API base for the Huggingface API.

        Do not add the chat/embedding/rerank extension here. Let the handler do this.
        """
        if model.startswith(("http://", "https://")):
            base_url = model
        elif base_url is None:
            base_url = os.getenv("HF_API_BASE") or os.getenv("HUGGINGFACE_API_BASE", "")
        return base_url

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
        Get the complete URL for the API call.
        For provider-specific routing through huggingface
        """
        # Check if api_base is provided
        if api_base is not None:
            complete_url = api_base
            complete_url = _build_chat_completion_url(complete_url)
        elif env_api_base := _api_base_from_env():
            complete_url = env_api_base
        elif model.startswith(("http://", "https://")):
            complete_url = model
            complete_url = _build_chat_completion_url(complete_url)
        # Default construction with provider
        else:
            # Parse provider and model
            complete_url = "https://router.huggingface.co/v1/chat/completions"
            first_part, remaining = model.split("/", 1)
            if "/" in remaining:
                provider: Final = first_part
                if provider == "hf-inference":
                    route = f"{provider}/models/{model}/v1/chat/completions"
                elif provider == "novita":
                    route = f"{provider}/v3/openai/chat/completions"
                elif provider == "fireworks-ai":
                    route = f"{provider}/inference/v1/chat/completions"
                else:
                    route = f"{provider}/v1/chat/completions"
                complete_url = f"{BASE_URL}/{route}"
        # Ensure URL doesn't end with a slash
        complete_url = complete_url.rstrip("/")
        return complete_url

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        lacks_explicit_api_base: Final = not litellm_params.get("api_base")
        if not lacks_explicit_api_base or _api_base_from_env():
            endpoint_messages: Final = (
                self._transform_messages(messages=messages, model=model)
                if lacks_explicit_api_base
                else tool_reference_parts_as_text_in_tool_messages(messages)
            )
            return dict(ChatCompletionRequest(model=model, messages=endpoint_messages, **optional_params))
        if "max_retries" in optional_params:
            logger.warning("`max_retries` is not supported. It will be ignored.")
            optional_params.pop("max_retries", None)
        first_part, remaining = model.split("/", 1)
        mapped_model = model
        if "/" in remaining:
            provider: Final = first_part
            model_id: Final = remaining
            provider_mapping = fetch_inference_provider_mapping(model_id)
            if provider not in provider_mapping:
                raise HuggingFaceError(
                    message=f"Model {model_id} is not supported for provider {provider}",
                    status_code=404,
                    headers={},
                )
            provider_mapping = provider_mapping[provider]
            if provider_mapping["status"] == "staging":
                logger.warning(
                    "Model %s is in staging mode for provider %s. Meant for test purposes only.", model_id, provider
                )
            mapped_model = provider_mapping["providerId"]

        messages = self._transform_messages(messages=messages, model=mapped_model)
        return dict(ChatCompletionRequest(model=mapped_model, messages=messages, **optional_params))

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return replace(
            target,
            api_key=target.api_key
            or litellm.huggingface_key
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_API_KEY")
            or litellm.api_key,
            headers=target.headers or litellm.headers,
        )
