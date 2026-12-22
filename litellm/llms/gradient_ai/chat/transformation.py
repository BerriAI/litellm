from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Final, Literal

import litellm
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import allowed_openai_param_names, drops_unsupported_params
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import ChatCallTarget
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import (
    AllMessageValues,
)

from ...openai_like.chat.transformation import OpenAILikeChatConfig

# Default GradientAI endpoint
GRADIENT_AI_SERVERLESS_ENDPOINT: Final = "https://inference.do-ai.run"
SERVERLESS_ONLY_PARAMS: Final = ("seed", "tool_choice", "tools")


def _agent_endpoint(api_base: object) -> str | None:
    for candidate in (api_base, get_secret_str("GRADIENT_AI_AGENT_ENDPOINT")):
        endpoint = candidate.rstrip("/") if isinstance(candidate, str) else ""
        if endpoint and endpoint != GRADIENT_AI_SERVERLESS_ENDPOINT:
            return endpoint
    return None


def _params_for_endpoint(
    model: str, api_base: str | None, optional_params: Mapping[str, object], litellm_params: Mapping[str, object]
) -> Mapping[str, object]:
    allowed: Final = allowed_openai_param_names(litellm_params.get("allowed_openai_params"))
    unsupported: Final = [
        param for param in SERVERLESS_ONLY_PARAMS if param in optional_params and param not in allowed
    ]
    if not unsupported or _agent_endpoint(api_base) is None:
        return optional_params
    if not drops_unsupported_params(litellm_params.get("drop_params")):
        raise UnsupportedParamsError(
            status_code=500,
            message=(
                f"gradient_ai agent endpoints do not support parameters: {unsupported}, for model={model}. "
                "To drop these, set `litellm.drop_params=True` or for proxy:\n\n"
                "`litellm_settings:\n drop_params: true`\n"
            ),
        )
    return {param: value for param, value in optional_params.items() if param not in unsupported}


class GradientAIConfig(OpenAILikeChatConfig):
    k: int | None = None
    kb_filters: list[dict] | None = None
    filter_kb_content_by_query_metadata: bool | None = None
    instruction_override: str | None = None
    include_functions_info: bool | None = None
    include_retrieval_info: bool | None = None
    include_guardrails_info: bool | None = None
    provide_citations: bool | None = None
    retrieval_method: Literal["rewrite", "step_back", "sub_queries", "none"] | None = None

    def __init__(
        self,
        frequency_penalty: float | None = None,
        max_tokens: int | None = None,
        max_completion_tokens: int | None = None,
        presence_penalty: float | None = None,
        retrieval_method: str | None = None,
        stop: str | list[str] | None = None,
        stream: bool | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        k: int | None = None,
        kb_filters: Sequence[Mapping[str, object]] | None = None,
        filter_kb_content_by_query_metadata: bool | None = None,
        instruction_override: str | None = None,
        include_functions_info: bool | None = None,
        include_retrieval_info: bool | None = None,
        include_guardrails_info: bool | None = None,
        provide_citations: bool | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = MappingProxyType(locals().copy())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @classmethod
    def get_config(cls):
        return super().get_config()

    def get_supported_openai_params(self, model: str) -> list[str]:
        supported_params: Final = [
            "frequency_penalty",
            "max_tokens",
            "max_completion_tokens",
            "presence_penalty",
            "seed",
            "stop",
            "stream",
            "stream_options",
            "temperature",
            "tool_choice",
            "tools",
            "top_p",
            "user",
            # GradientAI specific parameters
            "k",
            "kb_filters",
            "filter_kb_content_by_query_metadata",
            "instruction_override",
            "include_functions_info",
            "include_retrieval_info",
            "include_guardrails_info",
            "provide_citations",
            "retrieval_method",
        ]
        return supported_params

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        api_key = api_key or get_secret_str("GRADIENT_AI_API_KEY")
        if api_key is None:
            raise ValueError("GradientAI API key not found")
        if headers is None:
            headers = {}
        headers["Authorization"] = f"Bearer {api_key}"
        headers["Content-Type"] = "application/json"
        return headers

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        agent_endpoint: Final = _agent_endpoint(api_base)
        if agent_endpoint:
            return join_api_base(agent_endpoint, "api/v1/chat/completions")
        return f"{GRADIENT_AI_SERVERLESS_ENDPOINT}/v1/chat/completions"

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        gradient_ai_endpoint: Final = get_secret_str("GRADIENT_AI_AGENT_ENDPOINT")

        if not api_base and not gradient_ai_endpoint:
            api_base = GRADIENT_AI_SERVERLESS_ENDPOINT
        else:
            api_base = api_base or gradient_ai_endpoint

        dynamic_api_key: Final = api_key or get_secret_str("GRADIENT_AI_API_KEY")
        return api_base, dynamic_api_key

    def get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str | None, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key)

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool = False,
        replace_max_completion_tokens_with_max_tokens: bool = False,
    ) -> dict[str, object]:
        supported_openai_params: Final = self.get_supported_openai_params(model=model)
        optional_params.update(
            {param: value for param, value in non_default_params.items() if param in supported_openai_params}
        )
        return optional_params

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        api_base: Final = litellm.api_base or target.api_base
        return replace(
            target,
            api_base=api_base,
            optional_params=dict(
                _params_for_endpoint(target.model, api_base, target.optional_params, target.litellm_params)
            ),
        )
