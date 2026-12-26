"""
Amazon Bedrock Mantle - OpenAI-compatible inference engine in Amazon Bedrock.

API docs: https://docs.aws.amazon.com/bedrock/latest/userguide/bedrock-mantle.html

Base URL: https://bedrock-mantle.{region}.api.aws/v1
Auth: Bearer token (litellm_params.api_key, BEDROCK_MANTLE_API_KEY, or the
      standard AWS_BEARER_TOKEN_BEDROCK) when present; otherwise AWS SigV4
      (service "bedrock") over the standard credential chain. See
      BedrockMantleAuthMixin in common_utils.
"""

from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils import model_cost_table
from litellm.litellm_core_utils.prompt_templates.json_schema_utils import with_sanitized_schema_at
from litellm.llms.base_llm.chat.transformation import ChatCallTarget
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.llms.bedrock_mantle.common_utils import (
    BEDROCK_MANTLE_DEFAULT_REGION,
    BedrockMantleAuthMixin,
    cap_schema_max_length_mantle_accepts,
    drop_schema_keywords_gemma_4_rejects,
    mantle_chat_call_target,
    mantle_supports_all_json_schema_keywords,
    mantle_url_region,
    resolve_mantle_region,
    with_values_gemma_4_accepts,
    with_values_mantle_max_length_accepts,
)
from litellm.llms.mistral.common_utils import with_mistral_tool_call_ids
from litellm.llms.openai.chat.gpt_reasoning_transformation import get_effort_level, is_gpt_reasoning_series_name
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import ModelResponse

from ...base_llm.chat.transformation import BaseLLMException
from ...bedrock.common_utils import BedrockError
from ...openai_like.chat.transformation import OpenAILikeChatConfig
from ..common_utils import mantle_base_segment, split_mantle_region_prefix

if TYPE_CHECKING:
    from litellm.llms.openai.chat.gpt_transformation import (
        OpenAIChatCompletionStreamingHandler,
    )


def _with_chat_reasoning_effort(non_default_params: Mapping[str, object]) -> Mapping[str, object]:
    """Chat Completions takes ``reasoning_effort`` as a level, so a Responses-shaped ``{"effort", "summary"}``
    passes only its effort, the way the OpenAI GPT-5 chat config reads it."""
    reasoning_effort: Final = non_default_params.get("reasoning_effort")
    if not isinstance(reasoning_effort, dict):
        return non_default_params
    effort: Final = get_effort_level(reasoning_effort)
    rest: Final = {key: value for key, value in non_default_params.items() if key != "reasoning_effort"}
    return rest if effort is None else {**rest, "reasoning_effort": effort}


def _unsupported_chat_values(non_default_params: Mapping[str, object]) -> tuple[str, ...]:
    n: Final = non_default_params.get("n")
    reasoning_effort: Final = non_default_params.get("reasoning_effort")
    summary: Final = reasoning_effort.get("summary") if isinstance(reasoning_effort, Mapping) else None
    return tuple(
        value
        for value, unsupported in (
            (f"n={n}", isinstance(n, int) and n > 1),
            (f"reasoning summary {summary}", summary is not None),
        )
        if unsupported
    )


def _drops_params(litellm_params: Mapping[str, object]) -> bool:
    return litellm.drop_params is True or litellm_params.get("drop_params") is True


def _chat_request_params(optional_params: Mapping[str, object], drop_params: bool) -> Mapping[str, object]:
    unsupported: Final = _unsupported_chat_values(optional_params)
    if unsupported and not drop_params:
        raise UnsupportedParamsError(
            message=f"Bedrock Mantle Chat Completions does not support {', '.join(unsupported)}. To drop unsupported "
            "openai params from the call, set `litellm.drop_params = True`",
            llm_provider="bedrock_mantle",
            status_code=400,
        )
    servable: Final = _with_chat_reasoning_effort(optional_params)
    n: Final = servable.get("n")
    return MappingProxyType(
        {key: value for key, value in servable.items() if not (key == "n" and isinstance(n, int) and n > 1)}
    )


_REQUEST_BODY: Final = TypeAdapter(dict[str, object])
_JSON_ARRAY: Final = TypeAdapter(list[object])
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object])

_CHAT_SCHEMA_PATHS: Final = MappingProxyType(
    {
        "tools": ("function", "parameters"),
        "functions": ("parameters",),
        "response_format": ("json_schema", "schema"),
    }
)


def _chat_entry_with_schema_sanitizer(
    entry: object,
    path: tuple[str, ...],
    sanitize: Callable[[Mapping[str, object]], Mapping[str, object]],
) -> object:
    original: Final[object] = entry
    if not isinstance(entry, dict):
        return entry
    validated: Final = _JSON_OBJECT.validate_python(entry)
    sanitized: Final = with_sanitized_schema_at(validated, path, sanitize)
    return original if sanitized is validated else sanitized


def _chat_value_with_schema_sanitizer(
    key: str,
    value: object,
    sanitize: Callable[[Mapping[str, object]], Mapping[str, object]],
) -> object:
    original: Final[object] = value
    path: Final = _CHAT_SCHEMA_PATHS.get(key)
    if path is None:
        return value
    if isinstance(value, list):
        entries: Final = _JSON_ARRAY.validate_python(value)
        sanitized: Final = [_chat_entry_with_schema_sanitizer(entry, path, sanitize) for entry in entries]
        return original if all(new is old for new, old in zip(sanitized, entries, strict=True)) else sanitized
    return _chat_entry_with_schema_sanitizer(value, path, sanitize)


def _chat_request_region(litellm_params: Mapping[str, object]) -> str:
    api_base: Final = litellm_params.get("api_base")
    if isinstance(api_base, str) and api_base:
        return mantle_url_region(api_base, litellm_params)
    return resolve_mantle_region(litellm_params)


def _with_schemas_model_accepts(
    params: Mapping[str, object], model: str, litellm_params: Mapping[str, object]
) -> Mapping[str, object]:
    capped: Final = with_values_mantle_max_length_accepts(
        params, model, partial(_chat_value_with_schema_sanitizer, sanitize=cap_schema_max_length_mantle_accepts)
    )
    if mantle_supports_all_json_schema_keywords(
        model, _chat_request_region(litellm_params), litellm_params, model_cost_table.published()
    ):
        return capped
    return with_values_gemma_4_accepts(
        capped, model, partial(_chat_value_with_schema_sanitizer, sanitize=drop_schema_keywords_gemma_4_rejects)
    )


class BedrockMantleChatConfig(BedrockMantleAuthMixin, OpenAILikeChatConfig):
    """
    Transformation config for Amazon Bedrock Mantle OpenAI-compatible API.
    """

    def __init__(self, aws_signer: BaseAWSLLM | None = None):
        super().__init__()
        self._aws_signer = aws_signer or BaseAWSLLM()

    @property
    def custom_llm_provider(self) -> str | None:
        return "bedrock_mantle"

    @classmethod
    def get_config(cls):
        return super().get_config()

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return BedrockError(status_code=status_code, message=error_message, headers=headers)

    def _get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
        litellm_params: GenericLiteLLMParams | None = None,
        model: str | None = None,
    ) -> tuple[str | None, str | None]:
        prefix_region, base_model = split_mantle_region_prefix(model) if model else (None, None)
        region: Final = (
            (litellm_params.aws_region_name if litellm_params else None)
            or prefix_region
            or get_secret_str("BEDROCK_MANTLE_REGION")
            or get_secret_str("AWS_REGION_NAME")
            or get_secret_str("AWS_REGION")
            or BEDROCK_MANTLE_DEFAULT_REGION
        )
        BaseAWSLLM.validate_aws_region_name(region)
        # The base path segment is data-driven per model (use_openai_responses_path
        # flag): gemma-4-* and gpt-5.x are served on /openai/v1, everything else on
        # /v1. An explicit api_base still wins over the derived default.
        api_base = (
            api_base
            or get_secret_str("BEDROCK_MANTLE_API_BASE")
            or f"https://bedrock-mantle.{region}.api.aws/{mantle_base_segment(base_model, litellm.model_cost)}"
        )
        dynamic_api_key: Final = self._resolve_bearer_token(api_key)
        return api_base, dynamic_api_key

    def get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
        litellm_params: GenericLiteLLMParams | None = None,
        model: str | None = None,
    ) -> tuple[str | None, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key, litellm_params, model)

    def validate_environment(
        self,
        headers: dict[str, str],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:
        headers = super().validate_environment(
            headers=headers,
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_key=api_key,
            api_base=api_base,
        )
        project_id: Final = litellm_params.get("aws_bedrock_project_id")
        if project_id:
            headers["OpenAI-Project"] = project_id
        return headers

    def get_supported_openai_params(self, model: str) -> list[str]:
        base_params: Final = super().get_supported_openai_params(model)
        extra_params: Final = tuple(
            param
            for param, supported in (
                ("verbosity", is_gpt_reasoning_series_name(model)),
                ("reasoning_effort", self._supports_reasoning(model)),
            )
            if supported and param not in base_params
        )
        return [*base_params, *extra_params]

    def map_openai_params(
        self,
        non_default_params: dict[str, object],  # mutable-ok: OpenAILikeChatConfig.map_openai_params signature
        optional_params: dict[str, object],  # mutable-ok: OpenAILikeChatConfig.map_openai_params signature
        model: str,
        drop_params: bool,
        replace_max_completion_tokens_with_max_tokens: bool = True,
    ) -> dict[str, object]:  # mutable-ok: OpenAILikeChatConfig.map_openai_params signature
        gpt_reasoning_model: Final = is_gpt_reasoning_series_name(model)
        mapped_params: Final[dict[str, object]] = super().map_openai_params(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # OpenAILikeChatConfig types its params and result as bare dicts  # mutable-ok: parent returns a dict
            non_default_params,
            optional_params,
            model,
            drop_params,
            replace_max_completion_tokens_with_max_tokens and not gpt_reasoning_model,
        )
        if not gpt_reasoning_model or "max_tokens" not in mapped_params:
            return mapped_params
        return {
            param: value
            for param, value in (("max_completion_tokens", mapped_params["max_tokens"]), *mapped_params.items())
            if param != "max_tokens"
        }

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: OpenAIGPTConfig.transform_request signature
        optional_params: dict[str, object],  # mutable-ok: OpenAIGPTConfig.transform_request signature
        litellm_params: dict[str, object],  # mutable-ok: OpenAIGPTConfig.transform_request signature
        headers: dict[str, str],  # mutable-ok: OpenAIGPTConfig.transform_request signature
    ) -> dict[str, object]:  # mutable-ok: OpenAIGPTConfig.transform_request signature
        request_params: Final = dict(_chat_request_params(optional_params, _drops_params(litellm_params)))
        sent_messages: Final = (
            [with_mistral_tool_call_ids(message) for message in messages]
            if BaseAWSLLM.get_bedrock_invoke_provider(model) == "mistral"
            else messages
        )
        request: Final = _REQUEST_BODY.validate_python(
            super().transform_request(model, sent_messages, request_params, litellm_params, headers)
        )
        return dict(_with_schemas_model_accepts(request, model, litellm_params))

    def transform_extra_body(
        self,
        extra_body: Mapping[str, object],
        request: Mapping[str, object],
        model: str,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, object]:
        return _with_schemas_model_accepts(
            _chat_request_params(
                super().transform_extra_body(extra_body, request, model, litellm_params), _drops_params(litellm_params)
            ),
            model,
            litellm_params,
        )

    def _supports_reasoning(self, model: str) -> bool:
        try:
            return litellm.supports_reasoning(model=model, custom_llm_provider=self.custom_llm_provider)
        except Exception as e:
            verbose_logger.debug("BedrockMantleChatConfig: error checking reasoning support: %s", e)
            return False

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> "OpenAIChatCompletionStreamingHandler":
        from litellm.llms.openai.chat.gpt_transformation import (
            OpenAIChatCompletionStreamingHandler,
        )

        return OpenAIChatCompletionStreamingHandler(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return mantle_chat_call_target(target, type(self).get_config())
