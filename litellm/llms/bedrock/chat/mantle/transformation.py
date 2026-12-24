"""
Transformation for Bedrock Mantle (Claude Mythos Preview)

https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-mythos-preview.html

The bedrock-mantle endpoint uses the Anthropic Messages API format but is served
at a different endpoint (bedrock-mantle.{region}.api.aws) with AWS SigV4 auth.
"""

from collections.abc import AsyncIterator, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Final

from litellm.anthropic_beta_headers_manager import is_beta_header_supported_by_bundled_config
from litellm.litellm_core_utils.prompt_templates.image_handling import async_inline_remote_media
from litellm.llms.anthropic.chat.transformation import AnthropicConfig, JsonModeRequest
from litellm.llms.anthropic.common_utils import requests_resumption
from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import (
    AmazonAnthropicClaudeConfig,
)
from litellm.llms.bedrock.common_utils import (
    BEDROCK_NATIVE_OUTPUT_MAX_PROPERTIES,
    bedrock_takes_native_output,
    build_mantle_messages_url,
    get_anthropic_beta_from_headers,
    schema_property_count,
)
from litellm.types.llms.anthropic import ANTHROPIC_BETA_HEADER_VALUES
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


def with_requested_resumption_beta(
    headers: Mapping[str, object], request_data: Mapping[str, object]
) -> dict[str, object]:  # mutable-ok: sign_request takes a dict
    resumption: Final = ANTHROPIC_BETA_HEADER_VALUES.RESUMPTION_2026_10_08.value
    if not requests_resumption(request_data) or not is_beta_header_supported_by_bundled_config(
        resumption, "bedrock_mantle"
    ):
        return dict(headers)
    betas: Final = dict.fromkeys((*get_anthropic_beta_from_headers(headers), resumption))
    return {**headers, "anthropic-beta": ", ".join(beta for beta in betas if beta)}


class AmazonMantleConfig(AmazonAnthropicClaudeConfig):
    """
    Config for the bedrock-mantle endpoint (Claude Mythos Preview).

    Uses the Anthropic Messages API format with AWS SigV4 auth, but at a
    different endpoint from bedrock-runtime. Model ID goes in the request body.

    Usage: model="bedrock/mantle/anthropic.claude-mythos-preview"
    """

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict,
        litellm_params: dict,
        stream: bool | None = None,
    ) -> str:
        region: Final = self._get_aws_region_name(optional_params=optional_params, model=model)
        return build_mantle_messages_url(
            api_base=api_base,
            aws_bedrock_runtime_endpoint=optional_params.get("aws_bedrock_runtime_endpoint"),
            region=region,
        )

    def chat_uses_native_structured_output(
        self, model: str, request_params: Mapping[str, object], model_info: Mapping[str, object] | None
    ) -> bool:
        provider: Final = "bedrock" if model.startswith("mantle/") else "bedrock_mantle"
        return bedrock_takes_native_output(model, provider, model_info)

    def native_output_route_model(self, model: str) -> str:
        return model if self.custom_llm_provider == "bedrock_mantle" else f"mantle/{model}"

    def uses_native_structured_output_for_schema(
        self,
        model: str,
        json_schema: Mapping[str, object] | None,
        request_params: Mapping[str, object],
    ) -> bool:
        return super().uses_native_structured_output_for_schema(model, json_schema, request_params) and (
            json_schema is None or schema_property_count(json_schema) <= BEDROCK_NATIVE_OUTPUT_MAX_PROPERTIES
        )

    def _default_max_tokens_models(self, model: str, litellm_params: Mapping[str, object]) -> tuple[str, ...]:
        return (f"bedrock_mantle/{model}", *super()._default_max_tokens_models(model, litellm_params))

    def validate_environment(
        self,
        headers: dict[str, str],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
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
            headers["anthropic-workspace-id"] = project_id
        return headers

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict[str, object]:
        # Strip the "mantle/" routing prefix to get the real model ID
        model_id: Final = model.replace("mantle/", "", 1)

        request: Final = self._build_bedrock_anthropic_request_base(
            model=model_id,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )
        # The parent strips "model" and "stream" from the body (Invoke API puts
        # the model in the URL and streams via a dedicated endpoint). The mantle
        # endpoint (Messages API) requires both in the body.
        return self._restore_mantle_body_fields(
            request=request,
            model_id=model_id,
            optional_params=optional_params,
        )

    async def async_transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict:
        return self.transform_request(
            model=model,
            messages=await async_inline_remote_media(messages),
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    def transform_extra_body(
        self,
        extra_body: Mapping[str, object],
        request: Mapping[str, object],
        model: str,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, object]:
        return AnthropicConfig.transform_extra_body(
            self, extra_body=extra_body, request=request, model=model, litellm_params=litellm_params
        )

    def sign_request(
        self,
        headers: Mapping[str, object],
        optional_params: Mapping[str, object],
        request_data: Mapping[str, object],
        api_base: str,
        api_key: str | None = None,
        model: str | None = None,
        stream: bool | None = None,
        fake_stream: bool | None = None,
    ) -> tuple[dict[str, object], bytes | None]:  # mutable-ok: the base sign_request returns a dict
        return super().sign_request(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # declared with a bare dict
            headers=with_requested_resumption_beta(headers, request_data),
            optional_params=dict(optional_params),
            request_data=dict(request_data),
            api_base=api_base,
            api_key=api_key,
            model=model,
            stream=stream,
            fake_stream=fake_stream,
        )

    @staticmethod
    def _restore_mantle_body_fields(
        request: Mapping[str, object], model_id: str, optional_params: Mapping[str, object]
    ) -> dict[str, object]:
        stream_fields: Final[dict[str, bool]] = {"stream": True} if optional_params.get("stream") is True else {}
        return {**request, "model": model_id, **stream_fields}

    @property
    def has_custom_stream_wrapper(self) -> bool:
        return False

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> "ModelResponseIterator":
        return self.get_model_response_iterator_for_request(
            streaming_response=streaming_response, sync_stream=sync_stream, json_mode=json_mode, optional_params={}
        )

    def get_model_response_iterator_for_request(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None,
        optional_params: Mapping[str, object],
        logging_obj: LiteLLMLoggingObj | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> "ModelResponseIterator":
        from litellm.llms.anthropic.chat.handler import ModelResponseIterator

        return ModelResponseIterator(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
            response_format_schema=JsonModeRequest.model_validate(optional_params).tool_schema() if json_mode else None,
        )
