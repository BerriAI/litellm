from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from pydantic import JsonValue, TypeAdapter

from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.anthropic.count_tokens.token_counter import AnthropicTokenCounter
from litellm.llms.base_llm.base_utils import BaseTokenCounter, deployment_litellm_params, optional_str
from litellm.llms.bedrock.base_aws_llm import run_aws_signing
from litellm.llms.bedrock.common_utils import BedrockModelInfo
from litellm.llms.bedrock.count_tokens.bedrock_token_counter import BedrockTokenCounter
from litellm.llms.bedrock.count_tokens.handler import aws_credentials_error
from litellm.secret_managers.main import get_secret_str
from litellm.types.utils import CountContextManagement, LlmProviders, TokenCountMessagesFormat, TokenCountResponse

from .common_utils import (
    CLAUDE_PLATFORM_ON_AWS_UNSUPPORTED_REQUEST_PARAMS,
    BedrockClaudePlatformMixin,
    filter_claude_platform_request_body,
    resolve_unsupported_override,
)
from .messages_transformation import BedrockClaudePlatformMessagesConfig
from .transformation import BedrockClaudePlatformConfig

_CLAUDE_PLATFORM: Final = BedrockClaudePlatformMixin()
_SIGNED_HEADERS: Final = TypeAdapter(dict[str, str])


def is_claude_platform_model(model: str) -> bool:
    return BedrockModelInfo.named_bedrock_route(model, None) == "claude_platform"


def _api_key(litellm_params: Mapping[str, object]) -> str | None:
    return optional_str(litellm_params.get("api_key")) or get_secret_str("ANTHROPIC_AWS_API_KEY")


def _sends_context_management(litellm_params: Mapping[str, object]) -> bool:
    override: Final = resolve_unsupported_override(litellm_params, log_invalid=False)
    return "context_management" not in (
        CLAUDE_PLATFORM_ON_AWS_UNSUPPORTED_REQUEST_PARAMS if override is None else override
    )


@dataclass(frozen=True, slots=True)
class ClaudePlatformCountUpstream:
    @property
    def provider(self) -> str:
        return LlmProviders.BEDROCK.value

    async def auth_header_and_api_base(
        self, litellm_params: Mapping[str, object], model: str, client_oauth_token: str | None
    ) -> tuple[Mapping[str, str] | None, str | None]:
        workspace_id: Final = _CLAUDE_PLATFORM.required_workspace_id(litellm_params, litellm_params, model)
        api_key: Final = _api_key(litellm_params)
        api_base: Final = _CLAUDE_PLATFORM.get_complete_url(
            optional_str(litellm_params.get("api_base")), api_key, model, litellm_params, litellm_params
        )
        return {"anthropic-workspace-id": workspace_id, **({"x-api-key": api_key} if api_key else {})}, api_base

    async def prepare_count_request(
        self, litellm_params: Mapping[str, object], url: str, headers: Mapping[str, str], body: Mapping[str, JsonValue]
    ) -> tuple[Mapping[str, str], Mapping[str, JsonValue] | bytes]:
        kept: Final = filter_claude_platform_request_body(
            body, unsupported_override=resolve_unsupported_override(litellm_params)
        )
        sent_body: Final = {name: value for name, value in body.items() if name in kept}
        try:
            signed_headers, signed_body = await run_aws_signing(
                _CLAUDE_PLATFORM.sign_request,
                headers=dict(headers),
                optional_params=dict(litellm_params),
                request_data=dict(sent_body),
                api_base=url,
                api_key=_api_key(litellm_params),
            )
        except Exception as e:
            credentials_error: Final = aws_credentials_error(e)
            if credentials_error is None:
                raise
            raise AnthropicError(status_code=credentials_error.status_code, message=credentials_error.message) from e
        return _SIGNED_HEADERS.validate_python(signed_headers), sent_body if signed_body is None else signed_body


class ClaudePlatformTokenCounter(BaseTokenCounter):
    def __init__(self) -> None:
        self._counter: Final = AnthropicTokenCounter(
            upstream=ClaudePlatformCountUpstream(),
            chat_translator=BedrockClaudePlatformConfig(),
            messages_translator=BedrockClaudePlatformMessagesConfig(),
        )

    def should_use_token_counting_api(self, custom_llm_provider: str | None = None) -> bool:
        return self._counter.should_use_token_counting_api(custom_llm_provider)

    async def count_tokens(
        self,
        model_to_use: str,
        messages: Sequence[Mapping[str, JsonValue]] | None,
        contents: Sequence[Mapping[str, object]] | None,
        deployment: Mapping[str, object] | None = None,
        request_model: str = "",
        tools: Sequence[Mapping[str, JsonValue]] | None = None,
        system: JsonValue = None,
        messages_format: TokenCountMessagesFormat = "anthropic",
        output_format: JsonValue = None,
        context_management: CountContextManagement | None = None,
        chat_params: Mapping[str, JsonValue] = MappingProxyType({}),
        count_options: Mapping[str, JsonValue] = MappingProxyType({}),
    ) -> TokenCountResponse | None:
        if not is_claude_platform_model(model_to_use):
            return await BedrockTokenCounter().count_tokens(
                model_to_use,
                messages,
                contents,
                deployment,
                request_model,
                tools,
                system,
                messages_format,
                output_format,
                context_management,
                chat_params,
                count_options,
            )
        return await self._counter.count_tokens(
            BedrockModelInfo.get_claude_platform_model(model_to_use),
            messages,
            contents,
            deployment,
            request_model,
            tools,
            system,
            messages_format,
            output_format,
            context_management if _sends_context_management(deployment_litellm_params(deployment)) else None,
            chat_params,
            count_options,
        )
