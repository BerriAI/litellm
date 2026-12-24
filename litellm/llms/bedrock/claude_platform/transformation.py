from collections.abc import AsyncIterator, Iterator, Mapping
from typing import TYPE_CHECKING, Final

import litellm
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.llms.anthropic.chat.transformation import (
    AnthropicConfig,
    JsonModeRequest,
    admitted_extra_body,
    request_extra_body,
)
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.types.llms.bedrock import AwsAuthParams
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse

from .common_utils import (
    CLAUDE_PLATFORM_UNSUPPORTED_PARAMS_OVERRIDE_KEY,
    BedrockClaudePlatformMixin,
    filter_claude_platform_request_body,
    ignored_extra_body_settings,
    resolve_unsupported_override,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator


def _nested_override_would_change_body(
    extra_body: Mapping[str, object], optional_params: Mapping[str, object], litellm_params: Mapping[str, object]
) -> bool:
    if extra_body.get(CLAUDE_PLATFORM_UNSUPPORTED_PARAMS_OVERRIDE_KEY) is None:
        return False
    applied: Final = resolve_unsupported_override(litellm_params, optional_params=optional_params, log_invalid=False)
    nested: Final = resolve_unsupported_override(extra_body)
    if nested == applied:
        return False
    nested_fields: Final = filter_claude_platform_request_body(extra_body, unsupported_override=frozenset())

    def body(override: frozenset[str] | None) -> Mapping[str, object] | AnthropicError:
        request: Final = filter_claude_platform_request_body(
            optional_params, unsupported_override=override, log_dropped=False
        )
        admitted: Final = admitted_extra_body(
            nested_fields, request, drops_unsupported_params(litellm_params.get("drop_params"))
        )
        return admitted if isinstance(admitted, AnthropicError) else {**request, **admitted}

    applied_body: Final = body(applied)
    return not isinstance(applied_body, AnthropicError) and body(nested) != applied_body


class BedrockClaudePlatformConfig(BedrockClaudePlatformMixin, AnthropicConfig):
    """
    Bedrock Claude Platform uses Anthropic's Messages API with AWS gateway auth.
    """

    @property
    def custom_llm_provider(self) -> str | None:
        return "bedrock"

    def runs_hosted_mcp(self) -> bool:
        return True

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:
        workspace_id: Final = self._get_workspace_id(optional_params, litellm_params)
        if workspace_id is None:
            raise litellm.AuthenticationError(
                message=(
                    "Missing workspace ID for Claude Platform on AWS. Pass "
                    "`workspace_id` or configure the provider workspace setting."
                ),
                llm_provider="bedrock",
                model=model,
            )

        anthropic_headers: Final = self.get_anthropic_headers(
            api_key=self._claude_platform_api_key(api_key, AwsAuthParams.model_validate(optional_params)),
            auth_token=None,
            computer_tool_used=self.is_computer_tool_used(tools=optional_params.get("tools")),
            prompt_caching_set=self.is_cache_control_set(messages=messages),
            pdf_used=self.is_pdf_used(messages=messages),
            file_id_used=self.is_file_id_used(messages=messages),
            mcp_server_used=self.is_mcp_server_used(mcp_servers=optional_params.get("mcp_servers")),
            web_search_tool_used=self.is_web_search_tool_used(tools=optional_params.get("tools")),
            tool_search_used=self.is_tool_search_used(tools=optional_params.get("tools")),
            programmatic_tool_calling_used=self.is_programmatic_tool_calling_used(tools=optional_params.get("tools")),
            input_examples_used=self.is_input_examples_used(tools=optional_params.get("tools")),
            effort_used=self.is_effort_used(
                optional_params=optional_params, model=model, custom_llm_provider="anthropic"
            ),
            user_anthropic_beta_headers=self._get_user_anthropic_beta_headers(
                anthropic_beta_header=headers.get("anthropic-beta")
            ),
            code_execution_tool_used=self.is_code_execution_tool_used(tools=optional_params.get("tools")),
            container_with_skills_used=self.is_container_with_skills_used(optional_params=optional_params),
            thinking=optional_params.get("thinking"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # optional_params is the base config's bare dict
        )
        anthropic_headers["anthropic-workspace-id"] = workspace_id
        return {**headers, **anthropic_headers}

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, str],
    ) -> dict[str, object]:
        return super().transform_request(
            model=model,
            messages=messages,
            optional_params=filter_claude_platform_request_body(
                optional_params,
                unsupported_override=resolve_unsupported_override(litellm_params, optional_params=optional_params),
            ),
            litellm_params=litellm_params,
            headers=headers,
        )

    def validate_extra_body(
        self,
        extra_body: Mapping[str, object],
        headers: Mapping[str, object],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> None:
        fields: Final = request_extra_body(extra_body)
        if isinstance(fields, AnthropicError):
            raise fields
        ignored_override: Final = (
            (CLAUDE_PLATFORM_UNSUPPORTED_PARAMS_OVERRIDE_KEY,)
            if _nested_override_would_change_body(fields, optional_params, litellm_params)
            else ()
        )
        conflicting: Final = (
            *ignored_extra_body_settings(
                fields,
                workspace_id=headers.get("anthropic-workspace-id"),
                aws_params=self.aws_authentication_params,
                optional_params=optional_params,
                litellm_params=litellm_params,
            ),
            *ignored_override,
        )
        if conflicting:
            raise AnthropicError(
                status_code=400,
                message=(
                    f"{', '.join(conflicting)} inside 'extra_body' would be ignored and does not match the settings "
                    "this request runs with. Pass it as a top-level parameter instead."
                ),
            )

    def transform_extra_body(
        self,
        extra_body: Mapping[str, object],
        request: Mapping[str, object],
        model: str,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, object]:
        fields: Final = request_extra_body(extra_body)
        if isinstance(fields, AnthropicError):
            raise fields
        return super().transform_extra_body(
            extra_body=filter_claude_platform_request_body(fields, unsupported_override=frozenset()),
            request=request,
            model=model,
            litellm_params=litellm_params,
        )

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
        logging_obj: "Logging | None" = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> "ModelResponseIterator":
        from litellm.llms.anthropic.chat.handler import ModelResponseIterator

        return ModelResponseIterator(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=bool(json_mode),
            response_format_schema=JsonModeRequest.model_validate(optional_params).tool_schema() if json_mode else None,
        )
