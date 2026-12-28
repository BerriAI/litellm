from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

import httpx

from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.types.llms.anthropic_messages.anthropic_response import (
    AnthropicMessagesResponse,
)
from litellm.types.router import GenericLiteLLMParams

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig
    from litellm.llms.base_llm.chat.transformation import BaseLLMException

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


class BaseAnthropicMessagesConfig(ABC):
    @abstractmethod
    def validate_anthropic_messages_environment(  # use different name because return type is different from base config's validate_environment
        self,
        headers: dict,
        model: str,
        messages: Sequence[object],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> tuple[dict, str | None]:
        """
        OPTIONAL

        Validate the environment for the request

        Returns:
        - headers: dict
        - api_base: Optional[str] - If the provider needs to update the api_base, return it here. Otherwise, return None.
        """
        return headers, api_base

    async def avalidate_anthropic_messages_environment(
        self,
        headers: dict[str, object],  # mutable-ok: mirrors the sync validate_anthropic_messages_environment contract
        model: str,
        messages: Sequence[object],
        optional_params: dict,  # mutable-ok: mirrors the sync validate_anthropic_messages_environment contract
        litellm_params: dict,  # mutable-ok: mirrors the sync validate_anthropic_messages_environment contract
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> tuple[dict, str | None]:  # mutable-ok: mirrors the sync validate_anthropic_messages_environment contract
        """Async counterpart used by the async handler. The default delegates to the
        sync implementation; providers whose sync path can block the event loop
        (e.g. a WIF token exchange) override this."""
        return self.validate_anthropic_messages_environment(
            headers=headers,
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_key=api_key,
            api_base=api_base,
        )

    @abstractmethod
    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        stream: bool | None = None,
    ) -> str:
        """
        OPTIONAL

        Get the complete url for the request

        Some providers need `model` in `api_base`
        """
        return api_base or ""

    @abstractmethod
    def get_supported_anthropic_messages_params(self, model: str) -> list[str]:
        pass

    @abstractmethod
    def transform_anthropic_messages_request(
        self,
        model: str,
        messages: list[dict[str, object]],
        anthropic_messages_optional_request_params: dict[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> dict[str, object]:
        pass

    @abstractmethod
    def transform_anthropic_messages_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> AnthropicMessagesResponse:
        pass

    def get_anthropic_messages_logging_config(self) -> "AnthropicConfig | None":
        return None

    def sign_request(
        self,
        headers: dict,
        optional_params: dict[str, object],
        request_data: dict,
        api_base: str,
        api_key: str | None = None,
        model: str | None = None,
        stream: bool | None = None,
        fake_stream: bool | None = None,
    ) -> tuple[dict, bytes | None]:
        """
        OPTIONAL

        Sign the request, providers like Bedrock need to sign the request before sending it to the API

        For all other providers, this is a no-op and we just return the headers
        """
        return headers, None

    def should_filter_anthropic_beta_headers(self) -> bool:
        """
        Whether ``anthropic-beta`` header values should be filtered down to the
        ones the routed provider supports before the upstream request.

        Cross-provider translation paths (bedrock, vertex_ai, ...) need this so
        unsupported betas are dropped. Configs that forward natively to an
        Anthropic-compatible endpoint return False to pass betas through verbatim.
        """
        return True

    def model_specific_anthropic_betas(self, model: str, litellm_params: GenericLiteLLMParams) -> frozenset[str]:
        return frozenset()

    def forwards_anthropic_beta(self, beta: str, model: str, litellm_params: GenericLiteLLMParams) -> bool:
        """Whether the request this config sends keeps the ``anthropic-beta`` value ``beta``."""
        return True

    def supports_safeguards(self) -> bool:
        return True

    def supports_message_threads(self) -> bool:
        return False

    def supports_diagnostics(self) -> bool:
        return True

    def serves_api_base(self, model: str, api_base: str | None) -> bool:
        return True

    def is_native_messages_route(self) -> bool:
        return True

    def handles_web_search_natively(self) -> bool:
        """
        Whether the upstream this config routes to executes ``web_search`` tools
        itself as part of its Anthropic Messages agentic loop.

        The web-search interception handler short-circuits web-search-only
        requests (running the search itself and returning synthetic results) only
        for providers that do NOT. Providers whose agentic loop already performs
        the search plus a follow-up synthesis step (bedrock, vertex_ai, ...)
        return True so those requests flow through untouched.
        """
        return True

    def uses_get_llm_provider_api_base(self) -> bool:
        return False

    def get_async_streaming_response_iterator(
        self,
        model: str,
        httpx_response: httpx.Response,
        request_body: dict[str, object],
        litellm_logging_obj: LiteLLMLoggingObj,
    ) -> AsyncIterator[bytes]:
        raise NotImplementedError("Subclasses must implement this method")

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict | httpx.Headers
    ) -> "BaseLLMException":
        from litellm.llms.base_llm.chat.transformation import BaseLLMException

        return BaseLLMException(message=error_message, status_code=status_code, headers=headers)

    @property
    def max_retry_on_anthropic_messages_http_error(self) -> int:
        """
        Max HTTP attempts for /v1/messages when the handler may mutate the body and
        retry (e.g. strip invalid encrypted thinking signatures after a deployment or
        credential change).
        """
        return 4

    def counted_anthropic_messages_http_error_retries(self, errors: Sequence[httpx.HTTPStatusError]) -> int:
        from litellm.llms.anthropic.common_utils import counted_thinking_retries

        return counted_thinking_retries(tuple(error.response.text for error in errors))

    def should_retry_anthropic_messages_on_http_error(
        self,
        e: httpx.HTTPStatusError,
        litellm_params: Mapping[str, object],
        request_body: object = None,
        caller_messages: Sequence[object] = (),
        earlier_errors: Sequence[httpx.HTTPStatusError] = (),
    ) -> bool:
        """
        When True, async_anthropic_messages_handler will transform the request body
        and issue one more attempt (bounded by max_retry_on_anthropic_messages_http_error).
        A binding-mismatch 400 goes back to the caller, so it drops its own stale thinking, unless it
        follows LiteLLM's own removal of a rejected block in ``earlier_errors``.
        A final turn that must open with thinking is retried only when LiteLLM removed the
        thinking that opened that turn of ``caller_messages``, by the unsigned strip before
        sending or by a retry for one of ``earlier_errors``, since otherwise the caller sent
        it that way.
        """
        from litellm.llms.anthropic.common_utils import (
            is_anthropic_missing_leading_thinking_error,
            is_anthropic_thinking_strip_error,
            is_anthropic_tool_use_id_pattern_error,
            is_binding_mismatch_after_a_thinking_strip,
            is_claude_strict_tools_rejection,
            lost_the_thinking_that_opened_the_final_turn,
            messages_with_renamed_tool_use_ids,
            stripped_thinking_after,
            strips_invalid_thinking_block_from_anthropic_messages_request,
            tools_without_strict,
            validated_object_mapping,
        )

        if e.response.status_code != 400:
            return False
        error_text: Final[str] = e.response.text
        body: Final = validated_object_mapping(request_body)
        if (
            is_anthropic_tool_use_id_pattern_error(error_text)
            and body is not None
            and messages_with_renamed_tool_use_ids(body.get("messages")) is not None
        ):
            return True
        drops_rejected_strict_tools: Final = (
            drops_unsupported_params(litellm_params.get("drop_params"))
            and is_claude_strict_tools_rejection(e.response.status_code, error_text)
            and body is not None
            and tools_without_strict(body.get("tools")) is not None
        )
        if drops_rejected_strict_tools:
            return True
        lost_leading_thinking_to_the_strip: Final = (
            is_anthropic_missing_leading_thinking_error(error_text)
            and body is not None
            and "thinking" in body
            and lost_the_thinking_that_opened_the_final_turn(
                caller_messages,
                body.get("messages"),
                after_a_thinking_strip=stripped_thinking_after(earlier.response.text for earlier in earlier_errors),
            )
        )
        strips_an_invalid_thinking_block: Final = (
            is_anthropic_thinking_strip_error(error_text)
            and body is not None
            and strips_invalid_thinking_block_from_anthropic_messages_request(
                body,
                error_text,
                every_block=stripped_thinking_after(earlier.response.text for earlier in earlier_errors),
            )
        )
        unbound_by_the_strip: Final = body is not None and is_binding_mismatch_after_a_thinking_strip(
            error_text, (earlier.response.text for earlier in earlier_errors)
        )
        return strips_an_invalid_thinking_block or lost_leading_thinking_to_the_strip or unbound_by_the_strip

    def transform_anthropic_messages_request_on_http_error(
        self,
        e: httpx.HTTPStatusError,
        request_data: dict[str, object],
        *,
        final_retry: bool = False,
        earlier_errors: Sequence[httpx.HTTPStatusError] = (),
        caller_messages: Sequence[object] = (),
    ) -> dict[str, object]:
        """
        Mutates request_data in place when retrying after a recoverable HTTP error. The first rejected thinking block
        goes with the blocks before it on any attempt, since that retry stays out of the budget, and a thinking error
        after that removes every thinking block, as a single retry used to. The final budgeted retry of any kind also
        turns thinking off once LiteLLM has removed the thinking that opened the final turn of ``caller_messages``,
        since no retry is left for a provider that requires it. The first thinking retry is never that one, since it
        stays out of the budget.
        """
        from litellm.llms.anthropic.common_utils import (
            drop_clear_thinking_edits,
            is_anthropic_missing_leading_thinking_error,
            is_anthropic_thinking_strip_error,
            is_anthropic_tool_use_id_pattern_error,
            is_binding_mismatch_after_a_thinking_strip,
            is_claude_strict_tools_rejection,
            lost_the_thinking_that_opened_the_final_turn,
            messages_with_renamed_tool_use_ids,
            messages_without_invalid_thinking_blocks,
            strip_thinking_blocks_from_anthropic_messages_request_dict,
            stripped_thinking_after,
            tools_without_strict,
            warn_claude_strict_tools_dropped,
        )

        earlier_texts: Final = tuple(earlier.response.text for earlier in earlier_errors)
        unbound_by_the_strip: Final = e.response.status_code == 400 and is_binding_mismatch_after_a_thinking_strip(
            e.response.text, earlier_texts
        )
        rejected_thinking: Final = unbound_by_the_strip or (
            e.response.status_code == 400 and is_anthropic_thinking_strip_error(e.response.text)
        )
        clears_every_block: Final = stripped_thinking_after(earlier_texts)
        turns_thinking_off: Final = e.response.status_code == 400 and is_anthropic_missing_leading_thinking_error(
            e.response.text
        )
        if turns_thinking_off:
            drop_clear_thinking_edits(request_data)
            strip_thinking_blocks_from_anthropic_messages_request_dict(request_data)
        without_bad_thinking: Final = (
            messages_without_invalid_thinking_blocks(
                request_data.get("messages"),
                e.response.text,
                every_block=clears_every_block,
            )
            if rejected_thinking and not turns_thinking_off
            else None
        )
        if without_bad_thinking is not None:
            request_data["messages"] = list(without_bad_thinking)  # rebind-ok: the retry loop re-signs this same dict
        renamed_messages: Final = (
            messages_with_renamed_tool_use_ids(request_data.get("messages"))
            if e.response.status_code == 400 and is_anthropic_tool_use_id_pattern_error(e.response.text)
            else None
        )
        if renamed_messages is not None:
            request_data["messages"] = list(renamed_messages)  # rebind-ok: the retry loop re-signs this same dict
        without_strict: Final = (
            tools_without_strict(request_data.get("tools"))
            if is_claude_strict_tools_rejection(e.response.status_code, e.response.text)
            else None
        )
        if without_strict is not None:
            warn_claude_strict_tools_dropped(without_strict.dropped_count)
            request_data["tools"] = list(without_strict.tools)  # rebind-ok: the retry loop re-signs this same dict
        last_budgeted_retry: Final = final_retry and (clears_every_block or not rejected_thinking)
        loses_leading_thinking_on_the_last_retry: Final = (
            last_budgeted_retry
            and "thinking" in request_data
            and lost_the_thinking_that_opened_the_final_turn(
                caller_messages,
                request_data.get("messages"),
                after_a_thinking_strip=clears_every_block or rejected_thinking,
            )
        )
        if loses_leading_thinking_on_the_last_retry:
            drop_clear_thinking_edits(request_data)
            strip_thinking_blocks_from_anthropic_messages_request_dict(request_data)
        return request_data

    def native_output_fallback_litellm_params(
        self,
        model: str,
        anthropic_messages_optional_request_params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
    ) -> GenericLiteLLMParams | None:
        return None

    def should_retry_anthropic_messages_without_native_output(
        self, e: httpx.HTTPStatusError, request_body: Mapping[str, object], model: str
    ) -> bool:
        return False
