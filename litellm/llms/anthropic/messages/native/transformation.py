from asyncio import to_thread
from collections.abc import AsyncIterator, Mapping, MutableMapping, Sequence
from typing import ClassVar, Final

import httpx
from pydantic import TypeAdapter
from typing_extensions import TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.anthropic_beta_gated_fields import (
    log_beta_gated_strips,
    strip_beta_gated_native_request,
    strip_beta_gated_system_messages,
    unstripped_native_request,
)
from litellm.anthropic_beta_headers_manager import (
    get_unsupported_headers,
    has_beta_headers_config,
    is_beta_header_supported_by_bundled_config,
)
from litellm.exceptions import AuthenticationError, UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    drops_unsupported_params,
    keyword_arguments,
    lax_bool,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.reasoning_effort_utils import OPAQUE_VALUE, warn_non_string_reasoning_effort
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.anthropic.messages.api_versions import (
    requested_api_version,
    sampling_params_to_drop,
    serves_anthropic_api_versions,
)
from litellm.llms.anthropic.messages.convertible_blocks import drop_non_string_texts
from litellm.llms.anthropic.messages.safeguards import proxy_serves_safeguards
from litellm.llms.base_llm.anthropic_messages.transformation import (
    BaseAnthropicMessagesConfig,
)
from litellm.llms.base_llm.auth.provider_oauth import oauth_credential_free_headers, provider_oauth_token
from litellm.types.llms.anthropic import (
    ANTHROPIC_ADVISOR_TOOL_TYPE,
    ANTHROPIC_BETA_HEADER_VALUES,
    ANTHROPIC_MID_CONVERSATION_TOOL_CHANGES_BETA_HEADER,
    FIT_THINKING_BUDGET_TO_MAX_TOKENS,
    AnthropicMessagesRequest,
)
from litellm.types.llms.anthropic_messages.anthropic_response import (
    AnthropicMessagesResponse,
)
from litellm.types.llms.anthropic_tool_search import get_tool_search_beta_header
from litellm.types.router import GenericLiteLLMParams

from ...common_utils import (
    NATIVE_COMPACTION_PROVIDERS,
    OBJECT_LIST_ADAPTER,
    AnthropicError,
    AnthropicModelInfo,
    context_management_betas,
    disables_thinking,
    drop_clear_thinking_edits_for_model,
    is_billing_header,
    is_claude_code_attribution_block,
    is_claude_model_target,
    is_malformed_billing_header,
    merge_anthropic_beta_headers,
    optionally_handle_anthropic_oauth,
    requests_thinking,
    requires_native_compaction_beta,
    strip_advisor_blocks_from_messages,
    strip_encrypted_reasoning_blocks_from_anthropic_messages,
    strip_unsignable_thinking_blocks_for_claude,
    supports_per_turn_effort,
    tools_without_custom_field,
    with_resolved_native_advisor_models,
)
from .mid_conversation_system import (
    as_system_content_blocks,
    convert_mid_conversation_system_turns,
    is_system_role_message,
)
from .utils import continues_message_thread

DEFAULT_ANTHROPIC_API_VERSION: Final = "2023-06-01"

_CALLER_CREDENTIAL_HEADERS: Final = frozenset({"x-api-key", "authorization"})

_MESSAGE_MAPPINGS: Final = TypeAdapter(tuple[Mapping[str, object], ...])

_DECODED_JSON: Final = TypeAdapter(object)
_OAUTH_MAPPING: Final = TypeAdapter(Mapping[str, object])


class _AnthropicMessagesResponseFields(TypedDict, total=False, extra_items=object):
    pass


def _carries_caller_credential(headers: Mapping[str, str]) -> bool:
    """Whether the caller sent their own Anthropic credential, in which case this passthrough
    honors it and never mints. Matched case-insensitively: an SDK caller passing ``X-Api-Key``
    through extra_headers would otherwise slip the check and end up sending their key beside a
    minted federation Bearer."""
    return any(name.lower() in _CALLER_CREDENTIAL_HEADERS for name in headers)


DROP_UNSUPPORTED_ADAPTIVE_EFFORT_WARNING: Final = (
    "Dropping adaptive `thinking`/`output_config.effort` for model=%s: the model "
    "does not support extended thinking, or max_tokens is too small to fit the "
    "minimum thinking budget."
)

DROP_UNFITTING_REASONING_EFFORT_WARNING: Final = (
    "Dropping `thinking` mapped from reasoning_effort=%s for model=%s: max_tokens=%s "
    "is too small to fit the minimum thinking budget."
)


def messages_carry_output_config(messages: Sequence[object]) -> bool:
    return any(isinstance(message, Mapping) and "output_config" in message for message in messages)


_messages_carry_output_config = messages_carry_output_config


def _ensure_stop_sequence(response: AnthropicMessagesResponse) -> AnthropicMessagesResponse:
    if "stop_sequence" not in response:
        response["stop_sequence"] = None  # rebind-ok: normalize the request-owned response in place
    return response


_MESSAGES_ADAPTER: Final = TypeAdapter(list[dict[str, object]])


def _never_dropped(_text: str) -> bool:
    return False


class AnthropicMessagesConfig(BaseAnthropicMessagesConfig):
    _report_reasoning_drops: ClassVar[bool] = True

    @property
    def custom_llm_provider(self) -> str | None:
        return "anthropic"

    @property
    def _resolved_provider(self) -> str:
        return self.custom_llm_provider or "anthropic"

    @property
    def _beta_headers_provider(self) -> str:
        return self._resolved_provider

    @property
    def _deployment_thinking_capabilities(self) -> frozenset[str]:
        return frozenset()

    def _drop_thinking(
        self,
        optional_params: MutableMapping[str, object],  # mutable-ok: edits optional params in place
        model: str,
        custom_llm_provider: str,
        max_tokens: int | None,
    ) -> None:
        optional_params.pop("thinking", None)
        self._drop_clear_thinking_edits(optional_params, model, custom_llm_provider, max_tokens)

    def _drop_clear_thinking_edits(
        self,
        optional_params: MutableMapping[str, object],  # mutable-ok: edits optional params in place
        model: str,
        custom_llm_provider: str,
        max_tokens: int | None,
        *,
        warn: bool = True,
        effort_decided: bool = False,
    ) -> None:
        drop_clear_thinking_edits_for_model(
            optional_params, model, custom_llm_provider, warn=warn, effort_decided=effort_decided
        )

    def keeps_clear_thinking_edits_under_effort_none(
        self, context_management: object, model: str, custom_llm_provider: str, max_tokens: int | None
    ) -> bool:
        pinned: Final[dict[str, object]] = {  # mutable-ok: the effort translation rewrites the trial params in place
            "context_management": context_management,
            "thinking": {"type": "adaptive"},
            "reasoning_effort": "none",
        }
        self._translate_reasoning_effort_to_anthropic(
            model, pinned, max_tokens, custom_llm_provider, drop_params=True, warn_on_edit_removal=False
        )
        return pinned.get("context_management") == context_management

    def get_supported_anthropic_messages_params(self, model: str) -> list[str]:
        return [
            "messages",
            "model",
            "system",
            "max_tokens",
            "stop_sequences",
            "temperature",
            "top_p",
            "top_k",
            "tools",
            "tool_choice",
            "thinking",
            "context_management",
            *(("compaction",) if self._resolved_provider in NATIVE_COMPACTION_PROVIDERS else ()),
            "output_format",
            "inference_geo",
            "speed",
            "service_tier",
            "output_config",
            "reasoning_effort",
            "safeguards",
            "thread",
            "resumption",
            "server_timeout_minutes",
            # TODO: Add Anthropic `metadata` support
            # "metadata",
        ]

    def should_filter_anthropic_beta_headers(self) -> bool:
        return self._beta_headers_provider != "anthropic"

    def supports_message_threads(self) -> bool:
        return is_beta_header_supported_by_bundled_config(
            ANTHROPIC_BETA_HEADER_VALUES.MESSAGE_THREADS_2026_08_12.value, self._beta_headers_provider
        )

    def supports_resumption(self) -> bool:
        """
        Whether the upstream platform takes ``resumption`` and ``server_timeout_minutes``. Both need
        the resumption beta, so a platform whose beta map has no cell for it rejects them as extra inputs.
        """
        return is_beta_header_supported_by_bundled_config(
            ANTHROPIC_BETA_HEADER_VALUES.RESUMPTION_2026_10_08.value, self._beta_headers_provider
        )

    def drop_unserved_resumption(self, params: dict[str, object]) -> None:  # mutable-ok: pops the request's own dict
        if not self.supports_resumption():
            params.pop("resumption", None)
            params.pop("server_timeout_minutes", None)

    def supports_safeguards(self) -> bool:
        """
        Whether the upstream platform answers the ``safeguards`` body field itself. A platform
        whose beta header map column marks the dangerous-tool-use beta unsupported does not, and
        a platform the map does not list is trusted to unless its config says otherwise.
        """
        return not self.should_filter_anthropic_beta_headers() or (
            ANTHROPIC_BETA_HEADER_VALUES.DANGEROUS_TOOL_USE_2026_09_03.value
            not in get_unsupported_headers(self._beta_headers_provider)
        )

    def drops_safeguards(self, safeguards: object, drop_params: bool) -> bool:
        """
        ``safeguards`` and the dangerous-tool-use beta leave together for a platform that does not
        answer them, when the proxy classifies in its place or drop_params is set. Otherwise both
        are forwarded as sent and the platform answers its own 400, like any unsupported param.
        """
        return not self.supports_safeguards() and (
            drop_params or litellm.drop_params is True or proxy_serves_safeguards(safeguards)
        )

    def _remove_scope_from_cache_control(self, anthropic_messages_request: dict) -> None:
        """
        Remove `scope` field from cache_control blocks.

        Some providers (Vertex AI, Azure AI Foundry) do not support the `scope`
        field in cache_control (e.g. "global" for cross-request caching).
        Processes both `system` and `messages` content blocks.
        """

        def _sanitize(cache_control: object) -> None:
            if isinstance(cache_control, dict):
                cache_control.pop("scope", None)

        def _process_content_list(content: list[object]) -> None:
            for item in content:
                if isinstance(item, dict) and "cache_control" in item:
                    _sanitize(item["cache_control"])

        if "system" in anthropic_messages_request:
            system: Final = anthropic_messages_request["system"]
            if isinstance(system, list):
                _process_content_list(system)

        if "messages" in anthropic_messages_request:
            for message in anthropic_messages_request["messages"]:
                if isinstance(message, dict) and "content" in message:
                    content = message["content"]
                    if isinstance(content, list):
                        _process_content_list(content)

    def should_strip_billing_metadata(self) -> bool:
        """
        Whether to drop x-anthropic-billing-header system blocks before sending upstream.

        The first-party Anthropic API uses these blocks for Claude Code attribution, so the
        base config keeps them. Providers that reject them override this to True.
        """
        return False

    def should_strip_malformed_billing_metadata(self) -> bool:
        """
        Whether to drop system blocks that carry the billing prefix without Claude Code's fields.

        Hosts that keep Claude Code's block and answer 400 to any other use of the prefix override this to True.
        """
        return False

    def should_strip_only_leading_billing_metadata(self) -> bool:
        """
        Whether the drop stops at the first kept system block.

        Vertex AI and Bedrock only mind the prefix at the start of the system prompt, so a later
        block that starts with it is the caller's own text and stays.
        """
        return False

    def _strips_some_billing_metadata(self) -> bool:
        return self.should_strip_billing_metadata() or self.should_strip_malformed_billing_metadata()

    def hoists_wrapped_defer_loading(self, model: str) -> bool:
        return is_claude_model_target(self._resolved_provider, model)

    def tools_for_upstream(self, tools: Sequence[object], model: str, drop_params: object) -> Sequence[object]:
        return tools_without_custom_field(
            tools,
            hoist_defer_loading=self.hoists_wrapped_defer_loading(model),
            drop_custom=drops_unsupported_params(drop_params),
        )

    @staticmethod
    def _filter_billing_headers_from_system(system_param, only_malformed: bool = False, only_leading: bool = False):
        """
        Filter out x-anthropic-billing-header metadata from system parameter.

        Args:
            system_param: Can be a string or a list of system message content blocks
            only_malformed: Keep Claude Code's own billing header and drop other text with the prefix
            only_leading: Drop the blocks ahead of the first kept one, so text further down that
                happens to start with the prefix still reaches the model. Unless only_malformed is set,
                Claude Code's own billing header is still dropped further down, since its value differs
                per conversation and would change the cached prompt prefix

        Returns:
            Filtered system parameter (string or list), or None if all content was filtered
        """
        is_dropped: Final = is_malformed_billing_header if only_malformed else is_billing_header
        is_dropped_after_kept_block: Final = (
            is_dropped if not only_leading else _never_dropped if only_malformed else is_claude_code_attribution_block
        )
        if isinstance(system_param, str):
            # If it's a string and starts with billing header, filter it out
            if is_dropped(system_param):
                return None
            return system_param
        elif isinstance(system_param, list):
            # Filter list of system content blocks
            filtered_list: Final[list[object]] = []
            for content_block in system_param:
                if isinstance(content_block, dict):
                    text = content_block.get("text", "")
                    content_type = content_block.get("type", "")
                    drops = is_dropped_after_kept_block if filtered_list else is_dropped
                    if content_type == "text" and isinstance(text, str) and drops(text):
                        continue
                    filtered_list.append(content_block)
                else:
                    # Keep non-dict items as-is
                    filtered_list.append(content_block)
            return filtered_list if len(filtered_list) > 0 else None
        else:
            return system_param

    def _strip_beta_gated_system_turns(
        self, messages: Sequence[Mapping[str, object]], model: str, drop_params: object
    ) -> Sequence[Mapping[str, object]]:
        if not has_beta_headers_config(self._resolved_provider):
            return messages
        gated: Final = strip_beta_gated_system_messages(
            messages, frozenset(), drop_params=drop_params, supports_per_turn_effort=False
        )
        log_beta_gated_strips(gated.stripped, model=model, provider=self._resolved_provider)
        return _MESSAGE_MAPPINGS.validate_python(gated.messages) if gated.stripped else messages

    def _normalize_system_role_messages(
        self, anthropic_messages_request: dict[str, object], model: str, drop_params: object
    ) -> None:
        """Normalize ``role: "system"`` entries in ``messages`` per the Anthropic
        ``/v1/messages`` contract, which the first-party API, Bedrock Invoke,
        Vertex, and Azure Foundry all enforce identically.

        A *leading* run of system entries is rejected on every model ("messages.0:
        use the top-level 'system' parameter for the initial system prompt") and
        must be hoisted into the top-level ``system`` field. Models flagged
        ``supports_mid_conversation_system`` in the cost map (Claude 4.8+ and the
        5 family) accept a *mid-conversation* entry (e.g. Claude Code's
        ``mid-conversation-system-2026-04-07`` reminders) in place, where it MUST
        stay: hoisting one mutates the ``system`` prefix and invalidates the
        prompt cache for the whole message history. Older Claude models reject the
        role in every position ("role 'system' is not supported on this model"),
        so without the flag a mid-conversation entry is converted to a user turn
        in place (prefixed with an operator note) rather than hoisted: hoisting
        would mutate the ``system`` prefix and likewise collapse the cache, while
        the in-place conversion keeps everything before it byte-identical. Like
        the hoist, the conversion carries only the entry's content. A run of
        entries wedged between an assistant ``tool_use`` turn and its
        ``tool_result`` turn is placed after that turn instead, since a user
        turn in between would split the tool call from its result ("tool_use
        ids were found without tool_result blocks immediately after") while
        consecutive user turns merge upstream.
        Billing-header system blocks are stripped from the top-level ``system``
        field when ``should_strip_billing_metadata`` says so, regardless of
        whether anything was hoisted.

        Subclasses whose upstream rejects the role opt in by calling this from
        their ``transform_anthropic_messages_request``; the first-party Anthropic
        path forwards ``messages`` untouched and never calls it."""
        from litellm.utils import supports_factory

        messages: Final = anthropic_messages_request.get("messages")
        if not isinstance(messages, list):
            return
        leading_count: Final = next(
            (i for i, m in enumerate(messages) if not is_system_role_message(m)),
            len(messages),
        )
        hoisted: Final = messages[:leading_count]
        remaining: Final = (
            messages[leading_count:]
            if supports_factory(
                model=model,
                custom_llm_provider=self.custom_llm_provider,
                key="supports_mid_conversation_system",
            )
            else list(
                convert_mid_conversation_system_turns(
                    self._strip_beta_gated_system_turns(
                        messages[leading_count:],  # pyright: ignore[reportUnknownArgumentType]  # messages comes from the bare request dict
                        model=model,
                        drop_params=drop_params,
                    )
                )
            )
        )
        if hoisted or remaining != messages:
            anthropic_messages_request["messages"] = remaining
        system_content: Final = [
            block
            for source in (
                anthropic_messages_request.get("system") or None,
                *(m.get("content") for m in hoisted),
            )
            for block in as_system_content_blocks(source)
        ]
        filtered_system: Final = (
            self._filter_billing_headers_from_system(
                system_content,
                only_malformed=not self.should_strip_billing_metadata(),
                only_leading=self.should_strip_only_leading_billing_metadata(),
            )
            if self._strips_some_billing_metadata()
            else system_content
        )
        if filtered_system:
            anthropic_messages_request["system"] = filtered_system
        else:
            anthropic_messages_request.pop("system", None)

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict,
        litellm_params: dict,
        stream: bool | None = None,
    ) -> str:
        return ensure_api_route(AnthropicModelInfo.get_api_base(api_base) or "https://api.anthropic.com", "v1/messages")

    def validate_anthropic_messages_environment(
        self,
        headers: dict,
        model: str,
        messages: Sequence[object],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> tuple[dict, str | None]:
        provider_token: Final = self._provider_oauth_token(
            _OAUTH_MAPPING.validate_python(litellm_params), api_base, model
        )
        if provider_token is None:
            oauth_headers, oauth_api_key = optionally_handle_anthropic_oauth(headers=headers, api_key=api_key)
            if not _carries_caller_credential(oauth_headers):
                self._apply_env_auth_header(
                    oauth_headers,
                    self._require_auth_header(
                        AnthropicModelInfo.get_auth_header(oauth_api_key, api_base=api_base),
                        model=model,
                    ),
                )
        else:
            oauth_headers = {  # rebind-ok: both branches provide headers for the existing finalizer
                **oauth_credential_free_headers(_OAUTH_MAPPING.validate_python(headers)),
                "authorization": f"Bearer {provider_token}",
            }
        return self.finalize_messages_headers(oauth_headers, optional_params, messages), api_base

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
        if type(self).validate_anthropic_messages_environment is not (
            AnthropicMessagesConfig.validate_anthropic_messages_environment
        ):
            # a subclass sync override must keep winning on the async path
            return self.validate_anthropic_messages_environment(
                headers=headers,
                model=model,
                messages=messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
                api_key=api_key,
                api_base=api_base,
            )
        params: Final = _OAUTH_MAPPING.validate_python(litellm_params)
        provider_token: Final = (
            await to_thread(self._provider_oauth_token, params, api_base, model)
            if params.get("oauth_client_credentials") is True
            else None
        )
        if provider_token is None:
            oauth_headers, oauth_api_key = optionally_handle_anthropic_oauth(headers=headers, api_key=api_key)
            if not _carries_caller_credential(oauth_headers):
                self._apply_env_auth_header(
                    oauth_headers,
                    self._require_auth_header(
                        await AnthropicModelInfo.aget_auth_header(oauth_api_key, api_base=api_base),
                        model=model,
                    ),
                )
        else:
            oauth_headers = {  # rebind-ok: both branches provide headers for the existing finalizer
                **oauth_credential_free_headers(_OAUTH_MAPPING.validate_python(headers)),
                "authorization": f"Bearer {provider_token}",
            }
        return self.finalize_messages_headers(oauth_headers, optional_params, messages), api_base

    def _provider_oauth_token(self, params: Mapping[str, object], api_base: str | None, model: str) -> str | None:
        if self._resolved_provider != "anthropic":
            return None
        return provider_oauth_token(params, api_base=api_base, provider=self._resolved_provider, model=model)

    def _require_auth_header(self, auth_header: Mapping[str, str] | None, model: str) -> Mapping[str, str]:
        if auth_header is None:
            raise AuthenticationError(
                message=(
                    "Missing Anthropic API Key - A call is being made to anthropic but no key is set "
                    "either in the environment variables or via params. Please set `ANTHROPIC_API_KEY` "
                    "or `ANTHROPIC_AUTH_TOKEN` in your environment vars"
                ),
                llm_provider=self._resolved_provider,
                model=model,
            )
        return auth_header

    @staticmethod
    def _apply_env_auth_header(headers: dict, auth_header: Mapping[str, str] | None) -> None:  # mutable-ok: out-param
        if auth_header is None:
            return
        merged_beta: Final = merge_anthropic_beta_headers(
            headers.get("anthropic-beta"), auth_header.get("anthropic-beta")
        )
        headers.update(auth_header)
        if merged_beta:
            headers["anthropic-beta"] = merged_beta

    def finalize_messages_headers(
        self,
        headers: dict,  # mutable-ok: out-param
        optional_params: dict,  # mutable-ok: out-param
        messages: Sequence[object],
    ) -> dict:  # mutable-ok: out-param
        if "anthropic-version" not in headers:
            headers["anthropic-version"] = DEFAULT_ANTHROPIC_API_VERSION
        if "content-type" not in headers:
            headers["content-type"] = "application/json"
        return self._update_headers_with_anthropic_beta(
            headers=headers,
            optional_params=optional_params,
            messages=messages,
        )

    def _translate_reasoning_effort_to_anthropic(
        self,
        model: str,
        optional_params: dict[str, object],
        max_tokens: int | None,
        custom_llm_provider: str,
        drop_params: bool = False,
        *,
        warn_on_edit_removal: bool = True,
    ) -> None:
        """Map OpenAI-style ``reasoning_effort`` to native Anthropic params.

        Caller-supplied ``thinking`` / ``output_config`` win over the alias.
        ``effort='none'`` disables optional default thinking and clears effort. Invalid efforts raise a 400. A mapped
        thinking budget is capped below ``max_tokens`` and dropped when even
        the minimum budget cannot fit.
        """
        from litellm.exceptions import BadRequestError as _BadRequestError
        from litellm.llms.anthropic.chat.transformation import (
            REASONING_EFFORT_TO_OUTPUT_CONFIG_EFFORT,
            AnthropicConfig,
        )

        reasoning_effort: Final = optional_params.pop("reasoning_effort", None)
        if not isinstance(reasoning_effort, str):
            return

        drops_clear_thinking_edits: Final = drop_params or requests_thinking(optional_params.get("thinking"))
        if reasoning_effort == "none":
            optional_params.pop("thinking", None)
            optional_params.pop("output_config", None)

        try:
            mapped_thinking: Final = AnthropicConfig.map_reasoning_effort(
                reasoning_effort=reasoning_effort,
                model=model,
                custom_llm_provider=custom_llm_provider,
                drop_params=drop_params,
            )
        except _BadRequestError as e:
            raise AnthropicError(message=str(e.message), status_code=400)

        if mapped_thinking is None:
            if drops_clear_thinking_edits:
                self._drop_clear_thinking_edits(
                    optional_params,
                    model,
                    custom_llm_provider,
                    max_tokens,
                    warn=warn_on_edit_removal,
                    effort_decided=True,
                )
            return

        fitted_thinking: Final = AnthropicConfig.cap_thinking_budget_to_max_tokens(mapped_thinking, max_tokens)
        if fitted_thinking is None:
            verbose_logger.warning(DROP_UNFITTING_REASONING_EFFORT_WARNING, reasoning_effort, model, max_tokens)
            if "thinking" not in optional_params:
                self._drop_thinking(optional_params, model, custom_llm_provider, max_tokens)
            return

        optional_params.setdefault("thinking", fitted_thinking)
        if fitted_thinking.get("type") in ("disabled", "between_tools"):
            if drops_clear_thinking_edits:
                self._drop_clear_thinking_edits(
                    optional_params,
                    model,
                    custom_llm_provider,
                    max_tokens,
                    warn=warn_on_edit_removal,
                    effort_decided=True,
                )
            return
        if AnthropicModelInfo.is_adaptive_thinking_model(model, custom_llm_provider):
            mapped_effort: Final = REASONING_EFFORT_TO_OUTPUT_CONFIG_EFFORT.get(reasoning_effort)
            if mapped_effort is None:
                raise AnthropicError(
                    message=(
                        f"Invalid reasoning_effort: {reasoning_effort!r}. "
                        f"Must be one of: 'minimal', 'low', 'medium', 'high', "
                        f"'xhigh', 'max', 'none'"
                    ),
                    status_code=400,
                )
            gate_error: Final = AnthropicConfig.validate_effort_for_model(model, mapped_effort, custom_llm_provider)
            if gate_error is not None:
                raise AnthropicError(message=gate_error, status_code=400)
            existing_output_config = optional_params.get("output_config")
            if not isinstance(existing_output_config, dict):
                existing_output_config = {}
            existing_output_config.setdefault("effort", mapped_effort)
            optional_params["output_config"] = existing_output_config

    def _translate_adaptive_effort_for_non_adaptive_model(
        self, model: str, optional_params: dict[str, object], max_tokens: int | None, custom_llm_provider: str
    ) -> None:
        """Translate the 4.6+ adaptive-thinking interface (``thinking.type=adaptive``
        and/or ``output_config.effort``) down to what an older Anthropic model
        supports. Clients like Claude Code send this interface unconditionally, so
        without translation it reaches a pre-4.6 model and Anthropic rejects it with
        "This model does not support the effort parameter".

        The reshape is silent, matching how the messages path already strips
        unsupported ``output_config`` for older models (bedrock invoke, issue
        #22797): the goal is to keep the request working, not to fail it.

        ``thinking.type=adaptive`` and ``output_config.effort`` are independent
        capabilities. Adaptive thinking needs ``supports_adaptive_thinking`` (4.6+);
        ``output_config.effort`` needs ``supports_output_config``, which some
        non-adaptive models (e.g. Claude Opus 4.5) advertise on its own. So the two
        are handled separately:

        - Adaptive-thinking models (4.6+): both are native, left untouched.
        - ``supports_output_config`` but non-adaptive (Opus 4.5): keep
          ``output_config.effort`` (native), only drop the unsupported adaptive
          ``thinking`` block. When adaptive thinking is being dropped and the
          effort level itself isn't supported by the model (e.g. ``xhigh``/``max``
          on Opus 4.5, which only accepts low/medium/high, while ``xhigh`` is
          Claude Code's default), fall through to the legacy translation below
          instead of forwarding a level Anthropic would reject. Effort-only
          requests are always left untouched: provider subclasses own their level
          normalization (bedrock clamps ``xhigh`` to the model's ceiling after
          this base transform runs).
        - Thinking-capable but neither (``supports_reasoning``, e.g. Haiku/Sonnet
          4.5): map effort to legacy ``thinking={type: enabled, budget_tokens}`` via
          ``AnthropicConfig._map_reasoning_effort``, capped below ``max_tokens``
          (Anthropic requires ``max_tokens > budget_tokens``) and dropped when
          ``max_tokens`` can't fit even the minimum budget.
        - No reasoning support: ``thinking`` is dropped.

        For the last two, only the consumed ``effort`` key is removed from
        ``output_config``; any residual (e.g. ``format``) is left for provider
        subclasses to handle.
        """
        from litellm.exceptions import BadRequestError as _BadRequestError
        from litellm.llms.anthropic.chat.transformation import AnthropicConfig

        if "supports_adaptive_thinking" in self._deployment_thinking_capabilities or (
            AnthropicConfig.is_adaptive_thinking_model(model, custom_llm_provider)
        ):
            return

        output_config: Final = optional_params.get("output_config")
        thinking: Final = optional_params.get("thinking")
        effort: Final = output_config.get("effort") if isinstance(output_config, dict) else None
        adaptive_thinking: Final = isinstance(thinking, dict) and thinking.get("type") == "adaptive"
        if effort is None and not adaptive_thinking:
            return

        # Models that natively accept `output_config.effort` but are not adaptive (Claude Opus 4.5).
        # Keep the native effort and only drop the adaptive `thinking` block, which these models
        # reject. Effort-only requests pass through so provider subclasses (bedrock/vertex) keep
        # owning level clamping; an adaptive request only stays here when its effort level is one
        # the model supports, otherwise it falls through to the legacy budget translation below.
        if AnthropicConfig.model_supports_effort_param(model, custom_llm_provider) and (
            not adaptive_thinking
            or AnthropicConfig.validate_effort_for_model(model, effort, custom_llm_provider) is None
        ):
            if adaptive_thinking:
                self._drop_thinking(optional_params, model, custom_llm_provider, max_tokens)
            return

        supports_thinking: Final = AnthropicModelInfo.supports_model_capability(
            model, "supports_reasoning", custom_llm_provider
        )
        try:
            legacy_thinking: Final = (
                AnthropicConfig.map_reasoning_effort(
                    reasoning_effort=effort or "medium",
                    model=model,
                    custom_llm_provider=custom_llm_provider,
                )
                if supports_thinking
                else None
            )
        except _BadRequestError as e:
            raise AnthropicError(message=str(e.message), status_code=400)
        capped_thinking: Final = (
            AnthropicConfig.cap_thinking_budget_to_max_tokens(legacy_thinking, max_tokens)
            if legacy_thinking is not None
            else None
        )

        if capped_thinking is not None:
            optional_params["thinking"] = capped_thinking
        else:
            verbose_logger.warning(DROP_UNSUPPORTED_ADAPTIVE_EFFORT_WARNING, model)
            self._drop_thinking(optional_params, model, custom_llm_provider, max_tokens)

        if isinstance(output_config, dict) and "effort" in output_config:
            residual: Final = {k: v for k, v in output_config.items() if k != "effort"}
            if residual:
                optional_params["output_config"] = residual
            else:
                optional_params.pop("output_config", None)

    def _fit_client_thinking_to_max_tokens(
        self,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: edits optional params in place
        max_tokens: object,
        litellm_params: GenericLiteLLMParams,
    ) -> None:
        if lax_bool(litellm_params.get(FIT_THINKING_BUDGET_TO_MAX_TOKENS)) is not True:
            return
        from litellm.llms.anthropic.chat.transformation import (
            AnthropicConfig,
            ClientThinkingDropped,
            ClientThinkingKept,
            ClientThinkingLowered,
        )

        fit: Final = AnthropicConfig.fit_client_thinking_to_max_tokens(
            optional_params.get("thinking"), max_tokens, model
        )
        if self._report_reasoning_drops:
            fit.warn()
        match fit:
            case ClientThinkingLowered(thinking=lowered):
                optional_params["thinking"] = dict(lowered)  # rebind-ok: edits the request params in place
            case ClientThinkingDropped(max_tokens=limit):
                self._drop_thinking(optional_params, model, self._resolved_provider, limit)
            case ClientThinkingKept():
                pass

    @staticmethod
    def _drop_incompatible_temperature_for_thinking(
        model: str, optional_params: dict[str, object], custom_llm_provider: str
    ) -> None:
        """Anthropic rejects any ``temperature`` other than 1 while extended thinking
        is enabled ("temperature may only be set to 1 when thinking is enabled").

        Clients like Claude Code send ``thinking``/``output_config.effort`` together
        with a pinned ``temperature`` (e.g. the safety classifier uses ``temperature=0``
        for determinism). When the request lands on a non-adaptive model, the effort
        interface is reshaped above into legacy ``thinking={type: enabled}`` (or kept
        as ``output_config.effort`` on Opus 4.5), and the leftover ``temperature`` would
        400. Preserving the thinking the caller asked for wins over an unhonorable
        sampling value (Anthropic forces ``temperature=1`` under thinking regardless),
        so drop it and let the API default apply.

        Adaptive models (4.6+) own this natively and are left untouched.
        """
        if AnthropicModelInfo.is_adaptive_thinking_model(model, custom_llm_provider):
            return
        temperature: Final = optional_params.get("temperature")
        if temperature is None or temperature == 1:
            return
        thinking: Final = optional_params.get("thinking")
        output_config: Final = optional_params.get("output_config")
        thinking_enabled: Final = isinstance(thinking, dict) and thinking.get("type") == "enabled"
        effort_enabled: Final = isinstance(output_config, dict) and output_config.get("effort") is not None
        if thinking_enabled or effort_enabled:
            optional_params.pop("temperature", None)

    def _drop_incompatible_temperature_unless_deployment_is_adaptive(
        self,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: edits optional params in place
    ) -> None:
        thinking: Final = as_str_mapping(optional_params.get("thinking"))
        legacy_thinking: Final = thinking is not None and thinking.get("type") == "enabled"
        if "supports_adaptive_thinking" in self._deployment_thinking_capabilities and not legacy_thinking:
            return
        self._drop_incompatible_temperature_for_thinking(
            model=model, optional_params=optional_params, custom_llm_provider=self._resolved_provider
        )

    def anthropic_api_version(self, headers: Mapping[str, object], api_base: str | None) -> str | None:
        serves_versions: Final = self._resolved_provider == "anthropic" and serves_anthropic_api_versions(
            AnthropicModelInfo.resolve_anthropic_api_base(api_base)
        )
        return requested_api_version(headers) if serves_versions else None

    def strips_beta_gated_fields_from_final_headers(self) -> bool:
        """False on legs whose final ``anthropic_beta`` list is only known after this transform (Bedrock Invoke),
        which strip beta-gated fields themselves once that list exists, and on providers with no row in
        ``anthropic_beta_headers_config.json``, whose filter drops every beta and so cannot say which fields fail."""
        return has_beta_headers_config(self._beta_headers_provider)

    def transform_anthropic_messages_request(
        self,
        model: str,
        messages: list[dict],
        anthropic_messages_optional_request_params: dict,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> dict[str, object]:
        """
        No transformation is needed for Anthropic messages


        This takes in a request in the Anthropic /v1/messages API spec -> transforms it to /v1/messages API spec (i.e) no transformation is needed
        """
        max_tokens: Final = anthropic_messages_optional_request_params.pop("max_tokens", None)
        if max_tokens is None:
            raise AnthropicError(
                message="max_tokens is required for Anthropic /v1/messages API",
                status_code=400,
            )

        if "safeguards" in anthropic_messages_optional_request_params and self.drops_safeguards(
            anthropic_messages_optional_request_params["safeguards"],  # pyright: ignore[reportUnknownArgumentType]  # the request params arrive as a bare dict
            litellm_params.drop_params is True,
        ):
            anthropic_messages_optional_request_params.pop("safeguards")  # pyright: ignore[reportUnknownMemberType]  # the request params arrive as a bare dict

        self.drop_unserved_resumption(anthropic_messages_optional_request_params)  # pyright: ignore[reportUnknownArgumentType]  # the request params arrive as a bare dict

        output_format: Final[object] = anthropic_messages_optional_request_params.get("output_format")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the request params arrive as a bare dict
        if (
            output_format is not None
            and not isinstance(output_format, Mapping)
            and drops_unsupported_params(litellm_params.drop_params)
        ):
            anthropic_messages_optional_request_params.pop("output_format")  # pyright: ignore[reportUnknownMemberType]  # the request params arrive as a bare dict

        thinking_drop_params: Final = drops_unsupported_params(getattr(litellm_params, "drop_params", None))
        requested_reasoning_effort: Final = OPAQUE_VALUE.validate_python(
            anthropic_messages_optional_request_params.get("reasoning_effort")  # pyright: ignore[reportUnknownMemberType]  # the request params arrive as a bare dict
        )
        self._translate_reasoning_effort_to_anthropic(
            model=model,
            optional_params=anthropic_messages_optional_request_params,  # pyright: ignore[reportUnknownArgumentType]  # the request params arrive as a bare dict
            max_tokens=max_tokens,
            custom_llm_provider=self._resolved_provider,
            drop_params=thinking_drop_params,
        )
        if self._report_reasoning_drops:
            warn_non_string_reasoning_effort(requested_reasoning_effort, model)

        requested_thinking: Final = OPAQUE_VALUE.validate_python(
            anthropic_messages_optional_request_params.get("thinking")  # pyright: ignore[reportUnknownMemberType]  # the request params arrive as a bare dict
        )
        AnthropicModelInfo.map_disabled_thinking(
            model=model,
            optional_params=anthropic_messages_optional_request_params,
            custom_llm_provider=self._resolved_provider,
            deployment_capabilities=self._deployment_thinking_capabilities,
        )
        dropped_budget: Final = AnthropicModelInfo.translate_legacy_thinking_for_adaptive_model_silently(
            model=model,
            optional_params=anthropic_messages_optional_request_params,
            custom_llm_provider=self._resolved_provider,
            drop_params=getattr(litellm_params, "drop_params", None) is True,
        )
        if dropped_budget is not None and self._report_reasoning_drops:
            dropped_budget.warn(model)

        self._translate_adaptive_effort_for_non_adaptive_model(
            model=model,
            optional_params=anthropic_messages_optional_request_params,  # pyright: ignore[reportUnknownArgumentType]  # the request params arrive as a bare dict
            max_tokens=max_tokens,
            custom_llm_provider=self._resolved_provider,
        )
        self._fit_client_thinking_to_max_tokens(
            model=model,
            optional_params=anthropic_messages_optional_request_params,  # pyright: ignore[reportUnknownArgumentType]  # the request params arrive as a bare dict
            max_tokens=max_tokens,  # pyright: ignore[reportUnknownArgumentType]  # max_tokens is popped from the bare request dict
            litellm_params=litellm_params,
        )
        always_on_thinking_dropped: Final = (
            "thinking_always_on" in self._deployment_thinking_capabilities
            and "thinking" not in anthropic_messages_optional_request_params
        )
        if thinking_drop_params and disables_thinking(requested_thinking) and not always_on_thinking_dropped:
            self._drop_clear_thinking_edits(
                optional_params=anthropic_messages_optional_request_params,  # pyright: ignore[reportUnknownArgumentType]  # the request params arrive as a bare dict
                model=model,
                custom_llm_provider=self._resolved_provider,
                max_tokens=max_tokens,  # pyright: ignore[reportUnknownArgumentType]  # max_tokens is popped from the bare request dict
            )

        self._drop_incompatible_temperature_unless_deployment_is_adaptive(
            model=model,
            optional_params=anthropic_messages_optional_request_params,
        )

        dropped_sampling_params: Final = sampling_params_to_drop(
            anthropic_messages_optional_request_params,  # pyright: ignore[reportUnknownArgumentType]  # the base signature types this as a bare dict
            self.anthropic_api_version(headers, getattr(litellm_params, "api_base", None)),  # pyright: ignore[reportUnknownArgumentType]  # the base signature types this as a bare dict
            model=model,
            provider=self._resolved_provider,
            drop_params=drops_unsupported_params(getattr(litellm_params, "drop_params", None)),
        )
        if isinstance(dropped_sampling_params, UnsupportedParamsError):
            raise dropped_sampling_params

        system_param: Final = anthropic_messages_optional_request_params.get("system")
        if self._strips_some_billing_metadata() and system_param is not None:
            filtered_system: Final = self._filter_billing_headers_from_system(
                system_param,  # pyright: ignore[reportUnknownArgumentType]  # the base signature types this as a bare dict
                only_malformed=not self.should_strip_billing_metadata(),
                only_leading=self.should_strip_only_leading_billing_metadata(),
            )
            if filtered_system is not None and len(filtered_system) > 0:
                anthropic_messages_optional_request_params["system"] = filtered_system
            else:
                anthropic_messages_optional_request_params.pop("system", None)

        # Transform context_management from OpenAI format to Anthropic format if needed
        context_management_param: Final = anthropic_messages_optional_request_params.get("context_management")
        if context_management_param is not None:
            from litellm.llms.anthropic.chat.transformation import AnthropicConfig

            transformed_context_management: Final = AnthropicConfig.map_openai_context_management_to_anthropic(
                context_management_param
            )
            if transformed_context_management is not None:
                anthropic_messages_optional_request_params["context_management"] = transformed_context_management
            elif drops_unsupported_params(litellm_params.drop_params):
                anthropic_messages_optional_request_params.pop("context_management")

        ####### get required params for all anthropic messages requests ######
        # Lazy %s: the f-string previously stringified the entire messages
        # payload on every request regardless of log level (a full scan of the
        # request body on the hot path). Defer it to when DEBUG is enabled.
        verbose_logger.debug("TRANSFORMATION DEBUG - Messages: %s", messages)

        # Auto-strip advisor blocks from history if advisor tool is absent.
        # Prevents Anthropic 400: advisor_tool_result in history requires advisor tool.
        # A thread continue turn omits tools by contract and the stored tools still apply, so it keeps them.
        tools: Final = with_resolved_native_advisor_models(
            anthropic_messages_optional_request_params.get("tools"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # the request params arrive as a bare dict
            {bucket: litellm_params.get(bucket) for bucket in ("metadata", "litellm_metadata")},
        )
        _tools: Final = tools if isinstance(tools, list) else []
        _has_advisor: Final = any(isinstance(t, dict) and t.get("type") == ANTHROPIC_ADVISOR_TOOL_TYPE for t in _tools)
        if not _has_advisor and not continues_message_thread(
            anthropic_messages_optional_request_params.get("thread")  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # the request params arrive as a bare dict
        ):
            messages = strip_advisor_blocks_from_messages(
                messages, drop_params=getattr(litellm_params, "drop_params", None), model=model
            )

        gated: Final = (
            strip_beta_gated_native_request(
                headers,  # pyright: ignore[reportUnknownArgumentType]  # the base signature types this as a bare dict
                anthropic_messages_optional_request_params,  # pyright: ignore[reportUnknownArgumentType]  # the base signature types this as a bare dict
                messages,  # pyright: ignore[reportUnknownArgumentType]  # the base signature types this as a bare list
                drop_params=getattr(litellm_params, "drop_params", None),
                supports_per_turn_effort=supports_per_turn_effort(model, self._resolved_provider, litellm_params),
            )
            if self.strips_beta_gated_fields_from_final_headers()
            else unstripped_native_request(anthropic_messages_optional_request_params, messages)  # pyright: ignore[reportUnknownArgumentType]  # the base signature types these as bare dicts
        )
        log_beta_gated_strips(gated.stripped, model=model, provider=self._resolved_provider)
        base_model: Final = getattr(litellm_params, "base_model", None)
        anthropic_messages_request: Final[AnthropicMessagesRequest] = AnthropicMessagesRequest(
            messages=strip_unsignable_thinking_blocks_for_claude(
                strip_encrypted_reasoning_blocks_from_anthropic_messages(
                    drop_non_string_texts(
                        _MESSAGES_ADAPTER.validate_python(gated.messages) if gated.messages_stripped else messages,
                        getattr(litellm_params, "drop_params", None),
                    )
                ),
                model=model,
                base_model=base_model if isinstance(base_model, str) else None,
                custom_llm_provider=self._resolved_provider,
                api_base=getattr(litellm_params, "api_base", None),
            ),
            max_tokens=max_tokens,
            model=model,
            **{  # pyright: ignore[reportUnknownArgumentType]  # the request params arrive as a bare dict
                name: value
                for name, value in anthropic_messages_optional_request_params.items()  # pyright: ignore[reportUnknownVariableType]  # the base signature types this as a bare dict
                if name not in dropped_sampling_params
            },
        )
        request: Final = (
            {**dict(anthropic_messages_request), "thinking": gated.thinking}
            if gated.thinking_stripped
            else dict(anthropic_messages_request)  # pyright: ignore[reportUnknownVariableType]  # built from the base signature's bare dict
        )
        if not isinstance(tools, list):
            return request
        return {
            **request,
            "tools": self.tools_for_upstream(
                OBJECT_LIST_ADAPTER.validate_python(tools), model, litellm_params.drop_params
            ),
        }

    def transform_anthropic_messages_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> AnthropicMessagesResponse:
        try:
            raw_response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception:
            raise AnthropicError(message=raw_response.text, status_code=raw_response.status_code)
        response: Final = AnthropicMessagesResponse(
            **_AnthropicMessagesResponseFields(**keyword_arguments(raw_response_json, AnthropicMessagesResponse))
        )
        return _ensure_stop_sequence(response)

    def get_async_streaming_response_iterator(
        self,
        model: str,
        httpx_response: httpx.Response,
        request_body: dict[str, object],  # mutable-ok: mirrors the base signature
        litellm_logging_obj: LiteLLMLoggingObj,
    ) -> AsyncIterator[bytes]:
        """Helper function to handle Anthropic streaming responses using the existing logging handlers"""
        from litellm.llms.anthropic.messages.native.streaming_iterator import (
            BaseAnthropicMessagesStreamingIterator,
        )

        # Use the shared streaming handler for Anthropic
        handler: Final = BaseAnthropicMessagesStreamingIterator(
            litellm_logging_obj=litellm_logging_obj,
            request_body=request_body,
        )
        return handler.get_async_streaming_response_iterator(
            httpx_response=httpx_response,
            request_body=request_body,
            litellm_logging_obj=litellm_logging_obj,
        )

    def _update_headers_with_anthropic_beta(
        self,
        headers: dict,
        optional_params: dict,
        custom_llm_provider: str = "anthropic",
        messages: Sequence[object] = (),
        beta_map_provider: str | None = None,
        drop_params: bool = False,
    ) -> dict:
        """
        Auto-inject anthropic-beta headers based on features used.

        Handles:
        - context_management: adds 'context-management-2025-06-27'
        - tool_search: adds provider-specific tool search header
        - output_format: adds 'structured-outputs-2025-11-13'
        - speed: adds 'fast-mode-2026-02-01'
        - a message carrying output_config: adds 'per-turn-control-2026-07-01'
        - resumption or server_timeout_minutes: adds 'resumption-2026-10-08'

        Args:
            headers: Request headers dict
            optional_params: Optional parameters including tools, context_management, output_format, speed
            custom_llm_provider: Provider name for looking up correct tool search header
            messages: Request messages, scanned for per-message output_config
            beta_map_provider: Provider whose beta map column gates safeguards, defaults to custom_llm_provider
            drop_params: Whether the deployment or request set drop_params
        """
        beta_values: Final[set[str]] = set()
        threaded: Final = optional_params.get("thread") is not None  # pyright: ignore[reportUnknownMemberType]  # the optional params arrive as a bare dict
        scanned_messages: Final = (
            ()
            if continues_message_thread(optional_params.get("thread"))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # the optional params arrive as a bare dict
            else messages
        )

        existing_beta: Final = tuple(
            piece.strip()
            for key, value in headers.items()
            if key.lower() == "anthropic-beta"
            for piece in value.split(",")
            if piece.strip()
        )
        beta_values.update(existing_beta)

        if requires_native_compaction_beta(custom_llm_provider, optional_params, scanned_messages):
            beta_values.add(ANTHROPIC_BETA_HEADER_VALUES.COMPACT_2026_09_04.value)

        beta_values.update(context_management_betas(optional_params.get("context_management")))

        # Check for structured outputs. Anthropic's newer request shape nests
        # the schema under output_config.format; the older top-level
        # output_format remains supported for backwards compatibility.
        output_config: Final = optional_params.get("output_config")
        if optional_params.get("output_format") is not None or (
            isinstance(output_config, dict) and output_config.get("format") is not None
        ):
            beta_values.add(ANTHROPIC_BETA_HEADER_VALUES.STRUCTURED_OUTPUT_2025_09_25.value)

        # Check for fast mode
        if optional_params.get("speed") == "fast":
            beta_values.add(ANTHROPIC_BETA_HEADER_VALUES.FAST_MODE_2026_02_01.value)

        if optional_params.get("safeguards") is not None and is_beta_header_supported_by_bundled_config(
            ANTHROPIC_BETA_HEADER_VALUES.DANGEROUS_TOOL_USE_2026_09_03.value,
            beta_map_provider or custom_llm_provider,
        ):
            beta_values.add(ANTHROPIC_BETA_HEADER_VALUES.DANGEROUS_TOOL_USE_2026_09_03.value)

        resumable: Final = optional_params.get("resumption") is not None  # pyright: ignore[reportUnknownMemberType]  # the optional params arrive as a bare dict
        server_timed: Final = optional_params.get("server_timeout_minutes") is not None  # pyright: ignore[reportUnknownMemberType]  # the optional params arrive as a bare dict
        if (resumable or server_timed) and is_beta_header_supported_by_bundled_config(
            ANTHROPIC_BETA_HEADER_VALUES.RESUMPTION_2026_10_08.value,
            beta_map_provider or custom_llm_provider,
        ):
            beta_values.add(ANTHROPIC_BETA_HEADER_VALUES.RESUMPTION_2026_10_08.value)

        if messages_carry_output_config(scanned_messages):
            beta_values.add(ANTHROPIC_BETA_HEADER_VALUES.PER_TURN_CONTROL_2026_07_01.value)

        if threaded:
            beta_values.add(ANTHROPIC_BETA_HEADER_VALUES.MESSAGE_THREADS_2026_08_12.value)

        tools: Final = optional_params.get("tools")
        if any(isinstance(tool, dict) and tool.get("type") == ANTHROPIC_ADVISOR_TOOL_TYPE for tool in tools or ()):
            beta_values.add(ANTHROPIC_BETA_HEADER_VALUES.ADVISOR_TOOL_2026_03_01.value)

        if AnthropicModelInfo().is_tool_search_used(tools):
            beta_values.add(get_tool_search_beta_header(custom_llm_provider))

        thinking_betas: Final = AnthropicModelInfo().thinking_betas(optional_params.get("thinking"))
        tool_change_betas: Final = (
            (ANTHROPIC_MID_CONVERSATION_TOOL_CHANGES_BETA_HEADER,)
            if AnthropicModelInfo().is_mid_conversation_tool_change_used(scanned_messages)
            else ()
        )
        all_beta_values: Final = beta_values.union(thinking_betas, tool_change_betas)
        dangerous_tool_use: Final = ANTHROPIC_BETA_HEADER_VALUES.DANGEROUS_TOOL_USE_2026_09_03.value
        forwarded_beta_values: Final = (  # pyright: ignore[reportUnknownVariableType]  # derived from the bare beta set
            all_beta_values - {dangerous_tool_use}
            if dangerous_tool_use in all_beta_values
            and self.drops_safeguards(
                optional_params.get("safeguards"),  # pyright: ignore[reportUnknownArgumentType]  # the optional params arrive as a bare dict
                drop_params,
            )
            else all_beta_values
        )

        if not all_beta_values:
            return headers
        merged: Final = {key: value for key, value in headers.items() if key.lower() != "anthropic-beta"}
        if forwarded_beta_values:
            merged["anthropic-beta"] = ",".join(sorted(forwarded_beta_values))
        return merged
