"""
OpenAI Token Counter implementation using the Responses API /input_tokens endpoint.
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Final

import httpx
import openai
from pydantic import JsonValue
from typing_extensions import assert_never

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, drops_unsupported_params, str_param
from litellm.litellm_core_utils.reasoning_effort_utils import (
    ReasoningSource,
    extra_body_sets_reasoning,
    is_hosted_clock_tool,
    persistent_reasoning_setting,
    requests_persistent_reasoning,
    responses_reasoning_drops,
    with_deployment_persistent_reasoning,
    with_persistent_reasoning_requirements,
    without_dropped_reasoning_fields,
)
from litellm.litellm_core_utils.tool_fields import DropPolicy, drop_policy
from litellm.llms.anthropic.messages.context_management import AnthropicContextManagementError
from litellm.llms.anthropic.messages.convertible_blocks import deployment_drops_params, unconvertible_blocks_error
from litellm.llms.anthropic.messages.responses_adapters.handler import (
    count_messages_as_sent,
    instructions_survive_drop,
    joined_instructions,
    preserves_system_instructions,
    sent_system,
)
from litellm.llms.anthropic.messages.responses_adapters.transformation import (
    LiteLLMAnthropicToResponsesAPIAdapter,
)
from litellm.llms.base_llm.base_utils import BaseTokenCounter, deployment_timeout
from litellm.llms.openai.common_utils import OpenAIError, decoded_json_object, get_openai_credentials
from litellm.llms.openai.responses.count_tokens.handler import (
    OpenAICountTokensHandler,
)
from litellm.llms.openai.responses.count_tokens.transformation import (
    OpenAICountTokensConfig,
    ResponsesCountRequestParts,
    native_count_request,
)
from litellm.llms.openai.workload_identity import (
    OpenAIWorkloadIdentityConfig,
    get_workload_identity_bearer_token,
    openai_static_api_key,
    resolve_openai_workload_identity_config,
)
from litellm.responses.instructions_length import with_long_instructions_in_input
from litellm.responses.utils import bridged_effort_after_drops
from litellm.rust_bridge.catalog import Target
from litellm.types.llms.openai import AllMessageValues
from litellm.types.proxy.guardrails.guardrail_hooks.generic_guardrail_api import structured_messages_from_response
from litellm.types.utils import CountContextManagement, LlmProviders, TokenCountMessagesFormat, TokenCountResponse

# Global handler instance - reuse across all token counting requests
openai_count_tokens_handler: Final = OpenAICountTokensHandler()


def _workload_identity_config(
    litellm_params: Mapping[str, object],
) -> OpenAIWorkloadIdentityConfig | OpenAIError | None:
    api_base: Final = litellm_params.get("api_base")
    try:
        return resolve_openai_workload_identity_config(
            api_key=None,
            api_base=api_base if isinstance(api_base, str) else None,
            litellm_params=litellm_params,
        )
    except OpenAIError as e:
        return e


@dataclass(frozen=True, slots=True)
class _CountCredential:
    api_base: str | None
    credential: str | OpenAIWorkloadIdentityConfig
    timeout: float | httpx.Timeout | None


def _count_credential(deployment: Mapping[str, object] | None, model_label: str) -> _CountCredential | OpenAIError:
    litellm_params: Final = as_str_mapping(None if deployment is None else deployment.get("litellm_params")) or {}
    api_base: Final = litellm_params.get("api_base")
    api_key: Final = litellm_params.get("api_key")
    credentials: Final = get_openai_credentials(
        api_base=api_base if isinstance(api_base, str) else None,
        api_key=api_key if isinstance(api_key, str) else None,
    )
    credential: Final = openai_static_api_key(credentials.api_key) or _workload_identity_config(litellm_params)
    if isinstance(credential, OpenAIError):
        return credential
    if credential is None:
        return OpenAIError(
            status_code=401,
            message=(
                f"No OpenAI API key is set for model {model_label}, so tokens can't be counted. Set api_key or "
                "workload identity on the deployment, or OPENAI_API_KEY in the proxy environment."
            ),
        )
    return _CountCredential(
        api_base=credentials.api_base, credential=credential, timeout=deployment_timeout(litellm_params)
    )


def _generation_kwargs(deployment: Mapping[str, object] | None) -> Mapping[str, object]:
    litellm_params: Final = as_str_mapping(None if deployment is None else deployment.get("litellm_params")) or {}
    return {
        **litellm_params,
        "custom_llm_provider": LlmProviders.OPENAI.value,
        "model_info": None if deployment is None else deployment.get("model_info"),
    }


def _reasoning_inference_keeps(
    requested: Mapping[str, object], params: Mapping[str, object], model: str, drop_params: bool
) -> Mapping[str, object] | None:
    from litellm.responses.bridge_check import is_openai_compatible_backend
    from litellm.responses.utils import RefusedReasoningFields, native_reasoning
    from litellm.utils import ProviderConfigManager

    api_base: Final = str_param(params, "api_base")
    if is_openai_compatible_backend(LlmProviders.OPENAI.value, api_base):
        return requested
    model_info: Final = as_str_mapping(params.get("model_info"))
    checked: Final = native_reasoning(
        requested,
        model=model,
        base_model=str_param(params, "base_model") or str_param(model_info or {}, "base_model"),
        custom_llm_provider=LlmProviders.OPENAI.value,
        responses_config=ProviderConfigManager.get_provider_responses_api_config(
            provider=LlmProviders.OPENAI, model=model, api_base=api_base
        ),
        deployment_model_info=model_info,
        drop_params=drop_params,
    )
    return None if isinstance(checked, RefusedReasoningFields) else checked


def _chat_reasoning_drops(dropped: frozenset[str], reasoning: object, source: ReasoningSource) -> object:
    requested: Final = as_str_mapping(reasoning)
    if source != "reasoning_effort" or requested is None:
        return responses_reasoning_drops(dropped, reasoning, source)
    return bridged_effort_after_drops(requested, list(dropped))


def _persistent_reasoning_inference_sends(
    params: Mapping[str, object], model: str, policy: DropPolicy, *, chat: bool = False
) -> Mapping[str, object] | None:
    persistent: Final = persistent_reasoning_setting(
        params,
        partial(_chat_reasoning_drops if chat else responses_reasoning_drops, policy.additional_drop_params),
    )
    kept: Final = (
        None if persistent is None else _reasoning_inference_keeps(persistent, params, model, policy.drop_params)
    )
    if kept is None or not requests_persistent_reasoning(kept):
        return None
    return kept


def _native_body_inference_sends(
    body: Mapping[str, object], params: Mapping[str, object], model: str, policy: DropPolicy
) -> Mapping[str, object]:
    after_drops: Final = without_dropped_reasoning_fields(body, policy.additional_drop_params)
    requested: Final = as_str_mapping(after_drops.get("reasoning"))
    kept: Final = (
        None if requested is None else _reasoning_inference_keeps(requested, params, model, policy.drop_params)
    )
    if kept is None or kept is requested:
        return after_drops
    rest: Final = {field: value for field, value in after_drops.items() if field != "reasoning"}
    sent: Final = {**rest, "reasoning": kept} if kept else rest
    tools: Final = as_object_list(sent.get("tools"))
    if tools is None or not requests_persistent_reasoning(requested) or requests_persistent_reasoning(kept):
        return sent
    return {**sent, "tools": [tool for tool in tools if not is_hosted_clock_tool(tool)]}


def _with_sent_persistent_reasoning(
    parts: ResponsesCountRequestParts, persistent: Mapping[str, object] | None
) -> tuple[ResponsesCountRequestParts, Mapping[str, object] | None]:
    input_items, instructions, tools, text = parts
    request: Final = {"input": list(input_items), "tools": None if tools is None else list(tools)}
    sent: Final = (
        with_persistent_reasoning_requirements(request)
        if persistent is None
        else with_deployment_persistent_reasoning(persistent, request)
    )
    return (
        OpenAICountTokensConfig.count_request_parts(sent.get("input"), instructions, sent.get("tools"), text),
        as_str_mapping(sent.get("reasoning")),
    )


def _sent_request_parts(parts: ResponsesCountRequestParts, keeps_instructions: bool) -> ResponsesCountRequestParts:
    input_items, instructions, tools, text = parts
    sent: Final = with_long_instructions_in_input({"input": list(input_items), "instructions": instructions})
    return OpenAICountTokensConfig.count_request_parts(
        sent.get("input"), sent.get("instructions") if keeps_instructions else None, tools, text
    )


def chat_ends_in_responses(
    messages_format: TokenCountMessagesFormat,
    request_params: Mapping[str, object],
    tools: Sequence[Mapping[str, object]] | None,
    chat_params: Mapping[str, JsonValue],
    count_options: Mapping[str, JsonValue],
    output_format: JsonValue,
) -> bool:
    from litellm.llms.anthropic.messages.adapters.handler import LiteLLMMessagesToCompletionTransformationHandler
    from litellm.responses.bridge_check import chat_request_ends_in_responses_api

    chat_kwargs: Final = (
        LiteLLMMessagesToCompletionTransformationHandler.chat_completion_kwargs(
            request_params, tools, count_options, output_format
        )
        if messages_format == "anthropic"
        else {**request_params, **chat_params, "tools": list(tools or ())}
    )
    try:
        return chat_kwargs is not None and chat_request_ends_in_responses_api(chat_kwargs)
    except ValueError:
        return False


def _messages_route(request_params: Mapping[str, object]) -> Target:
    from litellm.messages.dispatch import messages_target

    model: Final = request_params.get("model")
    api_base: Final = request_params.get("api_base")
    return messages_target(
        model if isinstance(model, str) else "",
        LlmProviders.OPENAI.value,
        request_params.get("model_info"),
        api_base if isinstance(api_base, str) else None,
        stop_sequences=tuple(map(str, as_object_list(request_params.get("stop_sequences")) or ())),
    )


def _chat_bridge_keeps_system_in_instructions(request_params: Mapping[str, object]) -> bool:
    extra_body: Final = as_str_mapping(request_params.get("extra_body")) or {}
    return "auto" in (request_params.get("truncation"), extra_body.get("truncation"))


def _chat_bridge_request_parts(
    parts: ResponsesCountRequestParts, request_params: Mapping[str, object], ends_in_responses: bool
) -> ResponsesCountRequestParts:
    from litellm.responses.bridge_check import chat_bridge_instructions

    input_items, system_instructions, tools, text = parts
    if not ends_in_responses:
        return parts
    caller: Final = chat_bridge_instructions(request_params)
    if not system_instructions:
        return OpenAICountTokensConfig.count_request_parts(input_items, caller, tools, text)
    if _chat_bridge_keeps_system_in_instructions(request_params):
        return OpenAICountTokensConfig.count_request_parts(
            input_items, f"{system_instructions}\n{caller}" if caller else system_instructions, tools, text
        )
    system_item: Final = {
        "type": "message",
        "role": "system",
        "content": [{"type": "input_text", "text": system_instructions}],
    }
    return OpenAICountTokensConfig.count_request_parts([system_item, *input_items], caller, tools, text)


def _inference_roles(
    messages: Sequence[AllMessageValues], model: str, request_params: Mapping[str, object]
) -> Sequence[AllMessageValues]:
    from litellm.utils import ProviderConfigManager

    base_model: Final = request_params.get("base_model")
    api_base: Final = request_params.get("api_base")
    config: Final = ProviderConfigManager.get_provider_chat_config(
        model=model, provider=LlmProviders.OPENAI, base_model=base_model if isinstance(base_model, str) else None
    )
    if config is None:
        return messages
    return config.translate_developer_role_to_system_role(
        messages,
        model=model,
        custom_llm_provider=LlmProviders.OPENAI.value,
        api_base=api_base if isinstance(api_base, str) else None,
        model_info=request_params.get("model_info"),
    )


_BRIDGED_CHAT_ROLES: Final = frozenset({"system", "developer", "user", "assistant", "tool"})


def _chat_response_text(
    chat_params: Mapping[str, JsonValue], *, sent_on_chat_completions: bool
) -> Mapping[str, object] | None:
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    response_format: Final = chat_params.get("response_format")
    sent_format: Final = as_str_mapping(response_format) or {}
    json_schema: Final = as_str_mapping(sent_format.get("json_schema", {}))
    if sent_format.get("type") != "json_schema" or json_schema is None:
        return None
    bridged: Final = LiteLLMResponsesTransformationHandler().transform_response_format_to_text_format(response_format)
    bridged_format: Final = None if bridged is None else bridged.get("format")
    description: Final = json_schema.get("description")
    if bridged_format is None or not sent_on_chat_completions or not isinstance(description, str):
        return bridged
    return {"format": {**bridged_format, "description": description}}


def _lenient_chat_request_parts(
    messages: Sequence[AllMessageValues],
    system: object,
    tools: Sequence[Mapping[str, object]] | None,
    text: Mapping[str, object] | None,
) -> ResponsesCountRequestParts:
    input_items, instructions = OpenAICountTokensConfig.messages_to_responses_input(
        [dict(message) for message in messages]
    )
    return OpenAICountTokensConfig.count_request_parts(
        input_items,
        instructions if instructions is not None else LiteLLMAnthropicToResponsesAPIAdapter.system_instructions(system),
        tools,
        text,
    )


def _bridged_chat_request_parts(
    model: str,
    messages: Sequence[AllMessageValues],
    system: object,
    tools: Sequence[Mapping[str, object]] | None,
    request_params: Mapping[str, object],
    text: Mapping[str, object] | None,
) -> ResponsesCountRequestParts:
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
        replays_responses_history,
    )
    from litellm.utils import cleanup_none_field_in_message

    if any(message["role"] not in _BRIDGED_CHAT_ROLES for message in messages):
        return _lenient_chat_request_parts(messages, system, tools, text)
    sent_messages: Final = (
        structured_messages_from_response([cleanup_none_field_in_message(message) for message in messages]) or messages
    )
    try:
        input_items, instructions = (
            LiteLLMResponsesTransformationHandler().convert_chat_completion_messages_to_responses_api(
                list(_inference_roles(sent_messages, model, request_params)),
                drop_params=True,
                target_trims_breakpoints=drops_unsupported_params(request_params.get("drop_params")),
                preserve_system_instructions=_chat_bridge_keeps_system_in_instructions(request_params),
                include_namespace=True,
                replay_openai_history=replays_responses_history(LlmProviders.OPENAI.value),
            )
        )
    except ValueError:
        return _lenient_chat_request_parts(messages, system, tools, text)
    sends_system: Final = any(message["role"] in ("system", "developer") for message in messages)
    return OpenAICountTokensConfig.count_request_parts(
        input_items,
        instructions if sends_system else LiteLLMAnthropicToResponsesAPIAdapter.system_instructions(system),
        tools,
        text,
    )


def _count_error(model_to_use: str, request_model: str, message: str, status_code: int) -> TokenCountResponse:
    return TokenCountResponse(
        total_tokens=0,
        request_model=request_model,
        model_used=model_to_use,
        tokenizer_type="openai_api",
        error=True,
        error_message=message,
        status_code=status_code,
    )


class OpenAITokenCounter(BaseTokenCounter):
    """Token counter implementation for OpenAI provider using the Responses API."""

    def should_use_token_counting_api(
        self,
        custom_llm_provider: str | None = None,
    ) -> bool:
        return custom_llm_provider == LlmProviders.OPENAI.value

    @staticmethod
    def _responses_request_parts(
        model_to_use: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        system: object,
        messages_format: TokenCountMessagesFormat,
        output_format: JsonValue,
        request_params: Mapping[str, object] = MappingProxyType({}),
        chat_params: Mapping[str, JsonValue] = MappingProxyType({}),
        count_options: Mapping[str, JsonValue] = MappingProxyType({}),
    ) -> ResponsesCountRequestParts:
        chat_request_params: Final = {**request_params, "model": request_params.get("model") or model_to_use}
        match messages_format:
            case "anthropic" if _messages_route(chat_request_params) is Target.CHAT_COMPLETIONS:
                ends_in_responses: Final = chat_ends_in_responses(
                    "anthropic", chat_request_params, tools, chat_params, count_options, output_format
                )
                return _sent_request_parts(
                    _chat_bridge_request_parts(
                        OpenAICountTokensConfig.anthropic_messages_to_responses_input(
                            model=model_to_use,
                            messages=messages,
                            system=system,
                            tools=tools,
                            output_format=output_format,
                            preserve_system_instructions=ends_in_responses,
                        ),
                        request_params,
                        ends_in_responses,
                    ),
                    keeps_instructions=True,
                )
            case "anthropic":
                sent_input, system_instructions, sent_tools, text = (
                    OpenAICountTokensConfig.anthropic_messages_to_responses_input(
                        model=model_to_use,
                        messages=messages,
                        system=sent_system(system, model_to_use, request_params),
                        tools=tools,
                        output_format=output_format,
                        preserve_system_instructions=preserves_system_instructions(request_params),
                    )
                )
                return _sent_request_parts(
                    (sent_input, joined_instructions(system_instructions, request_params), sent_tools, text),
                    keeps_instructions=instructions_survive_drop(request_params),
                )
            case "openai" if (
                chat_messages := structured_messages_from_response(list(messages))
            ) is not None and chat_ends_in_responses(
                "openai", chat_request_params, tools, chat_params, count_options, output_format
            ):
                return _sent_request_parts(
                    _chat_bridge_request_parts(
                        _bridged_chat_request_parts(
                            model_to_use,
                            chat_messages,
                            system,
                            tools,
                            request_params,
                            _chat_response_text(chat_params, sent_on_chat_completions=False),
                        ),
                        request_params,
                        True,
                    ),
                    keeps_instructions=True,
                )
            case "openai":
                input_items, instructions = OpenAICountTokensConfig.messages_to_responses_input(
                    [dict(message) for message in messages]
                )
                fallback_instructions: Final = LiteLLMAnthropicToResponsesAPIAdapter.system_instructions(system)
                return _sent_request_parts(
                    OpenAICountTokensConfig.count_request_parts(
                        input_items,
                        instructions if instructions is not None else fallback_instructions,
                        tools,
                        _chat_response_text(chat_params, sent_on_chat_completions=True),
                    ),
                    keeps_instructions=True,
                )
            case _:
                assert_never(messages_format)

    async def count_tokens(
        self,
        model_to_use: str,
        messages: list[dict[str, object]] | None,
        contents: list[dict[str, object]] | None,
        deployment: Mapping[str, object] | None = None,
        request_model: str = "",
        tools: list[dict[str, object]] | None = None,
        system: object = None,
        messages_format: TokenCountMessagesFormat = "openai",
        output_format: JsonValue = None,
        context_management: CountContextManagement | None = None,
        chat_params: Mapping[str, JsonValue] = MappingProxyType({}),
        count_options: Mapping[str, JsonValue] = MappingProxyType({}),
    ) -> TokenCountResponse | None:
        """
        Count tokens using OpenAI's Responses API /input_tokens endpoint.
        """
        if not messages:
            return None

        malformed_error: Final = (
            OpenAICountTokensConfig.malformed_anthropic_messages_error(
                messages, drop_params=deployment_drops_params(deployment)
            )
            if messages_format == "anthropic"
            else None
        )
        request_error: Final = malformed_error or unconvertible_blocks_error(messages, messages_format)
        if request_error is not None:
            return TokenCountResponse(
                total_tokens=0,
                request_model=request_model,
                model_used=model_to_use,
                tokenizer_type="openai_api",
                error=True,
                error_message=request_error,
                status_code=400,
                rejected_before_provider_call=True,
            )

        sent_messages: Final = await count_messages_as_sent(
            model=model_to_use,
            messages=messages,
            tools=tools,
            system=system,
            messages_format=messages_format,
            context_management=context_management,
        )
        if isinstance(sent_messages, AnthropicContextManagementError):
            return TokenCountResponse(
                total_tokens=0,
                request_model=request_model,
                model_used=model_to_use,
                tokenizer_type="openai_api",
                error=True,
                error_message=sent_messages.message,
                status_code=sent_messages.status_code,
                rejected_before_provider_call=True,
            )

        resolved: Final = _count_credential(deployment, request_model or model_to_use)
        if isinstance(resolved, OpenAIError):
            return _count_error(model_to_use, request_model, resolved.message, resolved.status_code)

        generation_kwargs: Final = _generation_kwargs(deployment)
        request_parts: Final = self._responses_request_parts(
            model_to_use=model_to_use,
            messages=sent_messages,
            tools=tools,
            system=system,
            messages_format=messages_format,
            output_format=output_format,
            request_params=generation_kwargs,
            chat_params=chat_params,
            count_options=count_options,
        )

        # If no input items were produced (e.g., system-only messages), fall back to local counting
        if not request_parts[0]:
            return None
        sent_params: Final = {**generation_kwargs, **chat_params}
        generate_content_sends_no_deployment_reasoning: Final = contents is not None
        (input_items, instructions, counted_tools, text), reasoning = _with_sent_persistent_reasoning(
            request_parts,
            None
            if generate_content_sends_no_deployment_reasoning
            else _persistent_reasoning_inference_sends(
                sent_params, model_to_use, drop_policy(sent_params), chat=messages_format == "openai"
            ),
        )

        return await self._counted(
            resolved,
            lambda api_key, api_base: openai_count_tokens_handler.handle_count_tokens_request(
                model=model_to_use,
                input=input_items,
                api_key=api_key,
                api_base=api_base,
                tools=counted_tools,
                instructions=instructions,
                text=text,
                reasoning=reasoning,
                timeout=resolved.timeout,
            ),
            model_to_use,
            request_model,
        )

    async def count_responses_request(
        self,
        model_to_use: str,
        request: Mapping[str, object],
        policy: DropPolicy,
        deployment: Mapping[str, object] | None,
        request_model: str,
    ) -> TokenCountResponse | None:
        resolved: Final = _count_credential(deployment, request_model or model_to_use)
        if isinstance(resolved, OpenAIError):
            return _count_error(model_to_use, request_model, resolved.message, resolved.status_code)
        generation_kwargs: Final = _generation_kwargs(deployment)
        native_body: Final = _native_body_inference_sends(
            native_count_request(request, model_to_use, policy), generation_kwargs, model_to_use, policy
        )
        persistent: Final = (
            None
            if extra_body_sets_reasoning(request)
            else _persistent_reasoning_inference_sends(
                {
                    **generation_kwargs,
                    **{name: request[name] for name in ("reasoning_effort", "extra_body") if name in request},
                },
                model_to_use,
                policy,
            )
        )
        body: Final = (
            native_body if persistent is None else with_deployment_persistent_reasoning(persistent, native_body)
        )
        return await self._counted(
            resolved,
            lambda api_key, api_base: openai_count_tokens_handler.post_count_request(
                body, api_key, api_base, resolved.timeout
            ),
            model_to_use,
            request_model,
        )

    @staticmethod
    async def _counted(
        resolved: _CountCredential,
        send: Callable[[str, str | None], Awaitable[object]],
        model_to_use: str,
        request_model: str,
    ) -> TokenCountResponse | None:
        try:
            api_key: Final = (
                resolved.credential
                if isinstance(resolved.credential, str)
                else await asyncify(get_workload_identity_bearer_token)(resolved.credential)
            )
            result: Final = await send(api_key, resolved.api_base)

            if result is not None:
                return TokenCountResponse.model_validate(
                    {
                        "total_tokens": decoded_json_object(result).get("input_tokens", 0),
                        "request_model": request_model,
                        "model_used": model_to_use,
                        "tokenizer_type": "openai_api",
                        "original_response": result,
                    }
                )
        except OpenAIError as e:
            verbose_logger.warning("OpenAI CountTokens API error: status=%s, message=%s", e.status_code, e.message)
            return _count_error(model_to_use, request_model, e.message, e.status_code)
        except openai.AuthenticationError as e:
            verbose_logger.warning("OpenAI workload identity token exchange failed: %s", e.message)
            return _count_error(model_to_use, request_model, e.message, 401)
        except Exception as e:
            verbose_logger.warning("Error calling OpenAI CountTokens API: %s", e)
            return _count_error(model_to_use, request_model, str(e), 500)

        return None
