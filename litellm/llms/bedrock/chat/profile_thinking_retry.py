from collections.abc import Callable, Coroutine, Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Final, TypeAlias

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, drops_unsupported_params
from litellm.litellm_core_utils.get_litellm_params import AWS_CREDENTIAL_KWARGS_KEYS
from litellm.llms.anthropic.chat.transformation import REASONING_EFFORT_TO_OUTPUT_CONFIG_EFFORT
from litellm.llms.anthropic.common_utils import (
    AnthropicModelInfo,
    adaptive_thinking_from_legacy,
    validated_object_mapping,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.bedrock.application_inference_profile import (
    AssumedBudgetThinkingRejection,
    aclaude_model_behind_profile,
    claude_model_behind_profile,
    rejects_budget_thinking,
    remember_budget_thinking_rejection,
)
from litellm.llms.bedrock.chat.native_output_fallback import NativeOutputAttemptResult, NativeOutputResponse
from litellm.llms.bedrock.chat.unresolved_arn_thinking_hint import (
    is_bedrock_enabled_thinking_rejection,
    is_bedrock_unexplained_rejection,
)
from litellm.llms.bedrock.common_utils import (
    BedrockModelInfo,
    deployment_model_info,
    is_bedrock_application_inference_profile_arn,
    strip_bedrock_routing_prefix,
)
from litellm.types.completion import CompletionDispatchContext

BedrockAttempt: TypeAlias = Callable[[CompletionDispatchContext], NativeOutputAttemptResult]

_REQUEST_IDENTITY_KEYS: Final = frozenset({"metadata", "litellm_metadata"})
_NATIVE_OUTPUT_FLAGS: Final = frozenset(
    {"supports_native_structured_output", "supports_bedrock_native_structured_output"}
)


def complete_with_profile_thinking_retry(
    ctx: CompletionDispatchContext, attempt: BedrockAttempt
) -> NativeOutputAttemptResult:
    profile: Final = _converse_profile_without_base_model(ctx)
    if profile is None:
        return attempt(ctx)
    lookup_params: Final = _lookup_params(ctx)
    unsent: Final = replace(ctx, litellm_params=dict(ctx.litellm_params))
    if rejects_budget_thinking(profile) and _sends_budget_thinking(ctx.optional_params):
        return _retry_for(unsent, attempt, profile, lookup_params)
    try:
        first: Final = attempt(ctx)
    except BaseLLMException as error:
        if is_bedrock_enabled_thinking_rejection(error):
            remember_budget_thinking_rejection(profile)
            return _retry_for(unsent, attempt, profile, lookup_params)
        if not _may_reject_budget_thinking(error, unsent):
            raise
        return _retry_unexplained_rejection(error, unsent, attempt, profile, lookup_params)
    if isinstance(first, Coroutine):
        return _await_or_retry(first, unsent, attempt, profile, lookup_params)
    return first


def _converse_profile_without_base_model(ctx: CompletionDispatchContext) -> str | None:
    profile: Final = strip_bedrock_routing_prefix(ctx.model)
    if (
        ctx.litellm_params.get("base_model")
        or BedrockModelInfo.get_bedrock_route(ctx.model) != "converse"
        or not is_bedrock_application_inference_profile_arn(profile)
    ):
        return None
    return profile


def _lookup_params(ctx: CompletionDispatchContext) -> Mapping[str, object]:
    return MappingProxyType(
        {
            **_aws_params(ctx.litellm_params),
            **_aws_params(ctx.optional_params),
            **{key: value for key, value in ctx.litellm_params.items() if key in _REQUEST_IDENTITY_KEYS},
            "api_key": ctx.api_key,
            "api_base": ctx.api_base,
        }
    )


def _aws_params(params: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in params.items() if key in AWS_CREDENTIAL_KWARGS_KEYS and value is not None}


def _sends_budget_thinking(params: Mapping[str, object]) -> bool:
    thinking: Final = as_str_mapping(params.get("thinking"))
    return thinking is not None and thinking.get("type") == "enabled"


def _retry_for(
    ctx: CompletionDispatchContext, attempt: BedrockAttempt, profile: str, lookup_params: Mapping[str, object]
) -> NativeOutputAttemptResult:
    if ctx.acompletion:
        return _aretry(ctx, attempt, profile, lookup_params)
    return attempt(_retry_context(ctx, profile, claude_model_behind_profile(profile, lookup_params)))


async def _aretry(
    ctx: CompletionDispatchContext, attempt: BedrockAttempt, profile: str, lookup_params: Mapping[str, object]
) -> NativeOutputResponse:
    retried: Final = attempt(_retry_context(ctx, profile, await aclaude_model_behind_profile(profile, lookup_params)))
    return await retried if isinstance(retried, Coroutine) else retried


async def _await_or_retry(
    first: Coroutine[object, object, NativeOutputResponse],
    ctx: CompletionDispatchContext,
    attempt: BedrockAttempt,
    profile: str,
    lookup_params: Mapping[str, object],
) -> NativeOutputResponse:
    try:
        return await first
    except BaseLLMException as error:
        if is_bedrock_enabled_thinking_rejection(error):
            remember_budget_thinking_rejection(profile)
            return await _aretry(ctx, attempt, profile, lookup_params)
        if not _may_reject_budget_thinking(error, ctx):
            raise
        return await _aretry_unexplained_rejection(error, ctx, attempt, profile, lookup_params)


def _may_reject_budget_thinking(error: BaseLLMException, ctx: CompletionDispatchContext) -> bool:
    return is_bedrock_unexplained_rejection(error) and _sends_budget_thinking(ctx.optional_params)


def _retry_unexplained_rejection(
    error: BaseLLMException,
    ctx: CompletionDispatchContext,
    attempt: BedrockAttempt,
    profile: str,
    lookup_params: Mapping[str, object],
) -> NativeOutputAttemptResult:
    if ctx.acompletion:
        return _aretry_unexplained_rejection(error, ctx, attempt, profile, lookup_params)
    claude_model: Final = claude_model_behind_profile(profile, lookup_params)
    try:
        with AssumedBudgetThinkingRejection(profile):
            retried: Final = attempt(_adaptive_retry_context(error, ctx, profile, claude_model))
    except BaseLLMException:
        raise error from None
    remember_budget_thinking_rejection(profile)
    return retried


async def _aretry_unexplained_rejection(
    error: BaseLLMException,
    ctx: CompletionDispatchContext,
    attempt: BedrockAttempt,
    profile: str,
    lookup_params: Mapping[str, object],
) -> NativeOutputResponse:
    claude_model: Final = await aclaude_model_behind_profile(profile, lookup_params)
    try:
        with AssumedBudgetThinkingRejection(profile):
            retried: Final = attempt(_adaptive_retry_context(error, ctx, profile, claude_model))
            answered: Final = await retried if isinstance(retried, Coroutine) else retried
    except BaseLLMException:
        raise error from None
    remember_budget_thinking_rejection(profile)
    return answered


def _adaptive_retry_context(
    error: BaseLLMException, ctx: CompletionDispatchContext, profile: str, claude_model: str | None
) -> CompletionDispatchContext:
    retry_ctx: Final = _retry_context(ctx, profile, claude_model)
    if _sends_budget_thinking(retry_ctx.optional_params):
        raise error
    return retry_ctx


def _retry_context(ctx: CompletionDispatchContext, profile: str, claude_model: str | None) -> CompletionDispatchContext:
    verbose_logger.debug(
        "Bedrock application inference profile %s rejects budget thinking, so the request is sent again as %s",
        profile,
        claude_model or "adaptive thinking",
    )

    def remap(model_info: Mapping[str, object] | None, /, *, profile_model: str | None = None) -> Mapping[str, object]:
        mapped_as: Final = profile_model or claude_model
        if mapped_as is not None:
            return ctx.optional_params_for_model_info(model_info, profile_model=mapped_as)
        return _with_adaptive_thinking(ctx.optional_params_for_model_info(model_info), ctx)

    retry_params: Final = (
        {"base_model": claude_model} if claude_model is not None else _native_output_opt_in(ctx.litellm_params)
    )
    litellm_params: Final = {**ctx.litellm_params, **retry_params}
    params: Final = remap(deployment_model_info(litellm_params))
    timeout: Final = ctx.timeout_for_optional_params(params)
    ctx.logging.record_applied_timeout(timeout)
    return replace(
        ctx,
        litellm_params=litellm_params,
        timeout=timeout,
        optional_params=dict(params),
        unnarrowed_optional_params=dict(params),
        optional_params_for_model_info=remap,
    )


def _native_output_opt_in(litellm_params: Mapping[str, object]) -> Mapping[str, object]:
    model_info: Final = deployment_model_info(litellm_params)
    if _NATIVE_OUTPUT_FLAGS & model_info.keys():
        return {}
    return {"model_info": {**model_info, "supports_bedrock_native_structured_output": True}}


def _with_adaptive_thinking(params: Mapping[str, object], ctx: CompletionDispatchContext) -> Mapping[str, object]:
    thinking: Final = validated_object_mapping(params.get("thinking"))
    if thinking is None or thinking.get("type") != "enabled":
        return params
    drop_params: Final = drops_unsupported_params(ctx.litellm_params.get("drop_params"))
    effort: Final = _output_config_effort(ctx.request_params.get("reasoning_effort")) or _caller_budget_effort(
        ctx, drop_params
    )
    output_config: Final = as_str_mapping(params.get("output_config")) or {}
    effort_display: Final = (
        {"display": "summarized"} if effort is not None and ctx.request_params.get("thinking") is None else {}
    )
    caller_thinking: Final = validated_object_mapping(ctx.request_params.get("thinking"))
    caller_adaptive: Final = (
        caller_thinking if caller_thinking is not None and caller_thinking.get("type") == "adaptive" else None
    )
    return {
        **params,
        "thinking": caller_adaptive
        or {**effort_display, **adaptive_thinking_from_legacy(thinking, ctx.custom_llm_provider, drop_params)},
        **({"output_config": {"effort": effort, **output_config}} if effort is not None else {}),
    }


def _caller_budget_effort(ctx: CompletionDispatchContext, drop_params: bool) -> str | None:
    thinking: Final = validated_object_mapping(ctx.request_params.get("thinking"))
    if thinking is None or thinking.get("type") != "enabled":
        return None
    return AnthropicModelInfo.adaptive_only_effort_from_legacy_budget(thinking, drop_params)


def _output_config_effort(reasoning_effort: object) -> str | None:
    fields: Final = as_str_mapping(reasoning_effort)
    effort: Final = fields.get("effort") if fields is not None else reasoning_effort
    return REASONING_EFFORT_TO_OUTPUT_CONFIG_EFFORT.get(effort) if isinstance(effort, str) else None
