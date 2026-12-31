from collections.abc import Callable, Coroutine, Mapping
from dataclasses import replace
from typing import Final

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import (
    as_object_sequence,
    as_str_mapping,
    drops_unsupported_params,
    single_log_line,
)
from litellm.litellm_core_utils.tool_fields import (
    claude_toolset_type,
    declared_tool_name,
    tools_without_claude_toolsets,
)
from litellm.llms.bedrock.application_inference_profile import amodel_behind_profile, model_behind_profile
from litellm.llms.bedrock.chat.native_output_fallback import NativeOutputAttemptResult, NativeOutputResponse
from litellm.llms.bedrock.chat.profile_thinking_retry import (
    BedrockAttempt,
    converse_profile_without_base_model,
    profile_lookup_params,
)
from litellm.llms.bedrock.common_utils import (
    BedrockError,
    BedrockModelInfo,
    deployment_model_info,
    split_bedrock_region_path,
)
from litellm.types.completion import CompletionDispatchContext

_BEDROCK_TOOLS_FIELD_REFUSALS: Final = ("extraneous key [tools]", "additional field tools conflicts")
_CLAUDE_TOOLSET_TYPE_REFUSALS: Final = ("does not support tool types", "does not match any of the expected tags")
TOOLSET_REFUSAL_RESEND_WARNING: Final = (
    "Bedrock refused the Claude toolset(s) %s for model=%s, so the request is sent again without them "
    "(drop_params=True): %s"
)


def complete_with_claude_toolsets_checked(
    ctx: CompletionDispatchContext, attempt: BedrockAttempt
) -> NativeOutputAttemptResult:
    if not _claude_toolset_types(ctx.optional_params):
        return attempt(ctx)
    routed_profile: Final = converse_profile_without_base_model(ctx)
    profile: Final = None if routed_profile is None else split_bedrock_region_path(routed_profile)[1]
    if ctx.acompletion:
        return _acomplete(ctx, attempt, profile)
    fronted_model: Final = None if profile is None else model_behind_profile(profile, profile_lookup_params(ctx))
    checked: Final = _without_claude_toolsets_off_claude(ctx, fronted_model)
    unsent: Final = replace(checked, litellm_params=dict(checked.litellm_params))
    try:
        return attempt(checked)
    except BedrockError as error:
        retry: Final = _without_refused_toolsets(unsent, error)
        if retry is None:
            raise
    return attempt(retry)


async def _acomplete(
    ctx: CompletionDispatchContext, attempt: BedrockAttempt, profile: str | None
) -> NativeOutputResponse:
    fronted_model: Final = None if profile is None else await amodel_behind_profile(profile, profile_lookup_params(ctx))
    checked: Final = _without_claude_toolsets_off_claude(ctx, fronted_model)
    unsent: Final = replace(checked, litellm_params=dict(checked.litellm_params))
    try:
        return await _settled(attempt(checked))
    except BedrockError as error:
        retry: Final = _without_refused_toolsets(unsent, error)
        if retry is None:
            raise
    return await _settled(attempt(retry))


async def _settled(sent: NativeOutputAttemptResult) -> NativeOutputResponse:
    return await sent if isinstance(sent, Coroutine) else sent


def _claude_toolset_types(params: Mapping[str, object]) -> frozenset[str]:
    return frozenset(
        tool_type for tool_type in map(claude_toolset_type, as_object_sequence(params.get("tools")) or ()) if tool_type
    )


def _refuses_a_toolset(error: BedrockError, toolset_types: frozenset[str]) -> bool:
    if error.status_code != 400 or error.status_code_is_synthesized:
        return False
    names_a_sent_toolset: Final = any(tool_type in error.message for tool_type in toolset_types)
    return any(refusal in error.message for refusal in _BEDROCK_TOOLS_FIELD_REFUSALS) or (
        names_a_sent_toolset and any(refusal in error.message for refusal in _CLAUDE_TOOLSET_TYPE_REFUSALS)
    )


def _without_refused_toolsets(
    unsent: CompletionDispatchContext, error: BedrockError
) -> CompletionDispatchContext | None:
    params: Final = unsent.optional_params_for_model_info(deployment_model_info(unsent.litellm_params))
    toolset_types: Final = _claude_toolset_types(params)
    if not toolset_types or not drops_unsupported_params(unsent.litellm_params.get("drop_params")):
        return None
    if not _refuses_a_toolset(error, toolset_types):
        return None
    verbose_logger.warning(
        TOOLSET_REFUSAL_RESEND_WARNING,
        ", ".join(sorted(toolset_types)),
        single_log_line(unsent.model),
        single_log_line(error.message)[:500],
    )
    kept_tools: Final = tuple(
        tool for tool in as_object_sequence(params.get("tools")) or () if claude_toolset_type(tool) is None
    )
    checked: Final = _params_keeping(kept_tools)
    fresh: Final = checked(params)

    def remap(model_info: Mapping[str, object] | None, /, *, profile_model: str | None = None) -> Mapping[str, object]:
        return checked(unsent.optional_params_for_model_info(model_info, profile_model=profile_model))

    return replace(
        unsent, optional_params=fresh, unnarrowed_optional_params=dict(fresh), optional_params_for_model_info=remap
    )


def _names_a_kept_tool(tool_choice: object, kept_names: frozenset[str]) -> bool:
    match tool_choice:
        case {"tool": {"name": str() as name}} | {"function": {"name": str() as name}}:
            return name in kept_names
        case _:
            return True


def _without_claude_toolsets_off_claude(
    ctx: CompletionDispatchContext, fronted_model: str | None
) -> CompletionDispatchContext:
    if fronted_model is None or BedrockModelInfo.get_base_model(fronted_model).startswith("anthropic"):
        return ctx
    return _without_claude_toolsets(ctx, fronted_model)


def _without_claude_toolsets(ctx: CompletionDispatchContext, model: str) -> CompletionDispatchContext:
    kept_tools: Final = tuple(
        tools_without_claude_toolsets(
            as_object_sequence(ctx.optional_params.get("tools")) or (),
            model=model,
            route="bedrock",
            drop_params=drops_unsupported_params(ctx.litellm_params.get("drop_params")),
        )
    )
    checked: Final = _params_keeping(kept_tools)

    def remap(model_info: Mapping[str, object] | None, /, *, profile_model: str | None = None) -> Mapping[str, object]:
        return checked(ctx.optional_params_for_model_info(model_info, profile_model=profile_model))

    return replace(
        ctx,
        optional_params=checked(ctx.optional_params),
        unnarrowed_optional_params=checked(as_str_mapping(ctx.unnarrowed_optional_params) or {}),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # the dispatch context types it as a bare dict
        optional_params_for_model_info=remap,
    )


def _params_keeping(
    kept_tools: tuple[object, ...],
) -> Callable[[Mapping[str, object]], dict[str, object]]:  # mutable-ok: the dispatch context holds a dict
    kept_names: Final = frozenset(name for name in map(declared_tool_name, kept_tools) if name is not None)

    def checked(params: Mapping[str, object]) -> dict[str, object]:  # mutable-ok: the dispatch context holds a dict
        if "tools" not in params:
            return dict(params)
        kept_params: Final = {
            key: value for key, value in params.items() if key != "tool_choice" or _names_a_kept_tool(value, kept_names)
        }
        return {**kept_params, "tools": list(kept_tools)}

    return checked
