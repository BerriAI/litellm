from collections.abc import Coroutine, Mapping
from dataclasses import replace
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_object_sequence, as_str_mapping, drops_unsupported_params
from litellm.litellm_core_utils.tool_fields import claude_toolset_type, tools_without_claude_toolsets
from litellm.llms.bedrock.application_inference_profile import amodel_behind_profile, model_behind_profile
from litellm.llms.bedrock.chat.native_output_fallback import NativeOutputAttemptResult, NativeOutputResponse
from litellm.llms.bedrock.chat.profile_thinking_retry import (
    BedrockAttempt,
    converse_profile_without_base_model,
    profile_lookup_params,
)
from litellm.llms.bedrock.common_utils import BedrockModelInfo
from litellm.types.completion import CompletionDispatchContext


def complete_with_profile_toolsets_checked(
    ctx: CompletionDispatchContext, attempt: BedrockAttempt
) -> NativeOutputAttemptResult:
    profile: Final = converse_profile_without_base_model(ctx)
    if profile is None or not _sends_a_claude_toolset(ctx.optional_params):
        return attempt(ctx)
    lookup_params: Final = profile_lookup_params(ctx)
    if ctx.acompletion:
        return _alook_up_then_attempt(ctx, attempt, profile, lookup_params)
    return attempt(_without_claude_toolsets_off_claude(ctx, model_behind_profile(profile, lookup_params)))


async def _alook_up_then_attempt(
    ctx: CompletionDispatchContext, attempt: BedrockAttempt, profile: str, lookup_params: Mapping[str, object]
) -> NativeOutputResponse:
    fronted_model: Final = await amodel_behind_profile(profile, lookup_params)
    sent: Final = attempt(_without_claude_toolsets_off_claude(ctx, fronted_model))
    return await sent if isinstance(sent, Coroutine) else sent


def _sends_a_claude_toolset(params: Mapping[str, object]) -> bool:
    return any(claude_toolset_type(tool) is not None for tool in as_object_sequence(params.get("tools")) or ())


def _without_claude_toolsets_off_claude(
    ctx: CompletionDispatchContext, fronted_model: str | None
) -> CompletionDispatchContext:
    if fronted_model is None or BedrockModelInfo.get_base_model(fronted_model).startswith("anthropic"):
        return ctx
    drop_params: Final = drops_unsupported_params(ctx.litellm_params.get("drop_params"))

    def checked(
        params: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: the dispatch context holds optional params as a dict
        tools: Final = as_object_sequence(params.get("tools"))
        if tools is None:
            return dict(params)
        return {
            **params,
            "tools": list(
                tools_without_claude_toolsets(tools, model=fronted_model, route="bedrock", drop_params=drop_params)
            ),
        }

    def remap(model_info: Mapping[str, object] | None, /, *, profile_model: str | None = None) -> Mapping[str, object]:
        return checked(ctx.optional_params_for_model_info(model_info, profile_model=profile_model))

    return replace(
        ctx,
        optional_params=checked(ctx.optional_params),
        unnarrowed_optional_params=checked(as_str_mapping(ctx.unnarrowed_optional_params) or {}),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # the dispatch context types it as a bare dict
        optional_params_for_model_info=remap,
    )
