"""Resolve which reasoning_effort values a deployment, and by intersection a model group, accepts.

An entry that states its levels outright in reasoning_effort_levels wins whole, for a model whose set
the per-level flags cannot express (DeepSeek V4 on Foundry takes none, high and max, and no flag can drop medium).
Every other entry answers through its supports_*_reasoning_effort flags, read with the polarity the
chat gate uses: medium and high are unconditional, minimal and low are opt-out (refused only on an
explicit false), xhigh is opt-in, and none is opt-out except on the azure gpt-5 family, whose chat
config refuses it without an explicit true.

The Responses gate reads none, minimal, low and xhigh as opt-out. Neither gate reads a flag for max,
which Chat Completions refuses and Responses honors on the gpt-6 family, so its flag is advisory and
advertised opt-in: outside the gpt-6 rows every entry carrying supports_max_reasoning_effort is
Claude-family, where anthropic/chat/transformation.py gates max on the output_config path, so an
explicit flag is the only signal that the tier is real.

A deployment the map describes with no effort flags at all resolves to None rather than to the
opt-out defaults. Most of the map's reasoning entries carry no flag, and the o1, o3-mini, o4-mini,
xai and bedrock nova entries among them take neither none nor minimal, so composing a set out of the
defaults alone would advertise levels those providers reject.

The advertisement order is the REASONING_EFFORT declaration order, which is presentation only. It
is not a strength scale and does not reconcile with bedrock's output_config ceiling order in
llms/bedrock/common_utils.py, which ranks max below xhigh while the thinking-budget constants rank
it above.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, Protocol, TypeAlias, get_args

import litellm
from litellm._logging import verbose_logger
from litellm.constants import OLLAMA_PROVIDERS
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.get_supported_openai_params import get_supported_openai_params
from litellm.litellm_core_utils.reasoning_effort_strength import (
    DEFAULT_REASONING_EFFORT,
    REASONING_EFFORT_STRENGTH_ORDER,
    ReasoningEffortRounding,
    nearest_declared_reasoning_effort,
)
from litellm.litellm_core_utils.reasoning_effort_utils import reasoning_effort_from_thinking_silently
from litellm.llms.anthropic.common_utils import AnthropicModelInfo, validated_object_mapping
from litellm.llms.ollama.common_utils import OllamaModelInfo
from litellm.types.llms.anthropic import AnthropicThinkingParam
from litellm.types.llms.openai import REASONING_EFFORT
from litellm.utils import catalog_with_runtime_registrations

RequestedReasoningEffort: TypeAlias = str | Mapping[str, object] | None

REASONING_EFFORT_ADVERTISEMENT_ORDER: Final[tuple[str, ...]] = get_args(REASONING_EFFORT)
_EMPTY_ENTRY: Final[Mapping[str, object]] = MappingProxyType({})

_EFFORT_FLAGS: Final = (
    ("none", "supports_none_reasoning_effort"),
    ("minimal", "supports_minimal_reasoning_effort"),
    ("low", "supports_low_reasoning_effort"),
    ("xhigh", "supports_xhigh_reasoning_effort"),
    ("max", "supports_max_reasoning_effort"),
)
_DECLARED_EFFORTS_KEY: Final = "reasoning_effort_levels"
_OPT_OUT_EFFORTS: Final = ("minimal", "low")
_OPT_IN_EFFORTS: Final = ("xhigh", "max")
_UNCONDITIONAL_EFFORTS: Final = frozenset(("medium", "high"))


def _bare_model_entry(model_info: Mapping[str, object]) -> Mapping[str, object]:
    """The unprefixed twin of a provider-prefixed map entry, which is where the flags often live:
    azure/gpt-5-mini carries none of them while gpt-5-mini carries all three. The request-path
    gates resolve through the same twin (_supports_factory, #20885), so reading it here is what
    keeps the advertisement and the gate on the same answer. An Ollama model reads the twin only when the
    loaded catalog has an Ollama row of its own, since otherwise the twin is another provider's model."""
    key: Final = model_info.get("key")
    provider: Final = model_info.get("litellm_provider")
    if not isinstance(key, str) or not isinstance(provider, str) or not key.startswith(f"{provider}/"):
        return _EMPTY_ENTRY
    if provider in OLLAMA_PROVIDERS and not OllamaModelInfo.has_loaded_price_row(key):
        return _EMPTY_ENTRY
    entry: Final[Mapping[str, object] | None] = litellm.model_cost.get(key.removeprefix(f"{provider}/"))
    return entry if entry is not None else _EMPTY_ENTRY


def _declared_effort_flags(model_info: Mapping[str, object]) -> Mapping[str, object]:
    bare: Final = _bare_model_entry(model_info)
    return MappingProxyType(
        {
            effort: model_info.get(flag) if model_info.get(flag) is not None else bare.get(flag)
            for effort, flag in _EFFORT_FLAGS
        }
    )


def declared_reasoning_efforts(model_info: Mapping[str, object]) -> tuple[str, ...] | None:
    """The entry's own answer, read through the same bare twin as the flags so both spellings of one
    model agree. Present-and-a-list IS the answer, so a declared [] correctly empties the group and
    an unknown level is dropped rather than raised: the bundled map is enum-validated by
    validate-model-prices-json, but an operator can put this key on a config.yaml model_info block
    where that schema never runs, and one mistyped level must not fail every sibling on the proxy."""
    own: Final = model_info.get(_DECLARED_EFFORTS_KEY)
    return _declared_levels(own if own is not None else _bare_model_entry(model_info).get(_DECLARED_EFFORTS_KEY))


def _declared_levels(raw: object) -> tuple[str, ...] | None:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return None
    declared: Final = frozenset(effort for effort in raw if isinstance(effort, str))
    return tuple(effort for effort in REASONING_EFFORT_ADVERTISEMENT_ORDER if effort in declared)


def declared_reasoning_efforts_for_model(model: str, custom_llm_provider: str) -> tuple[str, ...] | None:
    """The levels an entry declares, resolved from the model string a provider config holds rather
    than from a router deployment's model_info.

    None means the map has no opinion, either because the entry declares nothing or because it
    describes no such model, so a caller keeps whatever it did before the entry was described. The
    entry is read straight off the map rather than through get_model_info, which raises for a model
    it does not know: a provider config runs on the request path for every model it serves, most of
    which the map never named, and a lookup miss there must not fail the call.
    """
    entry: Final = litellm.model_cost.get(f"{custom_llm_provider}/{model}") or litellm.model_cost.get(model)
    if not isinstance(entry, dict):
        return None
    return declared_reasoning_efforts(entry)


def declared_reasoning_efforts_for_map_key(key: str) -> tuple[str, ...] | None:
    """The levels the catalog row itself lists, never a router deployment's copy of its own
    model_info on the shared key, since that copy would gate every sibling deployment of the model."""
    row: Final = catalog_with_runtime_registrations().get(key)
    return _declared_levels(row.get(_DECLARED_EFFORTS_KEY)) if row is not None else None


_ROUNDING_KEY: Final = "reasoning_effort_rounding"
_EFFORT_KEY: Final = "effort"
_LOGGABLE_REQUESTED_LEVELS: Final = frozenset((*REASONING_EFFORT_ADVERTISEMENT_ORDER, DEFAULT_REASONING_EFFORT))
_UNRECOGNIZED_LEVEL: Final = "unrecognized"
_PROVIDERS_SENDING_THINKING_AS_EFFORT: Final = frozenset(("hosted_vllm",))
_ROUTES_SENDING_ANTHROPIC_THINKING: Final = frozenset(
    ("anthropic", "azure_ai", "bedrock", "bedrock_mantle", "databricks", "vertex_ai")
)
_ROUTES_TURNING_THINKING_OFF_WITH_EFFORT_NONE: Final = frozenset(("openrouter",))


def deployment_reasoning_effort_levels(deployment_model_info: object) -> tuple[str, ...] | None:
    """Only the deployment's own declaration counts. The router copies it onto the shared
    provider/model map key, and map entries describe a model rather than what a deployment's
    endpoint accepts, so reading the map here would round requests for siblings and for models
    nobody declared levels on."""
    own_info: Final = as_str_mapping(deployment_model_info)
    return _declared_levels(own_info.get(_DECLARED_EFFORTS_KEY)) if own_info is not None else None


def deployment_rounds_reasoning_effort(deployment_model_info: object) -> bool:
    declared: Final = deployment_reasoning_effort_levels(deployment_model_info)
    return declared is not None and any(level in REASONING_EFFORT_STRENGTH_ORDER for level in declared)


def with_adaptive_thinking_as_effort(
    params: Mapping[str, object], *, model: str, custom_llm_provider: str, drop_params: bool
) -> Mapping[str, object]:
    translated: Final = dict(params)
    AnthropicModelInfo.translate_legacy_thinking_for_adaptive_model_silently(
        model=model, optional_params=translated, custom_llm_provider=custom_llm_provider, drop_params=drop_params
    )
    return translated


def thinking_budget_effort(thinking: object, *, model: str, custom_llm_provider: str, drop_params: bool) -> str | None:
    if custom_llm_provider in _PROVIDERS_SENDING_THINKING_AS_EFFORT:
        return reasoning_effort_from_thinking_silently(thinking, drop_params=drop_params)
    adaptive_config: Final = as_str_mapping(
        with_adaptive_thinking_as_effort(
            {"thinking": thinking}, model=model, custom_llm_provider=custom_llm_provider, drop_params=drop_params
        ).get("output_config")
    )
    if adaptive_config is not None:
        adaptive_effort: Final = adaptive_config.get(_EFFORT_KEY)
        return adaptive_effort if isinstance(adaptive_effort, str) else None
    if "thinking" in (get_supported_openai_params(model=model, custom_llm_provider=custom_llm_provider) or ()):
        return None
    return reasoning_effort_from_thinking_silently(thinking, drop_params=drop_params)


def provider_reads_thinking(thinking: object, *, model: str, custom_llm_provider: str, drop_params: bool) -> bool:
    if custom_llm_provider in _PROVIDERS_SENDING_THINKING_AS_EFFORT:
        return False
    if "output_config" in with_adaptive_thinking_as_effort(
        {"thinking": thinking}, model=model, custom_llm_provider=custom_llm_provider, drop_params=drop_params
    ):
        return True
    return "thinking" in (get_supported_openai_params(model=model, custom_llm_provider=custom_llm_provider) or ())


def _cost_map_knows_model(model: str, custom_llm_provider: str) -> bool:
    try:
        info: Final = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:  # noqa: BLE001  # get_model_info raises a bare Exception for unmapped models
        return False
    return info["key"] in catalog_with_runtime_registrations() or any(
        flag is not None for flag in (info.get("thinking_on_by_default"), info.get("thinking_always_on"))
    )


def _false_leaves_thinking_on(
    thinking: AnthropicThinkingParam | Literal[False] | None,
    reasoning_effort: RequestedReasoningEffort,
    *,
    model: str,
    base_model: str | None,
    custom_llm_provider: str,
) -> bool:
    if thinking is not False or _requested_level(reasoning_effort) not in (None, "none"):
        return False
    deciding_model: Final = (
        model if base_model is None or _cost_map_knows_model(model, custom_llm_provider) else base_model
    )
    return AnthropicModelInfo.thinks_unless_disabled(deciding_model, custom_llm_provider)


def _thinking_with_false_resolved(
    thinking: AnthropicThinkingParam | Literal[False] | None,
    reasoning_effort: RequestedReasoningEffort,
    *,
    model: str,
    base_model: str | None,
    custom_llm_provider: str,
) -> AnthropicThinkingParam | None:
    if thinking is not False:
        return thinking
    omitting_thinking_keeps_it_on: Final = custom_llm_provider in _ROUTES_SENDING_ANTHROPIC_THINKING and (
        _false_leaves_thinking_on(
            thinking, reasoning_effort, model=model, base_model=base_model, custom_llm_provider=custom_llm_provider
        )
    )
    return AnthropicThinkingParam(type="disabled") if omitting_thinking_keeps_it_on else None


def _effort_with_false_as_none(
    thinking: AnthropicThinkingParam | Literal[False] | None,
    reasoning_effort: RequestedReasoningEffort,
    *,
    model: str,
    base_model: str | None,
    custom_llm_provider: str,
    call_sets_provider_reasoning: bool,
) -> RequestedReasoningEffort:
    effort_none_turns_thinking_off: Final = (
        reasoning_effort is None
        and not call_sets_provider_reasoning
        and custom_llm_provider in _ROUTES_TURNING_THINKING_OFF_WITH_EFFORT_NONE
        and _false_leaves_thinking_on(
            thinking, reasoning_effort, model=model, base_model=base_model, custom_llm_provider=custom_llm_provider
        )
    )
    return "none" if effort_none_turns_thinking_off else reasoning_effort


def adaptive_thinking_beside_effort(
    thinking: AnthropicThinkingParam | None,
    effort: object,
    *,
    model: str,
    custom_llm_provider: str,
    drop_params: bool,
) -> Mapping[object, object] | AnthropicThinkingParam | None:
    if effort == "none":
        return None
    translated: Final = with_adaptive_thinking_as_effort(
        {"thinking": thinking}, model=model, custom_llm_provider=custom_llm_provider, drop_params=drop_params
    )
    if "output_config" not in translated:
        return None
    return thinking if effort is not None else validated_object_mapping(translated.get("thinking"))


def adaptive_thinking_without_effort(
    thinking: AnthropicThinkingParam | None, *, model: str, custom_llm_provider: str, drop_params: bool
) -> Mapping[object, object] | AnthropicThinkingParam | None:
    translated: Final = with_adaptive_thinking_as_effort(
        {"thinking": thinking}, model=model, custom_llm_provider=custom_llm_provider, drop_params=drop_params
    )
    adaptive: Final = validated_object_mapping(translated.get("thinking")) if "output_config" in translated else None
    return thinking if adaptive is None else adaptive


def keeps_effort(requested: RequestedReasoningEffort, resolved: RequestedReasoningEffort) -> bool:
    """A level dropped under drop_params counts as never sent, like any dropped param, so a thinking
    budget beside it still decides the effort. default is kept even though it resolves to no level,
    since the caller asked for the provider's own default in place of the budget's."""
    requested_level: Final = _requested_level(requested)
    return requested_level is not None and (
        requested_level == DEFAULT_REASONING_EFFORT or _requested_level(resolved) is not None
    )


def _rounding(value: object) -> ReasoningEffortRounding | None:
    match value.strip().lower() if isinstance(value, str) else value:
        case "up":
            return "up"
        case "down":
            return "down"
        case None:
            return None
        case _:
            verbose_logger.warning(
                "Ignoring reasoning_effort_rounding=%s, expected 'up' or 'down'", _single_line(value)
            )
            return None


def configured_reasoning_effort_rounding() -> ReasoningEffortRounding:
    return _rounding(litellm.reasoning_effort_rounding) or "up"


def deployment_reasoning_effort_rounding(deployment_model_info: object) -> ReasoningEffortRounding:
    own_info: Final = as_str_mapping(deployment_model_info)
    own: Final = _rounding(own_info.get(_ROUNDING_KEY)) if own_info is not None else None
    return own or configured_reasoning_effort_rounding()


def _requested_level(requested: object) -> str | None:
    if isinstance(requested, str):
        return requested
    fields: Final = as_str_mapping(requested)
    if fields is None:
        return None
    level: Final = fields.get(_EFFORT_KEY)
    return level if isinstance(level, str) else None


def _with_level(requested: RequestedReasoningEffort, level: str | None) -> RequestedReasoningEffort:
    fields: Final = as_str_mapping(requested)
    if fields is None:
        return level
    if level is not None:
        return {**fields, _EFFORT_KEY: level}
    rest: Final = {key: value for key, value in fields.items() if key != _EFFORT_KEY}
    return rest or None


def model_group_from_metadata(*metadata: object) -> str | None:
    mappings: Final = (as_str_mapping(entry) for entry in metadata)
    groups: Final = (mapping.get("model_group") for mapping in mappings if mapping is not None)
    return next((group for group in groups if isinstance(group, str)), None)


class RemapLogger(Protocol):
    def warning(self, msg: str, /, *args: object, extra: Mapping[str, object] | None = None) -> None: ...

    def info(self, msg: str, /, *args: object, extra: Mapping[str, object] | None = None) -> None: ...


@dataclass(frozen=True, slots=True)
class DeploymentReasoningEffort:
    value: RequestedReasoningEffort
    deployment_accepts_effort: bool


def resolve_deployment_reasoning_effort(
    requested: RequestedReasoningEffort,
    *,
    model: str,
    custom_llm_provider: str | None,
    deployment_model_info: object,
    model_group: str | None,
    drop_params: bool,
    remap_logger: RemapLogger = verbose_logger,
) -> DeploymentReasoningEffort:
    requested_level: Final = _requested_level(requested)
    unchanged: Final = DeploymentReasoningEffort(value=requested, deployment_accepts_effort=False)
    if requested_level is None:
        return unchanged
    declared: Final = deployment_reasoning_effort_levels(deployment_model_info)
    if declared is None:
        return unchanged
    rounding: Final = deployment_reasoning_effort_rounding(deployment_model_info)
    rounded_level: Final = (
        None
        if requested_level == DEFAULT_REASONING_EFFORT
        else nearest_declared_reasoning_effort(requested_level, declared, rounding)
    )
    sent_level: Final = None if drop_params and rounded_level not in declared else rounded_level
    deployment_accepts_effort: Final = sent_level is not None and len(declared) > 0
    if sent_level == requested_level:
        return DeploymentReasoningEffort(value=requested, deployment_accepts_effort=deployment_accepts_effort)
    _log_remap(
        remap_logger,
        requested_level=requested_level,
        sent_level=sent_level,
        rounding=rounding,
        deployment_model=_provider_model(model, custom_llm_provider),
        deployment_model_info=deployment_model_info,
        model_group=model_group,
    )
    return DeploymentReasoningEffort(
        value=_with_level(requested, sent_level), deployment_accepts_effort=deployment_accepts_effort
    )


@dataclass(frozen=True, slots=True)
class ChatReasoning:
    effort: DeploymentReasoningEffort
    thinking: Mapping[object, object] | AnthropicThinkingParam | None
    output_config: RequestedReasoningEffort


def resolve_chat_reasoning(
    reasoning_effort: RequestedReasoningEffort,
    requested_thinking: AnthropicThinkingParam | Literal[False] | None,
    output_config: Mapping[str, object] | None,
    *,
    model: str,
    base_model: str | None = None,
    custom_llm_provider: str,
    deployment_model_info: object,
    model_group: str | None,
    drop_params: bool,
    call_sets_provider_reasoning: bool = False,
    remap_logger: RemapLogger = verbose_logger,
) -> ChatReasoning:
    def resolve(requested: RequestedReasoningEffort) -> DeploymentReasoningEffort:
        return resolve_deployment_reasoning_effort(
            requested,
            model=model,
            custom_llm_provider=custom_llm_provider,
            deployment_model_info=deployment_model_info,
            model_group=model_group,
            drop_params=drop_params,
            remap_logger=remap_logger,
        )

    thinking_base_model: Final = base_model or None
    thinking: Final = _thinking_with_false_resolved(
        requested_thinking,
        reasoning_effort,
        model=model,
        base_model=thinking_base_model,
        custom_llm_provider=custom_llm_provider,
    )
    explicit: Final = resolve(
        _effort_with_false_as_none(
            requested_thinking,
            reasoning_effort,
            model=model,
            base_model=thinking_base_model,
            custom_llm_provider=custom_llm_provider,
            call_sets_provider_reasoning=call_sets_provider_reasoning,
        )
    )
    output: Final = resolve(output_config).value
    if thinking is None or deployment_reasoning_effort_levels(deployment_model_info) is None:
        return ChatReasoning(effort=explicit, thinking=thinking, output_config=output)
    explicit_kept: Final = keeps_effort(reasoning_effort, explicit.value)
    if not explicit_kept and not keeps_effort(output_config, output):
        budget_level: Final = thinking_budget_effort(
            thinking, model=model, custom_llm_provider=custom_llm_provider, drop_params=drop_params
        )
        budget_effort: Final = resolve(budget_level)
        return ChatReasoning(
            effort=budget_effort,
            thinking=thinking
            if budget_level is None
            else adaptive_thinking_beside_effort(
                thinking,
                budget_effort.value,
                model=model,
                custom_llm_provider=custom_llm_provider,
                drop_params=drop_params,
            ),
            output_config=output,
        )
    if not provider_reads_thinking(
        thinking, model=model, custom_llm_provider=custom_llm_provider, drop_params=drop_params
    ):
        return ChatReasoning(
            effort=explicit if explicit_kept else resolve(_requested_level(output)),
            thinking=None,
            output_config=output,
        )
    if _requested_level(reasoning_effort if explicit_kept else output_config) != DEFAULT_REASONING_EFFORT:
        return ChatReasoning(effort=explicit, thinking=thinking, output_config=output)
    return ChatReasoning(
        effort=explicit,
        thinking=adaptive_thinking_without_effort(
            thinking, model=model, custom_llm_provider=custom_llm_provider, drop_params=drop_params
        ),
        output_config=output,
    )


def _provider_model(model: str, custom_llm_provider: str | None) -> str:
    if custom_llm_provider is None or model.startswith(f"{custom_llm_provider}/"):
        return model
    return f"{custom_llm_provider}/{model}"


def _log_remap(
    logger: RemapLogger,
    *,
    requested_level: str,
    sent_level: str | None,
    rounding: ReasoningEffortRounding,
    deployment_model: str,
    deployment_model_info: object,
    model_group: str | None,
) -> None:
    own_info: Final = as_str_mapping(deployment_model_info)
    deployment_id: Final = own_info.get("id") if own_info is not None else None
    logged_requested_level: Final = _single_line(
        requested_level if requested_level in _LOGGABLE_REQUESTED_LEVELS else _UNRECOGNIZED_LEVEL
    )
    logged_sent_level: Final = _single_line(sent_level)
    logged_deployment_id: Final = _single_line(deployment_id)
    logged_model_group: Final = _single_line(model_group)
    logged_deployment_model: Final = _single_line(deployment_model)
    extra: Final = MappingProxyType(
        {
            "reasoning_effort_deployment_id": logged_deployment_id,
            "reasoning_effort_model_group": logged_model_group,
            "reasoning_effort_deployment_model": logged_deployment_model,
            "reasoning_effort_requested": logged_requested_level,
            "reasoning_effort_sent": logged_sent_level,
            "reasoning_effort_rounding": rounding,
        }
    )
    if sent_level is None and requested_level != DEFAULT_REASONING_EFFORT:
        logger.warning(
            "Dropping reasoning level %s (drop_params=True) for deployment %s, model group %s, model %s because its "
            "model_info.reasoning_effort_levels does not list that level. List every level the deployment supports.",
            logged_requested_level,
            logged_deployment_id,
            logged_model_group,
            logged_deployment_model,
            extra=extra,
        )
        return
    logger.info(
        "reasoning_effort %s sent as %s (rounding %s) to deployment %s, model group %s, model %s",
        logged_requested_level,
        logged_sent_level,
        rounding,
        logged_deployment_id,
        logged_model_group,
        logged_deployment_model,
        extra=extra,
    )


def _single_line(value: object) -> str | None:
    return None if value is None else str(value).replace("\r", "").replace("\n", "")


def reasoning_effort_needs_allowing(
    resolved: DeploymentReasoningEffort, *, model: str, custom_llm_provider: str, base_model: str | None
) -> bool:
    """A provider that lists reasoning_effort maps it itself, so allowing the raw key as well would
    send it twice (anthropic turns it into thinking and rejects the raw key). A level outside the
    declaration is still sent once the deployment declares any, for its backend to judge."""
    if not resolved.deployment_accepts_effort:
        return False
    return "reasoning_effort" not in (
        get_supported_openai_params(model=model, custom_llm_provider=custom_llm_provider, base_model=base_model) or ()
    )


def _gpt_5_row_declared_reasoning_efforts(
    model: str, custom_llm_provider: str, base_model: str | None
) -> tuple[str, ...] | None:
    from litellm.llms.azure.chat.gpt_reasoning_transformation import AzureOpenAIGPT5Config
    from litellm.llms.azure_ai.chat.transformation import AzureAIGPT5Config, AzureAIStudioConfig
    from litellm.llms.openai.chat.gpt_reasoning_transformation import OpenAIGPT5Config

    match custom_llm_provider:
        case "openai":
            if not OpenAIGPT5Config.is_openai_gpt_5_model(model):
                return None
            return OpenAIGPT5Config.row_declared_reasoning_efforts(model)
        case "azure":
            azure_model: Final = base_model or model
            if not AzureOpenAIGPT5Config.is_model_gpt_5_model(azure_model):
                return None
            return AzureOpenAIGPT5Config.row_declared_reasoning_efforts(azure_model)
        case "azure_ai":
            foundry_model: Final = AzureAIStudioConfig.gpt_5_base_model(model, base_model) or model
            if not AzureAIGPT5Config.is_model_gpt_5_model(foundry_model):
                return None
            return AzureAIGPT5Config.row_declared_reasoning_efforts(foundry_model)
        case _:
            return None


def gpt_5_row_refuses_reasoning_effort(
    requested: object, *, model: str, custom_llm_provider: str, base_model: str | None, deployment_model_info: object
) -> bool:
    """Whether a gpt-5-family deployment's map row lists its levels and leaves the requested one out,
    judged on the model each provider's chat mapper reads. Both gates refuse such a level on every
    route, so a router step that adds an effort drops it, as it drops a param the deployment lacks."""
    level: Final = _requested_level(requested)
    if level is None or level in (deployment_reasoning_effort_levels(deployment_model_info) or ()):
        return False
    declared: Final = _gpt_5_row_declared_reasoning_efforts(model, custom_llm_provider, base_model)
    return declared is not None and level not in declared


_ANTHROPIC_THINKING_PROVIDERS: Final = frozenset(
    (
        "anthropic",
        "anthropic_google_cloud",
        "azure_ai",
        "bedrock",
        "bedrock_converse",
        "bedrock_mantle",
        "databricks",
        "vertex_ai-anthropic_models",
    )
)


def _supports_none_reasoning_effort(model_info: Mapping[str, object], flag: object) -> bool:
    """Opt-in only where a request path refuses the level. AzureOpenAIGPT5Config raises
    UnsupportedParamsError on reasoning_effort='none' without an explicit true, and it is selected
    only for the gpt-5 family, so every other azure deployment keeps the opt-out default. A model
    that always thinks refuses the level too where LiteLLM maps it to Anthropic's thinking param,
    unless it can fall back to between-tools thinking. Gateways that take the level as is keep it."""
    if (
        model_info.get("thinking_always_on") is True
        and model_info.get("supports_between_tools_thinking") is not True
        and model_info.get("litellm_provider") in _ANTHROPIC_THINKING_PROVIDERS
    ):
        return flag is True
    if model_info.get("litellm_provider") != "azure":
        return flag is not False

    from litellm.llms.azure.chat.gpt_reasoning_transformation import AzureOpenAIGPT5Config

    key: Final = model_info.get("key")
    if not isinstance(key, str) or not AzureOpenAIGPT5Config.is_model_gpt_5_model(key):
        return flag is not False
    return flag is True


def deployment_is_catalog_mapped(
    resolved_model_info: Mapping[str, object] | None,
    operator_model_info: Mapping[str, object],
) -> bool:
    """Whether the model map described this deployment, as opposed to the operator describing it.

    Every deployment is registered in the cost map under its own id, so a mode the operator wrote
    on an off-map deployment reads back here exactly like one the catalog supplied. Excluding it is
    what stops such a deployment from claiming to be a known non-reasoning model and emptying the
    levels its mapped siblings agree on.
    """
    if resolved_model_info is None or resolved_model_info.get("mode") is None:
        return False
    return operator_model_info.get("mode") is None


def resolve_supported_reasoning_efforts(
    model_info: Mapping[str, object],
    *,
    deployment_is_mapped: bool,
) -> tuple[str, ...] | None:
    """None = nothing is known about this deployment, so it must not narrow its group; () = a known
    model that accepts no effort level, which correctly empties the group.

    Telling those apart needs provenance the flattened ModelInfo does not carry. A deployment the
    map does not describe arrives with supports_reasoning None, exactly like a mapped non-reasoning
    model: 2273 of the map's 3165 entries omit the key rather than setting it false, so reading an
    unset flag as () would let one custom deployment empty every level its mapped siblings agree
    on. deployment_is_mapped is that provenance, and an operator who wants either answer for an
    off-map deployment gets it by setting supports_reasoning explicitly.

    If supports_reasoning is unset but at least one per-level flag (e.g.
    supports_minimal_reasoning_effort) is present, treat it as implicitly True, since the
    per-level flags are evidence the model supports reasoning. An explicit False always wins:
    it is the operator's escape hatch and must not be overridden by inherited per-level flags.
    """
    supports_reasoning: Final = model_info.get("supports_reasoning")
    if supports_reasoning is False:
        return ()

    flags: Final = _declared_effort_flags(model_info)
    has_per_level_flag: Final = any(value is not None for value in flags.values())
    if supports_reasoning is not True and not has_per_level_flag:
        return () if deployment_is_mapped else None

    declared: Final = declared_reasoning_efforts(model_info)
    if declared is not None:
        return declared

    if all(value is None for value in flags.values()):
        return None

    opt_out: Final = frozenset(effort for effort in _OPT_OUT_EFFORTS if flags[effort] is not False)
    opt_in: Final = frozenset(effort for effort in _OPT_IN_EFFORTS if flags[effort] is True)
    none_level: Final[frozenset[str]] = (
        frozenset(("none",)) if _supports_none_reasoning_effort(model_info, flags["none"]) else frozenset()
    )
    allowed: Final = opt_out | _UNCONDITIONAL_EFFORTS | opt_in | none_level
    return tuple(effort for effort in REASONING_EFFORT_ADVERTISEMENT_ORDER if effort in allowed)


def intersect_supported_reasoning_efforts(
    current: Sequence[str] | None,
    resolved: Sequence[str] | None,
) -> tuple[str, ...] | None:
    """Deployments without metadata (None) never narrow the group; an effort survives only when
    every deployment with metadata accepts it, so the group offers nothing routing could reject."""
    if resolved is None:
        return tuple(current) if current is not None else None
    if current is None:
        return tuple(resolved)
    keep: Final = frozenset(current) & frozenset(resolved)
    return tuple(effort for effort in REASONING_EFFORT_ADVERTISEMENT_ORDER if effort in keep)
