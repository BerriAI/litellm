# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false
# (the ported core code reads the untyped strategy routers, LiteLLM_Params dict fields and request dicts)
"""
Host-side pre-routing for ``RustCore``.

Before an async pick resolves its name, the Rust core asks the host to pre-route it (a
``pre_route`` step, ``router-core/src/prerouting.rs``): the complexity, auto, adaptive and quality
routers registered from ``auto_router/...`` marker deployments, and the Claude Code session
binding, may send the request to another model group. They are live Python objects, so they stay
host-side for now (bridged, to port): this module registers them from the host registry's
deployments the way the Python router's ``init_*_router_deployment``,
``_finalize_adaptive_router_if_configured`` and ``_unregister_pre_routing_strategy_for_deployment``
do, and answers the step the way ``_core_async_pre_routing_hook`` and ``_pin_tier_params_onto_request``
do. It never reaches a Python router core.
"""

import json
import logging
import re
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, MutableMapping, Sequence
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, TypeAlias, cast  # noqa: TID251  # the strategy routers are untyped

from litellm._internal_context import with_service_target
from litellm._logging import verbose_router_logger
from litellm.caching.caching import DualCache, InMemoryCache
from litellm.caching.redis_cache import log_redis_failure
from litellm.constants import (
    CLIENT_OUTPUT_CEILING_METADATA_KEY,
    CONSUMED_REQUEST_TAGS_METADATA_KEY,
    DEFAULT_AUTO_ROUTER_MAX_INPUT_CHARS,
    OUTPUT_TOKEN_CEILING_PARAMS,
    SESSION_DEPLOYMENT_AFFINITY_CONVERSATION_METADATA_KEY,
    SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY,
)
from litellm.integrations.otel.routing import routing_decision_attributes
from litellm.integrations.otel.runtime import phase_attributes
from litellm.litellm_core_utils.core_helpers import allowed_openai_param_names, get_or_create_metadata_bucket, without
from litellm.litellm_core_utils.credential_accessor import reject_api_key_secret_reference
from litellm.router_api import deployment_id
from litellm.router_host import router_host
from litellm.router_strategy.auto_router.auto_router_model_naming import (
    AUTO_ROUTER_MODEL_PREFIX,
    COMPLEXITY_ROUTER_DEFAULT_MODEL_REQUIRED,
    STRATEGY_ROUTER_PARAM_FIELDS,
    GatedAutoRouterCapability,
    capability_limit_violation,
    claimed_capabilities,
    classify_strategy_router_model,
    count_capability_routers,
    resolve_complexity_router_default_model,
)
from litellm.router_strategy.complexity_router.context_compaction import (
    arm_compaction,
    is_native_compaction_call,
    reject_recursive_compactor,
)
from litellm.router_strategy.tag_based_routing import (
    get_routing_tags_from_request_kwargs,
    get_tag_metadata_variable_name_from_kwargs,
    is_valid_deployment_tag,
)
from litellm.router_utils.fallback_event_handlers import record_pre_routing_selection
from litellm.types.router import (
    AdaptiveRouterPreferences,
    ConsumedRequestTagsStamp,
    Deployment,
    LiteLLM_Params,
    TaggedPreRoutingStrategy,
)
from litellm.types.utils import (
    PROMPT_QUOTING_ROUTING_DECISION_FIELDS,
    CustomPricingLiteLLMParams,
    StandardLoggingRoutingDecision,
    all_litellm_params,
)
from litellm.utils import provider_rejectable_params

if TYPE_CHECKING:
    from litellm.caching.redis_cache import RedisCache
    from litellm.redis.stores.router_session_pins import RouterSessionPinStore
    from litellm.router_python_host import PythonHost
    from litellm.router_rust.surface.registry import HostRegistry
    from litellm.router_strategy.adaptive_router.adaptive_router import AdaptiveRouter
    from litellm.router_strategy.auto_router.auto_router import PreRoutingHookResponse
    from litellm.router_strategy.emissary_router.usage_reporter import EmissaryUsageReporter

# The live registry dicts: model_name -> the strategies registered under it, one per tag set.
StrategyRegistry: TypeAlias = "dict[str, list[TaggedPreRoutingStrategy[Any]]]"

_ALIAS_PARAMS_NEVER_FORWARDED: Final = frozenset(
    {"model", "api_base", "api_key", "api_version", "responses_api_version"}
)
_ALIAS_MARKER_FORWARDED_PARAMS_KWARG: Final = "_alias_marker_forwarded_params"
_EFFORT_NONE_TIER_PIN_KWARG: Final = "_effort_none_tier_pin"
_CLAUDE_CODE_SESSION_ID_RE: Final = re.compile(r"^[a-zA-Z0-9_\-]{8,}$")
_CLAUDE_CODE_SESSION_ROUTER_TTL_SECONDS: Final = 3600
CLAUDE_CODE_SESSION_ROUTER_BINDING_TARGET: Final = "claude_code_session_router_binding"
# `_async_get_available_deployment` runs the pre-routing hook only for the strategies with an async
# pick; any other router strategy takes the sync path, which never pre-routes.
_ASYNC_PICK_STRATEGIES: Final = frozenset(
    {"usage-based-routing-v2", "simple-shuffle", "cost-based-routing", "latency-based-routing", "least-busy"}
)


def picks_async(router_strategy: str | None) -> bool:
    """Whether the router's strategy has an async selector: the others pick on the sync path even
    for async callers (``_async_get_available_deployment``)."""
    return router_strategy in _ASYNC_PICK_STRATEGIES


TIER_PARAMS_NEVER_DROPPED: Final = frozenset(all_litellm_params) | frozenset(
    {
        "additional_drop_params",
        "drop_params",
        "messages",
        "model",
        "extra_headers",
        "max_tokens",
        "max_completion_tokens",
    }
)


def _json_default_stable_id(value: object) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _deployment_tags(deployment: Deployment) -> tuple[str, ...]:
    return tuple(deployment.litellm_params.tags or ())


def _has_registered_strategy(registry: StrategyRegistry, model_name: str, tags: tuple[str, ...]) -> bool:
    return any(existing.tags == tags for existing in registry.get(model_name, []))


def _routing_definition_fingerprint(deployment: Deployment) -> str | None:
    """Identify configured routing fields, excluding external files and live strategy state."""
    try:
        definition: Final = json.dumps(
            deployment.litellm_params.model_dump(
                include=set(STRATEGY_ROUTER_PARAM_FIELDS | {"model", "tags"}), exclude_none=True, warnings=False
            ),
            sort_keys=True,
            default=_json_default_stable_id,
        )
    except (TypeError, ValueError):
        return None
    return deployment_id(deployment.model_name, {"routing_definition": definition})


AdaptiveCandidateTerms: TypeAlias = tuple[AdaptiveRouterPreferences | None, float | None]


def _adaptive_candidate_terms(entry: Mapping[str, object]) -> AdaptiveCandidateTerms:
    """The tier preferences and input price an adaptive router reads off one candidate deployment."""
    model_info: Final = entry.get("model_info")
    info: Final[Mapping[str, object]] = model_info if isinstance(model_info, dict) else {}
    prefs: Final = info.get("adaptive_router_preferences")
    cost: Final = _adaptive_cost(as_dict(entry.get("litellm_params")), info)
    return (
        AdaptiveRouterPreferences(**prefs) if isinstance(prefs, dict) else None,
        float(cost) if isinstance(cost, int | float | str) else None,
    )


def _readable_candidate_terms(entry: Mapping[str, object]) -> AdaptiveCandidateTerms | None:
    try:
        return _adaptive_candidate_terms(entry)
    except (TypeError, ValueError):
        return None


def _log_new_adaptive_router(router: "AdaptiveRouter") -> None:
    verbose_router_logger.info(
        "AdaptiveRouter[%s] initialized with %d models", router.router_name, len(router.config.available_models)
    )


def _is_adaptive_marker(entry: Mapping[str, object]) -> bool:
    model: Final = as_dict(entry.get("litellm_params")).get("model")
    return bool(entry.get("model_name")) and isinstance(model, str) and model.startswith("auto_router/adaptive_router")


def _registrations(registry: StrategyRegistry) -> Iterator[tuple[str, TaggedPreRoutingStrategy[Any]]]:
    for model_name, tagged_strategies in registry.items():
        for tagged in tagged_strategies:
            yield model_name, tagged


def _slots_of(
    registrations: Iterable[tuple[str, TaggedPreRoutingStrategy[Any]]],
) -> Iterator[tuple[str, tuple[str, ...]]]:
    return ((model_name, tagged.tags) for model_name, tagged in registrations)


def _registered_strategies(registry: StrategyRegistry) -> frozenset[tuple[str, tuple[str, ...], int]]:
    return frozenset((model_name, tagged.tags, id(tagged.strategy)) for model_name, tagged in _registrations(registry))


def _first_per_slot(
    markers: tuple[Deployment, ...], claimed: frozenset[tuple[str, tuple[str, ...]]]
) -> tuple[Deployment, ...]:
    slots: Final = tuple((marker.model_name, _deployment_tags(marker)) for marker in markers)
    return tuple(
        marker
        for index, marker in enumerate(markers)
        if slots[index] not in claimed and slots[index] not in slots[:index]
    )


def _unregister(
    registry: StrategyRegistry, model_name: str, tags: tuple[str, ...], previous: Deployment | None = None
) -> bool:
    existing: Final = registry.get(model_name, [])
    remaining: Final = [
        entry for entry in existing if entry.tags != tags or (previous is not None and entry.deployment != previous)
    ]
    if len(remaining) == len(existing):
        return False
    if remaining:
        registry[model_name] = remaining  # rebind-ok: the live registry, edited in place as the Python router does
    else:
        registry.pop(model_name, None)
    return True


def is_strategy_marker(deployment: Mapping[str, object]) -> bool:
    params: Final = deployment.get("litellm_params")
    if not isinstance(params, Mapping):
        return False
    model: Final = params.get("model")
    return isinstance(model, str) and classify_strategy_router_model(model) is not None


def _participates_in_adaptive_routing(params: LiteLLM_Params) -> bool:
    kind: Final = classify_strategy_router_model(params.model)
    if kind == "adaptive":
        return True
    if kind != "complexity":
        return False
    config: Final = params.complexity_router_config
    return bool(config.get("adaptive")) if config else False


class PreRoutingStrategies:
    """The pre-routing strategies of one router, kept on its host registry (``registry().plugins``
    reads ``_core_auto_routers`` and its siblings there)."""

    def __init__(
        self,
        hosted: "HostRegistry",
        host: "PythonHost",
        ctx: object,
        capability_limit: object,
        pins: "RouterSessionPinStore",
    ) -> None:
        self._hosted: Final = hosted
        self._host: Final = host
        self._ctx: Final = ctx
        self._capability_limit: object = capability_limit
        self._pins: Final = pins
        self._affinity: object = None
        self._emissary_reporters: tuple[EmissaryUsageReporter, ...] = ()
        self._standalone_adaptive: tuple[object, ...] = ()
        # The router's own `_ensure_deployment_affinity_callback` (its optional checks), when set.
        self.ensure_affinity: Callable[[], None] | None = None

    # -- the registries ------------------------------------------------------------------------

    @property
    def auto(self) -> StrategyRegistry:
        return self._hosted._core_auto_routers  # pyright: ignore[reportPrivateUsage]  # the registries live on the host registry

    @property
    def complexity(self) -> StrategyRegistry:
        return self._hosted._core_complexity_routers  # pyright: ignore[reportPrivateUsage]  # see above

    @property
    def adaptive(self) -> StrategyRegistry:
        return self._hosted._core_adaptive_routers  # pyright: ignore[reportPrivateUsage]  # see above

    @property
    def quality(self) -> StrategyRegistry:
        return self._hosted._core_quality_routers  # pyright: ignore[reportPrivateUsage]  # see above

    @property
    def switchyard(self) -> StrategyRegistry:
        return self._hosted._core_switchyard_routers  # pyright: ignore[reportPrivateUsage]  # see above

    @property
    def emissary(self) -> StrategyRegistry:
        return self._hosted._core_emissary_routers  # pyright: ignore[reportPrivateUsage]  # see above

    def all(self) -> tuple[StrategyRegistry, ...]:
        """In the order ``_select_pre_routing_strategy`` searches them."""
        return (self.switchyard, self.emissary, self.auto, self.complexity, self.adaptive, self.quality)

    def any_registered(self) -> bool:
        return any(self.all())

    # -- registry hooks (HostRegistry calls these) -----------------------------------------------

    def reset(self) -> None:
        """``set_model_list`` drops the auto, complexity and quality routers, and ``finalize`` replaces the adaptive ones."""
        self._hosted._core_quality_routers = {}  # pyright: ignore[reportPrivateUsage]  # see above
        self._hosted._core_complexity_routers = {}  # pyright: ignore[reportPrivateUsage]  # see above
        self._hosted._core_auto_routers = {}  # pyright: ignore[reportPrivateUsage]  # see above
        self._hosted._core_switchyard_routers = {}  # pyright: ignore[reportPrivateUsage]  # see above
        self._hosted._core_emissary_routers = {}  # pyright: ignore[reportPrivateUsage]  # see above
        self._sync_emissary_reporters()

    def register(self, deployment: Deployment, *, replace_existing: bool = False) -> None:
        """The end of ``_add_deployment``: an auto, complexity or quality marker registers its router
        (adaptive ones wait for ``finalize``)."""
        match classify_strategy_router_model(deployment.litellm_params.model):
            case "semantic":
                self._init_auto_router(deployment, replace_existing=replace_existing)
            case "complexity":
                self._init_complexity_router(deployment, replace_existing=replace_existing)
            case "quality":
                self._init_quality_router(deployment, replace_existing=replace_existing)
            case "switchyard":
                self._init_switchyard_router(deployment, replace_existing=replace_existing)
            case "emissary":
                self._init_emissary_router(deployment, replace_existing=replace_existing)
            case _:
                pass

    def release(self, deployment: Deployment, *, replaced: bool = False) -> None:
        """``_unregister_pre_routing_strategy_for_deployment``. ``upserted`` settles the adaptive routers of a
        replaced deployment."""
        if not deployment.litellm_params.model.startswith("auto_router/"):
            return
        model_name: Final = deployment.model_name
        tags: Final = _deployment_tags(deployment)
        previous: Final = deployment if replaced else None
        for registry in (self.auto, self.complexity, self.quality, self.switchyard):
            _ = _unregister(registry, model_name, tags, previous)
        if _unregister(self.emissary, model_name, tags, previous):
            self._sync_emissary_reporters()
        if not replaced and _unregister(self.adaptive, model_name, tags):
            self._sync_adaptive_router_hooks()

    def release_entry(self, entry: Mapping[str, object]) -> None:
        """``release`` of a deleted model_list entry; a failure only logs, as the delete has happened."""
        try:
            self.release(Deployment(**entry))  # pyright: ignore[reportArgumentType]  # a model_list entry
        except Exception:  # noqa: BLE001  # the delete already happened; a failed release only logs
            verbose_router_logger.exception(
                "delete_deployment: could not release pre-routing strategies for model_id=%s; "
                "the deployment is out of the model_list and its indices are repaired",
                as_dict(entry.get("model_info")).get("id"),
            )

    def upserted(self, deployment: Deployment, previous: Deployment | None) -> None:
        """After an upsert's re-add: settle the adaptive routers the replaced deployment registered, then
        register the ones the upsert left without one. Every other router keeps serving with what it learned."""
        if not _participates_in_adaptive_routing(deployment.litellm_params) and (
            previous is None or not _participates_in_adaptive_routing(previous.litellm_params)
        ):
            return
        registered_before: Final = _registered_strategies(self.adaptive)
        try:
            if previous is not None:
                self._settle_replaced_adaptive_routers(previous)
            for marker in self._adaptive_markers():
                if not _has_registered_strategy(self.adaptive, marker.model_name, _deployment_tags(marker)):
                    self._register_new_adaptive_router(marker)
            for model_name, companion in self._adaptive_companions(frozenset(_slots_of(_registrations(self.adaptive)))):
                self.adaptive[model_name] = [*self.adaptive.get(model_name, []), companion]
        except BaseException:
            if _registered_strategies(self.adaptive) != registered_before:
                self._sync_adaptive_router_hooks()
            raise
        self._sync_adaptive_router_hooks()

    def finalize(self) -> None:
        """``_finalize_adaptive_router_if_configured`` for ``set_model_list``: an adaptive router for
        every adaptive marker, kept while it would be built the same way, the routers registered
        outside the model list, and the adaptive companion of every complexity router configured with
        ``adaptive``. Every router is built before any is replaced, then the live registry is updated in place.
        Every (model name, tags) slot keeps its registration order, edited ones included, so untagged
        requests and the post-call hook stay with the slot that had them."""
        standalone: Final = tuple(
            (model_name, tagged) for model_name, tagged in _registrations(self.adaptive) if self._is_standalone(tagged)
        )
        markers: Final = _first_per_slot(self._adaptive_markers(), frozenset(_slots_of(standalone)))
        from_markers: Final = tuple((marker.model_name, self._adaptive_registration_for(marker)) for marker in markers)
        claimed: Final = frozenset(_slots_of((*standalone, *from_markers)))
        positions: Final = MappingProxyType(
            {slot: index for index, slot in enumerate(_slots_of(_registrations(self.adaptive)))}
        )
        registrations: Final = tuple(
            sorted(
                (*standalone, *from_markers, *self._adaptive_companions(claimed)),
                key=lambda registration: positions.get((registration[0], registration[1].tags), len(positions)),
            )
        )
        rebuilt: Final = MappingProxyType(
            {
                model_name: [tagged for owner, tagged in registrations if owner == model_name]
                for model_name in dict.fromkeys(owner for owner, _ in registrations)
            }
        )
        for model_name in tuple(self.adaptive.keys() - rebuilt.keys()):
            del self.adaptive[model_name]
        self.adaptive.update(rebuilt)
        self._standalone_adaptive = tuple(tagged.strategy for _, tagged in standalone)
        self._sync_adaptive_router_hooks()

    def retire(self) -> None:
        """Release the adaptive routers' post-call hooks and the Emissary usage reporters this router registered."""
        from litellm.router_strategy.adaptive_router.hooks import AdaptiveRouterPostCallHook

        own: Final = frozenset(id(tagged.strategy) for tagged in chain.from_iterable(self.adaptive.values()))
        hooks: Final[list[object]] = [  # mutable-ok: built here
            hook
            for hook in self._host.callbacks.get_custom_loggers_for_type(AdaptiveRouterPostCallHook)
            if isinstance(hook, AdaptiveRouterPostCallHook) and id(hook.adaptive_router) in own
        ]
        if self._affinity is not None:
            hooks.append(self._affinity)
            self._affinity = None
        hooks.extend(self._emissary_reporters)
        self._emissary_reporters = ()
        if hooks:
            self._host.callbacks.drop_callbacks(hooks)

    # -- building --------------------------------------------------------------------------------

    def _register(
        self,
        registry: StrategyRegistry,
        deployment: Deployment,
        strategy: object,
        strategy_label: str,
        *,
        replace_existing: bool = False,
    ) -> None:
        tags: Final = _deployment_tags(deployment)
        existing: Final = registry.get(deployment.model_name, [])
        remaining: Final = [
            entry
            for entry in existing
            if not replace_existing
            or entry.deployment is None
            or entry.deployment.model_info.id != deployment.model_info.id
        ]
        if any(entry.tags == tags for entry in remaining):
            raise ValueError(
                f"{strategy_label} deployment {deployment.model_name} with tags {list(tags)} already exists. "
                "Please use a different model name or set different tags."
            )
        registry[deployment.model_name] = [  # rebind-ok: the live registry, edited in place as the Python router does
            *remaining,
            TaggedPreRoutingStrategy(
                tags=tags,
                strategy=strategy,
                definition_fingerprint=_routing_definition_fingerprint(deployment),
                deployment=deployment,
            ),
        ]

    def _capability_violation(self, capability: GatedAutoRouterCapability, deployment: Deployment) -> str | None:
        resolver: Final = self._capability_limit
        # `self.auto_router_capability_limit() if ... is not None`: a value that cannot be called raises.
        limit: Final = resolver() if resolver is not None else None  # pyright: ignore[reportCallIssue]  # called as given, as Python calls it
        others: Final = count_capability_routers(
            (
                entry
                for entry in self._hosted._core_model_list  # pyright: ignore[reportPrivateUsage]  # the live list
                if isinstance(entry, Mapping)  # pyright: ignore[reportUnnecessaryIsInstance]  # stored entries are mappings
                and as_dict(entry.get("model_info")).get("id") != deployment.model_info.id
            ),
            capability=capability,
        )
        return capability_limit_violation(capability=capability, held=others + 1, limit=limit)  # pyright: ignore[reportArgumentType]  # the resolver's limit

    def _init_auto_router(self, deployment: Deployment, *, replace_existing: bool = False) -> None:
        from litellm.router_strategy.auto_router.auto_router import AutoRouter

        params: Final = deployment.litellm_params
        if params.auto_router_config_path is None and params.auto_router_config is None:
            raise ValueError(
                "auto_router_config_path or auto_router_config is required for auto-router deployments. Please set it in the litellm_params"
            )
        if params.auto_router_default_model is None:
            raise ValueError(
                "auto_router_default_model is required for auto-router deployments. Please set it in the litellm_params"
            )
        if params.auto_router_embedding_model is None:
            raise ValueError(
                "auto_router_embedding_model is required for auto-router deployments. Please set it in the litellm_params"
            )
        max_input_chars: Final = params.auto_router_max_input_chars
        router: Final = AutoRouter(
            model_name=deployment.model_name,
            auto_router_config_path=params.auto_router_config_path,
            auto_router_config=params.auto_router_config,
            default_model=params.auto_router_default_model,
            embedding_model=params.auto_router_embedding_model,
            ctx=self._ctx,  # pyright: ignore[reportArgumentType]  # the core's RoutingContext
            max_input_chars=max_input_chars if max_input_chars is not None else DEFAULT_AUTO_ROUTER_MAX_INPUT_CHARS,
        )
        self._register(self.auto, deployment, router, "Auto-router", replace_existing=replace_existing)

    def _init_complexity_router(self, deployment: Deployment, *, replace_existing: bool = False) -> None:
        from litellm.router_strategy.complexity_router.complexity_router import ComplexityRouter

        config: Final = deployment.litellm_params.complexity_router_config
        for capability in claimed_capabilities(config):
            if (violation := self._capability_violation(capability, deployment)) is not None:
                raise ValueError(violation)
        default_model: Final = resolve_complexity_router_default_model(
            config, deployment.litellm_params.complexity_router_default_model
        )
        if default_model is None:
            raise ValueError(COMPLEXITY_ROUTER_DEFAULT_MODEL_REQUIRED)
        router: Final = ComplexityRouter(
            model_name=deployment.model_name,
            default_model=default_model,
            ctx=self._ctx,  # pyright: ignore[reportArgumentType]  # the core's RoutingContext
            complexity_router_config=config,
        )
        self._register(self.complexity, deployment, router, "Complexity-router", replace_existing=replace_existing)
        if router._uses_deployment_pin:  # pyright: ignore[reportPrivateUsage]  # the Python router reads the same flag
            self._ensure_deployment_affinity_callback()

    def hand_over_affinity(self, adopt: Callable[[object], None]) -> None:
        """Give the affinity check registered while the deployments were built, before the optional
        checks existed, to those checks: they own it from then on, as ``optional_callbacks``."""
        if self._affinity is not None:
            adopt(self._affinity)
            self._affinity = None

    def _ensure_deployment_affinity_callback(self) -> None:
        """``_ensure_deployment_affinity_callback``: the affinity check (every global flag off) a
        complexity router's session pin needs, registered once."""
        from litellm.router_utils.pre_call_checks.deployment_affinity_check import DeploymentAffinityCheck

        if self.ensure_affinity is not None:
            self.ensure_affinity()
            return
        if self._affinity is not None:
            return
        hosted: Final = self._hosted

        def is_priority_group(model: str) -> bool:
            resolved: Final = hosted._core_get_model_from_alias(model=model) or model  # pyright: ignore[reportPrivateUsage]  # the host registry's alias lookup
            group: Final = hosted.get_routing_group(resolved)
            return group is not None and group.routing_strategy == "priority"

        affinity: Final = DeploymentAffinityCheck(
            pins=self._pins,
            ttl_seconds=3600,
            enable_user_key_affinity=False,
            enable_responses_api_affinity=False,
            enable_session_id_affinity=False,
            model_group_affinity_config=None,
            is_priority_group=is_priority_group,
            session_affinity_repin_on_failover=False,
        )
        self._affinity = affinity
        self._host.callbacks.add_litellm_callback(affinity)

    def _init_quality_router(self, deployment: Deployment, *, replace_existing: bool = False) -> None:
        from litellm.router_strategy.quality_router.quality_router import QualityRouter

        config: Final = deployment.litellm_params.quality_router_config
        configured: Final = deployment.litellm_params.quality_router_default_model
        default_model: Final = configured if configured is not None or not config else config.get("default_model")
        if default_model is None:
            raise ValueError(
                "quality_router_default_model is required for quality-router deployments, "
                "or set default_model in quality_router_config. Please configure it in the litellm_params"
            )
        router: Final = QualityRouter(
            model_name=deployment.model_name,
            default_model=default_model,
            ctx=self._ctx,  # pyright: ignore[reportArgumentType]  # the core's RoutingContext
            quality_router_config=config,
        )
        self._register(self.quality, deployment, router, "Quality-router", replace_existing=replace_existing)

    def _init_switchyard_router(self, deployment: Deployment, *, replace_existing: bool = False) -> None:
        from litellm.router_strategy.savings_baseline import resolve_baseline
        from litellm.router_strategy.switchyard_router.config import SwitchyardRouterConfig, build_algorithm
        from litellm.router_strategy.switchyard_router.switchyard_router import SwitchyardRouter
        from litellm.types.decisions import OpenAIDecisionResponse
        from litellm.types.utils import ModelResponse

        config: Final = SwitchyardRouterConfig.model_validate(deployment.litellm_params.switchyard_router_config)
        if deployment.model_name in (config.models.capable, config.models.efficient, config.models.judge):
            raise ValueError("Switchyard cannot route to itself")
        ctx: Final = self._ctx

        async def complete_judge(request: Mapping[str, object]) -> ModelResponse:
            result: Final = await ctx.acompletion(**request)  # pyright: ignore[reportAttributeAccessIssue]  # the core's RoutingContext
            if not isinstance(result, ModelResponse):
                raise TypeError("Switchyard judge must return a non-streaming completion")
            return result

        async def decide(request: Mapping[str, object]) -> OpenAIDecisionResponse:
            result: Final = await ctx.adecisions(**request)  # pyright: ignore[reportAttributeAccessIssue]  # see above
            if not isinstance(result, OpenAIDecisionResponse):
                raise TypeError("Switchyard decision judge must return an OpenAI-shaped decision response")
            return result

        def baseline_version() -> object:
            registry: Final = ctx.registry()  # pyright: ignore[reportAttributeAccessIssue, reportAny]  # see above
            alias_target: Final = registry.resolve(config.models.capable, kind="alias")  # pyright: ignore[reportAny]  # see above
            return registry.version, registry.prices_version, alias_target  # pyright: ignore[reportAny]  # see above

        router: Final = SwitchyardRouter(
            deployment.model_name,
            config,
            build_algorithm(config),
            complete_judge,
            decide,
            lambda capable: resolve_baseline(ctx, (capable,)),  # pyright: ignore[reportArgumentType]  # the core's RoutingContext
            baseline_version,
        )
        self._register(self.switchyard, deployment, router, "Switchyard", replace_existing=replace_existing)

    def _init_emissary_router(self, deployment: Deployment, *, replace_existing: bool = False) -> None:
        from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
        from litellm.router_strategy.emissary_router.breaker import (
            EMISSARY_BREAKER_THRESHOLD,
            ConsecutiveFailureBreaker,
        )
        from litellm.router_strategy.emissary_router.client import EmissaryClient
        from litellm.router_strategy.emissary_router.config import (
            EmissaryConnection,
            EmissaryConnectionError,
            EmissaryRouterConfig,
            resolve_emissary_connection,
        )
        from litellm.router_strategy.emissary_router.emissary_router import EmissaryRouter
        from litellm.router_strategy.emissary_router.template import RouterConfigTemplate
        from litellm.types.llms.custom_http import httpxSpecialProvider

        params: Final = deployment.litellm_params
        config: Final = EmissaryRouterConfig.model_validate(params.emissary_router_config)
        if deployment.model_name in config.label_by_group:
            raise ValueError("Emissary cannot route to itself")
        match resolve_emissary_connection(params.api_key, params.api_base):
            case EmissaryConnectionError():
                raise ValueError("Emissary router needs an api_key, or EMISSARY_API_KEY when it sets no api_base")
            case EmissaryConnection() as connection:
                http: Final = get_async_httpx_client(httpxSpecialProvider.PassThroughEndpoint)
                client: Final = EmissaryClient(connection, http, config.timeout_ms / 1000)
        template: Final = RouterConfigTemplate(deployment.model_name, config, self._ctx.registry)  # pyright: ignore[reportAttributeAccessIssue]  # the core's RoutingContext
        breaker: Final = (
            ConsecutiveFailureBreaker(EMISSARY_BREAKER_THRESHOLD, config.circuit_breaker_cooldown_seconds)
            if config.circuit_breaker_enabled
            else None
        )
        router: Final = EmissaryRouter(deployment.model_name, config, client, template, breaker)
        self._register(self.emissary, deployment, router, "Emissary", replace_existing=replace_existing)
        self._sync_emissary_reporters()

    def _init_adaptive_router(self, deployment: Deployment) -> None:
        """``init_adaptive_router_deployment``: a router no model list entry describes, so
        ``set_model_list`` keeps it."""
        from litellm.router_strategy.adaptive_router.hooks import AdaptiveRouterPostCallHook

        router: Final = self._new_adaptive_router(deployment)
        self._register(self.adaptive, deployment, router, "Adaptive-router")
        self._standalone_adaptive = (*self._standalone_adaptive, router)
        self._host.callbacks.add_litellm_callback(AdaptiveRouterPostCallHook(adaptive_router=router))
        _log_new_adaptive_router(router)

    def _register_new_adaptive_router(self, marker: Deployment) -> None:
        router: Final = self._new_adaptive_router(marker)
        self._register(self.adaptive, marker, router, "Adaptive-router")
        _log_new_adaptive_router(router)

    def _settle_replaced_adaptive_routers(self, previous: Deployment) -> None:
        markers: Final = MappingProxyType(
            {(marker.model_name, _deployment_tags(marker)): marker for marker in reversed(self._adaptive_markers())}
        )
        replaced: Final = tuple(
            (model_name, tagged)
            for model_name, tagged in _registrations(self.adaptive)
            if tagged.deployment == previous
        )
        for model_name, tagged in replaced:
            self._settle_replaced_adaptive_router(model_name, tagged, markers.get((model_name, tagged.tags)))

    def _settle_replaced_adaptive_router(
        self, model_name: str, replaced: TaggedPreRoutingStrategy[Any], marker: Deployment | None
    ) -> None:
        """Keep the replaced router in its place while the marker now in its slot would build it the same
        way, else build a new one there, and drop it once no adaptive marker holds its slot."""
        if marker is None:
            _ = _unregister(self.adaptive, model_name, replaced.tags, replaced.deployment)
            return
        try:
            successor: Final = self._adaptive_registration_for(marker)
        except Exception:
            _ = _unregister(self.adaptive, model_name, replaced.tags, replaced.deployment)
            raise
        self.adaptive[model_name] = [successor if entry is replaced else entry for entry in self.adaptive[model_name]]

    def _is_standalone(self, tagged: TaggedPreRoutingStrategy[Any]) -> bool:
        return any(tagged.strategy is router for router in self._standalone_adaptive)

    def _adaptive_markers(self) -> tuple[Deployment, ...]:
        return tuple(
            Deployment(**entry)  # pyright: ignore[reportArgumentType]  # a stored entry, read as _core_get_deployment reads it
            for entry in self._hosted._core_model_list or []  # pyright: ignore[reportPrivateUsage]  # the host registry's live list
            if _is_adaptive_marker(entry)
        )

    def _adaptive_companions(
        self, claimed: frozenset[tuple[str, tuple[str, ...]]]
    ) -> Iterator[tuple[str, TaggedPreRoutingStrategy[Any]]]:
        for model_name, tagged in _registrations(self.complexity):
            if not tagged.strategy.config.adaptive or (model_name, tagged.tags) in claimed:
                continue
            if (adaptive_router := tagged.strategy._ensure_adaptive_router()) is not None:
                yield (
                    model_name,
                    TaggedPreRoutingStrategy(
                        tags=tagged.tags,
                        strategy=adaptive_router,
                        definition_fingerprint=tagged.definition_fingerprint,
                        deployment=tagged.deployment,
                    ),
                )

    def _adaptive_registration_for(self, marker: Deployment) -> TaggedPreRoutingStrategy[Any]:
        return TaggedPreRoutingStrategy(
            tags=_deployment_tags(marker),
            strategy=self._adaptive_router_for(marker),
            definition_fingerprint=_routing_definition_fingerprint(marker),
            deployment=marker,
        )

    def _adaptive_router_for(self, marker: Deployment) -> "AdaptiveRouter":
        """The router serving ``marker`` while its config is unchanged and each candidate's tier and price
        still match one of that candidate's deployments, so it keeps what it learned, else a new one. An
        unchanged marker whose candidate models no longer build keeps its router, so a failed
        ``set_model_list`` can always put the old list back."""
        from litellm.router_strategy.adaptive_router.adaptive_router import AdaptiveRouter

        tags: Final = _deployment_tags(marker)
        serving: Final = next(
            (
                tagged
                for tagged in self.adaptive.get(marker.model_name, [])
                if tagged.tags == tags and isinstance(tagged.strategy, AdaptiveRouter)
            ),
            None,
        )
        try:
            rebuilt: Final = self._new_adaptive_router(marker)
        except (TypeError, ValueError) as error:
            if serving is None or serving.definition_fingerprint != _routing_definition_fingerprint(marker):
                raise
            verbose_router_logger.warning(
                "AdaptiveRouter[%s] keeps its current model preferences and costs, since its models no longer build: %s",
                marker.model_name,
                error,
            )
            return serving.strategy
        if serving is not None and self._priced_from_listed_deployments(serving.strategy, rebuilt):
            return serving.strategy
        _log_new_adaptive_router(rebuilt)
        return rebuilt

    def _priced_from_listed_deployments(self, serving: "AdaptiveRouter", rebuilt: "AdaptiveRouter") -> bool:
        return serving.config == rebuilt.config and all(
            self._lists_candidate_terms(name, (serving.model_to_prefs.get(name), serving.model_to_cost.get(name)))
            for name in rebuilt.config.available_models
        )

    def _lists_candidate_terms(self, model_name: str, terms: AdaptiveCandidateTerms) -> bool:
        deployments: Final = self._hosted._core_deployments_named(model_name) or ()  # pyright: ignore[reportPrivateUsage]  # the host registry's name index
        if not deployments:
            return terms == (None, None)
        return any(_readable_candidate_terms(entry) == terms for entry in deployments)

    def _new_adaptive_router(self, deployment: Deployment) -> "AdaptiveRouter":
        from litellm.router_strategy.adaptive_router.adaptive_router import AdaptiveRouter
        from litellm.types.router import AdaptiveRouterConfig

        raw_config: Final = deployment.litellm_params.adaptive_router_config
        if raw_config is None:
            raise ValueError("adaptive_router_config is required for adaptive-router deployments.")
        config: Final = AdaptiveRouterConfig(**raw_config)
        terms: Final = MappingProxyType(
            {
                name: _adaptive_candidate_terms(deployments[0])
                for name in config.available_models
                if (deployments := self._hosted._core_deployments_named(name))  # pyright: ignore[reportPrivateUsage]  # the host registry's name index
            }
        )
        return AdaptiveRouter(
            router_name=deployment.model_name,
            config=config,
            model_to_prefs={name: prefs for name, (prefs, _) in terms.items() if prefs is not None},
            model_to_cost={name: cost for name, (_, cost) in terms.items() if cost is not None},
        )

    def _sync_adaptive_router_hooks(self) -> None:
        """One post-call hook per registered adaptive router, plus the header hook while any exists."""
        from litellm.router_strategy.adaptive_router.hooks import (
            AdaptiveRouterPostCallHook,
            AdaptiveRouterResponseHeaderHook,
        )

        callbacks: Final = self._host.callbacks
        for callback in callbacks.get_custom_loggers_for_type(AdaptiveRouterPostCallHook):
            callbacks.remove_callback_from_all_lists(callback)
        for tagged in chain.from_iterable(self.adaptive.values()):
            callbacks.add_litellm_callback(AdaptiveRouterPostCallHook(adaptive_router=tagged.strategy))
        if self.adaptive:
            callbacks.add_litellm_callback(AdaptiveRouterResponseHeaderHook())

    def _sync_emissary_reporters(self) -> None:
        """One usage reporter per registered Emissary router, in place of the ones this router registered before."""
        from litellm.router_strategy.emissary_router.usage_reporter import EmissaryUsageReporter

        callbacks: Final = self._host.callbacks
        for reporter in self._emissary_reporters:
            callbacks.remove_callback_from_all_lists(reporter)
        registry: Final = self._ctx.registry  # pyright: ignore[reportAttributeAccessIssue]  # the core's RoutingContext

        def group_of_deployment(model_id: str) -> str | None:
            deployment: Final = registry().deployment(model_id)
            return deployment.model_name if deployment is not None else None

        self._emissary_reporters = tuple(
            EmissaryUsageReporter(tagged.strategy, group_of_deployment)
            for tagged in chain.from_iterable(self.emissary.values())
        )
        for reporter in self._emissary_reporters:
            callbacks.add_litellm_callback(reporter)


# -- the request side --------------------------------------------------------------------------


def _stamp_or_clear_metadata_key(
    request_kwargs: dict[str, object],  # mutable-ok: the request kwargs, stamped in place
    key: str,
    value: object | None,
) -> None:
    """Write a proxy-internal metadata key for this routing attempt, or clear it from both buckets."""
    if value is None:
        for bucket in (request_kwargs.get("metadata"), request_kwargs.get("litellm_metadata")):
            if isinstance(bucket, dict):
                bucket.pop(key, None)
        return
    if key == CONSUMED_REQUEST_TAGS_METADATA_KEY:
        selected_metadata: Final = request_kwargs.get(get_tag_metadata_variable_name_from_kwargs(request_kwargs))
        if isinstance(selected_metadata, dict):
            selected_metadata[key] = value
            return
    _, metadata_bucket = get_or_create_metadata_bucket(request_kwargs)
    metadata_bucket[key] = value


def _redact_prompt_text_if_needed(
    request_kwargs: Mapping[str, object], routing_decision: StandardLoggingRoutingDecision
) -> StandardLoggingRoutingDecision:
    from litellm.litellm_core_utils.redact_messages import is_redacted_no_log_call, should_redact_message_logging

    if not is_redacted_no_log_call(request_kwargs) and not should_redact_message_logging(
        {
            "litellm_params": request_kwargs,
            "standard_callback_dynamic_params": request_kwargs.get("standard_callback_dynamic_params"),
        }
    ):
        return routing_decision
    kept: Final = without(routing_decision, *PROMPT_QUOTING_ROUTING_DECISION_FIELDS)
    return cast(StandardLoggingRoutingDecision, kept)  # cast-ok: dropping optional keys preserves the type


def _record_routing_decision(
    request_kwargs: dict[str, object],  # mutable-ok: the request kwargs
    routing_decision: StandardLoggingRoutingDecision | None,
) -> None:
    """Make the request's metadata describe this routing attempt, and only this one."""
    from litellm.router_strategy.auto_router.baseline_request import capture_baseline_parameters
    from litellm.types.router import BaselineRouteStamp

    phase_attributes(routing_decision_attributes(routing_decision))
    baseline_model: Final = routing_decision.get("savings_baseline_model") if routing_decision else None
    baseline_id: Final = routing_decision.get("savings_baseline_deployment_id") if routing_decision else None
    router_name: Final = routing_decision.get("router_model_name") if routing_decision else None
    caller_parameters: Final = capture_baseline_parameters(request_kwargs) if router_name and baseline_model else None
    _stamp_or_clear_metadata_key(
        request_kwargs,
        "_autorouter_baseline_route",
        BaselineRouteStamp(router_name, baseline_model, baseline_id, caller_parameters)
        if router_name and baseline_model and baseline_id
        else None,
    )
    _stamp_or_clear_metadata_key(
        request_kwargs,
        "routing_decision",
        None if routing_decision is None else _redact_prompt_text_if_needed(request_kwargs, routing_decision),
    )


def as_output_cap(value: object) -> int | None:
    """A client-sent output cap coerced to an int: ints, floats and numeric strings, never bools
    or negatives."""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    try:
        cap: Final = int(float(value))
    except (ValueError, OverflowError):
        return None
    return cap if cap >= 0 else None


def stamped_client_ceiling(request_kwargs: Mapping[str, object]) -> Mapping[str, int] | None:
    """None means unstamped; an empty mapping means the original caller supplied no limit."""
    stamped: Final = next(
        (
            bucket.get(CLIENT_OUTPUT_CEILING_METADATA_KEY)
            for bucket in (request_kwargs.get("metadata"), request_kwargs.get("litellm_metadata"))
            if isinstance(bucket, dict) and CLIENT_OUTPUT_CEILING_METADATA_KEY in bucket
        ),
        None,
    )
    if not isinstance(stamped, dict):
        return None
    return MappingProxyType(
        {
            str(carrier): cap
            for carrier, value in stamped.items()
            if carrier in OUTPUT_TOKEN_CEILING_PARAMS and (cap := as_output_cap(value)) is not None
        }
    )


def _restore_client_output_ceiling(
    request_kwargs: MutableMapping[str, object],  # mutable-ok: the request kwargs, restored in place
) -> None:
    callers_ceiling: Final = stamped_client_ceiling(request_kwargs)
    if callers_ceiling is None:
        return
    for carrier in OUTPUT_TOKEN_CEILING_PARAMS:
        request_kwargs.pop(carrier, None)
    request_kwargs.update(callers_ceiling)


def _stamp_client_output_ceiling(request_kwargs: dict[str, object]) -> None:  # mutable-ok: the request kwargs
    _, metadata_bucket = get_or_create_metadata_bucket(request_kwargs)
    metadata_bucket.setdefault(
        CLIENT_OUTPUT_CEILING_METADATA_KEY,
        {carrier: request_kwargs[carrier] for carrier in OUTPUT_TOKEN_CEILING_PARAMS if carrier in request_kwargs},
    )


def _pop_effort_from_nested_carrier(request_kwargs: dict[str, object], carrier: str) -> None:  # mutable-ok: same
    nested: Final = request_kwargs.get(carrier)
    if not isinstance(nested, Mapping):
        return
    sanitized: Final = without(nested, "effort")
    if sanitized:
        request_kwargs[carrier] = sanitized  # rebind-ok: copy-on-write of the request's nested carrier
    else:
        request_kwargs.pop(carrier, None)


def _tier_ceiling_under_the_surface_name(
    tier_litellm_params: Mapping[str, object], responses_call: bool
) -> Mapping[str, object]:
    surface_key: Final = "max_output_tokens" if responses_call else "max_tokens"
    carried: Final = tuple(
        key
        for key in (surface_key, "max_tokens", "max_completion_tokens", "max_output_tokens")
        if key in tier_litellm_params
    )
    if not carried:
        return tier_litellm_params
    return MappingProxyType(
        {
            **without(tier_litellm_params, *OUTPUT_TOKEN_CEILING_PARAMS),
            surface_key: tier_litellm_params[carried[0]],
        }
    )


def _drop_client_carriers_a_tier_pin_supersedes(
    request_kwargs: dict[str, object],  # mutable-ok: the request kwargs
    tier_litellm_params: Mapping[str, object],
) -> None:
    if not OUTPUT_TOKEN_CEILING_PARAMS.isdisjoint(tier_litellm_params):
        _stamp_client_output_ceiling(request_kwargs)
        for carrier in OUTPUT_TOKEN_CEILING_PARAMS:
            request_kwargs.pop(carrier, None)
    if "reasoning_effort" not in tier_litellm_params:
        return
    request_kwargs.pop("thinking", None)
    _pop_effort_from_nested_carrier(request_kwargs, "output_config")
    _pop_effort_from_nested_carrier(request_kwargs, "reasoning")


def _request_header(request_kwargs: Mapping[str, object], header_name: str) -> str | None:
    proxy_server_request: Final = request_kwargs.get("proxy_server_request")
    if not isinstance(proxy_server_request, Mapping):
        return None
    headers: Final = proxy_server_request.get("headers")
    if not isinstance(headers, Mapping):
        return None
    return next(
        (
            value
            for key, value in headers.items()
            if isinstance(key, str) and key.lower() == header_name and isinstance(value, str)
        ),
        None,
    )


def _session_router_cache_key(request_kwargs: Mapping[str, object]) -> str | None:
    session_id: Final = _request_header(request_kwargs, "x-claude-code-session-id")
    if session_id is None or _CLAUDE_CODE_SESSION_ID_RE.fullmatch(session_id) is None:
        return None
    metadata_name: Final = "litellm_metadata" if "litellm_metadata" in request_kwargs else "metadata"
    metadata: Final = request_kwargs.get(metadata_name)
    if not isinstance(metadata, Mapping):
        return None
    caller_scope: Final = metadata.get("user_api_key_hash")
    if not isinstance(caller_scope, str) or not caller_scope:
        return None
    return f"claude_code_session_router:v1:{caller_scope}:{session_id}"


class PreRouter:
    """Answers the Rust core's ``pre_route`` steps (``_core_async_pre_routing_hook``)."""

    def __init__(
        self,
        strategies: PreRoutingStrategies,
        hosted: "HostRegistry",
        host: "PythonHost",
        ctx: object,
        routing_cache: DualCache,
    ) -> None:
        self._strategies: Final = strategies
        self._hosted: Final = hosted
        self._host: Final = host
        self._ctx: Final = ctx
        self._session_cache: Final = DualCache(redis_cache=routing_cache.redis_cache, in_memory_cache=InMemoryCache())

    def attach_redis_cache(self, redis_cache: "RedisCache") -> None:
        """``update_redis_cache``: the Claude Code session bindings are shared through it from now on."""
        self._session_cache.attach_redis_cache(redis_cache)

    # -- the step --------------------------------------------------------------------------------

    async def pre_route(
        self,
        model: str,
        request_kwargs: dict[str, object],  # mutable-ok: the request kwargs the hook stamps
        *,
        messages: object,
        input: object,
        fallback_depth: int,
        router_strategy: str | None,
        enable_tag_filtering: bool,
        match_any: bool,
        public_router: object,
        run_plugins: Callable[[str], Awaitable[None]] | None = None,
        pass_through: bool = False,
        call_type: str | None = None,
    ) -> str | None:
        """The start of ``_async_get_available_deployment``: run the hook, record its pick and pin the
        tier's litellm_params. The model group to resolve, or ``None`` to resolve ``model`` itself.
        ``pass_through`` is ``_async_get_available_deployment_for_pass_through``, which runs the hook
        whatever the router's strategy."""
        if not pass_through and not picks_async(router_strategy):
            return None
        responses_call: Final = input is not None and messages is None
        response: Final = await self._hook(
            model,
            request_kwargs,
            messages=messages,
            input=input,
            fallback_depth=fallback_depth,
            enable_tag_filtering=enable_tag_filtering,
            match_any=match_any,
            public_router=public_router,
            run_plugins=run_plugins,
            call_type=call_type,
        )
        routed: Final = response.model if response is not None else model
        if response is not None:
            record_pre_routing_selection(request_kwargs, routed)
        self._pin_tier_params(
            routed, response.litellm_params if response is not None else None, request_kwargs, responses_call
        )
        return routed if response is not None else None

    # -- the hook --------------------------------------------------------------------------------

    async def _hook(
        self,
        model: str,
        request_kwargs: dict[str, object],  # mutable-ok: see pre_route
        *,
        messages: object,
        input: object,
        fallback_depth: int,
        enable_tag_filtering: bool,
        match_any: bool,
        public_router: object,
        run_plugins: Callable[[str], Awaitable[None]] | None,
        call_type: str | None,
    ) -> "PreRoutingHookResponse | None":
        _restore_client_output_ceiling(request_kwargs)
        _record_routing_decision(request_kwargs, None)
        requested: Final = self._hosted._core_get_model_from_alias(model=model) or model  # pyright: ignore[reportPrivateUsage]  # the host registry's alias lookup
        registered: Final = await self._resolve_session_router(
            model, requested, request_kwargs, fallback_depth, enable_tag_filtering, match_any
        )
        # The routing plugins run on the session-resolved name, before a strategy is selected, so a
        # strategy reads their signals; router-core narrows the pick to what they left.
        if run_plugins is not None:
            await run_plugins(registered)
        selected: Final = self._select_strategy(registered, request_kwargs, enable_tag_filtering, match_any)
        if selected is None:
            await arm_compaction(request_kwargs, None)
            _stamp_or_clear_metadata_key(request_kwargs, SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY, None)
            _stamp_or_clear_metadata_key(request_kwargs, SESSION_DEPLOYMENT_AFFINITY_CONVERSATION_METADATA_KEY, None)
            _stamp_or_clear_metadata_key(request_kwargs, CONSUMED_REQUEST_TAGS_METADATA_KEY, None)
            return None
        from litellm.router_strategy.complexity_router.complexity_router import ComplexityRouter

        marker: Final = self._selected_marker(registered, selected.tags, request_kwargs)
        definition: Final = selected.deployment
        config_id: Final = definition.model_info.id if definition else None
        updated_at: Final = definition.model_info.updated_at if definition else None
        router_kind: Final = classify_strategy_router_model(definition.litellm_params.model) if definition else None
        provenance: Final[StandardLoggingRoutingDecision] = {
            "router_model_name": definition.model_name if definition else registered,
            **({"router_type": router_kind} if router_kind is not None else {}),
            **({"router_config_id": config_id} if config_id is not None else {}),
            **({"router_config_updated_at": updated_at.isoformat()} if updated_at is not None else {}),
            **(
                {"router_config_fingerprint": selected.definition_fingerprint}
                if selected.definition_fingerprint is not None
                else {}
            ),
        }  # pyright: ignore[reportAssignmentType]  # the optional keys, as the Python router builds them
        phase_attributes(routing_decision_attributes(provenance))
        reject_recursive_compactor(registered)
        strategy: Final = selected.strategy
        complexity: Final = strategy if isinstance(strategy, ComplexityRouter) else None
        await arm_compaction(
            request_kwargs,
            complexity.config.context_compaction if complexity is not None else None,
            _tier_members(complexity.config.tiers) if complexity is not None else (),  # pyright: ignore[reportArgumentType]  # the tiers' model names
            parent_model=model,
            ctx=self._ctx,  # pyright: ignore[reportArgumentType]  # the core's RoutingContext
            allow_escalation=complexity is not None and complexity.config.enable_context_window_escalation,
            messages=messages,  # pyright: ignore[reportArgumentType]  # the request's messages, as given
        )
        await router_host().authorize_strategy_inference(
            deployment=marker,
            request_kwargs=request_kwargs,
            llm_router=public_router,  # pyright: ignore[reportArgumentType]  # the litellm.Router this core serves
        )
        compression_policy: Final = router_host().compression_policy(
            llm_router=public_router,  # pyright: ignore[reportArgumentType]  # same
            model_alias=registered,
            request_kwargs=request_kwargs,
            request_tags=get_routing_tags_from_request_kwargs(request_kwargs),
        )
        independent_compression: Final = compression_policy is not None and not (
            compression_policy.is_same
            and compression_policy.model is not None
            and router_host().model_hop_compression_armed()
        )
        routing_messages: Final = (
            await router_host().messages_for_routing(
                policy=compression_policy,
                messages=messages,  # pyright: ignore[reportArgumentType]  # same
                request_kwargs=request_kwargs,
            )
            if independent_compression
            else None
        )
        routed: Final = await strategy.async_pre_routing_hook(
            model=registered,
            request_kwargs=request_kwargs,
            messages=routing_messages if routing_messages is not None else messages,  # pyright: ignore[reportArgumentType]  # the request's messages, as given
            input=input,  # pyright: ignore[reportArgumentType]  # the request's input, as given
            specific_deployment=False,
            call_type=call_type,
        )
        hooked: Final[PreRoutingHookResponse | None] = routed
        traced: Final = (
            hooked.model_copy(update={"routing_decision": {**provenance, **hooked.routing_decision}})
            if hooked is not None and hooked.routing_decision is not None
            else hooked
        )
        response: Final = (
            traced.model_copy(update={"messages": messages})
            if traced is not None and routing_messages is not None and traced.messages == routing_messages
            else traced
        )
        _record_routing_decision(request_kwargs, response.routing_decision if response else None)
        _stamp_or_clear_metadata_key(
            request_kwargs,
            SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY,
            response.session_affinity_ttl_seconds if response else None,
        )
        _stamp_or_clear_metadata_key(
            request_kwargs,
            SESSION_DEPLOYMENT_AFFINITY_CONVERSATION_METADATA_KEY,
            response.session_affinity_conversation_id if response else None,
        )
        request_tags: Final = get_routing_tags_from_request_kwargs(request_kwargs)
        consumed: Final = (
            ConsumedRequestTagsStamp(model_group=response.model, tags=selected.tags)
            if response is not None
            and selected.tags
            and request_tags
            and is_valid_deployment_tag(selected.tags, request_tags, match_any)  # pyright: ignore[reportArgumentType]  # the tags as the Python router passes them
            else None
        )
        _stamp_or_clear_metadata_key(request_kwargs, CONSUMED_REQUEST_TAGS_METADATA_KEY, consumed)
        marker_params: Final = (
            self._forwardable_marker_params(registered, selected.tags, request_kwargs) if response is not None else ()
        )
        tier_param_keys: Final = tuple(response.litellm_params or ()) if response is not None else ()
        overridden: Final = frozenset(tier_param_keys) | (
            OUTPUT_TOKEN_CEILING_PARAMS if not OUTPUT_TOKEN_CEILING_PARAMS.isdisjoint(tier_param_keys) else frozenset()
        )
        newly_forwarded: Final = tuple(
            (key, value) for key, value in marker_params if key not in request_kwargs and key not in overridden
        )
        if response is not None:
            _stamp_client_output_ceiling(request_kwargs)
        request_kwargs.pop(_ALIAS_MARKER_FORWARDED_PARAMS_KWARG, None)
        request_kwargs.update(newly_forwarded)
        if newly_forwarded:
            request_kwargs.update({_ALIAS_MARKER_FORWARDED_PARAMS_KWARG: tuple(key for key, _ in newly_forwarded)})
        return response

    # -- strategy selection ----------------------------------------------------------------------

    def _deployments_for_request(
        self, model: str, request_kwargs: Mapping[str, object]
    ) -> Sequence[Mapping[str, object]]:
        return self._hosted._core_deployments_for_request(model, request_kwargs)  # pyright: ignore[reportPrivateUsage]  # the host registry's lookup

    def _select_strategy(
        self, model: str, request_kwargs: Mapping[str, object], enable_tag_filtering: bool, match_any: bool
    ) -> "TaggedPreRoutingStrategy[Any] | None":
        """``_select_pre_routing_strategy``."""
        registries: Final = self._strategies.all()
        if not any(registries):
            return None
        deployments: Final = self._deployments_for_request(model, request_kwargs)
        registered_names: Final = tuple(dict.fromkeys(str(d.get("model_name")) for d in deployments)) or (model,)
        candidates: Final = (
            tuple(  # comprehension-ok: registry by registry, name by name, as the Python router searches
                tagged for registry in registries for name in registered_names for tagged in registry.get(name, [])
            )
        )
        if not candidates:
            return None
        request_tags: Final = get_routing_tags_from_request_kwargs(request_kwargs)
        if request_tags:
            for tagged in candidates:
                if tagged.tags and is_valid_deployment_tag(list(tagged.tags), request_tags, match_any):
                    return tagged
        for tagged in candidates:
            if "default" in tagged.tags:
                return tagged
        request_scoped: Final = request_kwargs.get("enable_tag_filtering") is True
        if (
            (enable_tag_filtering or request_scoped)
            and all(tagged.tags for tagged in candidates)
            and any(not is_strategy_marker(d) for d in deployments)
        ):
            return None
        return candidates[0]

    def _selected_marker(
        self, model: str, strategy_tags: tuple[str, ...], request_kwargs: Mapping[str, object]
    ) -> Mapping[str, object] | None:
        markers: Final = tuple(
            deployment
            for deployment in self._deployments_for_request(model, request_kwargs)
            if str(as_dict(deployment.get("litellm_params")).get("model", "")).startswith(AUTO_ROUTER_MODEL_PREFIX)
            and "model" in as_dict(deployment.get("litellm_params"))
        )
        tag_matched: Final = tuple(
            deployment
            for deployment in markers
            if tuple(_tags_of(as_dict(deployment.get("litellm_params")))) == strategy_tags
        )
        return tag_matched[0] if tag_matched else (markers[0] if markers else None)

    def _forwardable_marker_params(
        self, model: str, strategy_tags: tuple[str, ...], request_kwargs: Mapping[str, object]
    ) -> tuple[tuple[str, object], ...]:
        marker: Final = self._selected_marker(model, strategy_tags, request_kwargs)
        if marker is None:
            return ()
        return tuple(
            (key, value)
            for key, value in as_dict(marker.get("litellm_params")).items()
            if key not in _ALIAS_PARAMS_NEVER_FORWARDED
            and key not in CustomPricingLiteLLMParams.model_fields
            and value is not None
        )

    # -- the Claude Code session binding ---------------------------------------------------------

    @with_service_target(CLAUDE_CODE_SESSION_ROUTER_BINDING_TARGET)
    async def _delete_binding(self, cache_key: str) -> None:
        try:
            await self._session_cache.async_delete_cache(key=cache_key)
        except Exception as e:  # noqa: BLE001  # cache cleanup must not fail an otherwise routable request
            verbose_router_logger.warning(
                "Failed to delete Claude Code session router binding; the binding may remain until its TTL expires: %s",
                e,
            )

    @with_service_target(CLAUDE_CODE_SESSION_ROUTER_BINDING_TARGET)
    async def _get_binding(self, cache_key: str) -> object:
        try:
            if self._session_cache.redis_cache is None:
                return await self._session_cache.async_get_cache(key=cache_key)
            return await self._session_cache.redis_cache.async_get_cache(key=cache_key)
        except Exception as e:  # noqa: BLE001  # an optional binding must not make routing depend on Redis
            log_redis_failure(
                verbose_router_logger,
                logging.WARNING,
                "Failed to read Claude Code session router binding; using the requested model",
                e,
            )
            return None

    @with_service_target(CLAUDE_CODE_SESSION_ROUTER_BINDING_TARGET)
    async def _resolve_session_router(
        self,
        model: str,
        registered: str,
        request_kwargs: dict[str, object],  # mutable-ok: see pre_route
        fallback_depth: int,
        enable_tag_filtering: bool,
        match_any: bool,
    ) -> str:
        """``_resolve_claude_code_session_router``."""
        if is_native_compaction_call() or not self._strategies.any_registered():
            return registered
        cache_key: Final = _session_router_cache_key(request_kwargs)
        if cache_key is None:
            return registered
        depth: Final = fallback_depth or request_kwargs.get("fallback_depth")
        if depth not in (None, 0):
            return registered
        agent_id: Final = _request_header(request_kwargs, "x-claude-code-agent-id")
        if agent_id is not None:
            bound_model: Final = await self._get_binding(cache_key)
            if not isinstance(bound_model, str):
                return registered
            bound_registered: Final = self._hosted._core_get_model_from_alias(model=bound_model) or bound_model  # pyright: ignore[reportPrivateUsage]  # see _hook
            if self._select_strategy(bound_registered, request_kwargs, enable_tag_filtering, match_any) is None:
                await self._delete_binding(cache_key)
                return registered
            await self._session_cache.async_set_cache(
                key=cache_key, value=bound_model, ttl=_CLAUDE_CODE_SESSION_ROUTER_TTL_SECONDS
            )
            _stamp_or_clear_metadata_key(request_kwargs, "model_group", bound_model)
            return bound_registered
        if self._select_strategy(registered, request_kwargs, enable_tag_filtering, match_any) is None:
            return registered
        await self._session_cache.async_set_cache(
            key=cache_key, value=model, ttl=_CLAUDE_CODE_SESSION_ROUTER_TTL_SECONDS
        )
        return registered

    # -- tier litellm_params ---------------------------------------------------------------------

    def _tier_params_the_target_accepts(
        self, model: str, tier_params: Mapping[str, object], request_kwargs: Mapping[str, object]
    ) -> Mapping[str, object]:
        from litellm.router_rust.invoke.shaping import deployment_accepts_param

        deployments: Final = self._hosted._core_get_model_list(model_name=model) or ()  # pyright: ignore[reportPrivateUsage]  # the host registry's lookup
        if not deployments:
            return tier_params
        allowlisted: Final = _allowlist(tier_params) | _allowlist(request_kwargs)
        candidates: Final = provider_rejectable_params(tier_params) - TIER_PARAMS_NEVER_DROPPED - allowlisted
        unsupported: Final = frozenset(
            param
            for param in candidates
            if not any(
                deployment_accepts_param(deployment, model, param, tier_params.get(param), self._host)
                for deployment in deployments
            )
        )
        if not unsupported:
            return tier_params
        verbose_router_logger.warning(
            "litellm.router.py: dropping tier params %s for model=%s, no deployment behind it declares them",
            ", ".join(sorted(unsupported)),
            model,
        )
        return MappingProxyType(without(tier_params, *unsupported))

    def _pin_tier_params(
        self,
        model: str,
        tier_litellm_params: Mapping[str, object] | None,
        request_kwargs: dict[str, object],  # mutable-ok: see pre_route
        responses_call: bool,
    ) -> None:
        """``_pin_tier_params_onto_request``."""
        if not tier_litellm_params:
            return
        reject_api_key_secret_reference(tier_litellm_params)
        accepted: Final = self._tier_params_the_target_accepts(model, tier_litellm_params, request_kwargs)
        surface: Final = _tier_ceiling_under_the_surface_name(accepted, responses_call=responses_call)
        _drop_client_carriers_a_tier_pin_supersedes(request_kwargs, surface)
        request_kwargs.update(surface)
        if surface.get("reasoning_effort") == "none":
            request_kwargs.update({_EFFORT_NONE_TIER_PIN_KWARG: True})


def as_dict(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        return {}
    return cast(Mapping[str, object], value)  # cast-ok: a str-keyed config or request dict


def _adaptive_cost(params: Mapping[str, object], info: Mapping[str, object]) -> object:
    """A model's input price for the adaptive router: litellm_params win over model_info."""
    cost: Final = params.get("input_cost_per_token")
    return cost if cost is not None else info.get("input_cost_per_token")


def _tier_members(tiers: Mapping[str, object]) -> tuple[object, ...]:
    """Every model the tier pools name, once, in order."""
    pools: Final = (
        (pool,) if isinstance(pool, str) or not isinstance(pool, Iterable) else pool for pool in tiers.values()
    )
    return tuple(dict.fromkeys(chain.from_iterable(pools)))


def _tags_of(params: Mapping[str, object]) -> Sequence[object]:
    tags: Final = params.get("tags")
    return tags if isinstance(tags, list | tuple) else ()


def _allowlist(params: Mapping[str, object]) -> frozenset[str]:
    return frozenset(allowed_openai_param_names(params.get("allowed_openai_params")))


__all__ = ["PreRouter", "PreRoutingStrategies", "as_output_cap", "is_strategy_marker", "stamped_client_ceiling"]
