"""Naming contract for strategy-router (auto-router) pseudo-models.

A deployment whose ``litellm_params.model`` starts with ``auto_router/`` does not
name a provider model; the string is the discriminator that selects which
pre-routing strategy owns the deployment. This module is the single source of
truth for classifying that string (``Router._is_*_router_deployment`` delegates
here) and for checking that a client-supplied write leaves the deployment
coherent, so management endpoints can reject corruption with a 400 instead of
the router silently dropping the deployment at load time under
``ignore_invalid_deployments``.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, overload

from pydantic import TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import attribute_or_none, iter_items
from litellm.router_strategy.complexity_router.config import (
    COMPLEXITY_ROUTER_CONFIG_KEYS,
    DEFAULT_JEV_INSTRUCTIONS,
    LLM_CLASSIFIER_TYPES,
    ComplexityRouterConfig,
    ComplexityTier,
    configured_local_heuristic,
    normalize_classifier_config_aliases,
)
from litellm.router_strategy.emissary_router.config import EmissaryRouterConfig
from litellm.router_strategy.switchyard_router.config import SwitchyardRouterConfig

AUTO_ROUTER_MODEL_PREFIX: Final = "auto_router/"

StrategyRouterKind: TypeAlias = Literal["semantic", "complexity", "adaptive", "quality", "switchyard", "emissary"]

StrategyRouterDependencyRole: TypeAlias = Literal[
    "tier", "default", "classifier", "embedding", "evaluation", "compactor"
]


@dataclass(frozen=True, slots=True)
class StrategyRouterDependency:
    """A model name a strategy router must be able to reach to do its job."""

    model_name: str
    role: StrategyRouterDependencyRole


@dataclass(frozen=True, slots=True)
class StrategyRouterDependencyFailure:
    reason: Literal["file_backed_config", "invalid_config"]


STRATEGY_ROUTER_PARAM_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "switchyard_router_config",
        "emissary_router_config",
        "auto_router_config",
        "auto_router_config_path",
        "auto_router_default_model",
        "auto_router_embedding_model",
        "auto_router_max_input_chars",
        "complexity_router_config",
        "complexity_router_default_model",
        "adaptive_router_config",
        "quality_router_config",
        "quality_router_default_model",
    }
)

_REQUIRED_FIELD_GROUPS: Final[Mapping[StrategyRouterKind, tuple[tuple[str, ...], ...]]] = {
    "switchyard": (("switchyard_router_config",),),
    "emissary": (("emissary_router_config",),),
    "semantic": (
        ("auto_router_config", "auto_router_config_path"),
        ("auto_router_default_model",),
        ("auto_router_embedding_model",),
    ),
    "complexity": (("complexity_router_config", "complexity_router_default_model"),),
    "adaptive": (("adaptive_router_config",),),
    "quality": (("quality_router_config", "quality_router_default_model"),),
}


def classify_strategy_router_model(model: str) -> StrategyRouterKind | None:
    """Classify a ``litellm_params.model`` string the way the Router does.

    Returns None for regular provider models. Mirrors Router registration
    exactly: reserved names are matched by prefix, everything else under
    ``auto_router/`` is a semantic router.
    """
    if not model.startswith(AUTO_ROUTER_MODEL_PREFIX):
        return None
    remainder: Final = model[len(AUTO_ROUTER_MODEL_PREFIX) :]
    if remainder.startswith("switchyard"):
        return "switchyard"
    if remainder.startswith("emissary"):
        return "emissary"
    if remainder.startswith("complexity_router"):
        return "complexity"
    if remainder.startswith("adaptive_router"):
        return "adaptive"
    if remainder.startswith("quality_router"):
        return "quality"
    return "semantic"


def is_complexity_router_model(model: str | None) -> bool:
    """Whether ``model`` selects the complexity-router implementation."""
    return classify_strategy_router_model(model or "") == "complexity"


def _named(value: object, role: StrategyRouterDependencyRole) -> tuple[StrategyRouterDependency, ...]:
    """One dependency from a scalar field, or none when it is absent or not a name."""
    return (StrategyRouterDependency(value, role),) if isinstance(value, str) and value else ()


def _pool(value: object, role: StrategyRouterDependencyRole) -> tuple[StrategyRouterDependency, ...]:
    """Dependencies from a field holding either a single name or a pool of them."""
    if isinstance(value, str):
        return _named(value, role)
    if isinstance(value, Sequence):
        return tuple(dep for entry in value for dep in _named(entry, role))
    return ()


_NO_CONFIG: Final[Mapping[str, object]] = MappingProxyType({})
_SEMANTIC_ROUTE_NAMES: Final = TypeAdapter(tuple[str, ...])
_ENTRIES: Final = TypeAdapter(tuple[object, ...])


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else _NO_CONFIG


def _entries(value: object) -> tuple[object, ...]:
    try:
        return _ENTRIES.validate_python(value)
    except ValidationError:
        return ()


def _semantic_route_dependencies(
    inline: object,
) -> tuple[StrategyRouterDependency, ...] | StrategyRouterDependencyFailure:
    if not isinstance(inline, str) or not inline:
        return StrategyRouterDependencyFailure("invalid_config")
    try:
        from litellm.router_strategy.auto_router.auto_router import (
            load_inline_semantic_router_routes,  # pyright: ignore[reportUnknownVariableType]  # optional semantic-router extra
        )

        routes: Final[object] = load_inline_semantic_router_routes(inline)
        names: Final = _SEMANTIC_ROUTE_NAMES.validate_python(
            tuple(attribute_or_none(route, "name") for route in iter_items(routes)), strict=True
        )
    except (AttributeError, ImportError, RecursionError, TypeError, ValueError):
        return StrategyRouterDependencyFailure("invalid_config")
    return tuple(StrategyRouterDependency(name, "tier") for name in names)


def _switchyard_write_dependencies(
    config: object,
) -> tuple[StrategyRouterDependency, ...] | StrategyRouterDependencyFailure:
    try:
        models: Final = SwitchyardRouterConfig.model_validate(config).models
    except ValidationError:
        return StrategyRouterDependencyFailure("invalid_config")
    return _named(models.capable, "tier") + _named(models.efficient, "tier") + _named(models.judge, "classifier")


def _emissary_write_dependencies(
    config: object,
) -> tuple[StrategyRouterDependency, ...] | StrategyRouterDependencyFailure:
    try:
        models: Final = EmissaryRouterConfig.model_validate(config).models
    except ValidationError:
        return StrategyRouterDependencyFailure("invalid_config")
    return tuple(StrategyRouterDependency(mapping.model_group, "tier") for mapping in models)


@overload
def strategy_router_dependencies(
    litellm_params: Mapping[str, object], *, include_inline_targets: Literal[False] = False
) -> tuple[StrategyRouterDependency, ...]: ...


@overload
def strategy_router_dependencies(
    litellm_params: Mapping[str, object], *, include_inline_targets: bool
) -> tuple[StrategyRouterDependency, ...] | StrategyRouterDependencyFailure: ...


def strategy_router_dependencies(
    litellm_params: Mapping[str, object],
    *,
    include_inline_targets: bool = False,
) -> tuple[StrategyRouterDependency, ...] | StrategyRouterDependencyFailure:
    """The model names a strategy-router deployment must reach, in no particular order.

    A field is a dependency only under the condition the runtime itself reads it: the
    classifier model needs an LLM-backed classifier type, and the complexity embedding model needs
    `semantic_keyword_matching`. Listing one the router never calls reds a working deployment.

    The two default-model spellings are not symmetric. A quality router falls back to its
    config's `default_model`, so both are read. A complexity router ignores that field and
    derives its default from the tiers instead (`fallback_tier`, then MEDIUM, then SIMPLE),
    and the derived one is already covered as a tier. Management writes also check
    the config default when there is no deployment override.

    Returns empty for a regular deployment. Management writes can opt into resolving
    effective complexity defaults, enumerating inline semantic routes, and normalizing
    Switchyard targets. The default path stays defensive: health checks must not raise
    on a configuration the router would refuse.
    """
    kind: Final = classify_strategy_router_model(str(litellm_params.get("model", "")))
    if kind is None:
        return ()
    if kind == "switchyard":
        config: Final = litellm_params.get("switchyard_router_config")
        if include_inline_targets:
            return _switchyard_write_dependencies(config)
        models: Final = _mapping(_mapping(config).get("models"))
        return (
            _named(models.get("capable"), "tier")
            + _named(models.get("efficient"), "tier")
            + _named(models.get("judge"), "classifier")
        )
    if kind == "emissary":
        emissary_config: Final = litellm_params.get("emissary_router_config")
        if include_inline_targets:
            return _emissary_write_dependencies(emissary_config)
        return tuple(
            chain.from_iterable(
                _named(_mapping(mapping).get("model_group"), "tier")
                for mapping in _entries(_mapping(emissary_config).get("models"))
            )
        )
    if kind == "semantic":
        if include_inline_targets and litellm_params.get("auto_router_config_path"):
            return StrategyRouterDependencyFailure("file_backed_config")
        routes: Final = (
            _semantic_route_dependencies(litellm_params.get("auto_router_config")) if include_inline_targets else ()
        )
        if isinstance(routes, StrategyRouterDependencyFailure):
            return routes
        return (
            routes
            + _named(litellm_params.get("auto_router_default_model"), "default")
            + _named(litellm_params.get("auto_router_embedding_model"), "embedding")
        )
    if kind == "adaptive":
        return _pool(_mapping(litellm_params.get("adaptive_router_config")).get("available_models"), "tier")
    if kind == "quality":
        quality: Final = _mapping(litellm_params.get("quality_router_config"))
        return tuple(
            dict.fromkeys(
                _pool(quality.get("available_models"), "tier")
                + _named(
                    litellm_params.get("quality_router_default_model") or quality.get("default_model"),
                    "default",
                )
            )
        )
    raw_complexity: Final = normalize_classifier_config_aliases(
        _mapping(litellm_params.get("complexity_router_config"))
    )
    try:
        complexity: Final[Mapping[str, object]] = (
            ComplexityRouterConfig.model_validate(raw_complexity).model_dump(exclude_none=True)
            if include_inline_targets
            else raw_complexity
        )
    except ValidationError:
        return StrategyRouterDependencyFailure("invalid_config")
    classifier: Final = _mapping(complexity.get("classifier_llm_config"))
    decision_classifier: Final = _mapping(complexity.get("opensource_classifier_config"))
    decision_provider: Final = decision_classifier.get("provider", "jev")
    accounting_provider: Final = "typesafe" if decision_provider == "jev" else decision_provider
    tier_dependencies: Final = (_pool(tier, "tier") for tier in _mapping(complexity.get("tiers")).values())
    return tuple(
        dict.fromkeys(
            tuple(chain.from_iterable(tier_dependencies))
            + _named(
                litellm_params.get("complexity_router_default_model")
                or (complexity.get("default_model") if include_inline_targets else None),
                "default",
            )
            + _named(_mapping(complexity.get("context_compaction")).get("model"), "compactor")
            + (
                _named(classifier.get("model"), "classifier")
                if complexity.get("classifier_type") in LLM_CLASSIFIER_TYPES
                else ()
            )
            + (
                (
                    _named(decision_classifier.get("deployment_name"), "classifier")
                    if decision_classifier.get("deployment_name")
                    else _named(
                        f"{accounting_provider}/{decision_classifier.get('model', 'jev-latest')}",
                        "evaluation",
                    )
                )
                if complexity.get("classifier_type") == "oss_classifier"
                else ()
            )
            + (
                _named(complexity.get("embedding_model"), "embedding")
                if complexity.get("semantic_keyword_matching")
                else ()
            )
        )
    )


def uses_heuristic_v2_classifier(complexity_router_config: object) -> bool:
    """Whether this complexity config classifies with the bundled heuristic_v2 model."""
    return configured_local_heuristic(_mapping(complexity_router_config)) == "heuristic_v2"


def defines_custom_tiers(complexity_router_config: object) -> bool:
    """Whether this router uses explicitly defined or custom Python classifier tiers."""
    config: Final = _mapping(complexity_router_config)
    return isinstance(config.get("tier_definitions"), (list, tuple)) or (
        config.get("classifier_type") == "custom"
        and any(name not in ComplexityTier.__members__ for name in _mapping(config.get("tiers")))
    )


OPERATOR_CLASSIFIER_PROMPT_FIELDS: Final = ("classification_prompt", "classification_examples")


def defines_custom_classifier_prompt(complexity_router_config: object) -> bool:
    """Whether an operator wrote any part of this router's classifier prompt themselves.

    Three spellings, all metered: a whole replacement prompt (``classifier_llm_config.system_prompt``),
    replacement opening instructions (``classification_prompt``), and replacement calibration examples
    (``classification_examples``). Choosing a shipped ``classification_rubric`` preset is not authoring.
    Scoped to the classifier types that actually call an LLM, which is also where the config validator
    accepts these fields: the heuristic scorers never read them.
    """
    config: Final = normalize_classifier_config_aliases(_mapping(complexity_router_config))
    if config.get("classifier_type") == "oss_classifier":
        instructions: Final = _mapping(config.get("opensource_classifier_config")).get("instructions")
        return isinstance(instructions, str) and instructions != DEFAULT_JEV_INSTRUCTIONS
    if config.get("classifier_type") not in LLM_CLASSIFIER_TYPES:
        return False
    return _mapping(config.get("classifier_llm_config")).get("system_prompt") is not None or any(
        config.get(field) is not None for field in OPERATOR_CLASSIFIER_PROMPT_FIELDS
    )


def uses_custom_tier_or_classifier_prompt(complexity_router_config: object) -> bool:
    """Whether this router replaces shipped tiers or its shipped classifier prompt."""
    return defines_custom_tiers(complexity_router_config) or defines_custom_classifier_prompt(complexity_router_config)


_LLM_CLASSIFIER_TYPES_SQL: Final = ", ".join(f"'{name}'" for name in sorted(LLM_CLASSIFIER_TYPES))


@dataclass(frozen=True, slots=True)
class GatedAutoRouterCapability:
    """A complexity-router capability the license meters, in every spelling an enforcement point needs.

    ``uses`` and ``sql_config_predicate`` answer the same question, in process and in a DB count over
    stored ``litellm_params`` (``{config}`` is the caller's expression for the normalized
    ``complexity_router_config`` jsonb, substituted as many times as the predicate needs); they live
    on one record so they cannot drift apart. ``subject`` and ``remedy`` build the shared refusal
    message. A router chaining heuristic_v2 with an operator-written judge prompt claims both
    capabilities.
    """

    key: str
    subject: str
    remedy: str
    uses: Callable[[object], bool]
    sql_config_predicate: str


HEURISTIC_V2_CAPABILITY: Final = GatedAutoRouterCapability(
    key="heuristic_v2",
    subject="using the heuristic_v2 classifier",
    remedy="Choose the heuristic v1 classifier for this router or remove an existing heuristic_v2 router.",
    uses=uses_heuristic_v2_classifier,
    sql_config_predicate=(
        "{config} ->> 'classifier_type' = 'heuristic_v2' OR "
        "({config} ->> 'classifier_type' IN ('heuristic_first', 'hybrid') AND "
        "{config} ->> 'local_heuristic' = 'heuristic_v2')"
    ),
)

CAPABILITY_CLASSIFIER_CAPABILITY: Final = GatedAutoRouterCapability(
    key="capability",
    subject="with classifier_type 'capability' (Capability)",
    remedy="Use a different classifier or remove an existing Capability router.",
    uses=lambda config: _mapping(config).get("classifier_type") == "capability",
    sql_config_predicate="{config} ->> 'classifier_type' = 'capability'",
)

LLM_V2_CAPABILITY: Final = GatedAutoRouterCapability(
    key="llm_v2",
    subject="with classifier_type 'llm_v2' (Fuse v2)",
    remedy="Use a different classifier or remove an existing Fuse v2 router.",
    uses=lambda config: _mapping(config).get("classifier_type") == "llm_v2",
    sql_config_predicate="{config} ->> 'classifier_type' = 'llm_v2'",
)

_OPERATOR_PROMPT_FIELDS_SQL: Final = " OR ".join(
    f"{{config}} ->> '{field}' IS NOT NULL" for field in OPERATOR_CLASSIFIER_PROMPT_FIELDS
)
_DEFAULT_JEV_INSTRUCTIONS_SQL: Final = DEFAULT_JEV_INSTRUCTIONS.replace("'", "''")
_OPENSOURCE_CLASSIFIER_CONFIG_SQL: Final = (
    "COALESCE({config} -> 'opensource_classifier_config', {config} -> 'jev_classifier_config')"
)

_BUILT_IN_TIER_KEYS_SQL: Final = ", ".join(f"'{tier.value}'" for tier in ComplexityTier)

CUSTOMIZATION_CAPABILITY: Final = GatedAutoRouterCapability(
    key="tier_or_classifier_prompt",
    subject="with operator-defined tier_definitions or an operator-written classifier prompt",
    remedy=(
        "Use the shipped tiers and classifier prompt for this router or remove an existing router "
        "with tier_definitions or its own classifier prompt."
    ),
    uses=uses_custom_tier_or_classifier_prompt,
    sql_config_predicate=(
        "jsonb_typeof({config} -> 'tier_definitions') = 'array' OR "
        "({config} ->> 'classifier_type' = 'custom' AND "
        "jsonb_typeof({config} -> 'tiers') = 'object' AND "
        f"({{config}} -> 'tiers') - ARRAY[{_BUILT_IN_TIER_KEYS_SQL}]::text[] <> jsonb_build_object()) OR "
        f"({{config}} ->> 'classifier_type' IN ({_LLM_CLASSIFIER_TYPES_SQL}) AND ("
        "{config} -> 'classifier_llm_config' ->> 'system_prompt' IS NOT NULL OR "
        f"{_OPERATOR_PROMPT_FIELDS_SQL})) OR "
        "({config} ->> 'classifier_type' IN ('oss_classifier', 'jev') AND "
        f"jsonb_typeof({_OPENSOURCE_CLASSIFIER_CONFIG_SQL} -> 'instructions') = 'string' AND "
        f"{_OPENSOURCE_CLASSIFIER_CONFIG_SQL} ->> 'instructions' <> '{_DEFAULT_JEV_INSTRUCTIONS_SQL}')"
    ),
)

GATED_AUTO_ROUTER_CAPABILITIES: Final = (
    HEURISTIC_V2_CAPABILITY,
    CAPABILITY_CLASSIFIER_CAPABILITY,
    LLM_V2_CAPABILITY,
    CUSTOMIZATION_CAPABILITY,
)


def claimed_capabilities(complexity_router_config: object) -> tuple[GatedAutoRouterCapability, ...]:
    """The licensed capabilities this complexity config claims."""
    return tuple(
        capability for capability in GATED_AUTO_ROUTER_CAPABILITIES if capability.uses(complexity_router_config)
    )


def gated_capabilities_of(litellm_params: Mapping[str, object]) -> tuple[GatedAutoRouterCapability, ...]:
    """The licensed capabilities this deployment claims, or empty unless it is a complexity router."""
    model: Final = litellm_params.get("model")
    if not is_complexity_router_model(model if isinstance(model, str) else None):
        return ()
    return claimed_capabilities(litellm_params.get("complexity_router_config"))


def count_capability_routers(
    deployments: Iterable[Mapping[str, object]], *, capability: GatedAutoRouterCapability
) -> int:
    """How many of ``deployments`` (router model_list entries or config.yaml rows) claim ``capability``."""
    return sum(
        1
        for deployment in deployments
        if capability in gated_capabilities_of(_mapping(deployment.get("litellm_params")))
    )


def capability_limit_violation(*, capability: GatedAutoRouterCapability, held: int, limit: int | None) -> str | None:
    """Why holding ``held`` routers claiming ``capability`` exceeds ``limit``, or None when it fits.

    ``limit`` None means unlimited. The message is shared by every enforcement point (config
    load, model writes, router registration) and stays SDK-neutral: it names the cap and what
    the caller can change; the proxy appends how its license lifts the cap.
    """
    if limit is None or held <= limit:
        return None
    return (
        f"At most {limit} auto-router(s) {capability.subject} can be registered but this would make "
        f"{held}. {capability.remedy}"
    )


def validate_complexity_router_config_write(complexity_router_config: Mapping[str, object] | None) -> str | None:
    """Reject a complexity config the router would refuse to build a deployment from.

    Parsed with the router's own ``ComplexityRouterConfig`` rather than a copy of
    its rules, so the boundary rejects exactly what the load would. Plugins are
    resolved from dotted paths only on the config.yaml path, so a written config
    reaches this function in the same shape the load hands to the same model.
    Judged on the config alone: a patch may write one without naming a model, and
    the stored model is encrypted at rest, so it cannot be classified here.
    """
    from pydantic import ValidationError

    from litellm.router_strategy.complexity_router.config import (
        ComplexityRouterConfig,
        OpenSourceClassifierConnectionError,
        resolve_open_source_classifier_connection,
    )

    if complexity_router_config is None:
        return None
    try:
        parsed: Final = ComplexityRouterConfig.model_validate(complexity_router_config)
    except ValidationError as exc:
        first: Final = exc.errors()[0]
        location: Final = ".".join(str(part) for part in first.get("loc", ())) or "complexity_router_config"
        return (
            f"complexity_router_config is invalid at {location}: {first.get('msg', 'invalid value')}. "
            "The router would drop this deployment at load time, so the write is rejected instead."
        )
    classifier: Final = parsed.opensource_classifier_config
    if classifier is None or classifier.deployment_name is not None:
        return None
    connection: Final = resolve_open_source_classifier_connection(classifier)
    if not isinstance(connection, OpenSourceClassifierConnectionError):
        return None
    return (
        f"complexity_router_config is invalid: {connection.message}. "
        "The router could not load this deployment, so the write is rejected instead."
    )


COMPLEXITY_ROUTER_DEFAULT_MODEL_REQUIRED: Final = (
    "complexity_router_default_model is required for complexity-router deployments, "
    "or configure tiers in complexity_router_config. Please set it in the litellm_params"
)


def resolve_complexity_router_default_model(
    complexity_router_config: Mapping[str, object] | None, default_model: str | None
) -> str | None:
    """The model a complexity router falls back to, resolved the way the router registers it:
    the deployment's own default, then the config's ``default_model``, then one derived from the tiers."""
    from litellm.router_strategy.complexity_router.config import ComplexityRouterConfig

    if not complexity_router_config:
        return default_model
    return ComplexityRouterConfig.model_validate(complexity_router_config).resolve_default_model(default_model)


def complexity_router_default_model_violation(
    complexity_router_config: Mapping[str, object] | None, default_model: str | None
) -> str | None:
    """Why a complexity router with this config and deployment default would fail to load: the
    registry finds no default at all, or the router needs one for ``classifier_fallback`` and gets
    an empty one. A stored config that no longer parses is left to the config check."""
    from pydantic import ValidationError

    from litellm.router_strategy.complexity_router.config import (
        CLASSIFIER_FALLBACK_DEFAULT_MODEL_REQUIRED,
        ComplexityRouterConfig,
    )

    try:
        parsed: Final = (
            ComplexityRouterConfig.model_validate(complexity_router_config)
            if complexity_router_config
            else ComplexityRouterConfig()
        )
    except ValidationError:
        return None
    resolved: Final = resolve_complexity_router_default_model(complexity_router_config, default_model)
    if resolved is None:
        return COMPLEXITY_ROUTER_DEFAULT_MODEL_REQUIRED
    if parsed.classifier_fallback == "default_model" and not (resolved or parsed.default_model):
        return CLASSIFIER_FALLBACK_DEFAULT_MODEL_REQUIRED
    return None


_COMPLEXITY_ROUTER_FIELDS: Final[frozenset[str]] = frozenset(
    field for group in _REQUIRED_FIELD_GROUPS["complexity"] for field in group
)


def carries_complexity_router_settings(model: str | None, present_fields: frozenset[str]) -> bool:
    """Whether this deployment configures a complexity router, so is judged on its key set.

    Scoped rather than applied to every deployment because the setting names are only
    unambiguous in this context: ``embedding_model``, for one, is a legitimate flat param
    on an s3_vectors vector store. ``present_fields`` carries the same merged view
    ``validate_strategy_router_model_write`` is judged on, so a router named only by its
    default model is in scope, and a field added to the table above is covered here for free.
    """
    return is_complexity_router_model(model) or bool(present_fields & _COMPLEXITY_ROUTER_FIELDS)


def validate_complexity_router_config_placement(litellm_params: Mapping[str, object] | None) -> str | None:
    """Reject a complexity-router setting written beside ``complexity_router_config``.

    The router reads its settings only from ``litellm_params.complexity_router_config``, so a
    key one level too high configures nothing. It does not stay inert: the alias-marker
    forwarding carries every unrecognized ``litellm_params`` key onto the outbound request,
    where the provider rejects it as an unknown body field, and the deployment then fails
    every call with an error naming an internal config key. Caller scopes; this judges.
    """
    if litellm_params is None:
        return None
    misplaced: Final = tuple(sorted(frozenset(litellm_params) & COMPLEXITY_ROUTER_CONFIG_KEYS))
    if not misplaced:
        return None
    return (
        f"litellm_params sets complexity_router_config settings directly: {', '.join(misplaced)}. "
        "The router reads these only from complexity_router_config, so there they configure nothing "
        "and are forwarded to the provider as unknown request params, which rejects the call. "
        "Move them under complexity_router_config."
    )


def validate_strategy_router_model_write(model: str, present_fields: frozenset[str]) -> str | None:
    """Check that writing ``model`` leaves a deployment the router can load.

    ``present_fields`` is the set of strategy-router param fields that are
    non-None on the deployment after the write (stored fields merged with the
    incoming ones). Returns a human-readable violation, or None when coherent.
    A config's contents are ``validate_complexity_router_config_write``'s to
    judge, since a write may carry one without naming a model at all.
    """
    kind: Final = classify_strategy_router_model(model)
    if kind is None:
        offending: Final = sorted(present_fields & STRATEGY_ROUTER_PARAM_FIELDS)
        if offending:
            return (
                f"litellm_params.model='{model}' does not start with '{AUTO_ROUTER_MODEL_PREFIX}' but the "
                f"deployment carries auto-router settings ({', '.join(offending)}), so the router could not "
                f"load it. Keep the '{AUTO_ROUTER_MODEL_PREFIX}' prefix; to change the name clients call, "
                "edit the public model_name instead."
            )
        return None
    remainder: Final = model[len(AUTO_ROUTER_MODEL_PREFIX) :]
    if remainder.startswith(AUTO_ROUTER_MODEL_PREFIX):
        return (
            f"litellm_params.model='{model}' repeats the '{AUTO_ROUTER_MODEL_PREFIX}' prefix, so the router "
            f"could not load it. Use '{remainder}'; to change the name clients call, edit the public "
            "model_name instead."
        )
    if not remainder:
        return (
            f"litellm_params.model='{model}' is missing the router name after the '{AUTO_ROUTER_MODEL_PREFIX}' prefix."
        )
    missing: Final = tuple(
        " or ".join(group) for group in _REQUIRED_FIELD_GROUPS[kind] if not any(f in present_fields for f in group)
    )
    if missing:
        return (
            f"litellm_params.model='{model}' selects the {kind} router, which requires "
            f"{'; '.join(missing)} in litellm_params."
        )
    return None
