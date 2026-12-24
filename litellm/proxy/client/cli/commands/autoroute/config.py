from collections.abc import Mapping, Sequence
from typing import Final, Literal

from pydantic import ConfigDict, Field, JsonValue, TypeAdapter

from litellm.proxy.client.cli.commands.pi import ALL_PROXY_MODELS
from litellm.types.llms.base_model import LiteLLMBaseModel

TIER_NAMES: Final[tuple[str, ...]] = ("SIMPLE", "MEDIUM", "COMPLEX", "REASONING")
AUTOROUTER_MODEL_NAME: Final = "autorouter"


class ConfigGenerationError(Exception):
    """Raised when an AutorouteConfig references a model the discovery step didn't find."""


class DiscoveredModel(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    mode: str = "chat"


class _RawModelListing(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    # /v1/models attaches "mode" (sourced from the cost map) only for models it can resolve;
    # a model whose mode is unknown arrives without the field, so default it to chat rather
    # than dropping it, which keeps it selectable as a routing target in the wizard.
    mode: str = "chat"


_RAW_MODEL_LISTING_ADAPTER: Final = TypeAdapter(list[_RawModelListing])


def parse_discovered_models(raw: Sequence[object]) -> tuple[DiscoveredModel, ...]:
    """Validate a raw `/v1/models` response into typed models."""
    parsed: Final = _RAW_MODEL_LISTING_ADAPTER.validate_python(raw)
    return tuple(DiscoveredModel(name=item.id, mode=item.mode) for item in parsed if item.id != ALL_PROXY_MODELS)


def chat_models(models: tuple[DiscoveredModel, ...]) -> tuple[DiscoveredModel, ...]:
    return tuple(m for m in models if m.mode == "chat")


def embedding_models(models: tuple[DiscoveredModel, ...]) -> tuple[DiscoveredModel, ...]:
    return tuple(m for m in models if m.mode == "embedding")


class HeuristicClassifier(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    kind: Literal["heuristic"] = "heuristic"


class LLMClassifier(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    kind: Literal["llm"] = "llm"
    model: str
    timeout_ms: int = 3000


ClassifierChoice = HeuristicClassifier | LLMClassifier


class NoSemanticMatching(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    kind: Literal["none"] = "none"


class KeywordTierRule(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    keywords: tuple[str, ...]
    tier: str


# Satisfies complexity_router's "semantic matching requires non-empty keyword_tier_rules"
# invariant with a sane starting point; the wizard lets the user override these per tier.
DEFAULT_KEYWORD_TIER_RULES: Final[tuple[KeywordTierRule, ...]] = (
    KeywordTierRule(keywords=("hi", "hello", "thanks"), tier="SIMPLE"),
    KeywordTierRule(keywords=("explain", "how does"), tier="MEDIUM"),
    KeywordTierRule(keywords=("refactor", "implement", "debug"), tier="COMPLEX"),
    KeywordTierRule(keywords=("step by step", "think through", "prove"), tier="REASONING"),
)


class SemanticMatching(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    kind: Literal["semantic"] = "semantic"
    embedding_model: str
    match_threshold: float = 0.5
    keyword_tier_rules: tuple[KeywordTierRule, ...] = DEFAULT_KEYWORD_TIER_RULES


SemanticMatchingChoice = NoSemanticMatching | SemanticMatching


class AutorouteConfig(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    base_url: str
    api_key: str
    # Each tier maps to a pool of one or more models; complexity_router picks randomly among
    # them per request (or, in adaptive mode, learns which to prefer within the pool).
    tiers: dict[str, tuple[str, ...]]
    default_model: str
    classifier: ClassifierChoice = Field(default_factory=HeuristicClassifier)
    semantic_matching: SemanticMatchingChoice = Field(default_factory=NoSemanticMatching)
    adaptive: bool = False


def validate_config(config: AutorouteConfig, discovered: tuple[DiscoveredModel, ...]) -> None:
    """Raise ConfigGenerationError if config references a model discovery didn't return."""
    chat_names: Final[frozenset[str]] = frozenset(m.name for m in chat_models(discovered))
    embedding_names: Final[frozenset[str]] = frozenset(m.name for m in embedding_models(discovered))

    for tier, models in config.tiers.items():
        for model in models:
            if model not in chat_names:
                raise ConfigGenerationError(f"Tier {tier} references unknown chat model '{model}'")

    if config.default_model not in chat_names:
        raise ConfigGenerationError(f"default_model '{config.default_model}' is not a known chat model")

    if isinstance(config.classifier, LLMClassifier) and config.classifier.model not in chat_names:
        raise ConfigGenerationError(f"classifier model '{config.classifier.model}' is not a known chat model")

    if (
        isinstance(config.semantic_matching, SemanticMatching)
        and config.semantic_matching.embedding_model not in embedding_names
    ):
        raise ConfigGenerationError(
            f"embedding model '{config.semantic_matching.embedding_model}' is not a known embedding model"
        )


def _litellm_proxy_deployment(name: str, base_url: str, api_key: str) -> dict[str, JsonValue]:
    return {
        "model_name": name,
        "litellm_params": {
            "model": f"litellm_proxy/{name}",
            "api_base": base_url,
            "api_key": api_key,
        },
    }


def build_generated_model_list(config: AutorouteConfig) -> list[JsonValue]:
    """Build the model_list for the ephemeral proxy's config.yaml.

    Every real model referenced anywhere (tier targets, classifier, embedding) is deduplicated
    to exactly one `litellm_proxy/<name>` deployment forwarding to the customer's real proxy,
    plus one `auto_router/complexity_router` deployment tying the tiers together.
    """
    referenced_names: Final = {model for models in config.tiers.values() for model in models}
    referenced_names.add(config.default_model)
    if isinstance(config.classifier, LLMClassifier):
        referenced_names.add(config.classifier.model)
    if isinstance(config.semantic_matching, SemanticMatching):
        referenced_names.add(config.semantic_matching.embedding_model)

    proxy_deployments: Final = [
        _litellm_proxy_deployment(name, config.base_url, config.api_key) for name in sorted(referenced_names)
    ]

    complexity_router_config: Final[dict[str, JsonValue]] = {
        "tiers": {tier: list(models) for tier, models in config.tiers.items()},
        "default_model": config.default_model,
        "return_raw_model_name": True,
    }
    if isinstance(config.classifier, LLMClassifier):
        complexity_router_config["classifier_type"] = "llm"
        complexity_router_config["classifier_llm_config"] = {
            "model": config.classifier.model,
            "timeout_ms": config.classifier.timeout_ms,
        }
    if isinstance(config.semantic_matching, SemanticMatching):
        complexity_router_config["semantic_keyword_matching"] = True
        complexity_router_config["embedding_model"] = config.semantic_matching.embedding_model
        complexity_router_config["match_threshold"] = config.semantic_matching.match_threshold
        complexity_router_config["keyword_tier_rules"] = [
            {"keywords": list(rule.keywords), "tier": rule.tier} for rule in config.semantic_matching.keyword_tier_rules
        ]
    if config.adaptive:
        complexity_router_config["adaptive"] = True

    auto_router_litellm_params: Final[dict[str, JsonValue]] = {
        "model": "auto_router/complexity_router",
        "complexity_router_config": complexity_router_config,
    }
    # A bare "*" model_name looks like the obvious way to catch every request Claude Code
    # might send regardless of which model it thinks it's using, but Router's auto-router
    # registry is keyed by the literal requested model string (router.py:10711-10717), not
    # resolved through pattern/wildcard matching first -- so a "*" entry here would only ever
    # match a client that literally sends model="*", never an actual wildcard catch-all. Callers
    # instead need to make Claude Code request this "autorouter" name directly (see
    # ANTHROPIC_DEFAULT_*_MODEL in settings.py's merge_claude_settings_static_token).
    return [
        *proxy_deployments,
        {"model_name": AUTOROUTER_MODEL_NAME, "litellm_params": auto_router_litellm_params},
    ]


def build_generated_proxy_config(config: AutorouteConfig, master_key: str) -> dict[str, JsonValue]:
    """Full config.yaml content for the ephemeral proxy, including its own auth key.

    master_key must live under general_settings, not litellm_settings -- the proxy server
    only ever reads general_settings.master_key (proxy_server.py:4530) to authenticate
    requests; a key placed under litellm_settings is silently ignored, leaving the proxy
    with no real auth at all.
    """
    return {
        "model_list": build_generated_model_list(config),
        "general_settings": {"master_key": master_key},
    }


def master_key_from_config(config: dict[str, JsonValue]) -> str | None:
    """The master key persisted in a generated config, or None when absent or blank.

    Single definition of "this config already has a usable key", shared by `start` (reuse
    instead of minting) and the configure wizard (carry the key forward on rewrite) so the
    two sites can never disagree on what counts as one. Returned verbatim, never stripped:
    the proxy authenticates against the exact bytes under general_settings.master_key, so a
    normalized copy here would diverge from what the proxy expects.
    """
    general_settings: Final = config.get("general_settings")
    if not isinstance(general_settings, Mapping):
        return None
    master_key: Final = general_settings.get("master_key")
    if isinstance(master_key, str) and master_key.strip():
        return master_key
    return None


__all__ = [
    "AUTOROUTER_MODEL_NAME",
    "DEFAULT_KEYWORD_TIER_RULES",
    "TIER_NAMES",
    "AutorouteConfig",
    "ClassifierChoice",
    "ConfigGenerationError",
    "DiscoveredModel",
    "HeuristicClassifier",
    "KeywordTierRule",
    "LLMClassifier",
    "NoSemanticMatching",
    "SemanticMatching",
    "SemanticMatchingChoice",
    "build_generated_model_list",
    "build_generated_proxy_config",
    "chat_models",
    "embedding_models",
    "master_key_from_config",
    "parse_discovered_models",
    "validate_config",
]
