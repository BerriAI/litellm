"""
Declarative fallback generalizations for unknown / newly-released models.

The ``fallback_generalizations`` block in ``model_prices_and_context_window.json``
holds an ordered list of rules. Each rule pairs a single case-insensitive regex
with a ``model_info`` dict, and the structure of ``model_info`` decides which of
two kinds the rule is.

A ROUTING rule carries exactly one ``model_info`` key, ``litellm_provider``. It is
consumed only by ``get_llm_provider`` bare-id inference: the first routing rule
whose regex matches decides the provider. Routing rules never contribute to model
info.

A CAPABILITY rule carries any ``model_info`` keys except ``litellm_provider``
(``mode``, ``supports_*``, context window, pricing, ...). It is consumed by
``get_model_info`` fallback resolution: the ``model_info`` of ALL capability rules
whose regex matches is unioned in file order, with later rules overriding earlier
ones on key conflicts, and the caller backfills ``litellm_provider`` with the
provider it requested. If no capability rule matches, model-info resolution misses
as if no rules existed.

A rule whose ``model_info`` carries ``litellm_provider`` alongside any other key,
or carries it as a non-string, is neither kind: it is warned about and skipped
rather than raising, since released proxies fetch this JSON remotely. A rule
carrying ``extends`` is skipped the same way. Mixed rules and ``extends`` are the
old rule format, so their warning points the operator at a current cost map.

Rules are only consulted after exact and case-insensitive lookups miss, so an
exact cost-map entry always takes precedence over any rule.

Rules flagged with ``fill_missing_for_providers: [..]`` also fill only keys
missing from an exact cost-map entry when the entry's ``litellm_provider`` is
listed, while values already present on the entry win on conflict. Only flagged
capability rules participate in this fill; routing rules never do.

Patterns are matched case-insensitively with ``re.search`` and are not implicitly
anchored: a rule must include ``^`` and ``$`` to bind to the whole model name,
otherwise it matches as a substring. Keeping anchoring in the regex makes the rule
the single, self-contained source of truth for what it matches.

Any other keys on a rule (for example a free-text ``description`` documenting what
the regex matches) are ignored by the engine and exist only for the reader.

Rules are compiled and classified once, at install time. The match functions are
O(number of rules); callers must only invoke them on a cache miss.
"""

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, TypeAlias

verbose_logger: Final = logging.getLogger("LiteLLM")
NAME_FIELD: Final = "name"
PATTERN_FIELD: Final = "pattern"
MODEL_INFO_FIELD: Final = "model_info"
PROVIDER_KEY: Final = "litellm_provider"
FILL_MISSING_FOR_PROVIDERS_FIELD: Final = "fill_missing_for_providers"
EXTENDS_FIELD: Final = "extends"
CAPABILITY_MATCH_CACHE_SIZE: Final = 1024


@dataclass(frozen=True, slots=True)
class _RoutingRule:
    pattern: re.Pattern[str]
    provider: str


@dataclass(frozen=True, slots=True)
class _CapabilityRule:
    pattern: re.Pattern[str]
    model_info: dict
    fill_missing_for_providers: frozenset[str]


_CompiledRule = _RoutingRule | _CapabilityRule
_MatchingRules: TypeAlias = tuple[_CapabilityRule, ...]


def _parse_fill_missing_for_providers(rule: Mapping[object, object], pattern_label: object) -> frozenset[str] | None:
    if FILL_MISSING_FOR_PROVIDERS_FIELD not in rule:
        return frozenset()
    raw_fill_missing_for_providers: Final = rule.get(FILL_MISSING_FOR_PROVIDERS_FIELD)
    if not isinstance(raw_fill_missing_for_providers, (list, tuple)) or not all(
        isinstance(provider, str) for provider in raw_fill_missing_for_providers
    ):
        verbose_logger.warning(
            "LiteLLM: skipping malformed fallback generalization rule %s ('%s' must be a list of provider strings).",
            rule.get(NAME_FIELD, pattern_label),
            FILL_MISSING_FOR_PROVIDERS_FIELD,
        )
        return None
    return frozenset(raw_fill_missing_for_providers)


def _warn_old_format_rule(rule_label: str, reason: str) -> None:
    verbose_logger.warning(
        "LiteLLM: skipping fallback generalization rule %s, written in the old cost map rule format (%s). "
        "Point LITELLM_MODEL_COST_MAP_URL at a current cost map, or with LITELLM_LOCAL_MODEL_COST_MAP set, "
        "replace the bundled backup with a current one.",
        rule_label,
        reason,
    )


def _as_dict(value: object) -> Mapping[object, object] | None:
    return value if isinstance(value, dict) else None


def _compile_rule(raw_rule: object) -> _CompiledRule | None:
    rule: Final = _as_dict(raw_rule)
    if rule is None:
        return None
    pattern: Final = rule.get(PATTERN_FIELD)
    model_info: Final = rule.get(MODEL_INFO_FIELD)
    rule_label: Final = f"{rule.get(NAME_FIELD, pattern)}"
    if not isinstance(pattern, str) or not isinstance(model_info, dict):
        verbose_logger.warning(
            "LiteLLM: skipping malformed fallback generalization rule %s (needs string '%s' and dict '%s').",
            rule_label,
            PATTERN_FIELD,
            MODEL_INFO_FIELD,
        )
        return None
    if EXTENDS_FIELD in rule:
        _warn_old_format_rule(rule_label, f"'{EXTENDS_FIELD}' is no longer supported")
        return None
    try:
        compiled: Final = re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        verbose_logger.warning(
            "LiteLLM: skipping fallback generalization rule with invalid regex %r: %s",
            pattern,
            e,
        )
        return None
    fill_missing_for_providers: Final = _parse_fill_missing_for_providers(rule, pattern)
    if fill_missing_for_providers is None:
        return None
    if PROVIDER_KEY not in model_info:
        return _CapabilityRule(
            pattern=compiled,
            model_info=model_info,
            fill_missing_for_providers=fill_missing_for_providers,
        )
    provider: Final = model_info[PROVIDER_KEY]
    if not isinstance(provider, str):
        verbose_logger.warning(
            "LiteLLM: skipping malformed fallback generalization rule %s ('%s' must be a string).",
            rule_label,
            PROVIDER_KEY,
        )
        return None
    if len(model_info) != 1:
        _warn_old_format_rule(rule_label, f"'{PROVIDER_KEY}' must be the only key in '{MODEL_INFO_FIELD}'")
        return None
    return _RoutingRule(pattern=compiled, provider=provider)


class _FallbackGeneralizations:
    """Holds the raw rule list and its install-time-compiled routing and capability rules."""

    def __init__(self) -> None:
        self.rules: list[object] = []
        self.version: int = 0
        self.routing_rules: tuple[_RoutingRule, ...] = ()
        self.routing_table: tuple[tuple[str, str], ...] = ()
        self.capability_rules: tuple[_CapabilityRule, ...] = ()
        self.fill_missing_rules: tuple[_CapabilityRule, ...] = ()
        self.capability_matches: dict[str, _MatchingRules] = {}  # mutable-ok: bounded memo filled per looked up name

    def set_rules(self, rules: Sequence[object] | None) -> None:
        installed: Final = rules if isinstance(rules, list) else []
        compiled: Final = tuple(kind for kind in map(_compile_rule, installed) if kind is not None)
        self.rules = installed
        self.version = self.version + 1
        self.routing_rules = tuple(rule for rule in compiled if isinstance(rule, _RoutingRule))
        self.routing_table = tuple((rule.pattern.pattern, rule.provider) for rule in self.routing_rules)
        self.capability_rules = tuple(rule for rule in compiled if isinstance(rule, _CapabilityRule))
        self.fill_missing_rules = tuple(rule for rule in self.capability_rules if rule.fill_missing_for_providers)
        self.capability_matches = {}

    def match_routing(self, model: str) -> str | None:
        if not model:
            return None
        return next(
            (rule.provider for rule in self.routing_rules if rule.pattern.search(model) is not None),
            None,
        )

    def match_capabilities(self, model: str) -> dict[object, object] | None:
        if not model:
            return None
        matched = tuple(rule.model_info for rule in self._matching_capability_rules(model))
        if not matched:
            return None
        return {key: value for model_info in matched for key, value in model_info.items()}

    def _matching_capability_rules(self, model: str) -> tuple[_CapabilityRule, ...]:
        """Remembered per name, since one model info lookup asks about each candidate spelling several times."""
        matches: Final = self.capability_matches
        remembered: Final = matches.get(model)
        if remembered is not None:
            return remembered
        matched: Final = tuple(rule for rule in self.capability_rules if rule.pattern.search(model) is not None)
        if len(matches) >= CAPABILITY_MATCH_CACHE_SIZE:
            matches.clear()
        matches[model] = matched
        return matched

    def match_fill_missing(self, model: str, provider: str) -> Mapping[str, object] | None:
        if not model or not provider:
            return None
        if not any(provider in rule.fill_missing_for_providers for rule in self.fill_missing_rules):
            return None
        matched = tuple(
            rule.model_info
            for rule in self._matching_capability_rules(model)
            if provider in rule.fill_missing_for_providers
        )
        if not matched:
            return None
        return {key: value for model_info in matched for key, value in model_info.items()} or None


_registry: Final = _FallbackGeneralizations()


def set_fallback_generalizations(rules: Sequence[object] | None) -> None:
    """Install the active rule list, compiling and classifying each rule.

    Malformed, mixed-kind, and invalid-regex rules are warned about and skipped.
    Called once when the model cost map is loaded (and again on any reload).
    """
    _registry.set_rules(rules)


def get_fallback_generalization_rules() -> list[object]:
    """Return the raw rule list (read-only view for callers/tests)."""
    return _registry.rules


def fallback_generalizations_version() -> int:
    """How many rule lists have been installed, so a cache of the compiled rules knows when to drop them."""
    return _registry.version


def routing_generalization_rules() -> tuple[tuple[str, str], ...]:
    """``(pattern, provider)`` of every installed routing rule, in match order."""
    return _registry.routing_table


def match_routing_generalization(model: str) -> str | None:
    """Return the provider of the first routing rule whose regex matches ``model``.

    O(number of rules). Only call this once exact lookups have missed.
    """
    return _registry.match_routing(model)


def match_capability_generalizations(model: str) -> dict | None:
    """Return the union of the ``model_info`` of every capability rule matching ``model``.

    Later rules override earlier ones on key conflicts. Returns ``None`` when no
    capability rule matches. O(number of rules); only call once exact lookups have missed.
    """
    return _registry.match_capabilities(model)


def match_fill_missing_generalizations(model: str, provider: str) -> Mapping[str, object] | None:
    """Return flagged capability rules matching ``model`` for ``provider``.

    Later rules override earlier ones on key conflicts. Only rules listing
    ``provider`` in ``fill_missing_for_providers`` contribute. Returns ``None``
    when no flagged rule matches. O(number of rules); only call once exact
    lookups have matched.
    """
    return _registry.match_fill_missing(model, provider)
