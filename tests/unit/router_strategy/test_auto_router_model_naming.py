from collections.abc import Mapping
from typing import Final

import pytest

import litellm
from litellm.router_api import RoutingContext
from litellm.router_strategy.auto_router.auto_router_model_naming import (
    GATED_AUTO_ROUTER_CAPABILITIES,
    StrategyRouterDependency,
    StrategyRouterDependencyFailure,
    capability_limit_violation,
    carries_complexity_router_settings,
    claimed_capabilities,
    classify_strategy_router_model,
    complexity_router_default_model_violation,
    count_capability_routers,
    gated_capabilities_of,
    strategy_router_dependencies,
    validate_complexity_router_config_placement,
    validate_complexity_router_config_write,
    validate_strategy_router_model_write,
)
from litellm.router_strategy.complexity_router.complexity_router import ComplexityRouter
from litellm.router_strategy.complexity_router.fuse_presets import get_fuse_presets
from litellm.router_strategy.complexity_router.jev_classifier import DEFAULT_JEV_INSTRUCTIONS

COMPLEXITY_FIELDS = frozenset({"complexity_router_config"})
EMISSARY_VALID: Final = {
    "router_model": "emissary-model-router-shared-v4",
    "default": "claude-opus-5.5",
    "models": [
        {"label": "claude-opus-5.5", "model_group": "claude-opus", "effort_routing": True},
        {"label": "claude-haiku-5.5", "model_group": "claude-haiku"},
    ],
}
SEMANTIC_FIELDS = frozenset({"auto_router_config", "auto_router_default_model", "auto_router_embedding_model"})


@pytest.mark.parametrize(
    ("classifier_type", "config_key"),
    [
        ("jev", "jev_classifier_config"),
        ("oss_classifier", "opensource_classifier_config"),
        ("jev", "opensource_classifier_config"),
        ("oss_classifier", "jev_classifier_config"),
    ],
)
@pytest.mark.parametrize(
    ("provider", "model", "accounting_provider"),
    [
        (None, "jev-latest", "typesafe"),
        ("typesafe", "jev-preview", "typesafe"),
        ("jev", "jev-preview", "typesafe"),
        ("laya", "english", "laya"),
        ("bespoke", "nimble-latest", "bespoke"),
    ],
)
def test_open_source_classifier_enumerates_its_accounting_model(
    classifier_type: str, config_key: str, provider: str | None, model: str, accounting_provider: str
) -> None:
    found: Final = strategy_router_dependencies(
        {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {
                "classifier_type": classifier_type,
                config_key: {"model": model, **({"provider": provider} if provider else {})},
                "tiers": {"SIMPLE": "cheap"},
            },
        }
    )
    assert tuple((dep.model_name, dep.role) for dep in found) == (
        ("cheap", "tier"),
        (f"{accounting_provider}/{model}", "evaluation"),
    )


@pytest.mark.parametrize("instructions", [None, DEFAULT_JEV_INSTRUCTIONS, "Route conservatively"])
@pytest.mark.parametrize(
    ("classifier_type", "config_key"),
    [
        ("jev", "jev_classifier_config"),
        ("oss_classifier", "opensource_classifier_config"),
        ("jev", "opensource_classifier_config"),
        ("oss_classifier", "jev_classifier_config"),
    ],
)
def test_only_non_default_open_source_instructions_claim_the_shared_customization_slot(
    instructions: str | None, classifier_type: str, config_key: str
) -> None:
    capabilities: Final = claimed_capabilities(
        {"classifier_type": classifier_type, config_key: {"instructions": instructions}}
    )
    assert tuple(capability.key for capability in capabilities) == (
        ("tier_or_classifier_prompt",) if instructions == "Route conservatively" else ()
    )


@pytest.mark.parametrize(
    "model,expected",
    [
        ("anthropic/claude-sonnet-5", None),
        ("complexity_router", None),
        ("autorouter/complexity_router", None),
        ("auto_router/my-router", "semantic"),
        ("auto_router/complexity_router", "complexity"),
        ("auto_router/complexity_router-eu", "complexity"),
        ("auto_router/adaptive_router", "adaptive"),
        ("auto_router/quality_router", "quality"),
        ("auto_router/emissary", "emissary"),
        ("auto_router/auto_router/complexity_router", "semantic"),
        ("auto_router/", "semantic"),
    ],
)
def test_classify_strategy_router_model(model, expected):
    assert classify_strategy_router_model(model) == expected


@pytest.mark.parametrize(
    "model,present_fields,expected_fragment",
    [
        ("auto_router/auto_router/complexity_router", COMPLEXITY_FIELDS, "repeats"),
        ("complexity_router", COMPLEXITY_FIELDS, "does not start with"),
        ("anthropic/claude-sonnet-5", COMPLEXITY_FIELDS, "does not start with"),
        ("auto_router/", frozenset(), "missing the router name"),
        ("auto_router/complexity_router", frozenset(), "requires"),
        ("auto_router/my-router", frozenset({"auto_router_config"}), "requires"),
        ("auto_router/adaptive_router", frozenset(), "requires"),
        ("auto_router/quality_router", frozenset(), "requires"),
    ],
)
def test_validate_rejects_incoherent_writes(model, present_fields, expected_fragment):
    violation = validate_strategy_router_model_write(model=model, present_fields=present_fields)
    assert violation is not None
    assert expected_fragment in violation


@pytest.mark.parametrize(
    "model,present_fields",
    [
        ("anthropic/claude-sonnet-5", frozenset()),
        ("openai/gpt-4o-mini", frozenset({"api_key"})),
        ("auto_router/complexity_router", COMPLEXITY_FIELDS),
        ("auto_router/complexity_router", frozenset({"complexity_router_default_model"})),
        ("auto_router/complexity_router-eu", COMPLEXITY_FIELDS),
        ("auto_router/my-router", SEMANTIC_FIELDS),
        (
            "auto_router/my-router",
            frozenset(
                {
                    "auto_router_config_path",
                    "auto_router_default_model",
                    "auto_router_embedding_model",
                }
            ),
        ),
        ("auto_router/adaptive_router", frozenset({"adaptive_router_config"})),
        ("auto_router/quality_router", frozenset({"quality_router_default_model"})),
        ("auto_router/quality_router", frozenset({"quality_router_config"})),
    ],
)
def test_validate_accepts_coherent_writes(model, present_fields):
    assert validate_strategy_router_model_write(model=model, present_fields=present_fields) is None


VALID_TIERS = {
    "SIMPLE": ["gpt-4o-mini"],
    "MEDIUM": ["gpt-4o-mini"],
    "COMPLEX": ["gpt-4o"],
    "REASONING": ["gpt-4o"],
}


@pytest.mark.parametrize("legacy_config", [None, {}, {"provider": "laya", "model": "english"}])
def test_dual_classifier_blocks_return_a_write_validation_error(legacy_config: Mapping[str, object] | None) -> None:
    violation: Final = validate_complexity_router_config_write(
        {
            "tiers": VALID_TIERS,
            "classifier_type": "oss_classifier",
            "opensource_classifier_config": {"provider": "laya", "model": "english"},
            "jev_classifier_config": legacy_config,
        }
    )
    assert violation is not None
    assert "opensource_classifier_config" in violation
    assert "jev_classifier_config" in violation


def _router_loads(config: Mapping[str, object]) -> bool:
    try:
        _ = ComplexityRouter("write-check", RoutingContext(litellm.Router()), config, derive_savings_baseline=False)
    except ValueError:
        return False
    return True


_JEV_KEY_REQUIRED: Final = "TYPESAFE_API_KEY is required"
_LAYA: Final = {"provider": "laya", "model": "english"}
_BESPOKE: Final = {"provider": "bespoke", "model": "nimble-latest"}
_DATABRICKS: Final = {"provider": "databricks", "model": "ai_decide"}
_CONNECTION_ENVIRONMENT: Final = (
    "TYPESAFE_API_KEY",
    "TYPESAFE_API_BASE",
    "JEV_WRITE_KEY",
    "JEV_WRITE_BASE",
    "LAYA_API_BASE",
    "LAYA_API_KEY",
    "BESPOKE_API_BASE",
    "BESPOKE_API_KEY",
    "DATABRICKS_API_BASE",
    "DATABRICKS_API_KEY",
    "DATABRICKS_TOKEN",
)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    "classifier,environment,rejection",
    [
        ({}, {}, _JEV_KEY_REQUIRED),
        ({"provider": "typesafe"}, {}, _JEV_KEY_REQUIRED),
        ({}, {"TYPESAFE_API_KEY": "   "}, _JEV_KEY_REQUIRED),
        ({"api_key": "os.environ/JEV_WRITE_KEY"}, {"TYPESAFE_API_KEY": "default-key"}, _JEV_KEY_REQUIRED),
        ({"api_key": "os.environ/JEV_WRITE_KEY"}, {"JEV_WRITE_KEY": ""}, _JEV_KEY_REQUIRED),
        ({"api_key": "os.environ/JEV_WRITE_KEY"}, {"JEV_WRITE_KEY": "  "}, _JEV_KEY_REQUIRED),
        ({"api_key": "os.environ/JEV_WRITE_KEY"}, {"JEV_WRITE_KEY": "referenced-key"}, None),
        ({"api_key": "literal-key"}, {}, None),
        ({}, {"TYPESAFE_API_KEY": "default-key"}, None),
        (
            {"api_key": "literal-key", "api_base": "os.environ/JEV_WRITE_BASE"},
            {"TYPESAFE_API_BASE": "https://default-jev.test"},
            "api_base must resolve",
        ),
        (
            {"api_key": "literal-key", "api_base": "os.environ/JEV_WRITE_BASE"},
            {"JEV_WRITE_BASE": "https://jev.test"},
            None,
        ),
        ({"deployment_name": "decision-deployment"}, {}, None),
        (_LAYA, {}, "laya requires api_base or LAYA_API_BASE"),
        (_LAYA, {"LAYA_API_BASE": "https://laya.test"}, None),
        ({**_LAYA, "api_base": "https://laya.test"}, {}, None),
        (_BESPOKE, {}, "bespoke requires api_base or BESPOKE_API_BASE"),
        (_BESPOKE, {"BESPOKE_API_BASE": "https://bespoke.test"}, None),
        ({**_BESPOKE, "api_base": "https://bespoke.test"}, {}, None),
        (_DATABRICKS, {}, "Databricks requires api_key"),
        (
            _DATABRICKS,
            {"DATABRICKS_API_BASE": "https://workspace.test/serving-endpoints"},
            "Databricks requires api_key",
        ),
        (_DATABRICKS, {"DATABRICKS_API_KEY": "workspace-key"}, "Databricks requires api_key"),
        (
            _DATABRICKS,
            {"DATABRICKS_API_BASE": "https://workspace.test/serving-endpoints", "DATABRICKS_API_KEY": "workspace-key"},
            None,
        ),
        ({**_DATABRICKS, "api_base": "https://workspace.test/serving-endpoints", "api_key": "workspace-key"}, {}, None),
    ],
)
def test_classifier_connection_write_check_agrees_with_router_load(
    monkeypatch: pytest.MonkeyPatch,
    legacy: bool,
    classifier: Mapping[str, object],
    environment: Mapping[str, str],
    rejection: str | None,
) -> None:
    for name in _CONNECTION_ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    config: Final = {
        "classifier_type": "jev" if legacy else "oss_classifier",
        "jev_classifier_config" if legacy else "opensource_classifier_config": classifier,
        "tiers": VALID_TIERS,
    }
    violation: Final = validate_complexity_router_config_write(config)
    assert (violation is None, _router_loads(config)) == (rejection is None, rejection is None)
    assert rejection is None or rejection in (violation or "")


@pytest.mark.parametrize(
    "keyword_tier_rules,expected_fragment",
    [
        ([{"keywords": [], "tier": "COMPLEX"}], "at least 1 item"),
        ([{"keywords": ["   "], "tier": "COMPLEX"}], "non-empty keyword"),
        (
            [{"keywords": ["invoice"], "tier": "MEDIUM"}, {"keywords": [], "tier": "COMPLEX"}],
            "at least 1 item",
        ),
    ],
)
def test_validate_rejects_unloadable_complexity_config(keyword_tier_rules, expected_fragment):
    """A rule with no keyword makes ComplexityRouterConfig unbuildable, so the row must never be
    written: without this the deployment is persisted, dropped at load, and the caller gets a 500."""
    violation = validate_complexity_router_config_write(
        complexity_router_config={
            "tiers": VALID_TIERS,
            "classifier_type": "heuristic",
            "keyword_tier_rules": keyword_tier_rules,
        }
    )
    assert violation is not None
    assert "complexity_router_config is invalid" in violation
    assert expected_fragment in violation


@pytest.mark.parametrize(
    "tier_labels,expected_fragment",
    [
        ({"SIMPLE": "Cheap", "MEDIUM": "Cheap"}, "unique across tiers"),
        ({"SIMPLE": "   "}, "non-empty"),
        ({"SIMPLE": "COMPLEX"}, "another tier's canonical name"),
    ],
)
def test_validate_rejects_ambiguous_tier_labels(tier_labels, expected_fragment):
    """Ambiguous labels must be refused at /model/new and /model/update, not at load.

    A stored config the router then refuses to build turns a 400 the operator could have fixed in
    the form into a 500 on the next proxy start.
    """
    violation = validate_complexity_router_config_write(
        complexity_router_config={
            "tiers": VALID_TIERS,
            "classifier_type": "heuristic",
            "tier_labels": tier_labels,
        }
    )
    assert violation is not None
    assert "complexity_router_config is invalid" in violation
    assert expected_fragment in violation


@pytest.mark.parametrize(
    "complexity_router_config",
    [
        {"tiers": VALID_TIERS, "classifier_type": "heuristic"},
        {
            "tiers": VALID_TIERS,
            "classifier_type": "heuristic",
            "keyword_tier_rules": [{"keywords": ["invoice", "refund"], "tier": "MEDIUM"}],
        },
        # extra="allow" on the model, so an unrecognised key is not this gate's business
        {"tiers": VALID_TIERS, "classifier_type": "heuristic", "some_future_key": "value"},
        {
            "tiers": VALID_TIERS,
            "classifier_type": "heuristic",
            "tier_labels": {"SIMPLE": "Cheap", "MEDIUM": "Standard", "COMPLEX": "Premium", "REASONING": "Deep"},
        },
        {"tiers": VALID_TIERS, "classifier_type": "heuristic", "tier_labels": {"REASONING": "Deep"}},
    ],
)
def test_validate_accepts_loadable_complexity_config(complexity_router_config):
    assert validate_complexity_router_config_write(complexity_router_config=complexity_router_config) is None


def _fuse_write_config(profiles: Mapping[str, object]) -> Mapping[str, object]:
    return {
        "classifier_type": "llm_v2",
        "classifier_llm_config": {"model": "judge"},
        "tiers": {"SIMPLE": ["opaque-efficient"], "REASONING": ["opaque-capable"]},
        "llm_v2_config": {"max_quality_gap": 0.05, **profiles},
    }


def test_fuse_write_accepts_presets_and_custom_text_with_the_same_entitlement() -> None:
    catalog: Final = get_fuse_presets()
    presets: Final = _fuse_write_config(
        {
            "efficient_profile_preset": catalog.models[0].id,
            "capable_profile_preset": catalog.models[-1].id,
            "harness_preset": catalog.harnesses[0].id,
        }
    )
    custom: Final = _fuse_write_config(
        {
            "efficient_profile": catalog.models[0].text,
            "capable_profile": catalog.models[-1].text,
            "harness": catalog.harnesses[0].text,
        }
    )
    assert validate_complexity_router_config_write(presets) is None
    assert validate_complexity_router_config_write(custom) is None
    assert claimed_capabilities(presets) == claimed_capabilities(custom)
    assert claimed_capabilities(presets)


@pytest.mark.parametrize("field", ("efficient_profile", "capable_profile", "harness"))
def test_fuse_write_rejects_unknown_preset_even_with_custom_text(field: str) -> None:
    config: Final = _fuse_write_config(
        {
            "efficient_profile": "Custom efficient solver",
            "capable_profile": "Custom capable solver",
            "harness": "Custom runtime",
            f"{field}_preset": "unknown-v1",
        }
    )
    violation: Final = validate_complexity_router_config_write(config)
    assert violation is not None
    assert f"{field}_preset" in violation


def test_naming_check_ignores_the_config_entirely():
    """The naming contract and the config's contents are separate questions with separate owners;
    a write may carry a config without naming a model, so neither can stand in for the other."""
    violation = validate_strategy_router_model_write(model="auto_router/complexity_router", present_fields=frozenset())
    assert violation is not None
    assert "requires" in violation


def test_default_model_check_leaves_an_unparseable_stored_config_to_the_config_check() -> None:
    defaultless: Final = {"tiers": {"COMPLEX": "strong"}}
    unparseable: Final = {**defaultless, "keyword_tier_rules": [{"keywords": [], "tier": "COMPLEX"}]}
    assert complexity_router_default_model_violation(defaultless, None) is not None
    assert complexity_router_default_model_violation(unparseable, None) is None


def test_config_check_ignores_the_model_entirely():
    assert validate_complexity_router_config_write(complexity_router_config=None) is None
    assert (
        validate_complexity_router_config_write(
            complexity_router_config={"tiers": VALID_TIERS, "keyword_tier_rules": [{"keywords": [], "tier": "COMPLEX"}]}
        )
        is not None
    )


@pytest.mark.parametrize(
    "litellm_params, expected",
    [
        ({"model": "openai/gpt-4o"}, ()),
        (
            {
                "model": "auto_router/complexity_router",
                "complexity_router_config": {"tiers": {"SIMPLE": "a", "MEDIUM": ["b", "c"]}},
                "complexity_router_default_model": "d",
            },
            (("a", "tier"), ("b", "tier"), ("c", "tier"), ("d", "default")),
        ),
        (
            {
                "model": "auto_router/complexity_router",
                "complexity_router_config": {
                    "tiers": {"SIMPLE": "a"},
                    "classifier_type": "llm",
                    "classifier_llm_config": {"model": "clf"},
                },
            },
            (("a", "tier"), ("clf", "classifier")),
        ),
        (
            {
                "model": "auto_router/complexity_router",
                "complexity_router_config": {
                    "tiers": {"SIMPLE": "a", "REASONING": "b"},
                    "classifier_type": "capability",
                    "classifier_llm_config": {"model": "clf"},
                    "capability_classifier_config": {
                        "efficient_tier": "SIMPLE",
                        "capable_tier": "REASONING",
                        "base_threshold": 0.5,
                    },
                },
            },
            (("a", "tier"), ("b", "tier"), ("clf", "classifier")),
        ),
        (
            {
                "model": "auto_router/complexity_router",
                "complexity_router_config": {
                    "tiers": {"SIMPLE": "a"},
                    "classifier_llm_config": {"model": "clf"},
                },
            },
            (("a", "tier"),),
        ),
        (
            {"model": "auto_router/my_router", "auto_router_default_model": "d", "auto_router_embedding_model": "e"},
            (("d", "default"), ("e", "embedding")),
        ),
        (
            {"model": "auto_router/adaptive_router", "adaptive_router_config": {"available_models": ["m1", "m2"]}},
            (("m1", "tier"), ("m2", "tier")),
        ),
        (
            {
                "model": "auto_router/quality_router",
                "quality_router_config": {"available_models": ["q1"], "default_model": "qd"},
            },
            (("q1", "tier"), ("qd", "default")),
        ),
    ],
)
def test_strategy_router_dependencies(litellm_params, expected):
    found = strategy_router_dependencies(litellm_params)
    assert tuple((d.model_name, d.role) for d in found) == expected


def test_complexity_default_model_param_wins_over_the_config_field():
    """ComplexityRouter overwrites config.default_model with the litellm_params one, so the
    config field is dead whenever the param is set and must not be able to red the router."""
    found = strategy_router_dependencies(
        {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {"tiers": {}, "default_model": "shadowed"},
            "complexity_router_default_model": "winner",
        }
    )

    assert tuple(d.model_name for d in found) == ("winner",)


def test_complexity_ignores_its_config_default_model_and_quality_does_not():
    """Router init derives a complexity default from the tiers (fallback_tier, MEDIUM, SIMPLE)
    and overwrites config.default_model, so that field names a model complexity never calls.
    Quality init really does fall back to it, so the two must not be treated alike."""
    complexity = strategy_router_dependencies(
        {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {"tiers": {"MEDIUM": "derived"}, "default_model": "never-called"},
        }
    )
    quality = strategy_router_dependencies(
        {
            "model": "auto_router/quality_router",
            "quality_router_config": {"available_models": ["q1"], "default_model": "really-used"},
        }
    )

    assert tuple(d.model_name for d in complexity) == ("derived",)
    assert tuple(d.model_name for d in quality) == ("q1", "really-used")


@pytest.mark.parametrize(
    "config",
    ["not-a-dict", None, {"tiers": "not-a-dict"}, {"tiers": {"SIMPLE": 7}}, {"tiers": {"SIMPLE": [None, ""]}}],
)
def test_strategy_router_dependencies_never_raises_on_a_malformed_config(config):
    """A config the router itself would refuse must not take the whole /health response down."""
    assert (
        strategy_router_dependencies({"model": "auto_router/complexity_router", "complexity_router_config": config})
        == ()
    )


@pytest.mark.parametrize("config", ["not-a-dict", None, {"models": "x"}, {"models": [7, {"model_group": 3}]}])
def test_emissary_dependencies_never_raise_on_a_malformed_config(config):
    assert strategy_router_dependencies({"model": "auto_router/emissary", "emissary_router_config": config}) == ()


@pytest.mark.parametrize(
    ("models", "expected"),
    [(None, ()), ("x", ()), ({}, ()), ([{"model_group": "g1"}, 7, {"model_group": "g2"}], ("g1", "g2"))],
)
def test_emissary_lenient_dependencies_name_each_model_group(models, expected) -> None:
    deps = strategy_router_dependencies(
        {"model": "auto_router/emissary", "emissary_router_config": {"models": models}}
    )
    assert tuple(dep.model_name for dep in deps) == expected


def test_emissary_write_dependencies_are_the_mapped_groups() -> None:
    assert strategy_router_dependencies(
        {"model": "auto_router/emissary", "emissary_router_config": EMISSARY_VALID}, include_inline_targets=True
    ) == (StrategyRouterDependency("claude-opus", "tier"), StrategyRouterDependency("claude-haiku", "tier"))


def test_emissary_write_dependencies_reject_an_invalid_config() -> None:
    assert strategy_router_dependencies(
        {"model": "auto_router/emissary", "emissary_router_config": {**EMISSARY_VALID, "router_model": ""}},
        include_inline_targets=True,
    ) == StrategyRouterDependencyFailure("invalid_config")


@pytest.mark.parametrize(
    ("include_inline_targets", "expected"),
    [
        (False, (" capable ", " efficient ", " judge ")),
        (True, ("capable", "efficient", "judge")),
    ],
)
def test_switchyard_write_dependencies_use_runtime_model_names(
    include_inline_targets: bool, expected: tuple[str, str, str]
) -> None:
    assert strategy_router_dependencies(
        {
            "model": "auto_router/switchyard",
            "switchyard_router_config": {
                "models": {"capable": " capable ", "efficient": " efficient ", "judge": " judge "},
                "classifier": {"kind": "llm"},
            },
        },
        include_inline_targets=include_inline_targets,
    ) == (
        StrategyRouterDependency(expected[0], "tier"),
        StrategyRouterDependency(expected[1], "tier"),
        StrategyRouterDependency(expected[2], "classifier"),
    )


@pytest.mark.parametrize(
    "params",
    [
        {"model": "auto_router/semantic", "auto_router_config": "{"},
        {"model": "auto_router/complexity_router", "complexity_router_config": {"tiers": {"SIMPLE": 7}}},
        {
            "model": "auto_router/switchyard",
            "switchyard_router_config": {"models": {"capable": "same", "efficient": " same "}},
        },
    ],
)
def test_strategy_router_write_dependencies_return_invalid_config_failure(params: Mapping[str, object]) -> None:
    assert strategy_router_dependencies(params, include_inline_targets=True) == StrategyRouterDependencyFailure(
        "invalid_config"
    )


@pytest.mark.parametrize(
    ("kind", "config", "expected"),
    [
        ("adaptive_router", {"available_models": ["first"]}, (StrategyRouterDependency("first", "tier"),)),
        ("quality_router", {"available_models": ["first"]}, (StrategyRouterDependency("first", "tier"),)),
        ("complexity_router", {"tiers": {"SIMPLE": "first"}}, (StrategyRouterDependency("first", "tier"),)),
        ("switchyard", {"models": {"capable": "first", "efficient": "second"}}, (
            StrategyRouterDependency("first", "tier"), StrategyRouterDependency("second", "tier"),
        )),
    ],
)
def test_nonsemantic_write_dependencies_ignore_semantic_config_path(
    kind: str, config: Mapping[str, object], expected: tuple[StrategyRouterDependency, ...]
) -> None:
    config_field: Final = "switchyard_router_config" if kind == "switchyard" else f"{kind}_config"
    assert strategy_router_dependencies(
        {"model": f"auto_router/{kind}", config_field: config, "auto_router_config_path": "/unused/routes.json"},
        include_inline_targets=True,
    ) == expected


@pytest.mark.parametrize(
    "semantic_on, expected",
    [(False, ("t",)), (True, ("t", "emb"))],
)
def test_complexity_embedding_model_is_a_dependency_only_when_semantic_matching_is_on(semantic_on, expected):
    """The runtime reads embedding_model only under semantic_keyword_matching, so listing it
    unconditionally would red a router that never calls it."""
    found = strategy_router_dependencies(
        {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {
                "tiers": {"SIMPLE": "t"},
                "embedding_model": "emb",
                "semantic_keyword_matching": semantic_on,
            },
        }
    )

    assert tuple(d.model_name for d in found) == expected


@pytest.mark.parametrize(
    "misplaced",
    [
        ("tier_boundaries",),
        ("token_thresholds", "dimension_weights"),
        ("reasoning_override_min_score",),
        ("tiers",),
        ("jev_classifier_config",),
        ("opensource_classifier_config",),
    ],
)
def test_placement_rejects_settings_written_beside_the_config(misplaced):
    """A setting one level above complexity_router_config configures nothing and is forwarded to
    the provider as an unknown body field, so the deployment fails every call with an error naming
    an internal config key. The whole key set leaks the same way, not just the one first reported."""
    violation = validate_complexity_router_config_placement(
        {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {"tiers": VALID_TIERS},
            **{key: {"anything": 1} for key in misplaced},
        }
    )
    assert violation is not None
    for key in misplaced:
        assert key in violation
    assert "Move them under complexity_router_config" in violation


def test_placement_accepts_the_documented_nesting():
    assert (
        validate_complexity_router_config_placement(
            {
                "model": "auto_router/complexity_router",
                "complexity_router_config": {"tiers": VALID_TIERS, "tier_boundaries": {"simple_medium": 0.1}},
            }
        )
        is None
    )


def test_placement_guards_every_setting_the_config_owns():
    """Derived from the model rather than listed here, so a field added to ComplexityRouterConfig
    later is covered without editing this gate. Pinned so a rename cannot silently shrink it."""
    from litellm.router_strategy.complexity_router.config import (
        COMPLEXITY_ROUTER_CONFIG_KEYS,
        ComplexityRouterConfig,
    )

    assert COMPLEXITY_ROUTER_CONFIG_KEYS == frozenset(ComplexityRouterConfig.model_fields) | {"jev_classifier_config"}
    assert {"tier_boundaries", "token_thresholds", "dimension_weights"} <= COMPLEXITY_ROUTER_CONFIG_KEYS


@pytest.mark.parametrize(
    "model,present_fields,scoped",
    [
        ("auto_router/complexity_router", frozenset(), True),
        ("openai/gpt-4o", frozenset({"complexity_router_config"}), True),
        (None, frozenset({"complexity_router_default_model"}), True),
        ("auto_router/semantic_router", frozenset({"auto_router_default_model"}), False),
        ("openai/gpt-4o", frozenset(), False),
    ],
)
def test_placement_is_scoped_to_complexity_router_deployments(model, present_fields, scoped):
    """The setting names only mean this on a complexity router: `embedding_model` is a legitimate
    flat param on an s3_vectors vector store, so an unscoped gate would reject a valid deployment.
    Either complexity field names one on its own, which is what the load itself requires."""
    assert carries_complexity_router_settings(model, present_fields) is scoped


_HV2_CONFIG: Mapping[str, object] = {"classifier_type": "heuristic_v2"}
_CAPABILITY_CONFIG: Mapping[str, object] = {"classifier_type": "capability"}
_FUSE_CONFIG: Mapping[str, object] = {"classifier_type": "llm_v2"}
_CUSTOM_TIER_CONFIG: Mapping[str, object] = {
    "classifier_type": "llm",
    "tier_definitions": [{"name": "routine", "description": "easy"}, {"name": "hard", "description": "hard"}],
}
_CUSTOM_PROMPT_CONFIG: Mapping[str, object] = {
    "classifier_type": "llm",
    "classifier_llm_config": {"model": "gpt-4o-mini", "system_prompt": "judge it my way"},
}


@pytest.mark.parametrize(
    "config,expected_key",
    [
        (_CUSTOM_PROMPT_CONFIG, "tier_or_classifier_prompt"),
        (
            {"classifier_type": "llm", "classifier_llm_config": {"model": "m"}, "classification_prompt": "grade it"},
            "tier_or_classifier_prompt",
        ),
        (
            {
                "classifier_type": "llm",
                "classifier_llm_config": {"model": "m"},
                "classification_examples": '- "x" -> SIMPLE',
            },
            "tier_or_classifier_prompt",
        ),
        ({"classifier_type": "hybrid", "classification_examples": "- y -> MEDIUM"}, "tier_or_classifier_prompt"),
        (
            {
                "classifier_type": "llm",
                "classifier_llm_config": {"model": "m"},
                "classification_prompt": None,
                "classification_examples": None,
            },
            None,
        ),
        ({"classifier_type": "heuristic", "classification_examples": "- x -> SIMPLE"}, None),
        ({"classifier_type": "hybrid", "classifier_llm_config": {"system_prompt": "p"}}, "tier_or_classifier_prompt"),
        (
            {"classifier_type": "heuristic_first", "classifier_llm_config": {"system_prompt": "p"}},
            "tier_or_classifier_prompt",
        ),
        ({"classifier_type": "llm", "classifier_llm_config": {"model": "m", "classification_rubric": "chat"}}, None),
        ({"classifier_type": "llm", "classifier_llm_config": {"model": "m"}}, None),
        ({"classifier_type": "llm", "classifier_llm_config": {"model": "m", "system_prompt": None}}, None),
        ({"classifier_type": "heuristic", "classifier_llm_config": {"system_prompt": "p"}}, None),
        ({"classifier_type": "heuristic_v2", "classifier_llm_config": {"system_prompt": "p"}}, "heuristic_v2"),
        ({"classifier_type": "llm", "classifier_llm_config": "not a mapping"}, None),
    ],
)
def test_custom_classifier_prompt_capability(config: Mapping[str, object], expected_key: str | None) -> None:
    """Every operator-written part of the classifier prompt claims the customization slot: a whole
    replacement system_prompt, replacement opening instructions (classification_prompt), or replacement
    calibration examples (classification_examples).

    A shipped rubric preset stays free, and the heuristic scorers never read system_prompt, so a
    value sitting on one is inert and claims nothing (heuristic_v2 still claims its own capability).
    """
    claimed: Final = claimed_capabilities(config)
    assert tuple(capability.key for capability in claimed) == (() if expected_key is None else (expected_key,))


@pytest.mark.parametrize(
    "model,expected",
    [
        ("auto_router/complexity_router", True),
        ("auto_router/complexity_router-eu", True),
        ("auto_router/semantic_router", False),
        ("auto_router/adaptive_router", False),
        ("auto_router/quality_router", False),
        ("openai/gpt-4o", False),
        (None, False),
    ],
)
def test_is_complexity_router_model(model: str | None, expected: bool) -> None:
    from litellm.router_strategy.auto_router.auto_router_model_naming import is_complexity_router_model

    assert is_complexity_router_model(model) is expected


@pytest.mark.parametrize(
    "litellm_params,expected_key",
    [
        ({"model": "auto_router/complexity_router", "complexity_router_config": _CAPABILITY_CONFIG}, "capability"),
        ({"model": "auto_router/complexity_router-eu", "complexity_router_config": _FUSE_CONFIG}, "llm_v2"),
        ({"model": "openai/solver", "complexity_router_config": _CAPABILITY_CONFIG}, None),
        ({"model": "auto_router/quality_router", "complexity_router_config": _FUSE_CONFIG}, None),
        ({"model": "auto_router/complexity_router", "complexity_router_config": _HV2_CONFIG}, "heuristic_v2"),
        ({"model": "auto_router/complexity_router-eu", "complexity_router_config": _HV2_CONFIG}, "heuristic_v2"),
        (
            {"model": "auto_router/complexity_router", "complexity_router_config": _CUSTOM_TIER_CONFIG},
            "tier_or_classifier_prompt",
        ),
        (
            {"model": "auto_router/complexity_router-eu", "complexity_router_config": _CUSTOM_TIER_CONFIG},
            "tier_or_classifier_prompt",
        ),
        (
            {"model": "auto_router/complexity_router", "complexity_router_config": {"classifier_type": "heuristic"}},
            None,
        ),
        ({"model": "auto_router/complexity_router", "complexity_router_config": {"tiers": {"SIMPLE": "a"}}}, None),
        ({"model": "auto_router/complexity_router", "complexity_router_config": {"tier_definitions": None}}, None),
        (
            {
                "model": "auto_router/complexity_router",
                "complexity_router_config": {"tier_labels": {"SIMPLE": "Cheap"}},
            },
            None,
        ),
        ({"model": "auto_router/complexity_router"}, None),
        ({"model": "auto_router/quality_router", "complexity_router_config": _HV2_CONFIG}, None),
        ({"model": "auto_router/quality_router", "complexity_router_config": _CUSTOM_TIER_CONFIG}, None),
        ({"model": "openai/gpt-4o", "complexity_router_config": _HV2_CONFIG}, None),
        ({"model": "openai/gpt-4o", "complexity_router_config": _CUSTOM_TIER_CONFIG}, None),
        ({"model": "auto_router/complexity_router", "complexity_router_config": "heuristic_v2"}, None),
        ({}, None),
    ],
)
def test_gated_capabilities_of(litellm_params: Mapping[str, object], expected_key: str | None) -> None:
    """Only a complexity router claiming a licensed capability counts toward that capability's limit.

    Renaming the built-in tiers through tier_labels is not a custom tier set, so it stays ungated.
    """
    capabilities: Final = gated_capabilities_of(litellm_params)
    assert tuple(capability.key for capability in capabilities) == (() if expected_key is None else (expected_key,))


@pytest.mark.parametrize("capability", GATED_AUTO_ROUTER_CAPABILITIES, ids=lambda c: c.key)
def test_count_capability_routers_counts_only_its_own_capability(capability) -> None:
    """Each capability has its own ceiling, so a router claiming the sibling capability never counts,
    while a custom tier set and a custom classifier prompt count into the SAME customization slot."""

    def row(name: str, config: Mapping[str, object] | None) -> Mapping[str, object]:
        params = {"model": "auto_router/complexity_router"} | (
            {} if config is None else {"complexity_router_config": config}
        )
        return {"model_name": name, "litellm_params": params}

    by_key = {
        "heuristic_v2": (_HV2_CONFIG, _HV2_CONFIG),
        "capability": (_CAPABILITY_CONFIG, _CAPABILITY_CONFIG),
        "llm_v2": (_FUSE_CONFIG, _FUSE_CONFIG),
        "tier_or_classifier_prompt": (_CUSTOM_TIER_CONFIG, _CUSTOM_PROMPT_CONFIG),
    }
    mine_first, mine_second = by_key[capability.key]
    theirs = next(configs[0] for key, configs in by_key.items() if key != capability.key)
    rows: list[Mapping[str, object]] = [
        row("a", mine_first),
        row("b", theirs),
        {"model_name": "c", "litellm_params": {"model": "openai/gpt-4o"}},
        row("d", mine_second),
        {"model_name": "e"},
        {"model_name": "f", "litellm_params": "not a mapping"},
    ]
    assert count_capability_routers(rows, capability=capability) == 2
    assert count_capability_routers((), capability=capability) == 0


@pytest.mark.parametrize("capability", GATED_AUTO_ROUTER_CAPABILITIES, ids=lambda c: c.key)
@pytest.mark.parametrize(
    "held,limit,violates",
    [
        (1, 1, False),
        (2, 1, True),
        (0, 1, False),
        (5, None, False),
        (3, 3, False),
        (4, 3, True),
    ],
)
def test_capability_limit_violation(held: int, limit: int | None, violates: bool, capability) -> None:
    violation = capability_limit_violation(capability=capability, held=held, limit=limit)
    assert (violation is not None) is violates
    if violation is not None:
        assert f"At most {limit} auto-router" in violation
        assert f"would make {held}" in violation
        assert capability.subject in violation
        assert capability.remedy in violation
        assert "license" not in violation


def test_every_gated_capability_has_a_distinct_predicate_and_sql_spelling() -> None:
    """The in-process and SQL halves of a capability must stay paired, and no two capabilities may collide."""
    keys = tuple(capability.key for capability in GATED_AUTO_ROUTER_CAPABILITIES)
    assert len(set(keys)) == len(keys)
    for capability in GATED_AUTO_ROUTER_CAPABILITIES:
        assert "{config}" in capability.sql_config_predicate
        assert capability.uses is not None


@pytest.mark.parametrize(
    "config",
    [
        _HV2_CONFIG,
        _CAPABILITY_CONFIG,
        _FUSE_CONFIG,
        _CUSTOM_TIER_CONFIG,
        _CUSTOM_PROMPT_CONFIG,
        {"classifier_type": "heuristic"},
        {"classifier_type": "heuristic_v2", "classifier_llm_config": {"system_prompt": "p"}},
        {
            "classifier_type": "llm",
            "classifier_llm_config": {"model": "m", "system_prompt": "p"},
            "tier_labels": {"SIMPLE": "Cheap"},
        },
    ],
)
def test_standalone_classifiers_claim_at_most_one_capability(config: Mapping[str, object]) -> None:
    assert sum(1 for capability in GATED_AUTO_ROUTER_CAPABILITIES if capability.uses(config)) <= 1


@pytest.mark.parametrize("classifier", ("heuristic_first", "hybrid"))
@pytest.mark.parametrize("local_heuristic", (None, "heuristic", "heuristic_v2"))
@pytest.mark.parametrize("custom_prompt", (False, True))
def test_chained_heuristic_and_judge_prompt_claim_each_active_capability(
    classifier: str, local_heuristic: str | None, custom_prompt: bool
) -> None:
    config: Final = {
        "classifier_type": classifier,
        **({"local_heuristic": local_heuristic} if local_heuristic is not None else {}),
        **({"classification_prompt": "Grade by difficulty"} if custom_prompt else {}),
    }
    params: Final = {"model": "auto_router/complexity_router", "complexity_router_config": config}
    expected: Final = (
        *(("heuristic_v2",) if local_heuristic == "heuristic_v2" else ()),
        *(("tier_or_classifier_prompt",) if custom_prompt else ()),
    )
    assert tuple(capability.key for capability in claimed_capabilities(config)) == expected
    assert tuple(capability.key for capability in gated_capabilities_of(params)) == expected
    for capability in GATED_AUTO_ROUTER_CAPABILITIES:
        assert count_capability_routers(({"litellm_params": params},), capability=capability) == (
            1 if capability.key in expected else 0
        )


def test_deployed_decision_classifier_is_a_model_access_dependency() -> None:
    dependencies: Final = strategy_router_dependencies(
        {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {
                "classifier_type": "oss_classifier",
                "opensource_classifier_config": {"deployment_name": "decision-deployment"},
                "tiers": {"SIMPLE": "cheap"},
            },
        }
    )
    assert tuple((dependency.model_name, dependency.role) for dependency in dependencies) == (
        ("cheap", "tier"),
        ("decision-deployment", "classifier"),
    )


@pytest.mark.parametrize(
    "classifier, tiers, expected",
    [
        ("custom", {"quick": "fast", "careful": "capable"}, True),
        ("custom", {"SIMPLE": "fast", "SECURITY": "capable"}, True),
        ("custom", {"SIMPLE": "fast", "REASONING": "capable"}, False),
        ("heuristic", {"quick": "fast"}, False),
    ],
)
def test_inferred_custom_tiers_claim_existing_gateway_capability(
    classifier: str,
    tiers: dict[str, str],
    expected: bool,
) -> None:
    capabilities: Final = claimed_capabilities({"classifier_type": classifier, "tiers": tiers})
    assert any(capability.key == "tier_or_classifier_prompt" for capability in capabilities) is expected
