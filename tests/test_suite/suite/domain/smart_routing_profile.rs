use std::collections::BTreeMap;

use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::smart_routing::profile::{
    ClassifierType, GroupKinds, RouterKind, RouterProfileConfig, ValidateCtx, validate,
};
use litellm_domain::smart_routing::text::{Content, ContentPart, Message, Role, last_user_text};
use litellm_domain::smart_routing::tiers::{
    ReasoningEffort, TierDefinition, TierDefinitions, TierParams, TierTarget,
};
use litellm_domain::smart_routing::{ConfigIssue, IssueCode};
use serde_json::{Value, json};

struct Groups(BTreeMap<&'static str, ModelGroupKind>);

impl GroupKinds for Groups {
    fn kind_of(&self, name: &str) -> Option<ModelGroupKind> {
        self.0.get(name).copied()
    }
}

fn complexity_json() -> Value {
    json!({
        "tiers": {
            "SIMPLE": "fast",
            "MEDIUM": "mid",
            "COMPLEX": "strong",
            "REASONING": ["deep", {"model_name": "deep2", "litellm_params": {"reasoning_effort": "high"}}]
        }
    })
}

fn parse(kind: RouterKind, config: Value) -> Result<RouterProfileConfig, ConfigIssue> {
    RouterProfileConfig::from_stored(kind, config)
}

fn complexity(patch: Value) -> RouterProfileConfig {
    let mut base = complexity_json();
    if let (Some(base), Some(patch)) = (base.as_object_mut(), patch.as_object()) {
        base.extend(patch.clone());
    }
    parse(RouterKind::Complexity, base).unwrap()
}

fn issues_of(
    config: &RouterProfileConfig,
    default_target: Option<&str>,
) -> Vec<(String, IssueCode)> {
    let ctx = ValidateCtx {
        default_target,
        groups: None,
    };
    match validate(config, &ctx) {
        Ok(()) => Vec::new(),
        Err(issues) => issues.into_iter().map(|i| (i.path, i.code)).collect(),
    }
}

fn has(issues: &[(String, IssueCode)], path: &str, code: IssueCode) -> bool {
    issues.iter().any(|(p, c)| p == path && *c == code)
}

fn semantic_json() -> Value {
    json!({
        "routes": [{"name": "code-model", "utterances": ["write a function"], "score_threshold": 0.4}],
        "embedding_model": "embedder"
    })
}

fn user(text: &str) -> Message {
    Message {
        role: Role::User,
        content: Some(Content::Text(text.to_owned())),
    }
}

#[test]
fn model_group_kind_smart_router_roundtrips_its_persisted_name() {
    assert_eq!(ModelGroupKind::SmartRouter.name(), "smart_router");
    assert_eq!(
        "smart_router".parse::<ModelGroupKind>(),
        Ok(ModelGroupKind::SmartRouter)
    );
    for kind in [
        RouterKind::Semantic,
        RouterKind::Complexity,
        RouterKind::Adaptive,
        RouterKind::Quality,
    ] {
        assert_eq!(kind.name().parse::<RouterKind>(), Ok(kind));
    }
}

#[test]
fn tier_params_reject_api_base_credentials_and_unknown_connection_fields() {
    for field in [
        "api_base",
        "api_key",
        "base_url",
        "api_version",
        "credential_name",
        "headers",
        "custom_llm_provider",
        "extra_body",
    ] {
        let mut config = complexity_json();
        config["tiers"]["SIMPLE"] = json!({"model_name": "fast", "litellm_params": {field: "x"}});
        let issue = parse(RouterKind::Complexity, config).unwrap_err();
        assert_eq!(issue.code, IssueCode::UnknownField, "{field}");
        assert_eq!(issue.path, "tiers.SIMPLE", "{field}");
    }
}

#[test]
fn tier_params_accept_the_whitelisted_reasoning_parameters_and_keep_their_values() {
    let mut config = complexity_json();
    config["tiers"]["SIMPLE"] = json!({"model_name": "fast", "litellm_params": {
        "reasoning_effort": "xhigh", "max_tokens": 512, "temperature": 0.25,
        "thinking": {"type": "enabled", "budget_tokens": 2048}
    }});
    let RouterProfileConfig::Complexity(parsed) = parse(RouterKind::Complexity, config).unwrap()
    else {
        panic!("complexity expected")
    };
    let Some(TierTarget::Object { model_name, params }) = parsed.tiers.get("SIMPLE") else {
        panic!("object target expected")
    };
    assert_eq!(model_name, "fast");
    assert_eq!(params.reasoning_effort, Some(ReasoningEffort::Xhigh));
    assert_eq!(params.max_tokens, Some(512));
    assert_eq!(params.temperature, Some(0.25));
    assert!(params.thinking.is_some());
}

#[test]
fn tier_param_values_are_range_checked_with_their_path() {
    let mut config = complexity_json();
    config["tiers"]["SIMPLE"] =
        json!({"model_name": "fast", "litellm_params": {"max_tokens": 0, "temperature": 2.5}});
    let issues = issues_of(&parse(RouterKind::Complexity, config).unwrap(), None);
    assert!(has(
        &issues,
        "tiers.SIMPLE.max_tokens",
        IssueCode::OutOfRange
    ));
    assert!(has(
        &issues,
        "tiers.SIMPLE.temperature",
        IssueCode::OutOfRange
    ));
}

#[test]
fn tier_pools_do_not_nest_and_reject_duplicate_members() {
    let mut config = complexity_json();
    config["tiers"]["SIMPLE"] = json!([["a"], "b"]);
    assert_eq!(
        parse(RouterKind::Complexity, config).unwrap_err().path,
        "tiers.SIMPLE"
    );

    let mut config = complexity_json();
    config["tiers"]["SIMPLE"] =
        json!(["a", {"model_name": "a", "litellm_params": {"max_tokens": 5}}]);
    let issues = issues_of(&parse(RouterKind::Complexity, config).unwrap(), None);
    assert!(has(&issues, "tiers.SIMPLE", IssueCode::Duplicate));
}

fn named(prefix: char, n: usize, chars: usize) -> String {
    let mut name = format!("{prefix}{n}");
    while name.chars().count() < chars {
        name.push('x');
    }
    name
}

fn definitions(names: Vec<String>) -> TierDefinitions {
    TierDefinitions(
        names
            .into_iter()
            .map(|name| TierDefinition {
                name,
                description: Some("a tier".to_owned()),
            })
            .collect(),
    )
}

#[test]
fn tier_definitions_cap_at_8_names_of_64_chars() {
    let eight: Vec<String> = (0..8).map(|n| named('t', n, 64)).collect();
    assert_eq!(definitions(eight.clone()).validate("d"), Vec::new());

    let nine: Vec<String> = (0..9).map(|n| named('t', n, 10)).collect();
    let issues = definitions(nine).validate("d");
    assert_eq!(issues.first().map(|i| i.code), Some(IssueCode::TooMany));

    let mut long = eight;
    long[3] = named('t', 3, 65);
    let issues = definitions(long).validate("d");
    assert_eq!(
        issues,
        vec![ConfigIssue {
            path: "d[3].name".to_owned(),
            code: IssueCode::TooLong
        }]
    );

    let issues = definitions(vec!["only".to_owned()]).validate("d");
    assert_eq!(issues.first().map(|i| i.code), Some(IssueCode::Missing));
}

#[test]
fn tier_definitions_need_unique_names_and_a_description_unless_built_in() {
    let defs = TierDefinitions(vec![
        TierDefinition {
            name: "Cheap".to_owned(),
            description: None,
        },
        TierDefinition {
            name: "cheap".to_owned(),
            description: Some("again".to_owned()),
        },
        TierDefinition {
            name: "SIMPLE".to_owned(),
            description: None,
        },
    ]);
    let issues: Vec<_> = defs
        .validate("d")
        .into_iter()
        .map(|i| (i.path, i.code))
        .collect();
    assert_eq!(
        issues,
        vec![
            ("d[0].description".to_owned(), IssueCode::Missing),
            ("d[1].name".to_owned(), IssueCode::Duplicate),
        ]
    );
}

#[test]
fn tier_target_may_not_be_a_smart_router_group() {
    let groups = Groups(BTreeMap::from([
        ("fast", ModelGroupKind::Exact),
        ("mid", ModelGroupKind::Exact),
        ("strong", ModelGroupKind::Exact),
        ("deep", ModelGroupKind::Exact),
        ("other-router", ModelGroupKind::SmartRouter),
        ("embedder", ModelGroupKind::Exact),
    ]));
    let check = |config: &RouterProfileConfig, default: Option<&str>| {
        let ctx = ValidateCtx {
            default_target: default,
            groups: Some(&groups),
        };
        validate(config, &ctx)
            .err()
            .unwrap_or_default()
            .into_iter()
            .map(|i| (i.path, i.code))
            .collect::<Vec<_>>()
    };

    let mut config = complexity_json();
    config["tiers"]["MEDIUM"] = json!("other-router");
    config["tiers"]["SIMPLE"] = json!(["fast", {"model_name": "other-router"}]);
    let issues = check(&parse(RouterKind::Complexity, config).unwrap(), None);
    assert!(has(&issues, "tiers.MEDIUM", IssueCode::NestedRouter));
    assert!(has(&issues, "tiers.SIMPLE", IssueCode::NestedRouter));
    assert!(has(&issues, "tiers.REASONING", IssueCode::UnknownGroup));

    let ok = complexity(
        json!({"tiers": {"SIMPLE": "fast", "MEDIUM": "mid", "COMPLEX": "strong", "REASONING": "deep"}}),
    );
    assert_eq!(check(&ok, None), Vec::new());
    assert!(has(
        &check(&ok, Some("other-router")),
        "default_target",
        IssueCode::NestedRouter
    ));

    let semantic = parse(
        RouterKind::Semantic,
        json!({"routes": [{"name": "other-router", "utterances": ["u"]}], "embedding_model": "embedder"}),
    )
    .unwrap();
    assert!(has(
        &check(&semantic, Some("fast")),
        "routes[0].name",
        IssueCode::NestedRouter
    ));

    let adaptive = parse(
        RouterKind::Adaptive,
        json!({"available_models": ["fast", "other-router"]}),
    )
    .unwrap();
    assert!(has(
        &check(&adaptive, None),
        "available_models[1]",
        IssueCode::NestedRouter
    ));

    let quality = parse(
        RouterKind::Quality,
        json!({"available_models": ["other-router"]}),
    )
    .unwrap();
    assert!(has(
        &check(&quality, Some("fast")),
        "available_models[0]",
        IssueCode::NestedRouter
    ));

    let compactor = complexity(json!({
        "tiers": {"SIMPLE": "fast", "MEDIUM": "mid", "COMPLEX": "strong", "REASONING": "deep"},
        "context_compaction": {"model": "other-router"}
    }));
    assert!(has(
        &check(&compactor, None),
        "context_compaction.model",
        IssueCode::NestedRouter
    ));
}

#[test]
fn last_user_text_joins_only_text_blocks_and_truncates_keeping_the_head() {
    let parts = Message {
        role: Role::User,
        content: Some(Content::Parts(vec![
            ContentPart::Text("alpha".to_owned()),
            ContentPart::Other,
            ContentPart::Text("beta".to_owned()),
        ])),
    };
    assert_eq!(last_user_text(&[parts], 100).as_deref(), Some("alpha beta"));

    let messages = [
        user("old question"),
        Message {
            role: Role::Other,
            content: Some(Content::Text("assistant reply".to_owned())),
        },
    ];
    assert_eq!(
        last_user_text(&messages, 100).as_deref(),
        Some("old question")
    );

    assert_eq!(
        last_user_text(&[user("abcdefghij")], 4).as_deref(),
        Some("abcd")
    );
    assert_eq!(
        last_user_text(&[user("héllo wörld")], 5).as_deref(),
        Some("héllo")
    );
    assert_eq!(
        last_user_text(&[user("short")], 2000).as_deref(),
        Some("short")
    );
}

#[test]
fn last_user_text_is_none_without_a_user_turn_or_without_text() {
    assert_eq!(last_user_text(&[], 10), None);
    let no_content = Message {
        role: Role::User,
        content: None,
    };
    assert_eq!(last_user_text(&[user("earlier"), no_content], 10), None);
    let only_images = Message {
        role: Role::User,
        content: Some(Content::Parts(vec![ContentPart::Other])),
    };
    assert_eq!(last_user_text(&[only_images], 10), None);
}

#[test]
fn validate_reports_every_issue_with_a_path_not_just_the_first() {
    let config = complexity(json!({
        "tiers": {
            "SIMPLE": {"model_name": "fast", "litellm_params": {"max_tokens": 0}},
            "MEDIUM": "",
            "COMPLEX": "strong",
            "REASONING": "deep"
        },
        "tier_boundaries": {"simple_medium": 0.5, "medium_complex": 0.2},
        "stall_escalation_window": 0,
        "match_threshold": 1.5,
        "keyword_tier_rules": [{"keywords": [" "], "tier": "NOPE"}],
        "dimension_weights": {"tokenCount": 0.1, "bogus": 0.2}
    }));
    let mut issues = issues_of(&config, None);
    issues.sort_by_key(|(path, code)| (path.clone(), code.name()));
    let mut expected = vec![
        ("tiers.SIMPLE.max_tokens".to_owned(), IssueCode::OutOfRange),
        ("tiers.MEDIUM".to_owned(), IssueCode::Blank),
        ("tier_boundaries".to_owned(), IssueCode::OutOfRange),
        ("stall_escalation_window".to_owned(), IssueCode::OutOfRange),
        ("match_threshold".to_owned(), IssueCode::OutOfRange),
        (
            "keyword_tier_rules[0].keywords".to_owned(),
            IssueCode::Blank,
        ),
        (
            "keyword_tier_rules[0].tier".to_owned(),
            IssueCode::UnknownTier,
        ),
        (
            "dimension_weights.bogus".to_owned(),
            IssueCode::UnknownField,
        ),
    ];
    expected.sort_by_key(|(path, code)| (path.clone(), code.name()));
    assert_eq!(issues, expected);
}

#[test]
fn each_kind_rejects_the_other_kinds_fields() {
    let semantic = semantic_json();
    let adaptive = json!({"available_models": ["a"]});
    let quality = json!({"available_models": ["a"], "complexity_to_quality": {"SIMPLE": 1}});
    let complexity = complexity_json();
    let cases = [
        (RouterKind::Semantic, adaptive.clone(), "available_models"),
        (RouterKind::Semantic, complexity.clone(), "tiers"),
        (RouterKind::Complexity, semantic.clone(), "routes"),
        (RouterKind::Complexity, quality.clone(), "available_models"),
        (RouterKind::Adaptive, complexity.clone(), "tiers"),
        (
            RouterKind::Adaptive,
            json!({"available_models": ["a"], "complexity_to_quality": {}}),
            "complexity_to_quality",
        ),
        (
            RouterKind::Quality,
            json!({"available_models": ["a"], "weights": {"quality": 1.0}}),
            "weights",
        ),
        (RouterKind::Quality, semantic, "routes"),
    ];
    for (kind, config, field) in cases {
        let mut merged = match kind {
            RouterKind::Semantic => semantic_json(),
            RouterKind::Complexity => complexity_json(),
            RouterKind::Adaptive | RouterKind::Quality => json!({"available_models": ["a"]}),
        };
        if let (Some(merged), Some(extra)) = (merged.as_object_mut(), config.as_object()) {
            merged.insert(
                field.to_owned(),
                extra.get(field).cloned().unwrap_or(Value::Null),
            );
        }
        let issue = parse(kind, merged).unwrap_err();
        assert_eq!(issue.code, IssueCode::UnknownField, "{kind:?} {field}");
        assert_eq!(issue.path, field, "{kind:?} {field}");
    }
}

#[test]
fn python_only_extension_points_are_not_fields() {
    for field in [
        "plugins",
        "classifier_plugin",
        "classifier_plugin_timeout_ms",
    ] {
        let mut config = complexity_json();
        config[field] = json!(null);
        assert_eq!(
            parse(RouterKind::Complexity, config).unwrap_err().code,
            IssueCode::UnknownField
        );
    }
}

#[test]
fn custom_classifier_has_no_implementation_and_is_refused() {
    let config = complexity(json!({"classifier_type": "custom"}));
    assert!(has(
        &issues_of(&config, None),
        "classifier_type",
        IssueCode::Unsupported
    ));
}

#[test]
fn semantic_needs_a_default_target_and_checks_routes() {
    let config = parse(RouterKind::Semantic, semantic_json()).unwrap();
    assert!(has(
        &issues_of(&config, None),
        "default_target",
        IssueCode::Missing
    ));
    assert!(has(
        &issues_of(&config, Some(" ")),
        "default_target",
        IssueCode::Missing
    ));
    assert_eq!(issues_of(&config, Some("fallback-model")), Vec::new());

    let bad = parse(
        RouterKind::Semantic,
        json!({
            "routes": [
                {"name": "a", "utterances": ["x"], "score_threshold": 1.5},
                {"name": "a", "utterances": []},
                {"name": " ", "utterances": [" "]}
            ],
            "embedding_model": "",
            "max_input_chars": 0
        }),
    )
    .unwrap();
    let issues = issues_of(&bad, Some("d"));
    assert!(has(
        &issues,
        "routes[0].score_threshold",
        IssueCode::OutOfRange
    ));
    assert!(has(&issues, "routes[1].name", IssueCode::Duplicate));
    assert!(has(&issues, "routes[1].utterances", IssueCode::Missing));
    assert!(has(&issues, "routes[2].name", IssueCode::Blank));
    assert!(has(&issues, "routes[2].utterances[0]", IssueCode::Blank));
    assert!(has(&issues, "embedding_model", IssueCode::Blank));
    assert!(has(&issues, "max_input_chars", IssueCode::OutOfRange));
}

#[test]
fn semantic_default_input_cap_is_2000_chars() {
    let RouterProfileConfig::Semantic(config) =
        parse(RouterKind::Semantic, semantic_json()).unwrap()
    else {
        panic!("semantic expected")
    };
    assert_eq!(config.max_input_chars, 2000);
}

#[test]
fn adaptive_weights_default_to_70_30_and_must_sum_to_one() {
    let RouterProfileConfig::Adaptive(config) = parse(
        RouterKind::Adaptive,
        json!({"available_models": ["a", "b"]}),
    )
    .unwrap() else {
        panic!("adaptive expected")
    };
    assert_eq!((config.weights.quality, config.weights.cost), (0.7, 0.3));
    let ok = RouterProfileConfig::Adaptive(config);
    assert_eq!(issues_of(&ok, None), Vec::new());
    assert!(has(
        &issues_of(&ok, Some("x")),
        "default_target",
        IssueCode::NotApplicable
    ));

    let off = parse(
        RouterKind::Adaptive,
        json!({"available_models": ["a", "a", ""], "weights": {"quality": 0.5, "cost": 0.4}}),
    )
    .unwrap();
    let issues = issues_of(&off, None);
    assert!(has(&issues, "weights", IssueCode::OutOfRange));
    assert!(has(&issues, "available_models[1]", IssueCode::Duplicate));
    assert!(has(&issues, "available_models[2]", IssueCode::Blank));
    let near = parse(
        RouterKind::Adaptive,
        json!({"available_models": ["a"], "weights": {"quality": 0.6, "cost": 0.4005}}),
    )
    .unwrap();
    assert_eq!(issues_of(&near, None), Vec::new());
}

#[test]
fn quality_defaults_map_complexity_to_one_through_four() {
    let RouterProfileConfig::Quality(config) =
        parse(RouterKind::Quality, json!({"available_models": ["a"]})).unwrap()
    else {
        panic!("quality expected")
    };
    let values: Vec<u8> = config.complexity_to_quality.values().copied().collect();
    assert_eq!(values, vec![1, 2, 3, 4]);

    let bad = parse(
        RouterKind::Quality,
        json!({"available_models": [], "complexity_to_quality": {"SIMPLE": 0, "NON_REASONING": 1}}),
    )
    .unwrap();
    let issues = issues_of(&bad, None);
    assert!(has(&issues, "available_models", IssueCode::Missing));
    assert!(has(
        &issues,
        "complexity_to_quality.SIMPLE",
        IssueCode::OutOfRange
    ));
    assert!(has(
        &issues,
        "complexity_to_quality.NON_REASONING",
        IssueCode::UnknownTier
    ));
}

fn llm_classifier() -> Value {
    json!({"model": "judge"})
}

#[test]
fn complexity_classifier_settings_require_their_classifier_type() {
    let table: Vec<(Value, &str, IssueCode)> = vec![
        (
            json!({"classifier_type": "llm"}),
            "classifier_llm_config",
            IssueCode::Missing,
        ),
        (
            json!({"classifier_llm_config": llm_classifier(), "classifier_type": "capability"}),
            "capability_classifier_config",
            IssueCode::Missing,
        ),
        (
            json!({"classifier_type": "oss_classifier"}),
            "opensource_classifier_config",
            IssueCode::Missing,
        ),
        (
            json!({"opensource_classifier_config": {"provider": "jev"}}),
            "opensource_classifier_config",
            IssueCode::NotApplicable,
        ),
        (
            json!({"capability_classifier_config": {"efficient_tier": "SIMPLE", "capable_tier": "REASONING", "base_threshold": 0.5}}),
            "capability_classifier_config",
            IssueCode::NotApplicable,
        ),
        (
            json!({"hybrid_boundary_margin": 0.1}),
            "hybrid_boundary_margin",
            IssueCode::NotApplicable,
        ),
        (
            json!({"classifier_type": "hybrid", "classifier_llm_config": llm_classifier()}),
            "hybrid_boundary_margin",
            IssueCode::Missing,
        ),
        (
            json!({"local_heuristic": "heuristic_v2"}),
            "local_heuristic",
            IssueCode::NotApplicable,
        ),
        (
            json!({"heuristic_first_max_tier": "SIMPLE"}),
            "heuristic_first_max_tier",
            IssueCode::NotApplicable,
        ),
        (
            json!({"classifier_type": "heuristic_first", "classifier_llm_config": llm_classifier()}),
            "heuristic_first_max_tier",
            IssueCode::Missing,
        ),
        (
            json!({"classifier_type": "heuristic_first", "classifier_llm_config": llm_classifier(), "heuristic_first_max_tier": "REASONING"}),
            "heuristic_first_max_tier",
            IssueCode::OutOfRange,
        ),
        (
            json!({"classifier_type": "heuristic_first", "classifier_llm_config": llm_classifier(), "heuristic_first_max_tier": "HUGE"}),
            "heuristic_first_max_tier",
            IssueCode::UnknownTier,
        ),
        (
            json!({"fallback_tier": "SIMPLE"}),
            "fallback_tier",
            IssueCode::NotApplicable,
        ),
        (
            json!({"classification_prompt": "be brief"}),
            "classification_prompt",
            IssueCode::NotApplicable,
        ),
        (
            json!({
                "classifier_type": "llm",
                "classifier_llm_config": {"model": "judge", "system_prompt": "x", "classification_rubric": "chat"}
            }),
            "classifier_llm_config.classification_rubric",
            IssueCode::Conflict,
        ),
        (
            json!({"classifier_type": "llm", "classifier_llm_config": {"model": "judge", "system_prompt": "x"}, "classification_examples": "e"}),
            "classification_examples",
            IssueCode::Conflict,
        ),
        (
            json!({"classifier_type": "llm", "classifier_llm_config": llm_classifier(), "classification_prompt": "  "}),
            "classification_prompt",
            IssueCode::Blank,
        ),
    ];
    for (patch, path, code) in table {
        let issues = issues_of(&complexity(patch.clone()), None);
        assert!(has(&issues, path, code), "{patch}: {issues:?}");
    }
}

#[test]
fn complexity_feature_gates_follow_the_reference_validators() {
    let table: Vec<(Value, &str, IssueCode)> = vec![
        (
            json!({"semantic_keyword_matching": true}),
            "embedding_model",
            IssueCode::Missing,
        ),
        (
            json!({"semantic_keyword_matching": true, "embedding_model": "e"}),
            "keyword_tier_rules",
            IssueCode::Missing,
        ),
        (
            json!({"stall_escalation_enabled": true, "session_affinity": true}),
            "stall_escalation_enabled",
            IssueCode::Conflict,
        ),
        (
            json!({"stall_escalation_enabled": true, "classification_mode": "user_turn"}),
            "stall_escalation_enabled",
            IssueCode::Conflict,
        ),
        (
            json!({"stall_escalation_enabled": true, "stall_escalation_window": 2, "stall_escalation_repeat_threshold": 3}),
            "stall_escalation_repeat_threshold",
            IssueCode::OutOfRange,
        ),
        (
            json!({"stall_escalation_repeat_threshold": 1}),
            "stall_escalation_repeat_threshold",
            IssueCode::OutOfRange,
        ),
        (
            json!({"plan_mode_min_tier": "HUGE"}),
            "plan_mode_min_tier",
            IssueCode::UnknownTier,
        ),
        (
            json!({"context_window_escalation_buffer": 0.0}),
            "context_window_escalation_buffer",
            IssueCode::OutOfRange,
        ),
        (
            json!({"context_compaction": {"trigger_ratio": 1.0}}),
            "context_compaction.trigger_ratio",
            IssueCode::OutOfRange,
        ),
        (
            json!({"context_compaction": {"max_tokens": 511}}),
            "context_compaction.max_tokens",
            IssueCode::OutOfRange,
        ),
        (
            json!({"reminder_markers": []}),
            "reminder_markers",
            IssueCode::Missing,
        ),
        (
            json!({"reminder_markers": [{"open": "<a>", "close": "<A>"}]}),
            "reminder_markers[0]",
            IssueCode::Invalid,
        ),
        (
            json!({"tier_labels": {"SIMPLE": "MEDIUM"}}),
            "tier_labels.SIMPLE",
            IssueCode::Conflict,
        ),
        (
            json!({"tier_labels": {"SIMPLE": "Cheap", "MEDIUM": "cheap"}}),
            "tier_labels",
            IssueCode::Duplicate,
        ),
        (
            json!({"enable_non_reasoning_tier": true}),
            "classifier_type",
            IssueCode::Conflict,
        ),
        (
            json!({"enable_non_reasoning_tier": true, "classifier_type": "llm", "classifier_llm_config": llm_classifier()}),
            "tiers.NON_REASONING",
            IssueCode::TierUnconfigured,
        ),
        (
            json!({"tiers": {"SIMPLE": "a", "MEDIUM": "b", "COMPLEX": "c", "REASONING": "d", "NON_REASONING": "e"}}),
            "tiers.NON_REASONING",
            IssueCode::UnknownTier,
        ),
        (
            json!({"adaptive": true, "tiers": {"SIMPLE": []}}),
            "tiers.SIMPLE",
            IssueCode::TierUnconfigured,
        ),
        (
            json!({"adaptive_weights": {"quality": 0.9, "cost": 0.9}}),
            "adaptive_weights",
            IssueCode::OutOfRange,
        ),
        (
            json!({"tier_distance_penalty": -0.1}),
            "tier_distance_penalty",
            IssueCode::OutOfRange,
        ),
        (
            json!({"heuristic_v2_success_threshold": 1.5}),
            "heuristic_v2_success_threshold",
            IssueCode::OutOfRange,
        ),
        (
            json!({"keyword_tier_rules": [{"keywords": ["x"], "tier": "simple"}]}),
            "keyword_tier_rules[0].tier",
            IssueCode::UnknownTier,
        ),
    ];
    for (patch, path, code) in table {
        let issues = issues_of(&complexity(patch.clone()), None);
        assert!(has(&issues, path, code), "{patch}: {issues:?}");
    }
}

#[test]
fn custom_tier_sets_need_an_llm_class_classifier_and_a_fallback_tier() {
    let defs = json!([
        {"name": "public", "description": "no sensitive data"},
        {"name": "private", "description": "sensitive data"}
    ]);
    let tiers = json!({"public": "a", "private": "b"});
    let base = json!({"tiers": tiers, "tier_definitions": defs});
    let heuristic = complexity(base.clone());
    assert!(has(
        &issues_of(&heuristic, None),
        "classifier_type",
        IssueCode::Conflict
    ));

    let mut llm = base.clone();
    llm["classifier_type"] = json!("llm");
    llm["classifier_llm_config"] = llm_classifier();
    let no_fallback = complexity(llm.clone());
    assert!(has(
        &issues_of(&no_fallback, None),
        "fallback_tier",
        IssueCode::Missing
    ));

    llm["fallback_tier"] = json!("public");
    assert_eq!(issues_of(&complexity(llm.clone()), None), Vec::new());

    llm["fallback_tier"] = json!("elsewhere");
    assert!(has(
        &issues_of(&complexity(llm.clone()), None),
        "fallback_tier",
        IssueCode::UnknownTier
    ));

    llm["fallback_tier"] = json!("public");
    llm["tiers"] = json!({"public": "a"});
    let issues = issues_of(&complexity(llm.clone()), None);
    assert!(has(&issues, "tiers.private", IssueCode::TierUnconfigured));

    llm["tiers"] = json!({"public": "a", "private": "b", "extra": "c"});
    assert!(has(
        &issues_of(&complexity(llm.clone()), None),
        "tiers.extra",
        IssueCode::UnknownTier
    ));

    llm["tiers"] = tiers;
    llm["session_affinity"] = json!(true);
    llm["tier_labels"] = json!({"SIMPLE": "Cheap"});
    let issues = issues_of(&complexity(llm), None);
    assert!(has(&issues, "session_affinity", IssueCode::Conflict));
    assert!(has(&issues, "tier_labels", IssueCode::Conflict));
}

#[test]
fn capability_classifier_checks_tier_order_thresholds_and_prompt_policy() {
    let capability = |patch: Value| {
        let mut cfg =
            json!({"efficient_tier": "SIMPLE", "capable_tier": "REASONING", "base_threshold": 0.5});
        if let (Some(cfg), Some(patch)) = (cfg.as_object_mut(), patch.as_object()) {
            cfg.extend(patch.clone());
        }
        complexity(json!({
            "classifier_type": "capability",
            "classifier_llm_config": llm_classifier(),
            "capability_classifier_config": cfg
        }))
    };
    assert_eq!(issues_of(&capability(json!({})), None), Vec::new());
    let path = "capability_classifier_config";
    let swapped = issues_of(
        &capability(json!({"efficient_tier": "REASONING", "capable_tier": "SIMPLE"})),
        None,
    );
    assert!(has(
        &swapped,
        &format!("{path}.capable_tier"),
        IssueCode::OutOfRange
    ));
    let steps = issues_of(
        &capability(json!({"base_threshold": 0.8, "threshold_step": 0.15})),
        None,
    );
    assert!(has(
        &steps,
        &format!("{path}.threshold_step"),
        IssueCode::OutOfRange
    ));
    let edge = issues_of(
        &capability(json!({"base_threshold": 0.8, "threshold_step": 0.1})),
        None,
    );
    assert_eq!(edge, Vec::new());
    let cal = issues_of(
        &capability(json!({"calibration": {"version": " v1", "slope": 21.0, "intercept": 0.0}})),
        None,
    );
    assert!(has(
        &cal,
        &format!("{path}.calibration.version"),
        IssueCode::Invalid
    ));
    assert!(has(
        &cal,
        &format!("{path}.calibration.slope"),
        IssueCode::OutOfRange
    ));
    let unknown = issues_of(&capability(json!({"capable_tier": "HUGE"})), None);
    assert!(has(
        &unknown,
        &format!("{path}.capable_tier"),
        IssueCode::UnknownTier
    ));

    let prompt = complexity(json!({
        "classifier_type": "capability",
        "classification_prompt": "x",
        "classifier_fallback": "default_model",
        "classifier_llm_config": {"model": "judge", "classification_rubric": "chat"},
        "capability_classifier_config": {"efficient_tier": "SIMPLE", "capable_tier": "REASONING", "base_threshold": 0.5}
    }));
    let issues = issues_of(&prompt, None);
    assert!(has(
        &issues,
        "classification_prompt",
        IssueCode::NotApplicable
    ));
    assert!(has(
        &issues,
        "classifier_llm_config",
        IssueCode::NotApplicable
    ));
    assert!(has(&issues, "classifier_fallback", IssueCode::Conflict));
}

#[test]
fn llm_v2_needs_two_distinct_single_model_tiers_and_profiles() {
    let v2 = |patch: Value| {
        let mut cfg = json!({
            "efficient_profile_preset": "p1", "capable_profile": "strong model",
            "harness_preset": "h1", "max_quality_gap": 0.1
        });
        if let (Some(cfg), Some(patch)) = (cfg.as_object_mut(), patch.as_object()) {
            cfg.extend(patch.clone());
        }
        complexity(json!({
            "classifier_type": "llm_v2",
            "classifier_llm_config": llm_classifier(),
            "tiers": {"SIMPLE": "small", "REASONING": "big"},
            "llm_v2_config": cfg
        }))
    };
    assert_eq!(issues_of(&v2(json!({})), None), Vec::new());
    let missing = issues_of(&v2(json!({"harness_preset": null, "harness": null})), None);
    assert!(has(&missing, "llm_v2_config.harness", IssueCode::Missing));
    let gap = issues_of(&v2(json!({"max_quality_gap": 1.5})), None);
    assert!(has(
        &gap,
        "llm_v2_config.max_quality_gap",
        IssueCode::OutOfRange
    ));
    let order = issues_of(
        &v2(json!({"efficient_tier": "REASONING", "capable_tier": "SIMPLE"})),
        None,
    );
    assert!(has(
        &order,
        "llm_v2_config.efficient_tier",
        IssueCode::OutOfRange
    ));

    let same = complexity(json!({
        "classifier_type": "llm_v2",
        "classifier_llm_config": llm_classifier(),
        "tiers": {"SIMPLE": "one", "REASONING": "one"},
        "llm_v2_config": {"efficient_profile": "a", "capable_profile": "b", "harness": "h", "max_quality_gap": 0.1}
    }));
    assert!(has(&issues_of(&same, None), "tiers", IssueCode::Conflict));
    let extra = complexity(json!({
        "classifier_type": "llm_v2",
        "classifier_llm_config": llm_classifier(),
        "tiers": {"SIMPLE": "a", "MEDIUM": "m", "REASONING": "b"},
        "llm_v2_config": {"efficient_profile": "a", "capable_profile": "b", "harness": "h", "max_quality_gap": 0.1}
    }));
    assert!(has(&issues_of(&extra, None), "tiers", IssueCode::Conflict));
}

#[test]
fn oss_classifier_checks_provider_model_and_accepts_the_jev_aliases() {
    let ok = complexity(json!({
        "classifier_type": "jev",
        "jev_classifier_config": {"provider": "typesafe"}
    }));
    let RouterProfileConfig::Complexity(parsed) = &ok else {
        panic!("complexity expected")
    };
    assert_eq!(parsed.classifier_type, ClassifierType::OssClassifier);
    assert_eq!(issues_of(&ok, None), Vec::new());

    let table: Vec<(Value, &str, IssueCode)> = vec![
        (
            json!({"provider": "laya"}),
            "opensource_classifier_config.model",
            IssueCode::Missing,
        ),
        (
            json!({"provider": "databricks", "model": "a/b"}),
            "opensource_classifier_config.model",
            IssueCode::Invalid,
        ),
        (
            json!({"timeout_ms": 0}),
            "opensource_classifier_config.timeout_ms",
            IssueCode::OutOfRange,
        ),
        (
            json!({"instructions": " "}),
            "opensource_classifier_config.instructions",
            IssueCode::Blank,
        ),
    ];
    for (cfg, path, code) in table {
        let config = complexity(
            json!({"classifier_type": "oss_classifier", "opensource_classifier_config": cfg}),
        );
        let issues = issues_of(&config, None);
        assert!(has(&issues, path, code), "{cfg}: {issues:?}");
    }

    let mut connection = complexity_json();
    connection["classifier_type"] = json!("oss_classifier");
    connection["opensource_classifier_config"] = json!({"api_base": "https://x", "api_key": "k"});
    assert_eq!(
        parse(RouterKind::Complexity, connection).unwrap_err().code,
        IssueCode::UnknownField
    );
}

#[test]
fn custom_dimensions_are_shape_checked_and_cannot_shadow_built_ins() {
    let dim = |name: &str, patterns: Value| json!({"name": name, "weight": 0.1, "keywords": ["k"], "patterns": patterns});
    let ok = complexity(json!({"custom_dimensions": [dim("legal", json!(["^contract\\b"]))]}));
    assert_eq!(issues_of(&ok, None), Vec::new());

    let bad = complexity(json!({"custom_dimensions": [
        dim("legal", json!(["(unclosed"])),
        dim("Legal", json!([])),
        dim("codePresence", json!([])),
        dim("1bad", json!([]))
    ]}));
    let issues = issues_of(&bad, None);
    assert!(has(
        &issues,
        "custom_dimensions[0].patterns[0]",
        IssueCode::Invalid
    ));
    assert!(has(
        &issues,
        "custom_dimensions[1].name",
        IssueCode::Duplicate
    ));
    assert!(has(
        &issues,
        "custom_dimensions[2].name",
        IssueCode::Duplicate
    ));
    assert!(has(
        &issues,
        "custom_dimensions[3].name",
        IssueCode::Invalid
    ));

    let v2 = complexity(json!({
        "classifier_type": "heuristic_v2",
        "custom_dimensions": [dim("legal", json!([]))]
    }));
    assert!(has(
        &issues_of(&v2, None),
        "custom_dimensions",
        IssueCode::Conflict
    ));

    let many: Vec<Value> = (0..17).map(|n| dim(&format!("d{n}"), json!([]))).collect();
    let too_many = complexity(json!({"custom_dimensions": many}));
    assert!(has(
        &issues_of(&too_many, None),
        "custom_dimensions",
        IssueCode::TooMany
    ));
}

#[test]
fn stored_documents_roundtrip_with_defaults_filled() {
    let inputs = [
        (RouterKind::Semantic, semantic_json()),
        (RouterKind::Adaptive, json!({"available_models": ["a"]})),
        (RouterKind::Quality, json!({"available_models": ["a"]})),
        (RouterKind::Complexity, complexity_json()),
        (
            RouterKind::Complexity,
            json!({
                "tiers": {"SIMPLE": "a"}, "max_tokens_from_tier_model": "clamp",
                "context_compaction": false, "classifier_type": "heuristic_v2"
            }),
        ),
    ];
    for (kind, input) in inputs {
        let parsed = parse(kind, input).unwrap();
        let stored = parsed.to_stored().unwrap();
        let again = parse(kind, stored.clone()).unwrap();
        assert_eq!(again, parsed, "{kind:?}");
        assert_eq!(again.to_stored().unwrap(), stored, "{kind:?}");
        assert_eq!(parsed.kind(), kind);
    }
}

#[test]
fn complexity_defaults_match_the_reference_config() {
    let RouterProfileConfig::Complexity(c) =
        parse(RouterKind::Complexity, complexity_json()).unwrap()
    else {
        panic!("complexity expected")
    };
    assert_eq!(
        (
            c.tier_boundaries.simple_medium,
            c.tier_boundaries.medium_complex,
            c.tier_boundaries.complex_reasoning
        ),
        (0.15, 0.35, 0.60)
    );
    assert_eq!(
        (c.token_thresholds.simple, c.token_thresholds.complex),
        (15, 400)
    );
    assert_eq!(c.dimension_weights.len(), 7);
    assert_eq!(
        (c.adaptive_weights.quality, c.adaptive_weights.cost),
        (0.3, 0.7)
    );
    assert_eq!(c.tier_distance_penalty, 0.5);
    assert_eq!(c.classifier_context_window_size, 3);
    assert_eq!(c.classifier_context_budget_chars, 8000);
    assert_eq!(c.stall_escalation_window, 6);
    assert_eq!(c.stall_escalation_repeat_threshold, 3);
    assert_eq!(c.session_affinity_ttl_seconds, 3600);
    assert_eq!(c.cache_aware_routing_output_tokens, 1024);
    assert_eq!(c.cache_aware_routing_timeout_ms, 2000);
    assert!(c.route_housekeeping_to_cheapest_tier);
    assert!(c.deployment_affinity);
    let compaction = c.context_compaction.as_ref().unwrap();
    assert_eq!(
        (compaction.trigger_ratio, compaction.max_tokens),
        (0.9, 4096)
    );
    assert_eq!(
        c.max_tokens_from_tier_model,
        litellm_domain::smart_routing::profile::MaxTokensFromTier::On
    );
}

#[test]
fn empty_tier_params_are_the_default_and_a_tier_can_be_a_bare_model() {
    assert!(TierParams::default().is_empty());
    let RouterProfileConfig::Complexity(c) =
        parse(RouterKind::Complexity, complexity_json()).unwrap()
    else {
        panic!("complexity expected")
    };
    assert_eq!(
        c.tiers.get("SIMPLE"),
        Some(&TierTarget::Model("fast".to_owned()))
    );
    assert_eq!(
        c.tiers.get("REASONING").map(TierTarget::model_names),
        Some(vec!["deep", "deep2"])
    );
}

fn capabilities_of(extra: Value) -> Vec<&'static str> {
    let mut config = complexity_json();
    for (key, value) in extra.as_object().unwrap() {
        config[key] = value.clone();
    }
    RouterProfileConfig::from_stored(RouterKind::Complexity, config)
        .unwrap()
        .licensed_capabilities()
        .into_iter()
        .collect()
}

#[test]
fn a_default_profile_uses_no_licensed_capability() {
    assert!(capabilities_of(json!({})).is_empty());
    for stated_default in [
        json!({"classifier_type": "heuristic"}),
        json!({"dimension_weights": {
            "tokenCount": 0.10, "codePresence": 0.30, "reasoningMarkers": 0.25,
            "technicalTerms": 0.25, "simpleIndicators": 0.05, "multiStepPatterns": 0.03,
            "questionComplexity": 0.02
        }}),
        json!({"token_thresholds": {"simple": 15, "complex": 400}}),
        json!({"classifier_type": "heuristic_first", "local_heuristic": "heuristic"}),
    ] {
        assert!(
            capabilities_of(stated_default.clone()).is_empty(),
            "{stated_default}"
        );
    }
}

#[test]
fn every_path_to_the_heuristic_v2_classifier_is_a_licensed_capability() {
    for (path, extra) in [
        ("classifier", json!({"classifier_type": "heuristic_v2"})),
        (
            "heuristic_first local",
            json!({"classifier_type": "heuristic_first", "local_heuristic": "heuristic_v2"}),
        ),
        (
            "hybrid local",
            json!({"classifier_type": "hybrid", "local_heuristic": "heuristic_v2"}),
        ),
        (
            "success threshold",
            json!({"heuristic_v2_success_threshold": 0.5}),
        ),
    ] {
        assert_eq!(capabilities_of(extra), ["heuristic_v2"], "{path}");
    }
}

#[test]
fn every_path_to_the_capability_and_llm_v2_classifiers_is_a_licensed_capability() {
    let capability = json!({
        "efficient_tier": "SIMPLE", "capable_tier": "COMPLEX", "base_threshold": 0.5
    });
    assert_eq!(
        capabilities_of(json!({"classifier_type": "capability"})),
        ["capability"]
    );
    assert_eq!(
        capabilities_of(json!({"capability_classifier_config": capability})),
        ["capability"]
    );
    assert_eq!(
        capabilities_of(json!({"classifier_type": "llm_v2"})),
        ["llm_v2"]
    );
    // `max_quality_gap` has no default, so a stored llm_v2 configuration states it.
    let llm_v2 = json!({
        "efficient_profile": "e", "capable_profile": "c", "harness": "h", "max_quality_gap": 0.1
    });
    assert_eq!(
        capabilities_of(json!({"llm_v2_config": llm_v2})),
        ["llm_v2"]
    );
}

#[test]
fn every_customization_of_the_heuristic_is_a_licensed_capability() {
    for (path, extra) in [
        ("simple keywords", json!({"simple_keywords": ["hi"]})),
        ("code keywords", json!({"code_keywords": ["fn"]})),
        ("reasoning keywords", json!({"reasoning_keywords": ["why"]})),
        ("technical keywords", json!({"technical_keywords": ["tcp"]})),
        (
            "custom technical keywords",
            json!({"custom_technical_keywords": ["tcp"]}),
        ),
        (
            "custom dimensions",
            json!({"custom_dimensions": [{"name": "legal", "keywords": ["contract"], "weight": 0.1}]}),
        ),
        (
            "dimension weights",
            json!({"dimension_weights": {"tokenCount": 0.15, "codePresence": 0.25}}),
        ),
        (
            "tier boundaries",
            json!({"tier_boundaries": {"simple_medium": 0.1, "medium_complex": 0.4, "complex_reasoning": 0.7}}),
        ),
        (
            "token thresholds",
            json!({"token_thresholds": {"simple": 10}}),
        ),
        ("tier labels", json!({"tier_labels": {"SIMPLE": "easy"}})),
        (
            "classification prompt",
            json!({"classification_prompt": "rate it"}),
        ),
        (
            "classification examples",
            json!({"classification_examples": "a => b"}),
        ),
        (
            "reasoning override",
            json!({"reasoning_override_min_score": 0.5}),
        ),
    ] {
        let found = capabilities_of(extra);
        assert!(found.contains(&"customization"), "{path}: {found:?}");
    }
}

#[test]
fn other_kinds_use_no_licensed_capability() {
    let quality =
        RouterProfileConfig::from_stored(RouterKind::Quality, json!({"available_models": ["a"]}));
    if let Ok(config) = quality {
        assert!(config.licensed_capabilities().is_empty());
    }
}
