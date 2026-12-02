//! Complexity scoring, the trained tier predictor, calibration, Fuse and custom dimensions. The
//! expected numbers are worked by hand from the formulas of the reference scorer
//! (`litellm/router_strategy/complexity_router/complexity_router.py` `_score_and_classify`,
//! `tier_predictor.py` `_probability`, `llm_v2.py` `classify`).

use std::time::{Duration, Instant};

use litellm_domain::smart_routing::adaptive::request_type::RequestType;
use litellm_domain::smart_routing::complexity::calibration::sigmoid;
use litellm_domain::smart_routing::complexity::custom_dims::{
    self, DimIssue, Refusal, compile, pattern_work,
};
use litellm_domain::smart_routing::complexity::fuse::{
    ProfileKind, VerdictError, decide, parse_verdict, presets, resolve_profile,
};
use litellm_domain::smart_routing::complexity::heuristic_v1::{
    HeuristicCfg, classify, near_boundary, score, tier_of,
};
use litellm_domain::smart_routing::complexity::keywords::KeywordMatcher;
use litellm_domain::smart_routing::complexity::tier_predictor::{
    ArtifactError, TierArtifact, cohort_patterns_compiled, embedded, embedded_artifact_sha256,
    similarity_cohort,
};
use litellm_domain::smart_routing::complexity::{DimensionScore, embedded_data_versions};
use litellm_domain::smart_routing::profile::{
    ComplexityTier, CustomDimension, LlmV2Cfg, RouterKind, RouterProfileConfig, TierBoundaries,
};
use serde_json::{Value, json};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

fn built_in() -> HeuristicCfg {
    HeuristicCfg::built_in().unwrap()
}

fn profile(patch: Value) -> HeuristicCfg {
    let mut base = json!({"tiers": {
        "SIMPLE": "fast", "MEDIUM": "mid", "COMPLEX": "strong", "REASONING": "deep"
    }});
    if let (Some(base), Some(patch)) = (base.as_object_mut(), patch.as_object()) {
        base.extend(patch.clone());
    }
    match RouterProfileConfig::from_stored(RouterKind::Complexity, base).unwrap() {
        RouterProfileConfig::Complexity(cfg) => HeuristicCfg::from_profile(&cfg).unwrap(),
        other => panic!("not a complexity profile: {other:?}"),
    }
}

fn dim<'a>(dims: &'a [DimensionScore], name: &str) -> &'a DimensionScore {
    dims.iter().find(|d| d.name == name).unwrap()
}

fn padded(prefix: &str) -> String {
    format!("{prefix}{}", "z".repeat(80))
}

#[test]
fn heuristic_v1_each_dimension_threshold_edges() {
    let cfg = built_in();
    // 59 characters are 14 tokens (under 15): short, -1 times weight 0.10.
    let short = score(&"x".repeat(59), &cfg);
    assert_eq!(dim(&short.dims, "tokenCount").score, -1.0);
    assert!(close(short.total, -0.10));
    // 60 characters are 15 tokens: no signal.
    assert_eq!(
        dim(&score(&"x".repeat(60), &cfg).dims, "tokenCount").score,
        0.0
    );
    // 1600 characters are 400 tokens: not over 400. 1604 are 401: long, +1.
    assert_eq!(
        dim(&score(&"x".repeat(1600), &cfg).dims, "tokenCount").score,
        0.0
    );
    let long = score(&"x".repeat(1604), &cfg);
    assert_eq!(dim(&long.dims, "tokenCount").score, 1.0);
    assert!(close(long.total, 0.10));

    // codePresence (1,2) -> (0, 0.5, 1.0): "api" alone is 0.5, "api" and "endpoint" is 1.0.
    let one = score(&padded("use the api "), &cfg);
    assert_eq!(dim(&one.dims, "codePresence").score, 0.5);
    assert!(close(one.total, 0.15));
    let two = score(&padded("use the api endpoint "), &cfg);
    assert_eq!(dim(&two.dims, "codePresence").score, 1.0);
    assert!(close(two.total, 0.30));

    // technicalTerms (2,4): one term is 0, two terms 0.5.
    let technical = score(&padded("latency "), &cfg);
    assert_eq!(dim(&technical.dims, "technicalTerms").score, 0.0);
    let technical = score(&padded("latency throughput "), &cfg);
    assert_eq!(dim(&technical.dims, "technicalTerms").score, 0.5);
    assert!(close(technical.total, 0.125));

    // simpleIndicators (1,2) -> (0, -1, -1) at weight 0.05.
    let simple = score(&padded("hello "), &cfg);
    assert_eq!(dim(&simple.dims, "simpleIndicators").score, -1.0);
    assert!(close(simple.total, -0.05));

    // multiStepPatterns is 0.5 at weight 0.03; questionComplexity needs more than three marks.
    let steps = score(&padded("first do a then b "), &cfg);
    assert_eq!(dim(&steps.dims, "multiStepPatterns").score, 0.5);
    assert!(close(steps.total, 0.015));
    let three = score(&padded("???"), &cfg);
    assert_eq!(dim(&three.dims, "questionComplexity").score, 0.0);
    let four = score(&padded("????"), &cfg);
    assert_eq!(dim(&four.dims, "questionComplexity").score, 0.5);
    assert!(close(four.total, 0.01));
}

#[test]
fn default_weights_are_not_normalised() {
    // Every built-in dimension firing at once keeps the plain weighted sum, here more than 1 is
    // impossible only because the defaults add up to 1.0; a profile that doubles one weight
    // changes the total by exactly that weight and nothing rescales it.
    let cfg = profile(json!({"dimension_weights": {
        "tokenCount": 0.10, "codePresence": 0.60, "reasoningMarkers": 0.25,
        "technicalTerms": 0.25, "simpleIndicators": 0.05,
        "multiStepPatterns": 0.03, "questionComplexity": 0.02
    }}));
    let scored = score(&padded("use the api endpoint "), &cfg);
    assert!(close(scored.total, 0.60));
}

#[test]
fn keyword_matching_word_boundary_phrase_and_cjk_substring() {
    let word = KeywordMatcher::new("api").unwrap();
    assert!(word.matches("an api call"));
    assert!(!word.matches("the capital"));
    let error = KeywordMatcher::new("error").unwrap();
    assert!(!error.matches("terrorism"));
    let phrase = KeywordMatcher::new("machine learning").unwrap();
    assert!(phrase.matches("amachine learningb"));
    let cjk = KeywordMatcher::new("发票").unwrap();
    assert!(cjk.matches("我需要开发票"));
    // A keyword is compared lowercased.
    assert!(KeywordMatcher::new("API").unwrap().matches("an api call"));
    // A keyword with no CJK keeps word boundaries whatever script the prompt is in.
    assert!(!word.matches("发api票"));
}

#[test]
fn tier_boundaries_are_strict_less_than() {
    let b = TierBoundaries::default();
    assert_eq!(tier_of(0.1499, &b), ComplexityTier::Simple);
    assert_eq!(tier_of(0.15, &b), ComplexityTier::Medium);
    assert_eq!(tier_of(0.3499, &b), ComplexityTier::Medium);
    assert_eq!(tier_of(0.35, &b), ComplexityTier::Complex);
    assert_eq!(tier_of(0.5999, &b), ComplexityTier::Complex);
    assert_eq!(tier_of(0.60, &b), ComplexityTier::Reasoning);
    assert_eq!(tier_of(-3.0, &b), ComplexityTier::Simple);
    assert!(near_boundary(0.169, &b, 0.02));
    assert!(!near_boundary(0.17, &b, 0.0199));
}

#[test]
fn reasoning_override_needs_two_hits_and_the_min_score() {
    let cfg = built_in();
    // Two reasoning markers: 1.0 times 0.25 is 0.25, above the unset floor (the 0.15 boundary).
    let (scored, classified) = classify(&padded("step by step evaluate "), &cfg);
    assert_eq!(scored.reasoning_hits, 2);
    assert!(close(scored.total, 0.25));
    assert_eq!(classified.tier, ComplexityTier::Reasoning);
    assert!(classified.reasoning_override);

    // One marker is 0.7 times 0.25 = 0.175: no override, the boundaries put it in MEDIUM.
    let (scored, classified) = classify(&padded("evaluate "), &cfg);
    assert_eq!(scored.reasoning_hits, 1);
    assert!(close(scored.total, 0.175));
    assert_eq!(classified.tier, ComplexityTier::Medium);
    assert!(!classified.reasoning_override);

    // A floor of 0.3 holds back the override of the 0.25 score.
    let high_floor = profile(json!({"reasoning_override_min_score": 0.3}));
    let (_, classified) = classify(&padded("step by step evaluate "), &high_floor);
    assert_eq!(classified.tier, ComplexityTier::Medium);
    assert!(!classified.reasoning_override);

    // An explicit floor of 0 is a real floor, not an absent one.
    let zero = profile(json!({"reasoning_override_min_score": 0.0}));
    let (_, classified) = classify(&padded("step by step evaluate "), &zero);
    assert!(classified.reasoning_override);
}

fn artifact_json(extra: Value) -> String {
    let mut base = json!({
        "schema_version": 1,
        "global_statistics": [
            {"tier": 1, "successes": 6.0, "observations": 8.0},
            {"tier": 2, "successes": 8.0, "observations": 8.0},
            {"tier": 3, "successes": 0.0, "observations": 1.0},
            {"tier": 4, "successes": 1.0, "observations": 1.0}
        ]
    });
    if let (Some(base), Some(extra)) = (base.as_object_mut(), extra.as_object()) {
        base.extend(extra.clone());
    }
    base.to_string()
}

#[test]
fn tier_predictor_shrinkage_formulas_and_monotone_cumulative_max() {
    // Global means (s+1)/(n+2): 7/10, 9/10, 1/3, 2/3; the running maximum makes them
    // 0.7, 0.9, 0.9, 0.9.
    let global = TierArtifact::parse(&artifact_json(json!({}))).unwrap();
    let p = global.predict("hello", RequestType::General, None);
    assert!(close(p.probabilities[0], 0.7));
    assert!(close(p.probabilities[1], 0.9));
    assert!(close(p.probabilities[2], 0.9));
    assert!(close(p.probabilities[3], 0.9));
    assert_eq!(p.required_tier, 2);
    assert_eq!(
        global
            .predict("hello", RequestType::General, Some(0.5))
            .required_tier,
        1
    );

    // The request type's counts, prior mass 200: (20 + 200 * 0.7) / (20 + 200) = 160 / 220.
    let domain = TierArtifact::parse(&artifact_json(json!({
        "domain_statistics": [
            {"tier": 1, "successes": 20.0, "observations": 20.0, "request_type": "general"}
        ]
    })))
    .unwrap();
    let p = domain.predict("hello", RequestType::General, None);
    assert!(close(p.probabilities[0], 160.0 / 220.0));
    // Another request type keeps the global rate.
    let p = domain.predict("hello", RequestType::Writing, None);
    assert!(close(p.probabilities[0], 0.7));

    // The cohort's counts, prior mass 20: (0 + 20 * 160/220) / (20 + 20).
    let cohort = TierArtifact::parse(&artifact_json(json!({
        "domain_statistics": [
            {"tier": 1, "successes": 20.0, "observations": 20.0, "request_type": "general"}
        ],
        "cohort_statistics": [
            {"tier": 1, "successes": 0.0, "observations": 20.0,
             "cohort": "general|short|code=0|math=0|mc=0|intl=0"}
        ]
    })))
    .unwrap();
    let p = cohort.predict("hello", RequestType::General, None);
    assert!(close(p.probabilities[0], 20.0 * (160.0 / 220.0) / 40.0));
    assert_eq!(p.required_tier, 2);
}

#[test]
fn tier_predictor_falls_back_to_tier_4() {
    let global = TierArtifact::parse(&artifact_json(json!({}))).unwrap();
    assert_eq!(
        global
            .predict("hello", RequestType::General, Some(0.95))
            .required_tier,
        4
    );
}

#[test]
fn tier_artifact_rejects_inconsistent_statistics() {
    let twice = artifact_json(json!({"global_statistics": [
        {"tier": 1, "successes": 1.0, "observations": 2.0},
        {"tier": 1, "successes": 1.0, "observations": 2.0},
        {"tier": 3, "successes": 1.0, "observations": 2.0},
        {"tier": 4, "successes": 1.0, "observations": 2.0}
    ]}));
    assert_eq!(
        TierArtifact::parse(&twice).unwrap_err(),
        ArtifactError::GlobalTiers
    );
    let over = artifact_json(json!({"global_statistics": [
        {"tier": 1, "successes": 3.0, "observations": 2.0},
        {"tier": 2, "successes": 1.0, "observations": 2.0},
        {"tier": 3, "successes": 1.0, "observations": 2.0},
        {"tier": 4, "successes": 1.0, "observations": 2.0}
    ]}));
    assert_eq!(
        TierArtifact::parse(&over).unwrap_err(),
        ArtifactError::Statistic
    );
    let duplicate = artifact_json(json!({"domain_statistics": [
        {"tier": 1, "successes": 1.0, "observations": 2.0, "request_type": "general"},
        {"tier": 1, "successes": 1.0, "observations": 2.0, "request_type": "general"}
    ]}));
    assert_eq!(
        TierArtifact::parse(&duplicate).unwrap_err(),
        ArtifactError::Duplicate
    );
    let mass = artifact_json(json!({"domain_prior_mass": 0.0}));
    assert_eq!(
        TierArtifact::parse(&mass).unwrap_err(),
        ArtifactError::Parameters
    );
}

#[test]
fn similarity_cohort_buckets_and_markers() {
    let c = |text: &str| similarity_cohort(text, RequestType::General);
    assert_eq!(c("hello"), "general|short|code=0|math=0|mc=0|intl=0");
    assert_eq!(
        c(&"x".repeat(199)),
        "general|short|code=0|math=0|mc=0|intl=0"
    );
    assert_eq!(
        c(&"x".repeat(200)),
        "general|medium|code=0|math=0|mc=0|intl=0"
    );
    assert_eq!(
        c(&"x".repeat(799)),
        "general|medium|code=0|math=0|mc=0|intl=0"
    );
    assert_eq!(
        c(&"x".repeat(800)),
        "general|long|code=0|math=0|mc=0|intl=0"
    );
    assert_eq!(
        c(&"x".repeat(1999)),
        "general|long|code=0|math=0|mc=0|intl=0"
    );
    assert_eq!(
        c(&"x".repeat(2000)),
        "general|very_long|code=0|math=0|mc=0|intl=0"
    );
    assert_eq!(c("def x = 1"), "general|short|code=1|math=1|mc=0|intl=0");
    assert_eq!(c("A. first"), "general|short|code=0|math=0|mc=1|intl=0");
    assert_eq!(c("你好你好"), "general|short|code=0|math=0|mc=0|intl=1");
    assert!(cohort_patterns_compiled());
}

#[test]
fn embedded_data_versions_are_exposed_for_the_decision_record() {
    let versions = embedded_data_versions().unwrap();
    assert!(!versions.keywords.is_empty());
    assert_eq!(versions.tier_artifact_sha256.len(), 64);
    assert_eq!(versions.tier_artifact_sha256, embedded_artifact_sha256());
    assert_eq!(versions.fuse_presets, "2026-09-22-v1");
    let artifact = embedded().unwrap();
    assert!(close(artifact.routing_threshold(), 0.75));
}

#[test]
fn calibration_clips_probabilities_at_1e6() {
    assert!(close(sigmoid(0.5, 1.0, 0.0), 0.5));
    assert!(close(sigmoid(0.5, 1.0, 1.0), 0.731_058_578_630_004_9));
    assert!((sigmoid(1.0, 1.0, 0.0) - (1.0 - 1e-6)).abs() < 1e-9);
    assert!((sigmoid(0.0, 1.0, 0.0) - 1e-6).abs() < 1e-9);
    assert!(sigmoid(-5.0, 1.0, 0.0).is_finite());
}

fn dimension(value: Value) -> CustomDimension {
    serde_json::from_value(value).unwrap()
}

#[test]
fn custom_dimensions_enforce_every_syntax_budget_at_write_time() {
    assert_eq!(pattern_work("abc"), Ok(4));
    assert_eq!(pattern_work("a{1,64}"), Ok(130));
    assert!(pattern_work("^contract\\b").is_ok());
    assert_eq!(pattern_work("a{1,65}"), Err(Refusal::Repeat));
    assert_eq!(pattern_work("a*"), Err(Refusal::Repeat));
    assert_eq!(pattern_work("a+"), Err(Refusal::Repeat));
    assert_eq!(pattern_work("a{2,}"), Err(Refusal::Repeat));
    assert_eq!(pattern_work("(ab){1,3}"), Err(Refusal::Repeat));
    let deep = format!("{}a{}", "(".repeat(18), ")".repeat(18));
    assert_eq!(pattern_work(&deep), Err(Refusal::Depth));
    assert_eq!(
        pattern_work("a{0,64}b{0,64}c{0,64}"),
        Err(Refusal::PatternWork)
    );
    assert_eq!(pattern_work("(unclosed"), Err(Refusal::Invalid));
    assert_eq!(pattern_work("(?=a)b"), Err(Refusal::Invalid));
    assert_eq!(pattern_work("(a)\\1"), Err(Refusal::Invalid));

    // a{0,64}b{0,10} costs 1 + 130 + 22 * 65 = 1561; five fit in 8192, six do not.
    let costly = |count: usize| {
        dimension(json!({"name": "d", "weight": 0.1,
            "patterns": vec!["a{0,64}b{0,10}"; count]}))
    };
    assert_eq!(pattern_work("a{0,64}b{0,10}"), Ok(1561));
    assert_eq!(custom_dims::validate(&[costly(5)]), Ok(()));
    assert_eq!(
        custom_dims::validate(&[costly(6)]),
        Err(DimIssue::TotalWork { work: 9366 })
    );
    let bad = dimension(json!({"name": "d", "weight": 0.1, "patterns": ["ok", "a*"]}));
    assert_eq!(
        custom_dims::validate(&[bad]),
        Err(DimIssue::Pattern {
            dimension: 0,
            pattern: 1,
            refusal: Refusal::Repeat
        })
    );
}

#[test]
fn custom_dimension_scoring_modes_and_weights() {
    let cfg = profile(json!({"custom_dimensions": [
        {"name": "legal", "weight": 0.1, "keywords": ["contract"]},
        {"name": "counted", "weight": 0.2, "keywords": ["clause", "Clause", "party"],
         "scoring_mode": "match_count"}
    ]}));
    let scored = score(&padded("sign the contract "), &cfg);
    assert_eq!(scored.custom.len(), 1);
    assert_eq!(scored.custom[0].0.name, "legal");
    assert_eq!(scored.custom[0].0.score, 1.0);
    assert!(close(scored.total, 0.1));
    assert!(scored.signals().contains(&"custom (legal)".to_owned()));

    // "clause" and "Clause" are one distinct keyword: one hit of two is 0.5.
    let scored = score(&padded("read the clause "), &cfg);
    assert_eq!(scored.custom[0].0.score, 0.5);
    assert!(close(scored.total, 0.1));
    // Two distinct keywords saturate it.
    let scored = score(&padded("the clause binds the party "), &cfg);
    assert_eq!(scored.custom[0].0.score, 1.0);
    assert!(close(scored.total, 0.2));
}

#[test]
fn custom_regex_scans_only_the_first_2048_chars() {
    let compiled = compile(&[dimension(json!({
        "name": "tail", "weight": 0.1, "patterns": ["zzz"]
    }))])
    .unwrap();
    let inside = format!("zzz{}", "a".repeat(3000));
    let outside = format!("{}zzz", "a".repeat(2048));
    assert_eq!(custom_dims::score(&compiled, &inside).len(), 1);
    assert!(custom_dims::score(&compiled, &outside).is_empty());
}

#[test]
fn pathological_regex_is_linear_time() {
    let compiled = compile(&[dimension(json!({
        "name": "p", "weight": 0.1, "patterns": ["(a|aa){1,3}b"]
    }))])
    .unwrap();
    let text = "a".repeat(200_000);
    let started = Instant::now();
    assert!(custom_dims::score(&compiled, &text).is_empty());
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[test]
fn same_input_always_same_output_property() {
    let cfg = built_in();
    for text in [
        "",
        "hello",
        "step by step evaluate the architecture of the api",
        "1. first 2. then 3. last? ? ? ?",
        "我需要开发票 and a pull request",
    ] {
        let first = classify(text, &cfg);
        for _ in 0..5 {
            assert_eq!(classify(text, &cfg), first);
        }
    }
}

fn v2_cfg(gap: f64, calibration: Option<Value>) -> LlmV2Cfg {
    let mut cfg = json!({
        "efficient_profile": "e", "capable_profile": "c", "harness": "h",
        "max_quality_gap": gap
    });
    if let (Some(cfg), Some(calibration)) = (cfg.as_object_mut(), calibration) {
        cfg.insert("calibration".to_owned(), calibration);
    }
    serde_json::from_value(cfg).unwrap()
}

fn verdict_json(efficient: f64, capable: f64) -> String {
    json!({
        "crux": "the hard part",
        "demands": {"reasoning": "multistep", "scope": "coupled", "specification": "clear"},
        "verification": "partial",
        "forecasts": {
            "efficient": {"likely_failure": "misses an edge", "p_solve": efficient},
            "capable": {"likely_failure": "none", "p_solve": capable}
        }
    })
    .to_string()
}

#[test]
fn fuse_presets_resolve_and_verdicts_parse_strictly() {
    let catalogue = presets().unwrap();
    assert_eq!(catalogue.models.len(), 12);
    assert_eq!(catalogue.harnesses.len(), 5);
    let model = |text, preset| resolve_profile(catalogue, text, preset, ProfileKind::Model);
    assert_eq!(model(Some("mine"), None).as_deref(), Some("mine"));
    assert_eq!(model(None, None), None);
    assert_eq!(model(None, Some("no-such-preset")), None);
    assert_eq!(model(Some("mine"), Some("no-such-preset")), None);
    let preset_text = model(None, Some("claude-sonnet-5-v1")).unwrap();
    assert!(preset_text.starts_with("Anthropic model balancing speed"));
    assert_eq!(
        model(Some("mine"), Some("claude-sonnet-5-v1")).as_deref(),
        Some("mine")
    );
    assert!(
        resolve_profile(
            catalogue,
            None,
            Some("claude-code-v1"),
            ProfileKind::Harness
        )
        .is_some()
    );
    // A model preset id is not a harness preset id.
    assert_eq!(
        resolve_profile(
            catalogue,
            None,
            Some("claude-sonnet-5-v1"),
            ProfileKind::Harness
        ),
        None
    );

    assert!(parse_verdict(&verdict_json(0.8, 0.9)).is_ok());
    assert_eq!(parse_verdict("not json").unwrap_err(), VerdictError::Format);
    assert_eq!(
        parse_verdict(&verdict_json(1.5, 0.9)).unwrap_err(),
        VerdictError::Value
    );
    assert_eq!(
        parse_verdict(&verdict_json(-0.1, 0.9)).unwrap_err(),
        VerdictError::Value
    );
    let mut extra: Value = serde_json::from_str(&verdict_json(0.8, 0.9)).unwrap();
    extra["selected_model"] = json!("capable");
    assert_eq!(
        parse_verdict(&extra.to_string()).unwrap_err(),
        VerdictError::Format
    );
    let mut blank: Value = serde_json::from_str(&verdict_json(0.8, 0.9)).unwrap();
    blank["crux"] = json!("  ");
    assert_eq!(
        parse_verdict(&blank.to_string()).unwrap_err(),
        VerdictError::Value
    );
}

#[test]
fn fuse_efficient_tier_is_used_within_the_quality_gap() {
    let verdict = parse_verdict(&verdict_json(0.8, 0.9)).unwrap();
    let within = decide(&verdict, &v2_cfg(0.1, None));
    assert!(within.use_efficient);
    assert_eq!(within.calibration_version, None);
    assert_eq!(within.signals.len(), 11);
    assert_eq!(within.signals[0], "llm-v2:prompt=llm-v2-1");
    assert!(
        within
            .signals
            .contains(&"llm-v2:reasoning=multistep".to_owned())
    );
    assert!(
        within
            .signals
            .contains(&"llm-v2:raw-efficient=0.800000".to_owned())
    );
    assert_eq!(within.signals.last().unwrap(), "llm-v2:calibration=none");
    assert!(!decide(&verdict, &v2_cfg(0.05, None)).use_efficient);
    // The efficient solver being better than the capable one is always within the gap.
    let reversed = parse_verdict(&verdict_json(0.9, 0.2)).unwrap();
    assert!(decide(&reversed, &v2_cfg(0.0, None)).use_efficient);

    let identity = json!({
        "version": "c1", "prompt_version": "llm-v2-1",
        "efficient": {"slope": 1.0, "intercept": 0.0},
        "capable": {"slope": 1.0, "intercept": 0.0}
    });
    let calibrated = decide(&verdict, &v2_cfg(0.1, Some(identity)));
    assert_eq!(calibrated.calibration_version.as_deref(), Some("c1"));
    assert!(close(calibrated.efficient, 0.8));
    assert!(close(calibrated.capable, 0.9));
    assert_eq!(calibrated.signals.last().unwrap(), "llm-v2:calibration=c1");
}
