//! The quality router, LAR-1 and the savings baseline (§8.24.5 to §8.24.7), worked by hand from
//! `quality_router.py`, `lar1_routing.py` and `savings_baseline.py`.

use std::collections::BTreeMap;

use litellm_domain::ids::{DeploymentId, RouterProfileId};
use litellm_domain::money::Money;
use litellm_domain::router::lar1::{
    Candidate as Lar1Candidate, Evidence, Lar1Meta, Thresholds, Time, select, target_type,
};
use litellm_domain::smart_routing::complexity::heuristic_v1::HeuristicCfg;
use litellm_domain::smart_routing::decision::Cause;
use litellm_domain::smart_routing::profile::{ComplexityTier, QualityCfg};
use litellm_domain::smart_routing::quality::{QualityError, QualityModel, decide};
use litellm_domain::smart_routing::savings_baseline::{
    BaselineCache, Candidate, PriceCatalogView, derive,
};
use rust_decimal::Decimal;
use serde_json::{Map, Value, json};
use ulid::Ulid;

fn model(name: &str, tier: u32) -> QualityModel {
    QualityModel {
        name: name.to_owned(),
        quality_tier: tier,
        keywords: Vec::new(),
        order: None,
        input_cost_per_token: None,
    }
}

fn with_keyword(mut m: QualityModel, keyword: &str) -> QualityModel {
    m.keywords = vec![keyword.to_owned()];
    m
}

fn cfg() -> QualityCfg {
    QualityCfg {
        available_models: Vec::new(),
        complexity_to_quality: BTreeMap::from([
            (ComplexityTier::Simple, 1),
            (ComplexityTier::Medium, 2),
            (ComplexityTier::Complex, 3),
            (ComplexityTier::Reasoning, 4),
        ]),
    }
}

fn route(
    text: Option<&str>,
    models: &[QualityModel],
    default: Option<&str>,
) -> Result<String, QualityError> {
    let scorer = HeuristicCfg::built_in().unwrap();
    decide(text, models, &cfg(), default, &scorer).map(|d| d.model)
}

fn padded(prefix: &str) -> String {
    format!("{prefix}{}", "z".repeat(80))
}

#[test]
fn quality_keyword_tie_break_order_table() {
    let text = Some("please check this legal contract");
    // Higher quality tier first.
    let models = [
        with_keyword(model("low", 2), "legal"),
        with_keyword(model("high", 3), "LEGAL"),
    ];
    assert_eq!(route(text, &models, None).unwrap(), "high");
    // Same tier: an explicit order beats an unset one, lower first.
    let mut a = with_keyword(model("a", 3), "legal");
    let mut b = with_keyword(model("b", 3), "legal");
    b.order = Some(1);
    assert_eq!(route(text, &[a.clone(), b.clone()], None).unwrap(), "b");
    a.order = Some(0);
    assert_eq!(route(text, &[a.clone(), b.clone()], None).unwrap(), "a");
    // Same tier and order: the priced model beats the unpriced one, cheaper first.
    let mut cheap = with_keyword(model("z-cheap", 3), "legal");
    cheap.input_cost_per_token = Some(0.5);
    let mut dear = with_keyword(model("a-dear", 3), "legal");
    dear.input_cost_per_token = Some(2.0);
    let unpriced = with_keyword(model("a-unpriced", 3), "legal");
    assert_eq!(
        route(text, &[unpriced.clone(), dear.clone(), cheap.clone()], None).unwrap(),
        "z-cheap"
    );
    assert_eq!(
        route(text, &[unpriced.clone(), dear.clone()], None).unwrap(),
        "a-dear"
    );
    // Everything equal: the name decides.
    let x = with_keyword(model("x", 3), "legal");
    let y = with_keyword(model("y", 3), "legal");
    assert_eq!(route(text, &[y, x], None).unwrap(), "x");
    // The decision says it was a keyword match and which.
    let scorer = HeuristicCfg::built_in().unwrap();
    let d = decide(text, &models, &cfg(), None, &scorer).unwrap();
    assert_eq!(d.cause, Cause::Keyword);
    assert_eq!(d.matched_keyword.as_deref(), Some("legal"));
    assert_eq!(d.quality_tier, Some(3));
}

#[test]
fn quality_selects_exact_then_up_then_down_then_default_then_error() {
    let simple = "hello";
    let medium = padded("evaluate ");
    let reasoning = padded("step by step evaluate ");
    let tiers_1_3 = [model("small", 1), model("big", 3)];
    // SIMPLE maps to 1: exact.
    assert_eq!(route(Some(simple), &tiers_1_3, None).unwrap(), "small");
    // MEDIUM maps to 2: nothing there, round up to 3.
    assert_eq!(route(Some(&medium), &tiers_1_3, None).unwrap(), "big");
    // REASONING maps to 4: nothing higher, round down to the closest lower tier, 3.
    assert_eq!(route(Some(&reasoning), &tiers_1_3, None).unwrap(), "big");
    let tiers_1_2 = [model("small", 1), model("mid", 2)];
    assert_eq!(route(Some(&reasoning), &tiers_1_2, None).unwrap(), "mid");
    // Within a tier the first by (order, cost, name) is used.
    let mut first = model("m-first", 1);
    first.order = Some(0);
    assert_eq!(
        route(Some(simple), &[model("a", 1), first], None).unwrap(),
        "m-first"
    );
    // No model at all: the default, else an error.
    assert_eq!(
        route(Some(simple), &[], Some("fallback")).unwrap(),
        "fallback"
    );
    assert_eq!(
        route(Some(simple), &[], None),
        Err(QualityError::NoModel(1))
    );
}

#[test]
fn quality_without_user_text_is_default_fallback() {
    let scorer = HeuristicCfg::built_in().unwrap();
    let d = decide(None, &[model("small", 1)], &cfg(), Some("dflt"), &scorer).unwrap();
    assert_eq!(d.model, "dflt");
    assert_eq!(d.cause, Cause::DefaultFallback);
    assert_eq!(
        route(None, &[model("small", 1)], None),
        Err(QualityError::NoDefault)
    );
}

#[test]
fn quality_reports_the_complexity_and_refuses_an_unmapped_tier() {
    let scorer = HeuristicCfg::built_in().unwrap();
    let models = [model("small", 1)];
    let d = decide(Some("hello"), &models, &cfg(), None, &scorer).unwrap();
    assert_eq!(d.cause, Cause::QualityTier);
    assert_eq!(d.complexity_tier, Some(ComplexityTier::Simple));
    assert_eq!(d.quality_tier, Some(1));
    assert!(d.score.is_some_and(|s| (s + 0.15).abs() < 1e-9));
    let mut partial = cfg();
    partial
        .complexity_to_quality
        .remove(&ComplexityTier::Simple);
    assert_eq!(
        decide(Some("hello"), &models, &partial, None, &scorer).unwrap_err(),
        QualityError::UnmappedTier("SIMPLE")
    );
}

fn meta(value: Value) -> Lar1Meta {
    Lar1Meta::parse(Some(&value))
}

#[test]
fn lar1_target_type_table_incl_unverified_mem_and_threshold_edges() {
    let th = Thresholds::default();
    let with = |confidence: f64| Lar1Meta {
        confidence,
        ..Lar1Meta::default()
    };
    let table = [
        (0.0, "cloud-smart"),
        (0.29, "cloud-smart"),
        (0.3, "cloud-fast"),
        (0.49, "cloud-fast"),
        (0.5, "local"),
        (0.69, "local"),
        (0.7, "deep"),
        (1.0, "deep"),
    ];
    for (confidence, expected) in table {
        assert_eq!(
            target_type(&with(confidence), &th),
            expected,
            "{confidence}"
        );
    }
    // UNVERIFIED evidence wins over a high confidence; MEM wins over confidence too, but UNVERIFIED
    // is checked first.
    let unverified = Lar1Meta {
        confidence: 0.95,
        evidence: vec![Evidence::Synth, Evidence::Unverified],
        ..Lar1Meta::default()
    };
    assert_eq!(target_type(&unverified, &th), "cloud-smart");
    let mem = Lar1Meta {
        confidence: 0.95,
        time: Time::Mem,
        ..Lar1Meta::default()
    };
    assert_eq!(target_type(&mem, &th), "cloud-fast");
    let both = Lar1Meta {
        time: Time::Mem,
        evidence: vec![Evidence::Unverified],
        ..Lar1Meta::default()
    };
    assert_eq!(target_type(&both, &th), "cloud-smart");
    let confirmed = Lar1Meta {
        confidence: 0.95,
        evidence: vec![Evidence::Confirmed, Evidence::Retrieved],
        time: Time::Ctx,
        ..Lar1Meta::default()
    };
    assert_eq!(target_type(&confirmed, &th), "deep");
    // Custom thresholds move the edges.
    let custom = Thresholds {
        low: 0.1,
        medium: 0.2,
        high: 0.9,
    };
    assert_eq!(target_type(&with(0.15), &custom), "cloud-fast");
    assert_eq!(target_type(&with(0.85), &custom), "local");
}

#[test]
fn lar1_invalid_meta_uses_defaults_and_invalid_thresholds_are_rejected_at_write() {
    let good = meta(
        json!({"act": "GEN", "time": "CTX", "mind": "HYP", "confidence": 0.9, "evidence": ["SYNTH", "CONFIRMED"]}),
    );
    assert_eq!(good.time, Time::Ctx);
    assert_eq!(good.confidence, 0.9);
    assert_eq!(good.evidence, vec![Evidence::Synth, Evidence::Confirmed]);
    for bad in [
        json!({"confidence": 1.5}),
        json!({"confidence": -0.1}),
        json!({"evidence": ["BOGUS"]}),
        json!({"time": "later"}),
        json!({"act": "NOPE"}),
        json!("not an object"),
        json!([1, 2]),
    ] {
        assert_eq!(meta(bad.clone()), Lar1Meta::default(), "{bad}");
    }
    assert_eq!(Lar1Meta::parse(None), Lar1Meta::default());
    assert_eq!(meta(json!({})), Lar1Meta::default());

    let args =
        |value: Value| -> Map<String, Value> { value.as_object().cloned().unwrap_or_default() };
    assert_eq!(
        Thresholds::from_args(&args(json!({}))),
        Ok(Thresholds::default())
    );
    assert_eq!(
        Thresholds::from_args(&args(json!({"confidence_threshold_low": "x"}))),
        Ok(Thresholds::default())
    );
    assert!(
        Thresholds::from_args(&args(
            json!({"confidence_threshold_low": 0.5, "confidence_threshold_medium": 0.4})
        ))
        .is_err()
    );
    assert!(Thresholds::from_args(&args(json!({"confidence_threshold_low": 0.0}))).is_err());
    assert!(Thresholds::from_args(&args(json!({"confidence_threshold_high": 1.0}))).is_err());
    assert!(Thresholds::from_args(&args(json!({"confidence_threshold_high": 0.6}))).is_ok());
}

#[test]
fn lar1_falls_back_to_first_healthy_with_a_warning() {
    let th = Thresholds::default();
    let low = Lar1Meta {
        confidence: 0.1,
        ..Lar1Meta::default()
    };
    let types = |list: &[Option<&'static str>]| -> Vec<Lar1Candidate<'static>> {
        list.iter()
            .map(|lar1_type| Lar1Candidate {
                lar1_type: *lar1_type,
            })
            .collect()
    };
    // The first healthy candidate of the target type.
    assert_eq!(
        select(
            &low,
            &types(&[Some("local"), Some("cloud-smart"), Some("cloud-smart")]),
            &th
        ),
        Some((1, true))
    );
    // No match: the first candidate and the flag the caller logs a warning for.
    assert_eq!(
        select(&low, &types(&[Some("local"), None]), &th),
        Some((0, false))
    );
    assert_eq!(select(&low, &types(&[None]), &th), Some((0, false)));
    assert_eq!(select(&low, &[], &th), None);
}

struct Prices(BTreeMap<String, Option<i64>>);

impl PriceCatalogView for Prices {
    fn reference_cost(&self, candidate: &Candidate) -> Option<Money> {
        let cents = (*self.0.get(&candidate.model)?)?;
        Some(Money::new(Decimal::new(cents, 2)))
    }
}

fn prices(list: &[(&str, Option<i64>)]) -> Prices {
    Prices(list.iter().map(|(m, c)| ((*m).to_owned(), *c)).collect())
}

fn candidate(model: &str, deployment: Option<DeploymentId>) -> Candidate {
    Candidate {
        model: model.to_owned(),
        deployment_id: deployment,
    }
}

#[test]
fn savings_baseline_picks_the_priciest_with_the_total_order_tie_break() {
    let pool = [
        candidate("openai/a", None),
        candidate("openai/b", None),
        candidate("openai/c", None),
    ];
    let table = prices(&[
        ("openai/a", Some(100)),
        ("openai/b", Some(300)),
        ("openai/c", Some(200)),
    ]);
    assert_eq!(derive(&pool, &table).unwrap().model, "openai/b");
    // The order of the pool does not matter.
    let reversed = [pool[2].clone(), pool[1].clone(), pool[0].clone()];
    assert_eq!(derive(&reversed, &table).unwrap().model, "openai/b");
    // Equal prices: the greater model name, then the greater deployment id (none smallest).
    let tie = prices(&[("openai/a", Some(300)), ("openai/b", Some(300))]);
    assert_eq!(derive(&pool[..2], &tie).unwrap().model, "openai/b");
    let low = DeploymentId::new(Ulid::from_parts(1, 1));
    let high = DeploymentId::new(Ulid::from_parts(1, 2));
    let same = [
        candidate("openai/a", Some(low)),
        candidate("openai/a", Some(high)),
        candidate("openai/a", None),
    ];
    let one_price = prices(&[("openai/a", Some(300))]);
    assert_eq!(derive(&same, &one_price).unwrap().deployment_id, Some(high));
    assert_eq!(derive(&same[2..], &one_price).unwrap().deployment_id, None);
}

#[test]
fn savings_baseline_excludes_unpriced_and_returns_none_without_error() {
    let pool = [
        candidate("openai/free", None),
        candidate("openai/unknown", None),
        candidate("openai/neg", None),
        candidate("openai/ok", None),
    ];
    let table = prices(&[
        ("openai/free", Some(0)),
        ("openai/neg", Some(-5)),
        ("openai/ok", Some(1)),
    ]);
    assert_eq!(derive(&pool, &table).unwrap().model, "openai/ok");
    assert_eq!(derive(&pool[..3], &table), None);
    assert_eq!(derive(&[], &table), None);
}

#[test]
fn savings_baseline_is_cached_per_profile_and_price_version() {
    let profile = RouterProfileId::new(Ulid::from_parts(1, 7));
    let mut cache = BaselineCache::default();
    let mut calls = 0;
    let mut get = |cache: &mut BaselineCache, profile_version, price_version, model: &str| {
        cache.get_or_derive(profile, profile_version, price_version, || {
            calls += 1;
            Some(candidate(model, None))
        })
    };
    assert_eq!(get(&mut cache, 1, 1, "first").unwrap().model, "first");
    // Same versions: the cached answer, no derivation.
    assert_eq!(get(&mut cache, 1, 1, "second").unwrap().model, "first");
    // A new profile version or price version derives again.
    assert_eq!(get(&mut cache, 2, 1, "third").unwrap().model, "third");
    assert_eq!(get(&mut cache, 1, 2, "fourth").unwrap().model, "fourth");
    assert_eq!(calls, 3);
}
