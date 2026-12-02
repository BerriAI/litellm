//! The pure parts of the complexity classifiers (§8.24.3): the breaker, the capability verdict,
//! and which local verdicts settle a request without a model call.

use litellm_domain::router::health::HealthState;
use litellm_domain::smart_routing::complexity::breaker::{BreakerState, DEFAULT_COOLDOWN_MS};
use litellm_domain::smart_routing::complexity::capability::{
    Boundary, VerdictError, decide, extract_json, parse_verdict,
};
use litellm_domain::smart_routing::complexity::classify::{
    LocalOutcome, heuristic_first_decides, hybrid_decides, local_is_decided, tier_from_label,
};
use litellm_domain::smart_routing::profile::{CapabilityCfg, TierBoundaries};
use serde_json::json;

const COOL: u64 = DEFAULT_COOLDOWN_MS;

#[test]
fn breaker_opens_on_timeout_cools_and_half_open_lets_exactly_one_probe_through() {
    let closed = BreakerState::default();
    let (_, permit) = closed.acquire(1_000);
    let permit = permit.unwrap();
    // A failure that is not a timeout does not open a closed breaker.
    assert_eq!(closed.record_failure(permit, false, 1_000, COOL), closed);
    // A timeout opens it for the cooldown and starts a new generation.
    let open = closed.record_failure(permit, true, 1_000, COOL);
    assert_eq!(
        open.health,
        HealthState::CoolingDown {
            until_ms: 1_000 + COOL
        }
    );
    assert_eq!(open.generation, 1);
    // While open nobody gets a permit, up to the last millisecond of the cooldown.
    assert_eq!(open.acquire(1_000 + COOL - 1), (open, None));
    // At the end of the cooldown the first caller is the probe, and the other 31 get nothing.
    let mut state = open;
    let mut permits = 0;
    for _ in 0..32 {
        let (next, granted) = state.acquire(1_000 + COOL);
        state = next;
        permits += usize::from(granted.is_some());
    }
    assert_eq!(permits, 1);
    assert_eq!(state.health, HealthState::Probing);
    assert_eq!(state.generation, 1);
}

#[test]
fn breaker_probe_result_closes_or_reopens_and_stale_permits_do_nothing() {
    let open = BreakerState::default().record_failure(
        BreakerState::default().acquire(0).1.unwrap(),
        true,
        0,
        COOL,
    );
    let (probing, probe) = open.acquire(COOL);
    let probe = probe.unwrap();
    // A permit of the generation before the trip cannot close or reopen anything.
    let stale = BreakerState::default().acquire(0).1.unwrap();
    assert_eq!(probing.record_success(stale), probing);
    assert_eq!(probing.record_failure(stale, true, COOL, COOL), probing);
    // The probe's success closes the breaker without a new generation.
    let healed = probing.record_success(probe);
    assert_eq!(healed.health, HealthState::Healthy);
    assert_eq!(healed.generation, 1);
    // The probe's failure reopens it, timeout or not, from the failure time, in a new generation.
    let reopened = probing.record_failure(probe, false, COOL + 5, COOL);
    assert_eq!(
        reopened.health,
        HealthState::CoolingDown {
            until_ms: COOL + 5 + COOL
        }
    );
    assert_eq!(reopened.generation, 2);
    // A success while closed, or a failure while open, changes nothing.
    assert_eq!(healed.record_success(probe), healed);
    assert_eq!(open.record_failure(probe, true, 1, COOL), open);
}

fn verdict(rule: &str, boundary: &str, p: f64) -> String {
    json!({"crux": "the hard part", "primary_rule": rule,
           "capability_boundary": boundary, "p_solve": p})
    .to_string()
}

fn cfg(extra: serde_json::Value) -> CapabilityCfg {
    let mut base = json!({"efficient_tier": "SIMPLE", "capable_tier": "REASONING",
                          "base_threshold": 0.5, "threshold_step": 0.1});
    if let (Some(base), Some(extra)) = (base.as_object_mut(), extra.as_object()) {
        base.extend(extra.clone());
    }
    serde_json::from_value(base).unwrap()
}

#[test]
fn capability_verdict_parses_from_prose_and_fences_and_refuses_anything_else() {
    let plain = verdict("SUP-1", "supported", 0.8);
    assert_eq!(
        parse_verdict(&plain).unwrap().capability_boundary,
        Boundary::Supported
    );
    let fenced = format!("Here is my answer:\n```json\n{plain}\n```\nHope it helps {{not json}}");
    assert!(parse_verdict(&fenced).is_ok());
    assert_eq!(extract_json("no braces here "), "no braces here");
    assert_eq!(extract_json("a {broken then {\"k\": 1} tail"), "{\"k\": 1}");
    for bad in [
        // The rule fixes the boundary.
        verdict("SUP-1", "uncertain", 0.8),
        verdict("LIM-2", "supported", 0.8),
        verdict("none", "supported", 0.8),
        // Range and text.
        verdict("SUP-1", "supported", 1.2),
        verdict("SUP-1", "supported", -0.1),
        json!({"crux": " ", "primary_rule": "SUP-1", "capability_boundary": "supported", "p_solve": 0.5}).to_string(),
        // Fields: missing, extra, unknown rule.
        json!({"primary_rule": "SUP-1", "capability_boundary": "supported", "p_solve": 0.5}).to_string(),
        json!({"crux": "x", "primary_rule": "SUP-1", "capability_boundary": "supported", "p_solve": 0.5, "route": "efficient"}).to_string(),
        verdict("SUP-9", "supported", 0.5),
        "the efficient model is fine".to_owned(),
        String::new(),
    ] {
        assert_eq!(parse_verdict(&bad), Err(VerdictError), "{bad}");
    }
    for (rule, boundary) in [
        ("SUP-5", "supported"),
        ("UNC-1", "uncertain"),
        ("UNC-2", "uncertain"),
        ("LIM-1", "unsupported"),
        ("none", "unmatched"),
    ] {
        assert!(
            parse_verdict(&verdict(rule, boundary, 0.5)).is_ok(),
            "{rule}"
        );
    }
}

#[test]
fn capability_threshold_steps_by_boundary_and_the_comparison_is_inclusive() {
    let config = cfg(json!({}));
    let pick = |rule: &str, boundary: &str, p: f64| {
        decide(
            &parse_verdict(&verdict(rule, boundary, p)).unwrap(),
            &config,
        )
    };
    // supported 0.5, uncertain and unmatched 0.6, unsupported 0.7.
    assert!(pick("SUP-1", "supported", 0.5).use_efficient);
    assert!(!pick("SUP-1", "supported", 0.4999).use_efficient);
    assert!(pick("UNC-1", "uncertain", 0.6).use_efficient);
    assert!(!pick("UNC-1", "uncertain", 0.59).use_efficient);
    assert!(pick("none", "unmatched", 0.6).use_efficient);
    assert!(!pick("LIM-1", "unsupported", 0.69).use_efficient);
    assert!(pick("LIM-1", "unsupported", 0.7).use_efficient);
    assert!((pick("LIM-1", "unsupported", 0.7).threshold - 0.7).abs() < 1e-12);
    // The calibration is applied before the comparison: the identity keeps the probability.
    let calibrated = cfg(json!({"calibration": {"version": "c1", "slope": 1.0, "intercept": 0.0}}));
    let d = decide(
        &parse_verdict(&verdict("SUP-1", "supported", 0.8)).unwrap(),
        &calibrated,
    );
    assert_eq!(d.calibration_version.as_deref(), Some("c1"));
    assert!((d.p_solve - 0.8).abs() < 1e-9);
}

#[test]
fn local_verdicts_settle_a_request_only_when_decided() {
    let b = TierBoundaries::default();
    let scored = |score, signals| LocalOutcome::Scored { score, signals };
    // v1: a signal is needed; the margin keeps a score near a boundary (0.35, 0.60) undecided.
    assert!(local_is_decided(&scored(0.5, true), None, &b));
    assert!(!local_is_decided(&scored(0.0, false), None, &b));
    assert!(!local_is_decided(&scored(0.5, true), Some(0.2), &b));
    assert!(local_is_decided(&scored(0.5, true), Some(0.05), &b));
    // v2: the predicted tier must reach the threshold, and with a margin every tier up to it must
    // be clear of the threshold.
    let predicted = |tier| LocalOutcome::Predicted {
        probabilities: [0.5, 0.8, 0.9, 0.95],
        threshold: 0.75,
        predicted_tier: tier,
    };
    assert!(local_is_decided(&predicted(2), None, &b));
    assert!(!local_is_decided(&predicted(2), Some(0.1), &b));
    assert!(local_is_decided(&predicted(2), Some(0.04), &b));
    assert!(!local_is_decided(&predicted(1), None, &b));
    assert!(!local_is_decided(&predicted(0), None, &b));
    assert!(local_is_decided(&predicted(4), None, &b));
}

#[test]
fn heuristic_first_returns_locally_only_below_the_max_tier_with_a_signal_hit() {
    let b = TierBoundaries::default();
    let hit = LocalOutcome::Scored {
        score: 0.5,
        signals: true,
    };
    let miss = LocalOutcome::Scored {
        score: 0.0,
        signals: false,
    };
    assert!(heuristic_first_decides(&hit, &b, 1, Some(1), false));
    assert!(heuristic_first_decides(&hit, &b, 0, Some(1), false));
    // Above the maximum tier, without a maximum, without a signal, or with images: ask the model.
    assert!(!heuristic_first_decides(&hit, &b, 2, Some(1), false));
    assert!(!heuristic_first_decides(&hit, &b, 0, None, false));
    assert!(!heuristic_first_decides(&miss, &b, 0, Some(1), false));
    assert!(!heuristic_first_decides(&hit, &b, 0, Some(1), true));
}

#[test]
fn hybrid_calls_the_llm_only_inside_the_boundary_margin_or_without_signals() {
    let b = TierBoundaries::default();
    let clear = LocalOutcome::Scored {
        score: 0.5,
        signals: true,
    };
    let near = LocalOutcome::Scored {
        score: 0.34,
        signals: true,
    };
    let silent = LocalOutcome::Scored {
        score: 0.0,
        signals: false,
    };
    assert!(hybrid_decides(&clear, &b, Some(0.05), false));
    assert!(!hybrid_decides(&near, &b, Some(0.05), false));
    assert!(!hybrid_decides(&silent, &b, Some(0.05), false));
    assert!(!hybrid_decides(&clear, &b, None, false));
    assert!(!hybrid_decides(&clear, &b, Some(0.05), true));
}

#[test]
fn classifier_output_must_parse_to_a_tier_or_it_is_a_failure_never_a_guess() {
    let labels = ["SIMPLE", "MEDIUM", "COMPLEX", "REASONING"];
    assert_eq!(tier_from_label("MEDIUM", &labels), Some("MEDIUM"));
    assert_eq!(tier_from_label("  complex\n", &labels), Some("COMPLEX"));
    for bad in [
        "",
        "HARD",
        "MEDIUM or COMPLEX",
        "the tier is MEDIUM",
        "MEDIUM.",
    ] {
        assert_eq!(tier_from_label(bad, &labels), None, "{bad:?}");
    }
}
