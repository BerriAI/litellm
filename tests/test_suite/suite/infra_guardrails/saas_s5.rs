//! The self hosted drivers of plan Task 56 that have public vendor documentation (presidio,
//! guardrails_ai, ibm_guardrails, llm_guard; design §8.20.10) against the local fake vendor.
//! Request shapes follow the vendors' OpenAPI documents and server sources cited in each driver
//! (read 2026-11-21). The assertions are about our invariants: when a request is blocked or
//! rewritten, that an answer we cannot read never allows, and that a failed PII check cannot be
//! turned into an allow when the instance meant to block.

use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::Direction;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_saas::guardrails_ai::GuardrailsAiDriver;
use litellm_infra_guardrails_saas::ibm::IbmGuardrailsDriver;
use litellm_infra_guardrails_saas::llm_guard::LlmGuardDriver;
use litellm_infra_guardrails_saas::presidio::PresidioDriver;
use litellm_ports::guardrail::{GuardrailDriver, PiiVault, ResolvedGuardrail};
use litellm_test_suite::fake_guardrail_vendor::{Behavior, FakeGuardrailVendor};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::saas_s1::{at, base, body, instance, run, run_in, run_with, with_extra};

const TOKEN: &str = "test-only-bearer-token";

fn presidio_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        base(vendor, &json!({})),
        &with_extra(
            json!({ "pii_entities_config": { "EMAIL_ADDRESS": "MASK", "PHONE_NUMBER": "MASK" } }),
            extra,
        ),
    )
}

fn guard_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        base(vendor, &json!({})),
        &with_extra(json!({ "guard_name": "pii-guard" }), extra),
    )
}

fn ibm_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        base(vendor, &json!({})),
        &with_extra(json!({ "mode": "detector", "detector_id": "det-1" }), extra),
    )
}

fn llm_guard_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(base(vendor, &json!({})), extra)
}

fn open(config: Value) -> ResolvedGuardrail {
    instance(config, None)
}

fn all(
    vendor: &FakeGuardrailVendor,
    extra: &Value,
) -> Vec<(Box<dyn GuardrailDriver>, ResolvedGuardrail)> {
    vec![
        (
            Box::new(PresidioDriver::new()),
            open(with_extra(presidio_config(vendor, &json!({})), extra)),
        ),
        (
            Box::new(GuardrailsAiDriver::new()),
            open(with_extra(guard_config(vendor, &json!({})), extra)),
        ),
        (
            Box::new(IbmGuardrailsDriver::new()),
            open(with_extra(ibm_config(vendor, &json!({})), extra)),
        ),
        (
            Box::new(LlmGuardDriver::new()),
            open(with_extra(llm_guard_config(vendor, &json!({})), extra)),
        ),
    ]
}

fn word(verdict: &Verdict) -> &'static str {
    match verdict {
        Verdict::Allow => "allow",
        Verdict::Block(_) => "block",
        Verdict::Flag(_) => "flag",
        Verdict::Modify(_) => "modify",
        _ => "other",
    }
}

fn finding(start: u64, end: u64, score: f64, entity: &str) -> Value {
    json!({ "start": start, "end": end, "score": score, "entity_type": entity })
}

#[tokio::test]
async fn presidio_masks_the_findings_of_mask_entities_with_the_anonymizer_default() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = open(presidio_config(&vendor, &json!({})));
    let text = "mail me at a@b.example or call 555-0100 now";
    vendor.always(Behavior::Json(json!([
        finding(11, 22, 0.9, "EMAIL_ADDRESS"),
        finding(31, 39, 0.8, "PHONE_NUMBER"),
    ])));
    let Ok(Verdict::Modify(edits)) = run(&PresidioDriver::new(), &vendor, &cfg, &[text]).await
    else {
        panic!("masking is a rewrite");
    };
    assert_eq!(
        edits.texts[0].replacement,
        "mail me at <EMAIL_ADDRESS> or call <PHONE_NUMBER> now"
    );
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "analyze"));
    let sent = body(&seen);
    assert_eq!(sent["text"], text);
    assert_eq!(sent["language"], "en");
    let mut entities: Vec<String> = sent["entities"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e.as_str().unwrap().to_owned())
        .collect();
    entities.sort();
    assert_eq!(entities, ["EMAIL_ADDRESS", "PHONE_NUMBER"]);
    assert!(seen.headers.get("authorization").is_none());
}

#[tokio::test]
async fn presidio_blocks_on_a_block_entity_and_applies_thresholds_per_entity() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = open(presidio_config(
        &vendor,
        &json!({
            "pii_entities_config": { "CREDIT_CARD": "BLOCK", "EMAIL_ADDRESS": "MASK" },
            "score_threshold": 0.5,
            "score_thresholds": { "CREDIT_CARD": 0.9 },
        }),
    ));
    let driver = PresidioDriver::new();
    for (answer, expect) in [
        (json!([]), "allow"),
        (json!([finding(0, 4, 0.89, "CREDIT_CARD")]), "allow"),
        (json!([finding(0, 4, 0.9, "CREDIT_CARD")]), "block"),
        (json!([finding(0, 4, 0.49, "EMAIL_ADDRESS")]), "allow"),
        (json!([finding(0, 4, 0.5, "EMAIL_ADDRESS")]), "modify"),
        (
            json!([
                finding(0, 4, 0.5, "EMAIL_ADDRESS"),
                finding(5, 9, 0.95, "CREDIT_CARD")
            ]),
            "block",
        ),
        (json!([finding(0, 4, 0.99, "LOCATION")]), "allow"),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        let verdict = run(&driver, &vendor, &cfg, &["abcd efgh"]).await.unwrap();
        assert_eq!(word(&verdict), expect, "{answer}");
    }
}

#[tokio::test]
async fn presidio_merges_overlapping_findings_under_the_higher_scoring_entity() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = open(presidio_config(&vendor, &json!({})));
    vendor.always(Behavior::Json(json!([
        finding(2, 8, 0.6, "PHONE_NUMBER"),
        finding(6, 12, 0.9, "EMAIL_ADDRESS"),
        finding(14, 16, 0.7, "PHONE_NUMBER"),
    ])));
    let Ok(Verdict::Modify(edits)) = run(
        &PresidioDriver::new(),
        &vendor,
        &cfg,
        &["01234567890123456789"],
    )
    .await
    else {
        panic!("masking is a rewrite");
    };
    assert_eq!(
        edits.texts[0].replacement,
        "01<EMAIL_ADDRESS>23<PHONE_NUMBER>6789"
    );
}

#[tokio::test]
async fn presidio_offsets_are_characters_not_bytes() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = open(presidio_config(&vendor, &json!({})));
    vendor.always(Behavior::Json(json!([finding(4, 7, 0.9, "PHONE_NUMBER")])));
    let Ok(Verdict::Modify(edits)) = run(
        &PresidioDriver::new(),
        &vendor,
        &cfg,
        &["\u{4e2d}\u{6587}: 555 ok"],
    )
    .await
    else {
        panic!("masking is a rewrite");
    };
    assert_eq!(
        edits.texts[0].replacement,
        "\u{4e2d}\u{6587}: <PHONE_NUMBER> ok"
    );
}

const REVERSIBLE_TEXT: &str = "mail me at a@b.example or call 555-0100 now";

fn reversible_findings() -> Value {
    json!([
        finding(11, 22, 0.9, "EMAIL_ADDRESS"),
        finding(31, 39, 0.8, "PHONE_NUMBER"),
    ])
}

async fn masked_into(
    vendor: &FakeGuardrailVendor,
    cfg: &ResolvedGuardrail,
    vault: &PiiVault,
    mode: Mode,
) -> Result<Verdict, DriverFailure> {
    run_in(
        &PresidioDriver::new(),
        vendor,
        cfg,
        vault,
        (Direction::Request, mode),
        &[REVERSIBLE_TEXT],
        None,
    )
    .await
}

fn replacement(verdict: Result<Verdict, DriverFailure>) -> String {
    let Ok(Verdict::Modify(edits)) = verdict else {
        panic!("expected a rewrite, got {verdict:?}");
    };
    edits.texts[0].replacement.clone()
}

async fn restored_from(
    vault: &PiiVault,
    vendor: &FakeGuardrailVendor,
    cfg: &ResolvedGuardrail,
    text: &str,
) -> Result<Verdict, DriverFailure> {
    run_in(
        &PresidioDriver::new(),
        vendor,
        cfg,
        vault,
        (Direction::Response, Mode::PostCall),
        &[text],
        None,
    )
    .await
}

#[tokio::test]
async fn presidio_reversible_masks_into_numbered_tokens_and_restores_the_response() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = open(presidio_config(
        &vendor,
        &json!({ "output_parse_pii": true }),
    ));
    let vault = PiiVault::default();
    vendor.always(Behavior::Json(reversible_findings()));
    let sent = replacement(masked_into(&vendor, &cfg, &vault, Mode::PreCall).await);
    assert_eq!(
        sent,
        "mail me at <EMAIL_ADDRESS_1> or call <PHONE_NUMBER_2> now"
    );
    let calls = vendor.requests().len();

    let reply =
        "I wrote to <EMAIL_ADDRESS_1>, then dialled <PHONE_NUMBER_2>. Again: <EMAIL_ADDRESS_1>";
    let restored = replacement(restored_from(&vault, &vendor, &cfg, reply).await);
    assert_eq!(
        restored,
        "I wrote to a@b.example, then dialled 555-0100. Again: a@b.example"
    );
    assert_eq!(
        vendor.requests().len(),
        calls,
        "restoring calls no analyzer"
    );
    assert!(matches!(
        restored_from(&vault, &vendor, &cfg, "nothing to put back").await,
        Ok(Verdict::Allow)
    ));
}

#[tokio::test]
async fn presidio_reversible_gives_one_value_one_token() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = open(presidio_config(
        &vendor,
        &json!({ "output_parse_pii": true }),
    ));
    let vault = PiiVault::default();
    vendor.always(Behavior::Json(reversible_findings()));
    let first = replacement(masked_into(&vendor, &cfg, &vault, Mode::PreCall).await);
    let second = replacement(masked_into(&vendor, &cfg, &vault, Mode::PreCall).await);
    assert_eq!(first, second);
}

#[tokio::test]
async fn presidio_reversible_never_restores_from_another_requests_vault() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = open(presidio_config(
        &vendor,
        &json!({ "output_parse_pii": true }),
    ));
    let mine = PiiVault::default();
    let theirs = PiiVault::default();
    vendor.always(Behavior::Json(reversible_findings()));
    masked_into(&vendor, &cfg, &mine, Mode::PreCall)
        .await
        .unwrap();
    let verdict = restored_from(&theirs, &vendor, &cfg, "<EMAIL_ADDRESS_1>").await;
    assert!(matches!(verdict, Ok(Verdict::Allow)), "{verdict:?}");
    assert!(!format!("{mine:?}{theirs:?}").contains("b.example"));
}

#[tokio::test]
async fn presidio_masks_irreversibly_and_keeps_the_vault_empty_without_output_parse_pii() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = open(presidio_config(&vendor, &json!({})));
    let vault = PiiVault::default();
    vendor.always(Behavior::Json(reversible_findings()));
    let sent = replacement(masked_into(&vendor, &cfg, &vault, Mode::PreCall).await);
    assert_eq!(
        sent,
        "mail me at <EMAIL_ADDRESS> or call <PHONE_NUMBER> now"
    );
    assert!(vault.is_empty());
    assert!(!PresidioDriver::new().restores(&cfg));
    assert!(PresidioDriver::new().restores(&open(presidio_config(
        &vendor,
        &json!({ "output_parse_pii": true })
    ))));
}

#[tokio::test]
async fn presidio_reversible_only_a_pre_call_check_fills_the_vault() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = open(presidio_config(
        &vendor,
        &json!({ "output_parse_pii": true }),
    ));
    let vault = PiiVault::default();
    vendor.always(Behavior::Json(reversible_findings()));
    let during = masked_into(&vendor, &cfg, &vault, Mode::DuringCall).await;
    assert!(vault.is_empty(), "{during:?}");
}

#[tokio::test]
async fn presidio_reversible_fails_closed_when_the_vault_cannot_take_another_token() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let vault = PiiVault::default();
    let mut filled = 0usize;
    while vault.token_for("FILLER", &filled.to_string()).is_ok() {
        filled += 1;
    }
    vendor.always(Behavior::Json(reversible_findings()));
    let mask_only = open(presidio_config(
        &vendor,
        &json!({ "output_parse_pii": true }),
    ));
    assert_eq!(
        masked_into(&vendor, &mask_only, &vault, Mode::PreCall).await,
        Err(DriverFailure::Error)
    );
    let with_block = open(presidio_config(
        &vendor,
        &json!({
            "output_parse_pii": true,
            "pii_entities_config": { "CREDIT_CARD": "BLOCK", "EMAIL_ADDRESS": "MASK" },
        }),
    ));
    assert_eq!(
        masked_into(&vendor, &with_block, &vault, Mode::PreCall).await,
        Err(DriverFailure::ForcedClosed)
    );
}

#[tokio::test]
async fn presidio_never_trusts_an_answer_it_cannot_map_onto_the_text() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = open(presidio_config(&vendor, &json!({})));
    for answer in [
        json!({ "error": "x" }),
        json!({}),
        json!([{ "start": 0, "end": 4, "score": 0.9 }]),
        json!([finding(5, 4, 0.9, "PHONE_NUMBER")]),
        json!([finding(0, 99, 0.9, "PHONE_NUMBER")]),
        json!([finding(0, 4, 1.5, "PHONE_NUMBER")]),
        json!([{ "start": "0", "end": 4, "score": 0.9, "entity_type": "PHONE_NUMBER" }]),
        json!([finding(0, 4, 0.9, "PHONE_NUMBER"), 7]),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            run(&PresidioDriver::new(), &vendor, &cfg, &["abcd efgh"]).await,
            Err(DriverFailure::Error),
            "{answer}"
        );
    }
}

#[tokio::test]
async fn a_failed_presidio_check_is_forced_closed_only_when_an_entity_blocks() {
    for (behavior, plain, forced) in [
        (
            Behavior::Status(500),
            DriverFailure::Error,
            DriverFailure::ForcedClosed,
        ),
        (
            Behavior::Status(503),
            DriverFailure::Unreachable,
            DriverFailure::ForcedClosed,
        ),
        (
            Behavior::Raw(b"nope".to_vec()),
            DriverFailure::Error,
            DriverFailure::ForcedClosed,
        ),
    ] {
        let vendor = FakeGuardrailVendor::start().await.unwrap();
        vendor.always(behavior.clone());
        let mask_only = open(presidio_config(&vendor, &json!({})));
        let with_block = open(presidio_config(
            &vendor,
            &json!({ "pii_entities_config": { "CREDIT_CARD": "BLOCK", "EMAIL_ADDRESS": "MASK" } }),
        ));
        let driver = PresidioDriver::new();
        assert_eq!(
            run(&driver, &vendor, &mask_only, &["abcd"]).await,
            Err(plain),
            "{behavior:?}"
        );
        assert_eq!(
            run(&driver, &vendor, &with_block, &["abcd"]).await,
            Err(forced),
            "{behavior:?}"
        );
    }
}

#[tokio::test]
async fn presidio_needs_entities_a_language_and_thresholds_that_name_them() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = PresidioDriver::new();
    for extra in [
        json!({ "pii_entities_config": {} }),
        json!({ "pii_entities_config": { "email": "MASK" } }),
        json!({ "pii_entities_config": { "EMAIL_ADDRESS": "REDACT" } }),
        json!({ "language": "english" }),
        json!({ "language": "EN" }),
        json!({ "score_threshold": 1.5 }),
        json!({ "score_thresholds": { "LOCATION": 0.5 } }),
        json!({ "score_thresholds": { "EMAIL_ADDRESS": -1.0 } }),
        json!({ "max_chunk_chars": 99 }),
        json!({ "surprise": 1 }),
    ] {
        assert!(
            driver
                .validate(&open(presidio_config(&vendor, &extra)))
                .await
                .is_err(),
            "{extra}"
        );
    }
    let mut no_entities = presidio_config(&vendor, &json!({}));
    no_entities
        .as_object_mut()
        .unwrap()
        .remove("pii_entities_config");
    assert!(driver.validate(&open(no_entities)).await.is_err());
}

#[tokio::test]
async fn guardrails_ai_blocks_on_a_failed_validation_and_applies_a_fixed_output() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = open(guard_config(&vendor, &json!({})));
    let driver = GuardrailsAiDriver::new();
    for (answer, expect) in [
        (
            json!({ "validationPassed": true, "validatedOutput": "hello" }),
            "allow",
        ),
        (json!({ "validationPassed": true }), "allow"),
        (json!({ "validationPassed": false }), "block"),
        (
            json!({ "validationPassed": true, "validatedOutput": "hi there" }),
            "modify",
        ),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        let verdict = run(&driver, &vendor, &cfg, &["hello"]).await.unwrap();
        assert_eq!(word(&verdict), expect, "{answer}");
    }
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "guards/pii-guard/validate"));
    assert_eq!(body(&seen), json!({ "llmOutput": "hello" }));
    assert!(seen.headers.get("authorization").is_none());
    for answer in [
        json!({}),
        json!({ "error": "boom" }),
        json!({ "validationPassed": "yes" }),
        json!({ "validationPassed": null, "validatedOutput": "x" }),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            run(&driver, &vendor, &cfg, &["hello"]).await,
            Err(DriverFailure::Error),
            "a body without a verdict is not a pass: {answer}"
        );
    }
}

#[tokio::test]
async fn guardrails_ai_sends_its_optional_bearer_token_and_refuses_other_secrets() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "validationPassed": true })));
    let driver = GuardrailsAiDriver::new();
    let mut cfg = open(guard_config(&vendor, &json!({})));
    cfg.secrets
        .insert("bearer_token".to_owned(), SecretValue::new(TOKEN));
    run(&driver, &vendor, &cfg, &["hello"]).await.unwrap();
    assert_eq!(
        vendor.requests()[0].headers["authorization"],
        format!("Bearer {TOKEN}").as_str()
    );
    for (name, value) in [("api_key", "x"), ("bearer_token", "")] {
        let mut other = open(guard_config(&vendor, &json!({})));
        other
            .secrets
            .insert(name.to_owned(), SecretValue::new(value));
        assert!(driver.validate(&other).await.is_err(), "{name}");
    }
    for extra in [json!({ "guard_name": "a/b" }), json!({ "guard_name": "" })] {
        assert!(
            driver
                .validate(&open(guard_config(&vendor, &extra)))
                .await
                .is_err(),
            "{extra}"
        );
    }
}

#[tokio::test]
async fn ibm_detector_mode_sends_one_batched_call_and_blocks_at_the_threshold() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = IbmGuardrailsDriver::new();
    let any = open(ibm_config(&vendor, &json!({})));
    let high = open(ibm_config(&vendor, &json!({ "score_threshold": 0.8 })));
    let monitor = open(ibm_config(&vendor, &json!({ "on_detection": "monitor" })));
    let detection = |score: f64| json!({ "start": 0, "end": 1, "detection": "d", "detection_type": "t", "score": score });
    for (cfg, answer, expect) in [
        (&any, json!([[], []]), "allow"),
        (&any, json!([[], [detection(0.01)]]), "block"),
        (&high, json!([[detection(0.79)], []]), "allow"),
        (&high, json!([[detection(0.8)], []]), "block"),
        (&monitor, json!([[detection(0.5)], []]), "flag"),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        let verdict = run(&driver, &vendor, cfg, &["one", "two"]).await.unwrap();
        assert_eq!(word(&verdict), expect, "{answer}");
    }
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "api/v1/text/contents"));
    assert_eq!(seen.headers["detector-id"], "det-1");
    assert_eq!(
        body(&seen),
        json!({ "contents": ["one", "two"], "detector_params": {} })
    );
    assert_eq!(
        vendor.requests().len(),
        5,
        "one call per check, not per text"
    );
}

#[tokio::test]
async fn ibm_orchestrator_mode_calls_per_text_and_stops_at_the_first_detection() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = open(ibm_config(
        &vendor,
        &json!({ "mode": "orchestrator", "detectors": ["pii", "hap"] }),
    ));
    let mut cfg = cfg;
    cfg.config.as_object_mut().unwrap().remove("detector_id");
    let driver = IbmGuardrailsDriver::new();
    vendor.then(Behavior::Json(json!({ "detections": [] })));
    vendor.then(Behavior::Json(
        json!({ "detections": [{ "start": 0, "end": 1, "text": "t", "detection_type": "x", "detection": "y", "score": 0.9 }] }),
    ));
    vendor.always(Behavior::Json(json!({ "detections": [] })));
    assert!(matches!(
        run(&driver, &vendor, &cfg, &["a", "b", "c"]).await,
        Ok(Verdict::Block(_))
    ));
    let seen = vendor.requests();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].path, at(&vendor, "api/v2/text/detection/content"));
    assert_eq!(
        body(&seen[0]),
        json!({ "content": "a", "detectors": { "hap": {}, "pii": {} } })
    );
    assert!(seen[0].headers.get("detector-id").is_none());
}

#[tokio::test]
async fn an_ibm_answer_that_does_not_match_the_documented_shape_never_allows() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let detector = open(ibm_config(&vendor, &json!({})));
    let driver = IbmGuardrailsDriver::new();
    for answer in [
        json!({}),
        json!([]),
        json!([[]]),
        json!([[], [], []]),
        json!([[{ "detection": "x" }], []]),
        json!([["x"], []]),
        json!({ "detections": [] }),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            run(&driver, &vendor, &detector, &["one", "two"]).await,
            Err(DriverFailure::Error),
            "{answer}"
        );
    }
    let mut orchestrator = open(ibm_config(
        &vendor,
        &json!({ "mode": "orchestrator", "detectors": ["pii"] }),
    ));
    orchestrator
        .config
        .as_object_mut()
        .unwrap()
        .remove("detector_id");
    for answer in [
        json!([]),
        json!({}),
        json!({ "detections": "none" }),
        json!({ "detections": [{ "detection": "x" }] }),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            run(&driver, &vendor, &orchestrator, &["one"]).await,
            Err(DriverFailure::Error),
            "{answer}"
        );
    }
}

#[tokio::test]
async fn ibm_needs_the_ids_of_its_mode_and_bounds_its_calls() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = IbmGuardrailsDriver::new();
    let strip = |mut config: Value| {
        config.as_object_mut().unwrap().remove("detector_id");
        config
    };
    for config in [
        ibm_config(&vendor, &json!({ "detector_id": "" })),
        strip(ibm_config(&vendor, &json!({}))),
        ibm_config(&vendor, &json!({ "detectors": ["pii"] })),
        strip(ibm_config(&vendor, &json!({ "mode": "orchestrator" }))),
        ibm_config(
            &vendor,
            &json!({ "mode": "orchestrator", "detectors": ["pii"] }),
        ),
        ibm_config(&vendor, &json!({ "mode": "sideways" })),
        ibm_config(&vendor, &json!({ "score_threshold": 2.0 })),
        ibm_config(&vendor, &json!({ "on_detection": "mask" })),
    ] {
        assert!(
            driver.validate(&open(config.clone())).await.is_err(),
            "{config}"
        );
    }
    vendor.always(Behavior::Json(json!({ "detections": [] })));
    let mut bounded = open(ibm_config(
        &vendor,
        &json!({ "mode": "orchestrator", "detectors": ["pii"], "max_calls_per_request": 2 }),
    ));
    bounded
        .config
        .as_object_mut()
        .unwrap()
        .remove("detector_id");
    assert!(matches!(
        run(&driver, &vendor, &bounded, &["a", "b"]).await,
        Ok(Verdict::Allow)
    ));
    assert_eq!(
        run(&driver, &vendor, &bounded, &["a", "b", "c"]).await,
        Err(DriverFailure::Error)
    );
    assert_eq!(vendor.requests().len(), 2);
}

#[tokio::test]
async fn llm_guard_uses_the_endpoint_of_the_direction_and_blocks_or_sanitizes() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = open(llm_guard_config(
        &vendor,
        &json!({ "scanners_suppress": ["Toxicity"] }),
    ));
    let driver = LlmGuardDriver::new();
    vendor.always(Behavior::Json(
        json!({ "is_valid": true, "sanitized_prompt": "hello", "scanners": {} }),
    ));
    assert!(matches!(
        run(&driver, &vendor, &cfg, &["hello"]).await,
        Ok(Verdict::Allow)
    ));
    vendor.always(Behavior::Json(
        json!({ "is_valid": false, "sanitized_prompt": "hello", "scanners": {} }),
    ));
    assert!(matches!(
        run(&driver, &vendor, &cfg, &["hello"]).await,
        Ok(Verdict::Block(_))
    ));
    vendor.always(Behavior::Json(
        json!({ "is_valid": true, "sanitized_prompt": "hi [REDACTED]", "scanners": {} }),
    ));
    assert!(matches!(
        run(&driver, &vendor, &cfg, &["hi secret"]).await,
        Ok(Verdict::Modify(_))
    ));
    vendor.always(Behavior::Json(
        json!({ "is_valid": true, "sanitized_output": "reply", "scanners": {} }),
    ));
    run_with(
        &driver,
        &vendor,
        &cfg,
        Direction::Response,
        Mode::PostCall,
        &["reply"],
        None,
    )
    .await
    .unwrap();
    let seen = vendor.requests();
    assert_eq!(seen[0].path, at(&vendor, "analyze/prompt"));
    assert_eq!(
        body(&seen[0]),
        json!({ "prompt": "hello", "scanners_suppress": ["Toxicity"] })
    );
    assert_eq!(seen[3].path, at(&vendor, "analyze/output"));
    assert_eq!(
        body(&seen[3]),
        json!({ "prompt": "", "output": "reply", "scanners_suppress": ["Toxicity"] })
    );
}

#[tokio::test]
async fn an_llm_guard_timeout_auth_failure_or_unreadable_answer_never_passes_the_prompt() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = open(llm_guard_config(&vendor, &json!({})));
    let driver = LlmGuardDriver::new();
    for (behavior, failure) in [
        (Behavior::Status(408), DriverFailure::Error),
        (Behavior::Status(401), DriverFailure::Error),
        (Behavior::Status(422), DriverFailure::Error),
        (Behavior::Status(503), DriverFailure::Unreachable),
    ] {
        vendor.always(behavior.clone());
        assert_eq!(
            run(&driver, &vendor, &cfg, &["hello"]).await,
            Err(failure),
            "{behavior:?}"
        );
    }
    for answer in [
        json!({ "message": "Request timeout.", "details": null }),
        json!({ "is_valid": true }),
        json!({ "sanitized_prompt": "hello" }),
        json!({ "is_valid": "yes", "sanitized_prompt": "hello" }),
        json!({ "is_valid": true, "sanitized_prompt": 7 }),
        json!({ "is_valid": true, "sanitized_output": "hello" }),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            run(&driver, &vendor, &cfg, &["hello"]).await,
            Err(DriverFailure::Error),
            "{answer}"
        );
    }
}

#[tokio::test]
async fn llm_guard_sends_its_optional_bearer_token_and_refuses_the_rest() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(
        json!({ "is_valid": true, "sanitized_prompt": "hello" }),
    ));
    let driver = LlmGuardDriver::new();
    let mut cfg = open(llm_guard_config(&vendor, &json!({})));
    cfg.secrets
        .insert("bearer_token".to_owned(), SecretValue::new(TOKEN));
    run(&driver, &vendor, &cfg, &["hello"]).await.unwrap();
    assert_eq!(
        vendor.requests()[0].headers["authorization"],
        format!("Bearer {TOKEN}").as_str()
    );
    for (name, value) in [("username", "u"), ("bearer_token", "")] {
        let mut other = open(llm_guard_config(&vendor, &json!({})));
        other
            .secrets
            .insert(name.to_owned(), SecretValue::new(value));
        assert!(driver.validate(&other).await.is_err(), "{name}");
    }
    for extra in [
        json!({ "scanners_suppress": [""] }),
        json!({ "max_chunk_chars": 99 }),
        json!({ "surprise": 1 }),
    ] {
        assert!(
            driver
                .validate(&open(llm_guard_config(&vendor, &extra)))
                .await
                .is_err(),
            "{extra}"
        );
    }
}

#[tokio::test]
async fn the_call_bound_holds_before_any_vendor_call_on_the_chunked_drivers() {
    for name in ["presidio", "guardrails_ai", "llm_guard"] {
        let vendor = FakeGuardrailVendor::start().await.unwrap();
        vendor.always(Behavior::Json(json!([])));
        let (driver, cfg) = all(
            &vendor,
            &json!({ "max_chunk_chars": 100, "max_calls_per_request": 3 }),
        )
        .into_iter()
        .find(|(driver, _)| driver.name() == name)
        .unwrap();
        assert_eq!(
            run(driver.as_ref(), &vendor, &cfg, &["x".repeat(301).as_str()]).await,
            Err(DriverFailure::Error),
            "{name}"
        );
        assert!(vendor.requests().is_empty(), "{name} sent before the bound");
    }
}

#[tokio::test]
async fn a_vendor_failure_never_allows_on_any_driver_of_the_batch() {
    for (behavior, failure) in [
        (Behavior::Status(400), DriverFailure::Error),
        (Behavior::Status(404), DriverFailure::Error),
        (Behavior::Status(422), DriverFailure::Error),
        (Behavior::Status(503), DriverFailure::Unreachable),
        (Behavior::Raw(b"not json".to_vec()), DriverFailure::Error),
    ] {
        let vendor = FakeGuardrailVendor::start().await.unwrap();
        vendor.always(behavior.clone());
        for (driver, cfg) in all(&vendor, &json!({})) {
            assert_eq!(
                run(driver.as_ref(), &vendor, &cfg, &["hello"]).await,
                Err(failure),
                "{} {behavior:?}",
                driver.name()
            );
        }
    }
}

#[tokio::test]
async fn an_endpoint_that_could_carry_a_credential_elsewhere_is_refused_by_every_driver() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let plain = vendor.base().unwrap().to_string();
    for (api_base, insecure) in [
        (plain.as_str(), false),
        ("ftp://vendor.example/api", true),
        ("https://user:pw@vendor.example/api", true),
        ("https://vendor.example/api?token=1", true),
        ("https://vendor.example/api#frag", true),
        ("not a url", true),
    ] {
        for (driver, cfg) in all(
            &vendor,
            &json!({ "api_base": api_base, "allow_insecure_http": insecure }),
        ) {
            assert!(
                driver.validate(&cfg).await.is_err(),
                "{} accepted {api_base} (insecure {insecure})",
                driver.name()
            );
        }
    }
}

#[tokio::test]
async fn a_call_without_text_makes_no_vendor_call() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!([[{ "score": 1.0 }]])));
    for (driver, cfg) in all(&vendor, &json!({})) {
        for texts in [vec![], vec![""]] {
            let verdict = run(driver.as_ref(), &vendor, &cfg, &texts).await;
            assert!(matches!(verdict, Ok(Verdict::Allow)), "{}", driver.name());
        }
    }
    assert!(vendor.requests().is_empty());
}

mod llm_guard_license {
    use litellm_app::guardrails::resolver::{
        GuardrailBindError, ResolveRequest, ResolveStage, ResolvedGuardrails,
    };
    use litellm_domain::guardrails::mounts::{
        RequestGuardrailFields, ResolveOptions, TeamGuardrailFlags,
    };
    use litellm_domain::license::feature::FeatureId;
    use litellm_ports::guardrail::ResolveCtx;
    use litellm_test_suite::tenant::{GuardrailFixture, InstanceSpec};

    use crate::support::bounded;
    use crate::support::guardrail_world::GuardrailWorld;

    async fn resolve(
        w: &GuardrailWorld,
        ctx: &ResolveCtx,
    ) -> Result<ResolvedGuardrails, GuardrailBindError> {
        w.resolver()
            .resolve(&ResolveRequest {
                ctx,
                stage: ResolveStage::PreCall,
                team: TeamGuardrailFlags {
                    allow_request_modification: false,
                },
                opts: ResolveOptions::default(),
                fields: RequestGuardrailFields::default(),
                requested: &[],
            })
            .await
    }

    #[tokio::test]
    #[serial_test::serial(pg_heavy)]
    async fn unlicensed_llm_guard_blocks_in_scope_requests_with_403() {
        bounded(async {
            let mut w = GuardrailWorld::new("gr_llm_guard_license").await;
            let mut spec = InstanceSpec::new("platform-llm-guard", "llm_guard", None);
            spec.default_on = true;
            let instance = GuardrailFixture::instance(&w.pool, &spec).await.unwrap();
            GuardrailFixture::consent(&w.pool, w.a.org, instance, &["content"])
                .await
                .unwrap();
            w.publish().await;

            let refused = resolve(&w, &w.a.ctx()).await.unwrap_err();
            assert_eq!(
                refused,
                GuardrailBindError::LicenseRequired {
                    feature: FeatureId::EntGuardrailLlmGuard
                }
            );
            assert_eq!(
                (refused.status(), refused.code()),
                (403, "license_required")
            );

            w.kit.grant(&["ent_guardrail.llm_guard"]).await;
            let resolved = resolve(&w, &w.a.ctx()).await.unwrap();
            assert_eq!(resolved.set.members().len(), 1);
            w.close().await;
        })
        .await;
    }
}
