//! The vendor drivers of plan Task 53 that have public documentation (promptguard, qualifire,
//! enkryptai; design §8.20.10) against the local fake vendor. Request shapes follow the public
//! references cited in each driver (read 2026-11-21). The assertions are about our invariants:
//! which credential goes out, when a request is blocked, that an answer we cannot read never
//! allows, and that nothing leaves without the instance's own key.

use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, Role};
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_saas::enkryptai::EnkryptAiDriver;
use litellm_infra_guardrails_saas::promptguard::PromptGuardDriver;
use litellm_infra_guardrails_saas::qualifire::QualifireDriver;
use litellm_ports::guardrail::{GuardrailDriver, ResolvedGuardrail};
use litellm_test_suite::fake_guardrail_vendor::{Behavior, FakeGuardrailVendor};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::saas_s1::{at, base, body, keyed, message, run, run_with, with_extra};

const KEY: &str = "test-only-vendor-key";

fn guard_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    base(vendor, extra)
}

fn quali_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        base(vendor, &json!({})),
        &with_extra(json!({ "checks": ["prompt_injections"] }), extra),
    )
}

fn enkrypt_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        base(vendor, &json!({})),
        &with_extra(json!({ "guardrail_name": "team-guard" }), extra),
    )
}

fn all(
    vendor: &FakeGuardrailVendor,
    extra: &Value,
) -> Vec<(Box<dyn GuardrailDriver>, ResolvedGuardrail)> {
    vec![
        (
            Box::new(PromptGuardDriver::new()),
            keyed(with_extra(guard_config(vendor, &json!({})), extra)),
        ),
        (
            Box::new(QualifireDriver::new()),
            keyed(with_extra(quali_config(vendor, &json!({})), extra)),
        ),
        (
            Box::new(EnkryptAiDriver::new()),
            keyed(with_extra(enkrypt_config(vendor, &json!({})), extra)),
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

fn decision(value: &str) -> Value {
    json!({ "decision": value })
}

#[tokio::test]
async fn promptguard_sends_the_direction_the_roles_and_its_own_key_header() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(decision("allow")));
    let cfg = keyed(guard_config(&vendor, &json!({})));
    let driver = PromptGuardDriver::new();
    run_with(
        &driver,
        &vendor,
        &cfg,
        Direction::Request,
        Mode::PreCall,
        &["rules", "question"],
        Some(vec![
            message(Role::System, "rules"),
            message(Role::User, "question"),
        ]),
    )
    .await
    .unwrap();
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
    assert_eq!(seen[0].path, at(&vendor, "api/v1/guard"));
    assert_eq!(seen[0].headers["x-api-key"], KEY);
    assert!(seen[0].headers.get("authorization").is_none());
    assert_eq!(
        body(&seen[0]),
        json!({ "direction": "input", "messages": [
            { "role": "system", "content": "rules" },
            { "role": "user", "content": "question" },
        ] })
    );
    assert_eq!(body(&seen[1])["direction"], "output");
    assert_eq!(
        body(&seen[1])["messages"],
        json!([{ "role": "assistant", "content": "reply" }])
    );
}

#[tokio::test]
async fn promptguard_decisions_block_allow_flag_and_never_guess() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(guard_config(&vendor, &json!({})));
    let driver = PromptGuardDriver::new();
    let mut flagged = decision("allow");
    flagged["flagged"] = json!(true);
    for (answer, expect) in [
        (decision("allow"), Ok("allow")),
        (decision("block"), Ok("block")),
        (flagged, Ok("flag")),
        (json!({}), Err(DriverFailure::Error)),
        (decision("quarantine"), Err(DriverFailure::Error)),
        (json!({ "decision": null }), Err(DriverFailure::Error)),
        (
            json!({ "decision": "allow", "unscanned": [{ "reason": "too_large" }] }),
            Err(DriverFailure::Error),
        ),
        (
            json!({ "decision": "allow", "unavailable": ["ml_inference_off"] }),
            Err(DriverFailure::Error),
        ),
        (
            json!({ "decision": "allow", "unscanned": [], "unavailable": [] }),
            Ok("allow"),
        ),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        let got = run(&driver, &vendor, &cfg, &["hello"])
            .await
            .map(|v| word(&v));
        assert_eq!(got, expect, "{answer}");
    }
}

#[tokio::test]
async fn promptguard_redaction_replaces_only_what_lines_up_with_the_sent_texts() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(guard_config(&vendor, &json!({})));
    let driver = PromptGuardDriver::new();
    vendor.always(Behavior::Json(
        json!({ "decision": "redact", "redacted_messages": [
        { "role": "user", "content": "keep" }, { "role": "user", "content": "call [PHONE]" }] }),
    ));
    let Ok(Verdict::Modify(edits)) = run(&driver, &vendor, &cfg, &["keep", "call 555-0100"]).await
    else {
        panic!("redaction is a rewrite");
    };
    assert_eq!(edits.texts.len(), 1, "only the text that changed is edited");
    assert_eq!(edits.texts[0].path.as_str(), "/messages/1/content");
    assert_eq!(edits.texts[0].replacement, "call [PHONE]");

    let during = run_with(
        &driver,
        &vendor,
        &cfg,
        Direction::Request,
        Mode::DuringCall,
        &["keep", "call 555-0100"],
        None,
    )
    .await;
    assert!(matches!(during, Ok(Verdict::Flag(_))));

    vendor.always(Behavior::Json(
        json!({ "decision": "redact", "redacted_messages": [
        { "role": "system", "content": "[X]" }, { "role": "user", "content": "[Y]" }] }),
    ));
    assert_eq!(
        run_with(
            &driver,
            &vendor,
            &cfg,
            Direction::Request,
            Mode::PreCall,
            &["only the user text"],
            Some(vec![
                message(Role::System, "rules"),
                message(Role::User, "only the user text")
            ]),
        )
        .await,
        Err(DriverFailure::Error),
        "messages that are not all texts cannot be mapped back"
    );

    for answer in [
        json!({ "decision": "redact" }),
        json!({ "decision": "redact", "redacted_messages": [{ "role": "user", "content": "x" }] }),
        json!({ "decision": "redact", "redacted_messages": [
            { "role": "user", "content": 1 }, { "role": "user", "content": "y" }] }),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            run(&driver, &vendor, &cfg, &["a", "b"]).await,
            Err(DriverFailure::Error),
            "a redaction that cannot be applied fails closed: {answer}"
        );
    }
}

fn evaluation(flags: &[bool]) -> Value {
    json!({
        "status": "success",
        "score": 90,
        "evaluationResults": [{
            "type": "prompt_injections",
            "results": flags.iter().map(|f| json!({
                "name": "x", "score": 1, "label": "l", "confidence_score": 1,
                "reason": "r", "flagged": f })).collect::<Vec<_>>(),
        }],
    })
}

#[tokio::test]
async fn qualifire_evaluate_sends_the_listed_checks_and_invoke_sends_the_evaluation_id() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(evaluation(&[false])));
    let driver = QualifireDriver::new();
    let evaluate = keyed(quali_config(
        &vendor,
        &json!({ "checks": ["prompt_injections", "pii_check"] }),
    ));
    run(&driver, &vendor, &evaluate, &["hello"]).await.unwrap();
    let invoke = keyed(with_extra(
        quali_config(&vendor, &json!({})),
        &json!({ "evaluation_id": "eval-1", "checks": [] }),
    ));
    run(&driver, &vendor, &invoke, &["hello"]).await.unwrap();
    let seen = vendor.requests();
    assert_eq!(seen[0].path, at(&vendor, "v1/evaluation/evaluate"));
    assert_eq!(seen[0].headers["x-qualifire-api-key"], KEY);
    assert!(seen[0].headers.get("authorization").is_none());
    assert_eq!(
        body(&seen[0]),
        json!({ "messages": [{ "role": "user", "content": "hello" }],
            "prompt_injections": true, "pii_check": true })
    );
    assert_eq!(seen[1].path, at(&vendor, "v1/evaluation/invoke"));
    assert_eq!(
        body(&seen[1]),
        json!({ "messages": [{ "role": "user", "content": "hello" }], "evaluation_id": "eval-1" })
    );
}

#[tokio::test]
async fn qualifire_monitor_mode_never_blocks() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = QualifireDriver::new();
    let blocking = keyed(quali_config(&vendor, &json!({})));
    let monitor = keyed(quali_config(&vendor, &json!({ "on_flagged": "monitor" })));
    for (cfg, flags, expect) in [
        (&blocking, vec![false, false], "allow"),
        (&blocking, vec![false, true], "block"),
        (&blocking, vec![true, false], "block"),
        (&monitor, vec![false, true], "flag"),
        (&monitor, vec![false], "allow"),
    ] {
        vendor.always(Behavior::Json(evaluation(&flags)));
        let verdict = run(&driver, &vendor, cfg, &["hello"]).await.unwrap();
        assert_eq!(word(&verdict), expect, "{flags:?}");
    }
}

#[tokio::test]
async fn a_qualifire_answer_that_proves_nothing_never_allows() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(quali_config(&vendor, &json!({})));
    let mut no_status = evaluation(&[false]);
    no_status.as_object_mut().unwrap().remove("status");
    for answer in [
        json!({}),
        no_status,
        json!({ "status": "success", "evaluationResults": [] }),
        json!({ "status": "success", "evaluationResults": [{ "type": "x", "results": [] }] }),
        json!({ "status": "success", "evaluationResults": [{ "type": "x", "results": [{ "flagged": "no" }] }] }),
        json!({ "status": "success", "evaluationResults": [{ "type": "x" }] }),
        json!({ "status": 1, "evaluationResults": [{ "type": "x", "results": [{ "flagged": false }] }] }),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            run(&QualifireDriver::new(), &vendor, &cfg, &["hello"]).await,
            Err(DriverFailure::Error),
            "{answer}"
        );
    }
}

#[tokio::test]
async fn qualifire_needs_exactly_one_of_an_evaluation_id_or_checks() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = QualifireDriver::new();
    let cfg = |extra: Value| {
        let mut config = quali_config(&vendor, &json!({}));
        config.as_object_mut().unwrap().remove("checks");
        keyed(with_extra(config, &extra))
    };
    for (extra, ok) in [
        (json!({}), false),
        (json!({ "checks": [] }), false),
        (json!({ "checks": ["pii_check"] }), true),
        (json!({ "evaluation_id": "e" }), true),
        (json!({ "evaluation_id": "" }), false),
        (
            json!({ "evaluation_id": "e", "checks": ["pii_check"] }),
            false,
        ),
        (json!({ "checks": ["tool_use_quality_check"] }), false),
        (json!({ "checks": ["tool_selection_quality_check"] }), false),
        (
            json!({ "on_flagged": "mask", "checks": ["pii_check"] }),
            false,
        ),
    ] {
        assert_eq!(
            driver.validate(&cfg(extra.clone())).await.is_ok(),
            ok,
            "{extra}"
        );
    }
}

fn enkrypt_summary(summary: Value) -> Value {
    json!({ "summary": summary, "details": {}, "result_message": null })
}

#[tokio::test]
async fn enkryptai_sends_the_guardrail_the_mode_and_one_call_per_text() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(enkrypt_summary(
        json!({ "nsfw": 0, "toxicity": [] }),
    )));
    let cfg = keyed(enkrypt_config(&vendor, &json!({})));
    let driver = EnkryptAiDriver::new();
    run(&driver, &vendor, &cfg, &["one", "two"]).await.unwrap();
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
    assert_eq!(seen.len(), 3);
    assert_eq!(seen[0].path, at(&vendor, "guardrails/guardrail/detect"));
    assert_eq!(seen[0].headers["apikey"], KEY);
    assert_eq!(seen[0].headers["x-enkrypt-guardrail"], "team-guard");
    assert_eq!(seen[0].headers["x-enkrypt-mode"], "prompt");
    assert_eq!(seen[2].headers["x-enkrypt-mode"], "response");
    assert!(seen[0].headers.get("authorization").is_none());
    assert_eq!(body(&seen[0]), json!({ "text": "one" }));
    assert_eq!(body(&seen[1]), json!({ "text": "two" }));
}

#[tokio::test]
async fn enkryptai_blocks_on_any_counter_or_toxicity_and_reads_nothing_it_cannot() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(enkrypt_config(&vendor, &json!({})));
    let driver = EnkryptAiDriver::new();
    for (summary, expect) in [
        (json!({ "nsfw": 0, "pii": 0, "toxicity": [] }), Ok("allow")),
        (json!({ "injection_attack": 1 }), Ok("block")),
        (json!({ "pii": 2 }), Ok("block")),
        (json!({ "toxicity": ["insult"] }), Ok("block")),
        (json!({ "nsfw": 0, "keyword_detected": 3 }), Ok("block")),
        (json!({ "nsfw": "0" }), Err(DriverFailure::Error)),
        (json!({ "nsfw": null }), Err(DriverFailure::Error)),
        (json!("none"), Err(DriverFailure::Error)),
    ] {
        vendor.always(Behavior::Json(enkrypt_summary(summary.clone())));
        let got = run(&driver, &vendor, &cfg, &["hello"])
            .await
            .map(|v| word(&v));
        assert_eq!(got, expect, "{summary}");
    }
    vendor.always(Behavior::Json(json!({ "details": {} })));
    assert_eq!(
        run(&driver, &vendor, &cfg, &["hello"]).await,
        Err(DriverFailure::Error)
    );
}

#[tokio::test]
async fn enkryptai_stops_at_the_first_block_and_bounds_its_calls() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.then(Behavior::Json(enkrypt_summary(json!({ "pii": 1 }))));
    vendor.always(Behavior::Json(enkrypt_summary(json!({ "pii": 0 }))));
    let cfg = keyed(enkrypt_config(
        &vendor,
        &json!({ "max_calls_per_request": 2 }),
    ));
    let driver = EnkryptAiDriver::new();
    assert!(matches!(
        run(&driver, &vendor, &cfg, &["a", "b"]).await,
        Ok(Verdict::Block(_))
    ));
    assert_eq!(vendor.requests().len(), 1);
    assert_eq!(
        run(&driver, &vendor, &cfg, &["a", "b", "c"]).await,
        Err(DriverFailure::Error)
    );
    assert_eq!(vendor.requests().len(), 1, "over the bound nothing is sent");
}

#[tokio::test]
async fn an_unusable_config_is_refused_by_every_driver_of_the_batch() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for (name, extra) in [
        ("promptguard", json!({ "surprise": 1 })),
        ("qualifire", json!({ "surprise": 1 })),
        ("enkryptai", json!({ "guardrail_name": "" })),
        ("enkryptai", json!({ "guardrail_name": "bad\nname" })),
        ("enkryptai", json!({ "max_calls_per_request": 0 })),
    ] {
        let (driver, cfg) = all(&vendor, &extra)
            .into_iter()
            .find(|(d, _)| d.name() == name)
            .unwrap();
        assert!(
            driver.validate(&cfg).await.is_err(),
            "{name} accepted {extra}"
        );
    }
    for (driver, cfg) in all(&vendor, &json!({})) {
        assert!(driver.validate(&cfg).await.is_ok(), "{}", driver.name());
    }
}

#[tokio::test]
async fn a_vendor_failure_never_allows_on_any_driver_of_the_batch() {
    for (behavior, failure) in [
        (Behavior::Status(401), DriverFailure::Error),
        (Behavior::Status(422), DriverFailure::Error),
        (Behavior::Status(429), DriverFailure::Error),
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
async fn no_driver_of_the_batch_can_use_the_host_identity_or_a_second_credential() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for key in [
        "role_arn",
        "profile",
        "use_default_credentials",
        "credential_chain",
        "api_key",
    ] {
        for (driver, cfg) in all(&vendor, &json!({ key: "x" })) {
            assert!(
                driver.validate(&cfg).await.is_err(),
                "{} accepted {key}",
                driver.name()
            );
        }
    }
    vendor.always(Behavior::Json(decision("allow")));
    for (driver, mut cfg) in all(&vendor, &json!({})) {
        for secrets in [vec![], vec![("api_key", "")], vec![("bearer_token", "x")]] {
            cfg.secrets = secrets
                .into_iter()
                .map(|(k, v)| (k.to_owned(), SecretValue::new(v)))
                .collect();
            assert!(driver.validate(&cfg).await.is_err(), "{}", driver.name());
            assert_eq!(
                run(driver.as_ref(), &vendor, &cfg, &["hello"]).await,
                Err(DriverFailure::Error),
                "{}",
                driver.name()
            );
        }
    }
    assert!(vendor.requests().is_empty());
}

#[tokio::test]
async fn a_redirect_never_carries_the_key_of_a_driver_to_another_address() {
    let count = all(&FakeGuardrailVendor::start().await.unwrap(), &json!({})).len();
    for index in 0..count {
        let vendor = FakeGuardrailVendor::start().await.unwrap();
        let landing = FakeGuardrailVendor::start().await.unwrap();
        vendor.always(Behavior::Redirect(landing.base().unwrap().to_string()));
        let (driver, cfg) = all(&vendor, &json!({})).into_iter().nth(index).unwrap();
        assert_eq!(
            run(driver.as_ref(), &vendor, &cfg, &["hello"]).await,
            Err(DriverFailure::Error),
            "{}",
            driver.name()
        );
        assert_eq!(vendor.requests().len(), 1, "{}", driver.name());
        assert!(
            landing.requests().is_empty(),
            "{} followed the redirect",
            driver.name()
        );
    }
}

#[tokio::test]
async fn a_conversation_without_text_makes_no_vendor_call() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(decision("block")));
    for (driver, cfg) in all(&vendor, &json!({})) {
        for texts in [vec![], vec![""]] {
            let verdict = run(driver.as_ref(), &vendor, &cfg, &texts).await;
            assert!(matches!(verdict, Ok(Verdict::Allow)), "{}", driver.name());
        }
    }
    assert!(vendor.requests().is_empty());
}

fn content_chars(node: &Value) -> usize {
    match node {
        Value::Object(map) => map
            .iter()
            .map(|(key, value)| match (key.as_str(), value) {
                ("content", Value::String(text)) => text.chars().count(),
                _ => content_chars(value),
            })
            .sum(),
        Value::Array(items) => items.iter().map(content_chars).sum(),
        _ => 0,
    }
}

#[tokio::test]
async fn an_oversized_structured_conversation_reaches_no_driver_of_the_batch_beyond_the_bound() {
    use futures_util::future::BoxFuture;
    use litellm_domain::guardrails::input::{
        GuardrailInput, OnOversize, OversizeOutcome, RequestFacts, ScanScope, TextPath, TextRef,
        apply_oversize,
    };
    use litellm_domain::ids::ModelGroupId;
    use litellm_ports::guardrail::{
        GuardrailCx, ModelCallError, ModelCallReply, ModelCallRequest, ModelCaller, UnitMeter,
    };
    use ulid::Ulid;

    struct NoModels;
    impl ModelCaller for NoModels {
        fn call<'a>(
            &'a self,
            _group: &'a str,
            _req: ModelCallRequest,
        ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>> {
            Box::pin(async { Err(ModelCallError::Unavailable) })
        }
    }

    let big = "x".repeat(400);
    let text = |i: usize| TextRef {
        path: TextPath::new(format!("/messages/{i}/content")),
        text: big.clone(),
    };
    let input = GuardrailInput {
        direction: Direction::Request,
        texts: vec![text(0), text(1)],
        images: Vec::new(),
        unscannable: Vec::new(),
        tools: Vec::new(),
        tool_calls: Vec::new(),
        structured_messages: Some(vec![message(Role::System, &big), message(Role::User, &big)]),
        mcp: None,
        model: ModelGroupId::new(Ulid::from_parts(1, 1)),
        stream_holdback_chars: None,
    };
    let scope = ScanScope {
        max_input_chars: Some(500),
        on_oversize: OnOversize::EvaluatePrefix,
        ..ScanScope::default()
    };
    let OversizeOutcome::Prefix { input: cut, .. } = apply_oversize(input, &scope) else {
        panic!("expected a prefix");
    };
    let probe = FakeGuardrailVendor::start().await.unwrap();
    for (driver, cfg) in all(&probe, &json!({})) {
        let vendor = FakeGuardrailVendor::start().await.unwrap();
        vendor.always(Behavior::Json(json!({
            "decision": "allow", "summary": { "pii": 0 },
            "status": "success",
            "evaluationResults": [{ "type": "x", "results": [{ "flagged": false }] }],
        })));
        let cfg = ResolvedGuardrail {
            config: with_extra(
                cfg.config.clone(),
                &json!({ "api_base": vendor.base().unwrap().to_string() }),
            ),
            ..cfg
        };
        let egress = super::cloud_a::loopback(&vendor);
        let cx = GuardrailCx {
            cfg: &cfg,
            mode: Mode::PreCall,
            input: &cut,
            egress: egress.as_ref(),
            models: &NoModels,
            request: &RequestFacts::default(),
            now: jiff::Timestamp::now(),
            units: &UnitMeter::default(),
            vault: &litellm_ports::guardrail::PiiVault::default(),
        };
        driver.check(&cx).await.unwrap();
        let sent: usize = vendor
            .requests()
            .iter()
            .map(|r| content_chars(&body(r)) + text_of(r))
            .sum();
        assert!(
            (1..=500).contains(&sent),
            "{} sent {sent} characters under a bound of 500",
            driver.name()
        );
    }
}

fn text_of(request: &litellm_test_suite::fake_guardrail_vendor::Received) -> usize {
    body(request)
        .get("text")
        .and_then(Value::as_str)
        .map_or(0, |t| t.chars().count())
}
