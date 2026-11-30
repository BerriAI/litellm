//! The vendor drivers of plan Task 55 that have public documentation (cisco_ai_defense,
//! panw_prisma_airs; design §8.20.10) against the local fake vendor. Request shapes follow the
//! public references cited in each driver (read 2026-11-21). The assertions are about our
//! invariants: which credential goes out, when a request is blocked, and that an answer we
//! cannot read never allows.

use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, Role};
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_saas::cisco::CiscoAiDefenseDriver;
use litellm_infra_guardrails_saas::panw::PanwPrismaAirsDriver;
use litellm_ports::guardrail::{GuardrailDriver, ResolvedGuardrail};
use litellm_test_suite::fake_guardrail_vendor::{Behavior, FakeGuardrailVendor};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::saas_s1::{at, base, body, keyed, message, run, run_with, with_extra};

const KEY: &str = "test-only-vendor-key";

fn cisco_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        base(vendor, &json!({})),
        &with_extra(
            json!({ "enabled_rules": ["PII", "Prompt Injection"] }),
            extra,
        ),
    )
}

fn panw_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        base(vendor, &json!({})),
        &with_extra(json!({ "profile_name": "profile-1" }), extra),
    )
}

fn all(
    vendor: &FakeGuardrailVendor,
    extra: &Value,
) -> Vec<(Box<dyn GuardrailDriver>, ResolvedGuardrail)> {
    vec![
        (
            Box::new(CiscoAiDefenseDriver::new()),
            keyed(with_extra(cisco_config(vendor, &json!({})), extra)),
        ),
        (
            Box::new(PanwPrismaAirsDriver::new()),
            keyed(with_extra(panw_config(vendor, &json!({})), extra)),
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

#[tokio::test]
async fn cisco_sends_the_conversation_the_rules_and_its_own_key_header() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "is_safe": true })));
    let cfg = keyed(cisco_config(&vendor, &json!({})));
    run_with(
        &CiscoAiDefenseDriver::new(),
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
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "api/v1/inspect/chat"));
    assert_eq!(seen.headers["x-cisco-ai-defense-api-key"], KEY);
    assert!(seen.headers.get("authorization").is_none());
    assert_eq!(
        body(&seen),
        json!({
            "messages": [
                { "role": "system", "content": "rules" },
                { "role": "user", "content": "question" },
            ],
            "config": { "enabled_rules": [{ "rule_name": "PII" }, { "rule_name": "Prompt Injection" }] },
        })
    );
}

#[tokio::test]
async fn cisco_decides_on_is_safe_alone_and_never_on_an_undocumented_action() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let blocking = keyed(cisco_config(&vendor, &json!({})));
    let monitor = keyed(cisco_config(&vendor, &json!({ "on_flagged": "monitor" })));
    let driver = CiscoAiDefenseDriver::new();
    for (cfg, answer, expect) in [
        (&blocking, json!({ "is_safe": true }), Ok("allow")),
        (
            &blocking,
            json!({ "is_safe": true, "action": "block" }),
            Ok("allow"),
        ),
        (&blocking, json!({ "is_safe": false }), Ok("block")),
        (
            &blocking,
            json!({ "is_safe": false, "action": "allow" }),
            Ok("block"),
        ),
        (&monitor, json!({ "is_safe": false }), Ok("flag")),
        (&monitor, json!({ "is_safe": true }), Ok("allow")),
        (&blocking, json!({}), Err(DriverFailure::Error)),
        (
            &blocking,
            json!({ "action": "allow" }),
            Err(DriverFailure::Error),
        ),
        (
            &blocking,
            json!({ "is_safe": "yes" }),
            Err(DriverFailure::Error),
        ),
        (
            &blocking,
            json!({ "is_safe": null }),
            Err(DriverFailure::Error),
        ),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        let got = run(&driver, &vendor, cfg, &["hello"])
            .await
            .map(|v| word(&v));
        assert_eq!(got, expect, "{answer}");
    }
}

#[tokio::test]
async fn cisco_needs_exactly_one_of_rules_or_an_integration_profile() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = CiscoAiDefenseDriver::new();
    let cfg = |extra: Value| {
        let mut config = cisco_config(&vendor, &json!({}));
        config.as_object_mut().unwrap().remove("enabled_rules");
        keyed(with_extra(config, &extra))
    };
    for (extra, ok) in [
        (json!({}), false),
        (json!({ "enabled_rules": [] }), false),
        (json!({ "enabled_rules": ["PII"] }), true),
        (json!({ "enabled_rules": ["Made Up Rule"] }), false),
        (json!({ "integration_profile_id": "p" }), true),
        (
            json!({ "integration_profile_id": "p", "integration_profile_version": "2" }),
            true,
        ),
        (json!({ "integration_profile_id": "" }), false),
        (
            json!({ "integration_profile_id": "p", "enabled_rules": ["PII"] }),
            false,
        ),
        (
            json!({ "integration_profile_version": "2", "enabled_rules": ["PII"] }),
            false,
        ),
        (
            json!({ "on_flagged": "mask", "enabled_rules": ["PII"] }),
            false,
        ),
    ] {
        assert_eq!(
            driver.validate(&cfg(extra.clone())).await.is_ok(),
            ok,
            "{extra}"
        );
    }
    let vendor2 = FakeGuardrailVendor::start().await.unwrap();
    vendor2.always(Behavior::Json(json!({ "is_safe": true })));
    let profile = keyed(with_extra(
        {
            let mut c = cisco_config(&vendor2, &json!({}));
            c.as_object_mut().unwrap().remove("enabled_rules");
            c
        },
        &json!({ "integration_profile_id": "prof-9", "integration_profile_version": "3" }),
    ));
    run(&driver, &vendor2, &profile, &["hello"]).await.unwrap();
    assert_eq!(
        body(&vendor2.requests()[0])["config"],
        json!({ "integration_profile_id": "prof-9", "integration_profile_version": "3" })
    );
}

#[tokio::test]
async fn panw_sends_the_profile_the_direction_and_chunks_at_the_vendors_limits() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(
        json!({ "action": "allow", "category": "benign" }),
    ));
    let cfg = keyed(panw_config(&vendor, &json!({})));
    let driver = PanwPrismaAirsDriver::new();
    let long = "x".repeat(25_000);
    run(&driver, &vendor, &cfg, &[long.as_str(), "tail"])
        .await
        .unwrap();
    run_with(
        &driver,
        &vendor,
        &cfg,
        Direction::Response,
        Mode::PostCall,
        &[long.as_str()],
        None,
    )
    .await
    .unwrap();
    let seen = vendor.requests();
    assert_eq!(seen.len(), 2, "one call per check");
    assert_eq!(seen[0].path, at(&vendor, "v1/scan/sync/request"));
    assert_eq!(seen[0].headers["x-pan-token"], KEY);
    assert!(seen[0].headers.get("authorization").is_none());
    let sent = body(&seen[0]);
    assert_eq!(sent["ai_profile"], json!({ "profile_name": "profile-1" }));
    assert!(sent["tr_id"].as_str().is_some_and(|id| !id.is_empty()));
    let prompts: Vec<&str> = sent["contents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["prompt"].as_str().unwrap())
        .collect();
    assert!(
        prompts.iter().all(|p| p.chars().count() <= 10_000),
        "prompt limit"
    );
    assert_eq!(prompts.concat(), format!("{long}tail"));
    let reply: Vec<String> = body(&seen[1])["contents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["response"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(reply.len(), 2, "25000 characters at 20000 per item");
    assert!(
        reply.iter().all(|p| p.chars().count() <= 20_000),
        "response limit"
    );
}

#[tokio::test]
async fn panw_follows_the_action_of_the_profile_and_never_guesses() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(panw_config(&vendor, &json!({})));
    let driver = PanwPrismaAirsDriver::new();
    for (answer, expect) in [
        (
            json!({ "action": "allow", "category": "benign" }),
            Ok("allow"),
        ),
        (json!({ "action": "allow" }), Ok("allow")),
        (
            json!({ "action": "allow", "category": "malicious" }),
            Ok("flag"),
        ),
        (
            json!({ "action": "block", "category": "malicious" }),
            Ok("block"),
        ),
        (
            json!({ "action": "block", "category": "benign" }),
            Ok("block"),
        ),
        (json!({}), Err(DriverFailure::Error)),
        (json!({ "category": "benign" }), Err(DriverFailure::Error)),
        (json!({ "action": "quarantine" }), Err(DriverFailure::Error)),
        (json!({ "action": null }), Err(DriverFailure::Error)),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        let got = run(&driver, &vendor, &cfg, &["hello"])
            .await
            .map(|v| word(&v));
        assert_eq!(got, expect, "{answer}");
    }
}

#[tokio::test]
async fn panw_needs_exactly_one_profile_reference() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = PanwPrismaAirsDriver::new();
    let cfg = |extra: Value| {
        let mut config = panw_config(&vendor, &json!({}));
        config.as_object_mut().unwrap().remove("profile_name");
        keyed(with_extra(config, &extra))
    };
    for (extra, ok) in [
        (json!({}), false),
        (json!({ "profile_name": "p" }), true),
        (json!({ "profile_id": "id-1" }), true),
        (json!({ "profile_name": "p", "profile_id": "id-1" }), false),
        (json!({ "profile_name": "" }), false),
    ] {
        assert_eq!(
            driver.validate(&cfg(extra.clone())).await.is_ok(),
            ok,
            "{extra}"
        );
    }
    vendor.always(Behavior::Json(json!({ "action": "allow" })));
    let by_id = cfg(json!({ "profile_id": "id-1" }));
    run(&driver, &vendor, &by_id, &["hello"]).await.unwrap();
    assert_eq!(
        body(&vendor.requests()[0])["ai_profile"],
        json!({ "profile_id": "id-1" })
    );
}

#[tokio::test]
async fn a_vendor_failure_never_allows_on_any_driver_of_the_batch() {
    for (behavior, failure) in [
        (Behavior::Status(400), DriverFailure::Error),
        (Behavior::Status(401), DriverFailure::Error),
        (Behavior::Status(413), DriverFailure::Error),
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
async fn no_driver_of_the_batch_can_use_the_host_identity_or_a_missing_key() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for key in ["role_arn", "profile", "use_default_credentials", "api_key"] {
        for (driver, cfg) in all(&vendor, &json!({ key: "x" })) {
            assert!(
                driver.validate(&cfg).await.is_err(),
                "{} accepted {key}",
                driver.name()
            );
        }
    }
    vendor.always(Behavior::Json(
        json!({ "is_safe": true, "action": "allow" }),
    ));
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
async fn a_call_without_text_makes_no_vendor_call() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(
        json!({ "is_safe": false, "action": "block" }),
    ));
    for (driver, cfg) in all(&vendor, &json!({})) {
        for texts in [vec![], vec![""]] {
            let verdict = run(driver.as_ref(), &vendor, &cfg, &texts).await;
            assert!(matches!(verdict, Ok(Verdict::Allow)), "{}", driver.name());
        }
    }
    assert!(vendor.requests().is_empty());
}
