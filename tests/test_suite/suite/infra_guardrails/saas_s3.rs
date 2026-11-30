//! The vendor drivers of plan Task 54 that have public documentation (akto, repelloai; design
//! §8.20.10) against the local fake vendor. Request shapes follow the public references cited in
//! each driver (read 2026-11-21). The assertions are about our invariants: which credential goes
//! out, when a request is blocked, that an answer we cannot read never allows, and that a held
//! request is never waved through.

use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::Direction;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_saas::akto::AktoDriver;
use litellm_infra_guardrails_saas::repello::RepelloDriver;
use litellm_ports::guardrail::{GuardrailDriver, ResolvedGuardrail};
use litellm_test_suite::fake_guardrail_vendor::{Behavior, FakeGuardrailVendor};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::saas_s1::{at, base, body, keyed, run, run_with, with_extra};

const KEY: &str = "test-only-vendor-key";

fn akto_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(base(vendor, &json!({})), extra)
}

fn repello_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        base(vendor, &json!({})),
        &with_extra(json!({ "asset_id": "asset-1" }), extra),
    )
}

fn all(
    vendor: &FakeGuardrailVendor,
    extra: &Value,
) -> Vec<(Box<dyn GuardrailDriver>, ResolvedGuardrail)> {
    vec![
        (
            Box::new(AktoDriver::new()),
            keyed(with_extra(akto_config(vendor, &json!({})), extra)),
        ),
        (
            Box::new(RepelloDriver::new()),
            keyed(with_extra(repello_config(vendor, &json!({})), extra)),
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

fn guardrails(result: Value) -> Value {
    json!({ "success": true, "data": { "success": true, "guardrailsResult": result } })
}

#[tokio::test]
async fn akto_sends_the_mirrored_exchange_with_the_three_flags_and_the_raw_token() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(guardrails(json!({ "Allowed": true }))));
    let cfg = keyed(akto_config(
        &vendor,
        &json!({ "account_id": "42", "vxlan_id": "7" }),
    ));
    let driver = AktoDriver::new();
    run(&driver, &vendor, &cfg, &["question", "more"])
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
    assert_eq!(seen[0].path, at(&vendor, "api/http-proxy"));
    let query = seen[0].query.clone().unwrap();
    for flag in [
        "guardrails=true",
        "response_guardrails=true",
        "ingest_data=true",
    ] {
        assert!(query.split('&').any(|part| part == flag), "{query}");
    }
    assert_eq!(
        seen[0].headers["authorization"], KEY,
        "the token goes in as it is"
    );
    let sent = body(&seen[0]);
    assert_eq!(sent["akto_account_id"], "42");
    assert_eq!(sent["akto_vxlan_id"], "7");
    assert_eq!(sent["method"], "POST");
    assert!(sent["type"].is_null());
    for key in [
        "requestPayload",
        "responsePayload",
        "requestHeaders",
        "tag",
        "time",
    ] {
        assert!(
            sent[key].is_string(),
            "{key} is a string in the mirrored exchange"
        );
    }
    let request_body: Value =
        serde_json::from_str(sent["requestPayload"].as_str().unwrap()).unwrap();
    assert_eq!(request_body["body"], "question\nmore");
    let reply_body: Value =
        serde_json::from_str(body(&seen[1])["responsePayload"].as_str().unwrap()).unwrap();
    assert_eq!(reply_body["body"], "reply");
}

#[tokio::test]
async fn akto_blocks_unless_the_answer_says_it_is_allowed_or_only_an_alert() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(akto_config(&vendor, &json!({})));
    let driver = AktoDriver::new();
    for (result, expect) in [
        (json!({ "Allowed": true }), Ok("allow")),
        (json!({ "allowed": true }), Ok("allow")),
        (
            json!({ "Allowed": false, "behaviour": "block" }),
            Ok("block"),
        ),
        (json!({ "Allowed": false }), Ok("block")),
        (
            json!({ "Allowed": false, "behaviour": "something_new" }),
            Ok("block"),
        ),
        (
            json!({ "Allowed": false, "behaviour": "human_approval", "activityId": "a1" }),
            Ok("block"),
        ),
        (
            json!({ "Allowed": false, "behaviour": "alert" }),
            Ok("flag"),
        ),
        (json!({ "Allowed": false, "behaviour": "warn" }), Ok("flag")),
        (
            json!({ "Allowed": true, "Modified": true, "ModifiedPayload": "x" }),
            Err(DriverFailure::Error),
        ),
        (json!({}), Err(DriverFailure::Error)),
        (json!({ "Allowed": "yes" }), Err(DriverFailure::Error)),
    ] {
        vendor.always(Behavior::Json(guardrails(result.clone())));
        let got = run(&driver, &vendor, &cfg, &["hello"])
            .await
            .map(|v| word(&v));
        assert_eq!(got, expect, "{result}");
    }
    for answer in [
        json!({}),
        json!({ "data": {} }),
        json!({ "data": { "success": true } }),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            run(&driver, &vendor, &cfg, &["hello"]).await,
            Err(DriverFailure::Error),
            "no guardrailsResult is no verdict: {answer}"
        );
    }
}

#[tokio::test]
async fn akto_reads_the_result_of_the_direction_of_the_call_when_both_flags_nest_them() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(akto_config(&vendor, &json!({})));
    let driver = AktoDriver::new();
    vendor.always(Behavior::Json(guardrails(json!({
        "requestResult": { "Allowed": true },
        "responseResult": { "Allowed": false, "behaviour": "block" },
    }))));
    assert!(matches!(
        run(&driver, &vendor, &cfg, &["hello"]).await,
        Ok(Verdict::Allow)
    ));
    assert!(matches!(
        run_with(
            &driver,
            &vendor,
            &cfg,
            Direction::Response,
            Mode::PostCall,
            &["hello"],
            None
        )
        .await,
        Ok(Verdict::Block(_))
    ));
}

#[tokio::test]
async fn akto_needs_its_own_host_and_numeric_ids() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = AktoDriver::new();
    let mut no_base = akto_config(&vendor, &json!({}));
    no_base.as_object_mut().unwrap().remove("api_base");
    assert!(driver.validate(&keyed(no_base)).await.is_err());
    for extra in [
        json!({ "account_id": "" }),
        json!({ "account_id": "12a" }),
        json!({ "vxlan_id": "-1" }),
        json!({ "surprise": 1 }),
    ] {
        assert!(
            driver
                .validate(&keyed(akto_config(&vendor, &extra)))
                .await
                .is_err(),
            "{extra}"
        );
    }
}

#[tokio::test]
async fn repello_verdicts_block_flag_allow_and_never_guess() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(repello_config(&vendor, &json!({})));
    let driver = RepelloDriver::new();
    for (answer, expect) in [
        (json!({ "verdict": "passed" }), Ok("allow")),
        (
            json!({ "verdict": "flagged", "policies_violated": [] }),
            Ok("flag"),
        ),
        (json!({ "verdict": "blocked" }), Ok("block")),
        (json!({}), Err(DriverFailure::Error)),
        (
            json!({ "verdict": "quarantined" }),
            Err(DriverFailure::Error),
        ),
        (json!({ "verdict": null }), Err(DriverFailure::Error)),
        (json!({ "verdict": true }), Err(DriverFailure::Error)),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        let got = run(&driver, &vendor, &cfg, &["hello"])
            .await
            .map(|v| word(&v));
        assert_eq!(got, expect, "{answer}");
    }
}

#[tokio::test]
async fn repello_scans_the_joined_text_of_its_direction_with_its_own_key_header() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "verdict": "passed" })));
    let cfg = keyed(repello_config(&vendor, &json!({})));
    let driver = RepelloDriver::new();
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
    assert_eq!(seen[0].path, at(&vendor, "sdk/v1/analyze/prompt"));
    assert_eq!(seen[0].headers["x-api-key"], KEY);
    assert!(seen[0].headers.get("authorization").is_none());
    assert_eq!(
        body(&seen[0]),
        json!({ "asset_id": "asset-1", "scan_data": { "prompt": "one\ntwo" } })
    );
    assert_eq!(seen[1].path, at(&vendor, "sdk/v1/analyze/response"));
    assert_eq!(
        body(&seen[1]),
        json!({ "asset_id": "asset-1", "scan_data": { "response": "reply" } })
    );
}

#[tokio::test]
async fn repello_needs_an_asset_id() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = RepelloDriver::new();
    let mut missing = repello_config(&vendor, &json!({}));
    missing.as_object_mut().unwrap().remove("asset_id");
    assert!(driver.validate(&keyed(missing)).await.is_err());
    for extra in [json!({ "asset_id": "" }), json!({ "policies": [] })] {
        assert!(
            driver
                .validate(&keyed(repello_config(&vendor, &extra)))
                .await
                .is_err(),
            "{extra}"
        );
    }
}

#[tokio::test]
async fn a_vendor_failure_never_allows_on_any_driver_of_the_batch() {
    for (behavior, failure) in [
        (Behavior::Status(400), DriverFailure::Error),
        (Behavior::Status(401), DriverFailure::Error),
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
    vendor.always(Behavior::Json(json!({ "verdict": "passed" })));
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
    vendor.always(Behavior::Json(json!({ "verdict": "blocked" })));
    for (driver, cfg) in all(&vendor, &json!({})) {
        for texts in [vec![], vec![""]] {
            let verdict = run(driver.as_ref(), &vendor, &cfg, &texts).await;
            assert!(matches!(verdict, Ok(Verdict::Allow)), "{}", driver.name());
        }
    }
    assert!(vendor.requests().is_empty());
}
