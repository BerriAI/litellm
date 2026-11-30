//! The vendor drivers whose wire comes from the reference implementation (onyx, airia, ovalix,
//! noma_v2, zscaler_ai_guard, singulr, alice, xecguard, vigil_guard, prompt_security, pillar,
//! lasso) against the local fake vendor. The request shapes follow the reference files cited in
//! each driver (read 2026-11-25), they are not vendor-documented. The assertions are about our
//! invariants: which credential goes out and where, what a request carries, when it is blocked,
//! and that an answer we cannot read never allows.

use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::Direction;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_saas::airia::AiriaDriver;
use litellm_infra_guardrails_saas::alice::AliceDriver;
use litellm_infra_guardrails_saas::hiddenlayer::HiddenLayerDriver;
use litellm_infra_guardrails_saas::lasso::LassoDriver;
use litellm_infra_guardrails_saas::noma_v2::NomaV2Driver;
use litellm_infra_guardrails_saas::onyx::OnyxDriver;
use litellm_infra_guardrails_saas::ovalix::OvalixDriver;
use litellm_infra_guardrails_saas::pillar::PillarDriver;
use litellm_infra_guardrails_saas::prompt_security::PromptSecurityDriver;
use litellm_infra_guardrails_saas::rubrik::RubrikDriver;
use litellm_infra_guardrails_saas::singulr::SingulrDriver;
use litellm_infra_guardrails_saas::straiker::StraikerDriver;
use litellm_infra_guardrails_saas::vigil_guard::VigilGuardDriver;
use litellm_infra_guardrails_saas::xecguard::XecGuardDriver;
use litellm_infra_guardrails_saas::zscaler_ai_guard::ZscalerAiGuardDriver;
use litellm_ports::guardrail::{GuardrailDriver, ResolvedGuardrail};
use litellm_test_suite::fake_guardrail_vendor::{Behavior, FakeGuardrailVendor};
use serde_json::{Value, json};

use super::saas_s1::{at, base, body, instance, keyed, run, run_with, with_extra};

const KEY: &str = "test-only-vendor-key";

fn ovalix_extra(auth: &str) -> Value {
    json!({
        "checkpoint_path": "/tracking/checkpoint",
        "auth_header": auth,
        "application_id": "app-1",
        "pre_checkpoint_id": "pre-1",
        "post_checkpoint_id": "post-1",
    })
}

fn config_for(name: &str, vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    let specific = match name {
        "ovalix" => ovalix_extra("bearer"),
        "zscaler_ai_guard" => json!({ "policy_id": 7 }),
        "noma_v2" => json!({ "application_id": "app-1" }),
        "singulr" => json!({ "application_id": "app-1", "guardrail_id": "g-1" }),
        _ => json!({}),
    };
    with_extra(with_extra(base(vendor, &json!({})), &specific), extra)
}

fn driver_for(name: &str) -> Box<dyn GuardrailDriver> {
    match name {
        "onyx" => Box::new(OnyxDriver::new()),
        "airia" => Box::new(AiriaDriver::new()),
        "ovalix" => Box::new(OvalixDriver::new()),
        "noma_v2" => Box::new(NomaV2Driver::new()),
        "zscaler_ai_guard" => Box::new(ZscalerAiGuardDriver::new()),
        "singulr" => Box::new(SingulrDriver::new()),
        "alice" => Box::new(AliceDriver::new()),
        "xecguard" => Box::new(XecGuardDriver::new()),
        "vigil_guard" => Box::new(VigilGuardDriver::new()),
        "prompt_security" => Box::new(PromptSecurityDriver::new()),
        "pillar" => Box::new(PillarDriver::new()),
        "lasso" => Box::new(LassoDriver::new()),
        "hiddenlayer" => Box::new(HiddenLayerDriver::new()),
        "rubrik" => Box::new(RubrikDriver::new()),
        "straiker" => Box::new(StraikerDriver::new()),
        other => panic!("{other}"),
    }
}

const NAMES: [&str; 12] = [
    "onyx",
    "airia",
    "ovalix",
    "noma_v2",
    "zscaler_ai_guard",
    "singulr",
    "alice",
    "xecguard",
    "vigil_guard",
    "prompt_security",
    "pillar",
    "lasso",
];

fn every_name() -> Vec<&'static str> {
    NAMES
        .into_iter()
        .chain(["hiddenlayer", "rubrik", "straiker"])
        .collect()
}

fn cfg(name: &str, vendor: &FakeGuardrailVendor) -> ResolvedGuardrail {
    keyed(config_for(name, vendor, &json!({})))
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

fn replacements(verdict: &Verdict) -> Vec<(String, String)> {
    match verdict {
        Verdict::Modify(edits) => edits
            .texts
            .iter()
            .map(|e| (e.path.as_str().to_owned(), e.replacement.clone()))
            .collect(),
        other => panic!("{other:?}"),
    }
}

async fn verdict_of(
    name: &str,
    vendor: &FakeGuardrailVendor,
    answer: Value,
    texts: &[&str],
) -> &'static str {
    vendor.always(Behavior::Json(answer));
    let result = run(driver_for(name).as_ref(), vendor, &cfg(name, vendor), texts)
        .await
        .unwrap();
    word(&result)
}

#[tokio::test]
async fn an_answer_that_cannot_be_read_never_allows() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for name in every_name() {
        for behavior in [
            Behavior::Json(json!({})),
            Behavior::Json(json!([1, 2])),
            Behavior::Raw(b"not json".to_vec()),
            Behavior::Status(500),
            Behavior::Status(401),
        ] {
            let passthrough = matches!(&behavior, Behavior::Json(Value::Object(o)) if o.is_empty());
            if name == "rubrik" && passthrough {
                continue;
            }
            vendor.always(behavior.clone());
            let result = run(
                driver_for(name).as_ref(),
                &vendor,
                &cfg(name, &vendor),
                &["hello"],
            )
            .await;
            assert!(
                result.is_err(),
                "{name} let {behavior:?} through: {result:?}"
            );
        }
    }
}

#[tokio::test]
async fn a_unreachable_vendor_status_is_told_apart_from_a_refusal() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for name in every_name() {
        vendor.always(Behavior::Status(503));
        let down = run(
            driver_for(name).as_ref(),
            &vendor,
            &cfg(name, &vendor),
            &["hello"],
        )
        .await;
        assert!(matches!(down, Err(DriverFailure::Unreachable)), "{name}");
        vendor.always(Behavior::Status(403));
        let refused = run(
            driver_for(name).as_ref(),
            &vendor,
            &cfg(name, &vendor),
            &["hello"],
        )
        .await;
        assert!(matches!(refused, Err(DriverFailure::Error)), "{name}");
    }
}

#[tokio::test]
async fn nothing_is_sent_when_there_is_no_text() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for name in every_name() {
        let result = run(
            driver_for(name).as_ref(),
            &vendor,
            &cfg(name, &vendor),
            &["", ""],
        )
        .await
        .unwrap();
        assert_eq!(word(&result), "allow", "{name}");
    }
    assert!(vendor.requests().is_empty());
}

#[tokio::test]
async fn an_instance_without_its_key_is_refused_at_validation() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for name in every_name()
        .into_iter()
        .filter(|n| !["noma_v2", "hiddenlayer"].contains(n))
    {
        let keyless = instance(config_for(name, &vendor, &json!({})), None);
        let verdict = driver_for(name).validate(&keyless).await;
        assert!(verdict.is_err(), "{name} accepted an instance with no key");
        let keyed = cfg(name, &vendor);
        assert!(driver_for(name).validate(&keyed).await.is_ok(), "{name}");
    }
}

#[tokio::test]
async fn an_unknown_configuration_key_is_refused() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for name in every_name() {
        let cfg = keyed(config_for(name, &vendor, &json!({ "surprise": true })));
        assert!(driver_for(name).validate(&cfg).await.is_err(), "{name}");
    }
}

#[tokio::test]
async fn a_plain_http_endpoint_needs_the_instance_to_allow_it() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for name in every_name() {
        let cfg = keyed(config_for(
            name,
            &vendor,
            &json!({ "allow_insecure_http": false }),
        ));
        assert!(driver_for(name).validate(&cfg).await.is_err(), "{name}");
    }
}

#[tokio::test]
async fn onyx_keeps_the_key_in_the_path_and_sends_only_the_texts() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "allowed": true })));
    let c = cfg("onyx", &vendor);
    run(&OnyxDriver::new(), &vendor, &c, &["hello"])
        .await
        .unwrap();
    let seen = vendor.requests().remove(0);
    assert_eq!(
        seen.path,
        at(&vendor, &format!("guard/evaluate/v1/{KEY}/litellm"))
    );
    assert!(seen.headers.get("authorization").is_none());
    let sent = body(&seen);
    assert_eq!(
        sent["payload"],
        json!({ "messages": [{ "role": "user", "content": "hello" }] })
    );
    assert_eq!(sent["input_type"], "request");
    assert!(
        sent["conversation_id"]
            .as_str()
            .is_some_and(|id| id.len() == 36)
    );
    let response = run_with(
        &OnyxDriver::new(),
        &vendor,
        &c,
        Direction::Response,
        Mode::PostCall,
        &["answer"],
        None,
    )
    .await
    .unwrap();
    assert_eq!(word(&response), "allow");
    let sent = body(&vendor.requests()[1]);
    assert_eq!(sent["input_type"], "response");
    assert_eq!(sent["payload"]["messages"][0]["role"], "assistant");
}

#[tokio::test]
async fn onyx_refuses_a_key_that_would_change_the_path() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for bad in ["a/b", "a?b", "a#b", "a b", "a%2Fb", "..", ""] {
        let cfg = instance(base(&vendor, &json!({})), Some(("api_key", bad)));
        assert!(OnyxDriver::new().validate(&cfg).await.is_err(), "{bad}");
    }
}

#[tokio::test]
async fn onyx_blocks_only_on_an_explicit_refusal() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    assert_eq!(
        verdict_of("onyx", &vendor, json!({ "allowed": true }), &["x"]).await,
        "allow"
    );
    assert_eq!(
        verdict_of(
            "onyx",
            &vendor,
            json!({ "allowed": false, "violated_rules": ["r"] }),
            &["x"]
        )
        .await,
        "block"
    );
}

#[tokio::test]
async fn airia_reads_the_action_and_applies_only_a_rewrite_that_lines_up() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let texts = ["one", "two"];
    assert_eq!(
        verdict_of("airia", &vendor, json!({ "action": "NONE" }), &texts).await,
        "allow"
    );
    assert_eq!(
        verdict_of("airia", &vendor, json!({ "action": "BLOCKED" }), &texts).await,
        "block"
    );
    assert_eq!(
        verdict_of("airia", &vendor, json!({ "action": "SURPRISE" }), &texts).await,
        "block"
    );
    vendor.always(Behavior::Json(
        json!({ "action": "GUARDRAIL_INTERVENED", "texts": ["one", "TWO"] }),
    ));
    let verdict = run(&AiriaDriver::new(), &vendor, &cfg("airia", &vendor), &texts)
        .await
        .unwrap();
    assert_eq!(
        replacements(&verdict),
        vec![("/messages/1/content".to_owned(), "TWO".to_owned())]
    );
    for misaligned in [
        json!({ "action": "GUARDRAIL_INTERVENED", "texts": ["one"] }),
        json!({ "action": "GUARDRAIL_INTERVENED" }),
        json!({ "action": "GUARDRAIL_INTERVENED", "texts": ["one", "two"], "structured_messages": [] }),
        json!({ "action": "GUARDRAIL_INTERVENED", "texts": ["one", 2] }),
    ] {
        assert_eq!(
            verdict_of("airia", &vendor, misaligned.clone(), &texts).await,
            "block",
            "{misaligned}"
        );
    }
}

#[tokio::test]
async fn airia_sends_the_key_as_bearer_and_the_direction() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "action": "NONE" })));
    run_with(
        &AiriaDriver::new(),
        &vendor,
        &cfg("airia", &vendor),
        Direction::Response,
        Mode::PostCall,
        &["answer"],
        None,
    )
    .await
    .unwrap();
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "v1/guardrails/litellm"));
    assert_eq!(
        seen.headers["authorization"],
        format!("Bearer {KEY}").as_str()
    );
    let sent = body(&seen);
    assert_eq!(sent["input_type"], "response");
    assert_eq!(sent["texts"], json!(["answer"]));
    assert_eq!(sent["tools"], json!([]));
    assert!(sent["litellm_call_id"].is_string());
}

#[tokio::test]
async fn ovalix_calls_the_configured_checkpoint_once_per_text_last_first() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "action_type": "allow" })));
    run(
        &OvalixDriver::new(),
        &vendor,
        &cfg("ovalix", &vendor),
        &["first", "", "last"],
    )
    .await
    .unwrap();
    let seen = vendor.requests();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].path, at(&vendor, "tracking/checkpoint"));
    assert_eq!(body(&seen[0])["data"]["content"], "last");
    assert_eq!(body(&seen[1])["data"]["content"], "first");
    let first = body(&seen[0]);
    assert_eq!(first["checkpoint_id"], "pre-1");
    assert_eq!(first["application_id"], "app-1");
    assert_eq!(first["data_type"], "TEXT");
    assert_eq!(
        seen[0].headers["authorization"],
        format!("Bearer {KEY}").as_str()
    );
}

#[tokio::test]
async fn ovalix_sends_the_key_in_the_header_the_instance_names() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "action_type": "allow" })));
    let c = keyed(config_for("ovalix", &vendor, &ovalix_extra("x_api_key")));
    run(&OvalixDriver::new(), &vendor, &c, &["hello"])
        .await
        .unwrap();
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.headers["x-api-key"], KEY);
    assert!(seen.headers.get("authorization").is_none());
}

#[tokio::test]
async fn ovalix_blocks_on_any_text_and_applies_corrections() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.then(Behavior::Json(json!({ "action_type": "allow" })));
    vendor.then(Behavior::Json(json!({ "action_type": "BLOCK" })));
    let blocked = run(
        &OvalixDriver::new(),
        &vendor,
        &cfg("ovalix", &vendor),
        &["a", "b"],
    )
    .await
    .unwrap();
    assert_eq!(word(&blocked), "block");
    vendor.always(Behavior::Json(
        json!({ "action_type": "modify", "modified_data": { "content": "fixed" } }),
    ));
    let fixed = run(
        &OvalixDriver::new(),
        &vendor,
        &cfg("ovalix", &vendor),
        &["a"],
    )
    .await
    .unwrap();
    assert_eq!(
        replacements(&fixed),
        vec![("/messages/0/content".to_owned(), "fixed".to_owned())]
    );
}

#[tokio::test]
async fn ovalix_uses_the_post_checkpoint_for_a_response_and_refuses_when_it_is_missing() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "action_type": "allow" })));
    let c = cfg("ovalix", &vendor);
    run_with(
        &OvalixDriver::new(),
        &vendor,
        &c,
        Direction::Response,
        Mode::PostCall,
        &["a"],
        None,
    )
    .await
    .unwrap();
    assert_eq!(body(&vendor.requests()[0])["checkpoint_id"], "post-1");
    let only_pre = keyed(with_extra(
        config_for("ovalix", &vendor, &json!({})),
        &json!({ "post_checkpoint_id": null }),
    ));
    let result = run_with(
        &OvalixDriver::new(),
        &vendor,
        &only_pre,
        Direction::Response,
        Mode::PostCall,
        &["a"],
        None,
    )
    .await;
    assert!(result.is_err());
    assert_eq!(vendor.requests().len(), 1);
}

#[tokio::test]
async fn ovalix_needs_an_explicit_endpoint_header_and_checkpoint() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for removed in ["checkpoint_path", "auth_header", "application_id"] {
        let mut config = config_for("ovalix", &vendor, &json!({}));
        config.as_object_mut().unwrap().remove(removed);
        assert!(
            OvalixDriver::new().validate(&keyed(config)).await.is_err(),
            "{removed}"
        );
    }
    let none = with_extra(
        config_for("ovalix", &vendor, &json!({})),
        &json!({ "pre_checkpoint_id": null, "post_checkpoint_id": null }),
    );
    assert!(OvalixDriver::new().validate(&keyed(none)).await.is_err());
    for path in ["no-slash", "/a/../b", "/a//b", "/a?x=1"] {
        let c = keyed(config_for(
            "ovalix",
            &vendor,
            &json!({ "checkpoint_path": path }),
        ));
        assert!(OvalixDriver::new().validate(&c).await.is_err(), "{path}");
    }
}

#[tokio::test]
async fn ovalix_refuses_a_call_that_needs_more_vendor_calls_than_allowed() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "action_type": "allow" })));
    let c = keyed(config_for(
        "ovalix",
        &vendor,
        &json!({ "max_calls_per_request": 2 }),
    ));
    let result = run(&OvalixDriver::new(), &vendor, &c, &["a", "b", "c"]).await;
    assert!(result.is_err());
    assert!(vendor.requests().is_empty());
}

#[tokio::test]
async fn noma_v2_decides_by_action_and_monitor_mode_only_flags() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    assert_eq!(
        verdict_of("noma_v2", &vendor, json!({ "action": "NONE" }), &["x"]).await,
        "allow"
    );
    assert_eq!(
        verdict_of("noma_v2", &vendor, json!({ "action": "BLOCKED" }), &["x"]).await,
        "block"
    );
    let monitor = keyed(config_for(
        "noma_v2",
        &vendor,
        &json!({ "monitor_mode": true }),
    ));
    vendor.always(Behavior::Json(json!({ "action": "BLOCKED" })));
    let flagged = run(&NomaV2Driver::new(), &vendor, &monitor, &["x"])
        .await
        .unwrap();
    assert_eq!(word(&flagged), "flag");
    let last = vendor.requests().pop().unwrap();
    assert_eq!(body(&last)["monitor_mode"], true);
    vendor.always(Behavior::Json(json!({ "action": "UNKNOWN" })));
    assert!(
        run(&NomaV2Driver::new(), &vendor, &monitor, &["x"])
            .await
            .is_err()
    );
}

#[tokio::test]
async fn noma_v2_applies_a_rewrite_only_when_it_lines_up_with_the_texts() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(
        json!({ "action": "GUARDRAIL_INTERVENED", "texts": ["a", "B"] }),
    ));
    let c = cfg("noma_v2", &vendor);
    let verdict = run(&NomaV2Driver::new(), &vendor, &c, &["a", "b"])
        .await
        .unwrap();
    assert_eq!(
        replacements(&verdict),
        vec![("/messages/1/content".to_owned(), "B".to_owned())]
    );
    let during = run_with(
        &NomaV2Driver::new(),
        &vendor,
        &c,
        Direction::Request,
        Mode::DuringCall,
        &["a", "b"],
        None,
    )
    .await
    .unwrap();
    assert_eq!(word(&during), "flag");
    vendor.always(Behavior::Json(
        json!({ "action": "GUARDRAIL_INTERVENED", "texts": ["a"] }),
    ));
    assert!(
        run(&NomaV2Driver::new(), &vendor, &c, &["a", "b"])
            .await
            .is_err()
    );
}

#[tokio::test]
async fn noma_v2_sends_the_instance_context_and_never_the_client_request() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "action": "NONE" })));
    let c = keyed(config_for(
        "noma_v2",
        &vendor,
        &json!({ "gateway_name": "gw" }),
    ));
    run(&NomaV2Driver::new(), &vendor, &c, &["hello"])
        .await
        .unwrap();
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "litellm/guardrail"));
    assert_eq!(
        seen.headers["authorization"],
        format!("Bearer {KEY}").as_str()
    );
    assert_eq!(
        body(&seen),
        json!({
            "inputs": { "texts": ["hello"] },
            "input_type": "request",
            "monitor_mode": false,
            "application_id": "app-1",
            "gateway_name": "gw",
        })
    );
}

#[tokio::test]
async fn noma_v2_needs_the_key_only_for_the_hosted_service() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let keyless = instance(config_for("noma_v2", &vendor, &json!({})), None);
    assert!(NomaV2Driver::new().validate(&keyless).await.is_ok());
    vendor.always(Behavior::Json(json!({ "action": "NONE" })));
    run(&NomaV2Driver::new(), &vendor, &keyless, &["x"])
        .await
        .unwrap();
    assert!(vendor.requests()[0].headers.get("authorization").is_none());
    let hosted = instance(json!({}), None);
    assert!(NomaV2Driver::new().validate(&hosted).await.is_err());
}

#[tokio::test]
async fn zscaler_joins_the_texts_and_sends_the_policy_and_direction() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(
        json!({ "statusCode": 200, "action": "ALLOW" }),
    ));
    let c = cfg("zscaler_ai_guard", &vendor);
    run(&ZscalerAiGuardDriver::new(), &vendor, &c, &["a", "", "b"])
        .await
        .unwrap();
    run_with(
        &ZscalerAiGuardDriver::new(),
        &vendor,
        &c,
        Direction::Response,
        Mode::PostCall,
        &["c"],
        None,
    )
    .await
    .unwrap();
    let seen = vendor.requests();
    assert_eq!(seen[0].path, at(&vendor, "v1/detection/execute-policy"));
    assert_eq!(
        seen[0].headers["authorization"],
        format!("Bearer {KEY}").as_str()
    );
    assert_eq!(
        body(&seen[0]),
        json!({ "direction": "IN", "content": "a b", "policyId": 7 })
    );
    assert_eq!(body(&seen[1])["direction"], "OUT");
}

#[tokio::test]
async fn zscaler_maps_the_action_and_refuses_an_answer_that_did_not_succeed() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let name = "zscaler_ai_guard";
    assert_eq!(
        verdict_of(
            name,
            &vendor,
            json!({ "statusCode": 200, "action": "BLOCK" }),
            &["x"]
        )
        .await,
        "block"
    );
    assert_eq!(
        verdict_of(
            name,
            &vendor,
            json!({ "statusCode": 200, "action": "DETECT" }),
            &["x"]
        )
        .await,
        "flag"
    );
    for bad in [
        json!({ "statusCode": 500, "action": "ALLOW" }),
        json!({ "action": "ALLOW" }),
        json!({ "statusCode": 200, "action": "MAYBE" }),
        json!({ "statusCode": 200 }),
    ] {
        vendor.always(Behavior::Json(bad.clone()));
        let result = run(
            &ZscalerAiGuardDriver::new(),
            &vendor,
            &cfg(name, &vendor),
            &["x"],
        )
        .await;
        assert!(result.is_err(), "{bad}");
    }
}

#[tokio::test]
async fn zscaler_needs_a_policy_id() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for config in [
        json!({}),
        json!({ "policy_id": 0 }),
        json!({ "policy_id": -1 }),
    ] {
        let c = keyed(with_extra(base(&vendor, &json!({})), &config));
        assert!(
            ZscalerAiGuardDriver::new().validate(&c).await.is_err(),
            "{config}"
        );
    }
}

#[tokio::test]
async fn singulr_sends_its_headers_and_a_request_as_messages() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "should_block": false })));
    run(
        &SingulrDriver::new(),
        &vendor,
        &cfg("singulr", &vendor),
        &["hello"],
    )
    .await
    .unwrap();
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "api/v1/ai-gateway/litellm-v2"));
    assert_eq!(seen.headers["x-singulr-gateway-token"], KEY);
    assert_eq!(seen.headers["x-singulr-enforcement-entity-id"], "app-1");
    assert_eq!(seen.headers["x-singulr-guardrail-id"], "g-1");
    assert!(seen.headers.get("authorization").is_none());
    assert_eq!(
        body(&seen),
        json!({ "guardrail_scope": "request", "messages": [{ "role": "user", "content": "hello" }] })
    );
}

#[tokio::test]
async fn singulr_sends_a_response_as_one_assistant_message_and_decides_by_should_block() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(
        json!({ "should_block": true, "blocking_due_to": "x" }),
    ));
    let blocked = run_with(
        &SingulrDriver::new(),
        &vendor,
        &cfg("singulr", &vendor),
        Direction::Response,
        Mode::PostCall,
        &["a", "b"],
        None,
    )
    .await
    .unwrap();
    assert_eq!(word(&blocked), "block");
    assert_eq!(
        body(&vendor.requests()[0]),
        json!({ "guardrail_scope": "response", "response": { "role": "assistant", "content": "a\nb" } })
    );
    assert_eq!(
        verdict_of("singulr", &vendor, json!({ "should_block": false }), &["x"]).await,
        "allow"
    );
    vendor.always(Behavior::Json(json!({ "should_block": "no" })));
    assert!(
        run(
            &SingulrDriver::new(),
            &vendor,
            &cfg("singulr", &vendor),
            &["x"]
        )
        .await
        .is_err()
    );
}

#[tokio::test]
async fn alice_sends_the_key_header_and_maps_each_verdict() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    assert_eq!(
        verdict_of("alice", &vendor, json!({ "verdict": "ALLOW" }), &["x"]).await,
        "allow"
    );
    assert_eq!(
        verdict_of("alice", &vendor, json!({ "verdict": "DETECT" }), &["x"]).await,
        "flag"
    );
    assert_eq!(
        verdict_of("alice", &vendor, json!({ "verdict": "BLOCK" }), &["x"]).await,
        "block"
    );
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "v2/evaluate/litellm"));
    assert_eq!(seen.headers["af-api-key"], KEY);
    assert!(seen.headers.get("authorization").is_none());
    assert_eq!(
        body(&seen),
        json!({ "input_type": "request", "inputs": { "texts": ["x"] } })
    );
}

#[tokio::test]
async fn alice_masks_only_when_every_replacement_applies() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({
        "verdict": "MASK",
        "replacements": [{ "index": 1, "text": "m" }],
    })));
    let c = cfg("alice", &vendor);
    let masked = run(&AliceDriver::new(), &vendor, &c, &["a", "b"])
        .await
        .unwrap();
    assert_eq!(
        replacements(&masked),
        vec![("/messages/1/content".to_owned(), "m".to_owned())]
    );
    for bad in [
        json!({ "verdict": "MASK" }),
        json!({ "verdict": "MASK", "replacements": [] }),
        json!({ "verdict": "MASK", "replacements": [{ "index": 5, "text": "m" }] }),
        json!({ "verdict": "MASK", "replacements": [{ "index": 0, "text": 1 }] }),
        json!({ "verdict": "MASK", "replacements": [{ "index": 0, "text": "m" }, { "index": 9, "text": "n" }] }),
    ] {
        assert_eq!(
            verdict_of("alice", &vendor, bad.clone(), &["a", "b"]).await,
            "block",
            "{bad}"
        );
    }
    vendor.always(Behavior::Json(json!({ "verdict": "SURPRISE" })));
    assert!(run(&AliceDriver::new(), &vendor, &c, &["a"]).await.is_err());
}

#[tokio::test]
async fn xecguard_scans_the_conversation_with_the_default_or_named_policies() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "decision": "SAFE" })));
    run(
        &XecGuardDriver::new(),
        &vendor,
        &cfg("xecguard", &vendor),
        &["hi"],
    )
    .await
    .unwrap();
    let named = keyed(config_for(
        "xecguard",
        &vendor,
        &json!({ "xecguard_model": "m-1", "policy_names": ["p1"] }),
    ));
    run_with(
        &XecGuardDriver::new(),
        &vendor,
        &named,
        Direction::Response,
        Mode::PostCall,
        &["out"],
        None,
    )
    .await
    .unwrap();
    let seen = vendor.requests();
    assert_eq!(seen[0].path, at(&vendor, "xecguard/v1/scan"));
    assert_eq!(
        seen[0].headers["authorization"],
        format!("Bearer {KEY}").as_str()
    );
    let first = body(&seen[0]);
    assert_eq!(first["scan_type"], "input");
    assert_eq!(first["model"], "xecguard_v2");
    assert_eq!(first["policy_names"].as_array().map(Vec::len), Some(3));
    let second = body(&seen[1]);
    assert_eq!(second["scan_type"], "response");
    assert_eq!(second["model"], "m-1");
    assert_eq!(second["policy_names"], json!(["p1"]));
}

#[tokio::test]
async fn xecguard_blocks_only_unsafe_and_refuses_any_other_decision() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    assert_eq!(
        verdict_of("xecguard", &vendor, json!({ "decision": "SAFE" }), &["x"]).await,
        "allow"
    );
    assert_eq!(
        verdict_of("xecguard", &vendor, json!({ "decision": "UNSAFE" }), &["x"]).await,
        "block"
    );
    vendor.always(Behavior::Json(json!({ "decision": "UNSURE" })));
    assert!(
        run(
            &XecGuardDriver::new(),
            &vendor,
            &cfg("xecguard", &vendor),
            &["x"]
        )
        .await
        .is_err()
    );
    let empty = keyed(config_for(
        "xecguard",
        &vendor,
        &json!({ "policy_names": [] }),
    ));
    assert!(XecGuardDriver::new().validate(&empty).await.is_err());
}

#[tokio::test]
async fn vigil_guard_analyzes_each_text_and_one_block_blocks_the_call() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.then(Behavior::Json(json!({ "decision": "ALLOWED" })));
    vendor.then(Behavior::Json(json!({ "decision": "BLOCKED" })));
    let verdict = run(
        &VigilGuardDriver::new(),
        &vendor,
        &cfg("vigil_guard", &vendor),
        &["a", "  ", "b"],
    )
    .await
    .unwrap();
    assert_eq!(word(&verdict), "block");
    let seen = vendor.requests();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].path, at(&vendor, "v1/guard/analyze"));
    assert_eq!(
        seen[0].headers["authorization"],
        format!("Bearer {KEY}").as_str()
    );
    assert_eq!(
        body(&seen[0]),
        json!({ "text": "a", "source": "user_input", "mode": "full", "metadata": {} })
    );
}

#[tokio::test]
async fn vigil_guard_replaces_sanitized_text_and_refuses_an_unknown_decision() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(
        json!({ "decision": "SANITIZED", "sanitizedText": "clean" }),
    ));
    let c = cfg("vigil_guard", &vendor);
    let verdict = run_with(
        &VigilGuardDriver::new(),
        &vendor,
        &c,
        Direction::Response,
        Mode::PostCall,
        &["dirty"],
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        replacements(&verdict),
        vec![("/messages/0/content".to_owned(), "clean".to_owned())]
    );
    assert_eq!(body(&vendor.requests()[0])["source"], "model_output");
    vendor.always(Behavior::Json(
        json!({ "decision": "SANITIZED", "outputText": "alt" }),
    ));
    let alt = run(&VigilGuardDriver::new(), &vendor, &c, &["dirty"])
        .await
        .unwrap();
    assert_eq!(replacements(&alt)[0].1, "alt");
    vendor.always(Behavior::Json(json!({ "decision": "MAYBE" })));
    assert!(
        run(&VigilGuardDriver::new(), &vendor, &c, &["x"])
            .await
            .is_err()
    );
}

#[tokio::test]
async fn prompt_security_sends_a_request_in_one_call_and_a_response_per_text() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(
        json!({ "result": { "prompt": { "action": "allow" }, "response": { "action": "allow" } } }),
    ));
    let c = cfg("prompt_security", &vendor);
    run(&PromptSecurityDriver::new(), &vendor, &c, &["a", "b"])
        .await
        .unwrap();
    run_with(
        &PromptSecurityDriver::new(),
        &vendor,
        &c,
        Direction::Response,
        Mode::PostCall,
        &["x", "y"],
        None,
    )
    .await
    .unwrap();
    let seen = vendor.requests();
    assert_eq!(seen.len(), 3);
    assert_eq!(seen[0].path, at(&vendor, "api/protect"));
    assert_eq!(seen[0].headers["app-id"], KEY);
    assert!(seen[0].headers.get("authorization").is_none());
    assert_eq!(
        body(&seen[0])["messages"],
        json!([{ "role": "user", "content": "a" }, { "role": "user", "content": "b" }])
    );
    assert_eq!(body(&seen[1])["response"], "x");
    assert_eq!(body(&seen[2])["response"], "y");
}

#[tokio::test]
async fn prompt_security_reads_the_side_of_the_answer_it_asked_about() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let c = cfg("prompt_security", &vendor);
    vendor.always(Behavior::Json(
        json!({ "result": { "response": { "action": "block" } } }),
    ));
    assert!(
        run(&PromptSecurityDriver::new(), &vendor, &c, &["a"])
            .await
            .is_err()
    );
    vendor.always(Behavior::Json(
        json!({ "result": { "prompt": { "action": "block", "violations": ["v"] } } }),
    ));
    let blocked = run(&PromptSecurityDriver::new(), &vendor, &c, &["a"])
        .await
        .unwrap();
    assert_eq!(word(&blocked), "block");
    vendor.always(Behavior::Json(
        json!({ "result": { "prompt": { "action": "log" } } }),
    ));
    assert!(
        run(&PromptSecurityDriver::new(), &vendor, &c, &["a"])
            .await
            .is_err()
    );
}

#[tokio::test]
async fn prompt_security_applies_a_rewrite_only_when_it_lines_up() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let c = cfg("prompt_security", &vendor);
    vendor.always(Behavior::Json(json!({ "result": { "prompt": {
        "action": "modify",
        "modified_messages": [{ "content": "A" }, { "content": "b" }],
    } } })));
    let verdict = run(&PromptSecurityDriver::new(), &vendor, &c, &["a", "", "b"])
        .await
        .unwrap();
    assert_eq!(
        replacements(&verdict),
        vec![("/messages/0/content".to_owned(), "A".to_owned())]
    );
    vendor.always(Behavior::Json(json!({ "result": { "prompt": {
        "action": "modify",
        "modified_messages": [{ "content": "A" }],
    } } })));
    assert!(
        run(&PromptSecurityDriver::new(), &vendor, &c, &["a", "b"])
            .await
            .is_err()
    );
    vendor.always(Behavior::Json(
        json!({ "result": { "response": { "action": "modify", "modified_text": "R" } } }),
    ));
    let response = run_with(
        &PromptSecurityDriver::new(),
        &vendor,
        &c,
        Direction::Response,
        Mode::PostCall,
        &["r"],
        None,
    )
    .await
    .unwrap();
    assert_eq!(replacements(&response)[0].1, "R");
    vendor.always(Behavior::Json(
        json!({ "result": { "response": { "action": "modify" } } }),
    ));
    let missing = run_with(
        &PromptSecurityDriver::new(),
        &vendor,
        &c,
        Direction::Response,
        Mode::PostCall,
        &["r"],
        None,
    )
    .await;
    assert!(missing.is_err());
}

#[tokio::test]
async fn pillar_acts_on_flagged_by_the_instance_setting() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "flagged": true })));
    let block = cfg("pillar", &vendor);
    let monitor = keyed(config_for(
        "pillar",
        &vendor,
        &json!({ "on_flagged": "monitor" }),
    ));
    assert_eq!(
        word(
            &run(&PillarDriver::new(), &vendor, &block, &["x"])
                .await
                .unwrap()
        ),
        "block"
    );
    assert_eq!(
        word(
            &run(&PillarDriver::new(), &vendor, &monitor, &["x"])
                .await
                .unwrap()
        ),
        "flag"
    );
    assert_eq!(
        verdict_of("pillar", &vendor, json!({ "flagged": false }), &["x"]).await,
        "allow"
    );
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "api/v1/protect"));
    assert_eq!(
        seen.headers["authorization"],
        format!("Bearer {KEY}").as_str()
    );
    assert_eq!(
        body(&seen)["messages"],
        json!([{ "role": "user", "content": "x" }])
    );
}

#[tokio::test]
async fn pillar_mask_rewrites_only_when_the_masked_messages_line_up() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let mask = keyed(config_for(
        "pillar",
        &vendor,
        &json!({ "on_flagged": "mask" }),
    ));
    vendor.always(Behavior::Json(json!({
        "flagged": true,
        "masked_session_messages": [{ "content": "a" }, { "content": "B" }],
    })));
    let verdict = run(&PillarDriver::new(), &vendor, &mask, &["a", "b"])
        .await
        .unwrap();
    assert_eq!(
        replacements(&verdict),
        vec![("/messages/1/content".to_owned(), "B".to_owned())]
    );
    vendor.always(Behavior::Json(
        json!({ "flagged": true, "masked_session_messages": [{ "content": "a" }] }),
    ));
    assert!(
        run(&PillarDriver::new(), &vendor, &mask, &["a", "b"])
            .await
            .is_err()
    );
    vendor.always(Behavior::Json(json!({ "flagged": true })));
    assert!(
        run(&PillarDriver::new(), &vendor, &mask, &["a"])
            .await
            .is_err()
    );
}

#[tokio::test]
async fn lasso_sends_its_headers_and_picks_the_endpoint_by_the_mask_setting() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "violations_detected": false })));
    run(
        &LassoDriver::new(),
        &vendor,
        &cfg("lasso", &vendor),
        &["hello"],
    )
    .await
    .unwrap();
    let masking = keyed(config_for(
        "lasso",
        &vendor,
        &json!({ "mask": true, "user_id": "u-1" }),
    ));
    run_with(
        &LassoDriver::new(),
        &vendor,
        &masking,
        Direction::Response,
        Mode::PostCall,
        &["out"],
        None,
    )
    .await
    .unwrap();
    let seen = vendor.requests();
    assert_eq!(seen[0].path, at(&vendor, "classify"));
    assert_eq!(seen[0].headers["lasso-api-key"], KEY);
    assert!(seen[0].headers.get("lasso-user-id").is_none());
    let first = body(&seen[0]);
    assert_eq!(first["messageType"], "PROMPT");
    assert_eq!(first["source"], json!({ "type": "litellm" }));
    assert_eq!(
        seen[0].headers["lasso-conversation-id"],
        first["sessionId"].as_str().unwrap()
    );
    assert_eq!(seen[1].path, at(&vendor, "classifix"));
    assert_eq!(seen[1].headers["lasso-user-id"], "u-1");
    assert_eq!(body(&seen[1])["messageType"], "COMPLETION");
}

#[tokio::test]
async fn lasso_blocks_only_on_a_block_finding_and_refuses_what_it_cannot_read() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let blocking = json!({ "violations_detected": true, "findings": { "jailbreak": [{ "action": "BLOCK" }] } });
    let warning =
        json!({ "violations_detected": true, "findings": { "pii": [{ "action": "WARN" }] } });
    assert_eq!(
        verdict_of("lasso", &vendor, blocking, &["x"]).await,
        "block"
    );
    assert_eq!(verdict_of("lasso", &vendor, warning, &["x"]).await, "flag");
    for bad in [
        json!({ "violations_detected": true, "findings": { "x": [{ "action": "SURPRISE" }] } }),
        json!({ "violations_detected": true, "findings": [] }),
        json!({ "violations_detected": true, "findings": { "x": "no" } }),
        json!({ "violations_detected": "yes" }),
    ] {
        vendor.always(Behavior::Json(bad.clone()));
        assert!(
            run(&LassoDriver::new(), &vendor, &cfg("lasso", &vendor), &["x"])
                .await
                .is_err(),
            "{bad}"
        );
    }
}

#[tokio::test]
async fn lasso_mask_rewrites_the_texts_and_refuses_a_misaligned_answer() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let masking = keyed(config_for("lasso", &vendor, &json!({ "mask": true })));
    vendor.always(Behavior::Json(json!({
        "violations_detected": true,
        "findings": { "pii": [{ "action": "AUTO_MASKING" }] },
        "messages": [{ "role": "user", "content": "a" }, { "role": "user", "content": "M" }],
    })));
    let verdict = run(&LassoDriver::new(), &vendor, &masking, &["a", "b"])
        .await
        .unwrap();
    assert_eq!(
        replacements(&verdict),
        vec![("/messages/1/content".to_owned(), "M".to_owned())]
    );
    vendor.always(Behavior::Json(json!({
        "violations_detected": true,
        "findings": { "pii": [{ "action": "AUTO_MASKING" }] },
        "messages": [{ "role": "user", "content": "a" }],
    })));
    assert!(
        run(&LassoDriver::new(), &vendor, &masking, &["a", "b"])
            .await
            .is_err()
    );
    vendor.always(Behavior::Json(json!({
        "violations_detected": true,
        "findings": { "pii": [{ "action": "WARN" }] },
    })));
    let warned = run(&LassoDriver::new(), &vendor, &masking, &["a"])
        .await
        .unwrap();
    assert_eq!(word(&warned), "flag");
}

fn action(value: &str, body: Value) -> Behavior {
    Behavior::WithHeaders(
        vec![("hl-runtime-action".to_owned(), value.to_owned())],
        Box::new(Behavior::Json(body)),
    )
}

#[tokio::test]
async fn hiddenlayer_reads_the_verdict_from_the_runtime_action_header() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let c = cfg("hiddenlayer", &vendor);
    for (value, expect) in [("Allow", "allow"), ("Alert", "flag"), ("BLOCK", "block")] {
        vendor.always(action(value, json!({})));
        let verdict = run(&HiddenLayerDriver::new(), &vendor, &c, &["x"])
            .await
            .unwrap();
        assert_eq!(word(&verdict), expect, "{value}");
    }
    for bad in ["", "deny", "maybe"] {
        vendor.always(action(bad, json!({})));
        let result = run(&HiddenLayerDriver::new(), &vendor, &c, &["x"]).await;
        assert!(result.is_err(), "{bad:?}");
    }
    vendor.always(Behavior::Json(json!({})));
    assert!(
        run(&HiddenLayerDriver::new(), &vendor, &c, &["x"])
            .await
            .is_err()
    );
}

#[tokio::test]
async fn hiddenlayer_sends_the_instance_headers_and_never_the_client_ones() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(action("allow", json!({})));
    let c = keyed(config_for(
        "hiddenlayer",
        &vendor,
        &json!({ "project_id": "proj-1", "requester_id": "gw-1" }),
    ));
    run(&HiddenLayerDriver::new(), &vendor, &c, &["hello"])
        .await
        .unwrap();
    run_with(
        &HiddenLayerDriver::new(),
        &vendor,
        &c,
        Direction::Response,
        Mode::PostCall,
        &["out", ""],
        None,
    )
    .await
    .unwrap();
    let seen = vendor.requests();
    assert_eq!(seen.len(), 2);
    assert_eq!(
        seen[0].path,
        at(&vendor, "detection/v2/request-evaluations")
    );
    assert_eq!(seen[0].headers["hl-project-id"], "proj-1");
    assert_eq!(seen[0].headers["hl-requester-id"], "gw-1");
    assert_eq!(seen[0].headers["hl-runtime-edge-provider"], "litellm");
    assert_eq!(
        seen[0].headers["authorization"],
        format!("Bearer {KEY}").as_str()
    );
    assert_eq!(
        body(&seen[0]),
        json!({ "messages": [{ "role": "user", "content": "hello" }], "model": null, "tools": [] })
    );
    assert_eq!(
        seen[1].path,
        at(&vendor, "detection/v2/response-evaluations")
    );
    assert_eq!(body(&seen[1])["choices"][0]["message"]["content"], "out");
    let plain = instance(config_for("hiddenlayer", &vendor, &json!({})), None);
    vendor.always(action("allow", json!({})));
    run(&HiddenLayerDriver::new(), &vendor, &plain, &["x"])
        .await
        .unwrap();
    let last = vendor.requests().pop().unwrap();
    assert!(last.headers.get("authorization").is_none());
    assert_eq!(last.headers["hl-requester-id"], "LiteLLM");
    assert!(last.headers.get("hl-project-id").is_none());
}

#[tokio::test]
async fn hiddenlayer_redacts_only_when_the_answer_lines_up() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let c = cfg("hiddenlayer", &vendor);
    vendor.always(action(
        "redact",
        json!({ "messages": [{ "content": "a" }, { "content": "B" }] }),
    ));
    let verdict = run(&HiddenLayerDriver::new(), &vendor, &c, &["a", "b"])
        .await
        .unwrap();
    assert_eq!(
        replacements(&verdict),
        vec![("/messages/1/content".to_owned(), "B".to_owned())]
    );
    vendor.always(action(
        "redact",
        json!({ "messages": [{ "content": "a" }] }),
    ));
    assert!(
        run(&HiddenLayerDriver::new(), &vendor, &c, &["a", "b"])
            .await
            .is_err()
    );
    vendor.always(action(
        "redact",
        json!({ "choices": [{ "message": { "content": "R" } }] }),
    ));
    let response = run_with(
        &HiddenLayerDriver::new(),
        &vendor,
        &c,
        Direction::Response,
        Mode::PostCall,
        &["r"],
        None,
    )
    .await
    .unwrap();
    assert_eq!(replacements(&response)[0].1, "R");
    vendor.always(action("redact", json!({})));
    let missing = run_with(
        &HiddenLayerDriver::new(),
        &vendor,
        &c,
        Direction::Response,
        Mode::PostCall,
        &["r"],
        None,
    )
    .await;
    assert!(missing.is_err());
}

#[tokio::test]
async fn hiddenlayer_needs_an_explicit_runtime_address() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let mut config = config_for("hiddenlayer", &vendor, &json!({}));
    config.as_object_mut().unwrap().remove("api_base");
    assert!(
        HiddenLayerDriver::new()
            .validate(&keyed(config))
            .await
            .is_err()
    );
    let bad = keyed(config_for(
        "hiddenlayer",
        &vendor,
        &json!({ "project_id": "bad\nid" }),
    ));
    assert!(HiddenLayerDriver::new().validate(&bad).await.is_err());
}

#[tokio::test]
async fn rubrik_lets_a_request_through_only_on_an_empty_answer() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    assert_eq!(
        verdict_of("rubrik", &vendor, json!({}), &["hello"]).await,
        "allow"
    );
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "v1/before_prompt/openai/v1"));
    assert_eq!(
        seen.headers["authorization"],
        format!("Bearer {KEY}").as_str()
    );
    assert_eq!(
        body(&seen),
        json!({ "model": "", "messages": [{ "role": "user", "content": "hello" }] })
    );
    let refusal = json!({ "choices": [{ "message": { "content": "no" } }] });
    assert_eq!(
        verdict_of("rubrik", &vendor, refusal, &["hello"]).await,
        "block"
    );
    for unreadable in [
        json!({ "error": "x" }),
        json!({ "choices": [] }),
        json!({ "choices": [{}] }),
    ] {
        vendor.always(Behavior::Json(unreadable.clone()));
        let result = run(
            &RubrikDriver::new(),
            &vendor,
            &cfg("rubrik", &vendor),
            &["hello"],
        )
        .await;
        assert!(result.is_err(), "{unreadable}");
    }
}

#[tokio::test]
async fn rubrik_blocks_a_response_whose_text_came_back_changed() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let c = cfg("rubrik", &vendor);
    let reply = |content: Value| json!({ "choices": [{ "message": { "content": content } }] });
    let mut outcomes = Vec::new();
    for answer in [
        reply(json!("a\nb")),
        reply(json!("redacted")),
        reply(json!(null)),
    ] {
        vendor.always(Behavior::Json(answer));
        let verdict = run_with(
            &RubrikDriver::new(),
            &vendor,
            &c,
            Direction::Response,
            Mode::PostCall,
            &["a", "", "b"],
            None,
        )
        .await
        .unwrap();
        outcomes.push(word(&verdict));
    }
    assert_eq!(outcomes, ["allow", "block", "block"]);
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "v1/after_completion/openai/v1"));
    let sent = body(&seen);
    assert_eq!(
        sent["choices"][0]["message"],
        json!({ "role": "assistant", "content": "a\nb" })
    );
    vendor.always(Behavior::Json(json!({ "choices": [] })));
    let missing = run_with(
        &RubrikDriver::new(),
        &vendor,
        &c,
        Direction::Response,
        Mode::PostCall,
        &["a"],
        None,
    )
    .await;
    assert!(missing.is_err());
}

#[tokio::test]
async fn rubrik_drops_a_trailing_v1_from_the_address() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({})));
    let with_v1 = format!(
        "{}/v1/",
        vendor.base().unwrap().as_str().trim_end_matches('/')
    );
    let c = keyed(config_for(
        "rubrik",
        &vendor,
        &json!({ "api_base": with_v1 }),
    ));
    run(&RubrikDriver::new(), &vendor, &c, &["x"])
        .await
        .unwrap();
    assert_eq!(
        vendor.requests()[0].path,
        at(&vendor, "v1/before_prompt/openai/v1")
    );
}

#[tokio::test]
async fn straiker_sends_the_v1_envelope_with_the_instance_application_only() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "action": "NONE" })));
    let c = keyed(config_for(
        "straiker",
        &vendor,
        &json!({ "default_app": "App 1" }),
    ));
    run(&StraikerDriver::new(), &vendor, &c, &["hello"])
        .await
        .unwrap();
    run_with(
        &StraikerDriver::new(),
        &vendor,
        &c,
        Direction::Response,
        Mode::PostCall,
        &["out"],
        None,
    )
    .await
    .unwrap();
    let seen = vendor.requests();
    assert_eq!(seen[0].path, at(&vendor, "api/v1/detect/webhook"));
    assert_eq!(
        seen[0].headers["authorization"],
        format!("Bearer {KEY}").as_str()
    );
    assert_eq!(seen[0].headers["x-straiker-webhook-format"], "litellm");
    let first = body(&seen[0]);
    assert_eq!(first["event"]["type"], "pre_call");
    assert_eq!(first["request"]["texts"], json!(["hello"]));
    assert_eq!(first["application"], json!({ "source": "App 1" }));
    assert_eq!(first["identity"], json!({}));
    assert!(first.get("response").is_none());
    let second = body(&seen[1]);
    assert_eq!(second["event"]["type"], "post_call");
    assert_eq!(second["response"]["texts"], json!(["out"]));
    assert_eq!(second["request"]["texts"], json!([]));
}

#[tokio::test]
async fn straiker_maps_the_action_and_applies_only_an_aligned_rewrite() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    assert_eq!(
        verdict_of("straiker", &vendor, json!({ "action": "NONE" }), &["x"]).await,
        "allow"
    );
    assert_eq!(
        verdict_of("straiker", &vendor, json!({ "action": "BLOCKED" }), &["x"]).await,
        "block"
    );
    let c = cfg("straiker", &vendor);
    vendor.always(Behavior::Json(
        json!({ "action": "GUARDRAIL_INTERVENED", "texts": ["a", "B"] }),
    ));
    let verdict = run(&StraikerDriver::new(), &vendor, &c, &["a", "b"])
        .await
        .unwrap();
    assert_eq!(
        replacements(&verdict),
        vec![("/messages/1/content".to_owned(), "B".to_owned())]
    );
    for bad in [
        json!({ "action": "GUARDRAIL_INTERVENED" }),
        json!({ "action": "GUARDRAIL_INTERVENED", "texts": ["a"] }),
        json!({ "action": "MAYBE" }),
    ] {
        vendor.always(Behavior::Json(bad.clone()));
        assert!(
            run(&StraikerDriver::new(), &vendor, &c, &["a", "b"])
                .await
                .is_err(),
            "{bad}"
        );
    }
}

#[tokio::test]
async fn straiker_refuses_a_v3_key_and_an_oversized_body() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let v3 = instance(
        config_for("straiker", &vendor, &json!({})),
        Some(("api_key", "sk_agt_test-only")),
    );
    assert!(StraikerDriver::new().validate(&v3).await.is_err());
    vendor.always(Behavior::Json(json!({ "action": "NONE" })));
    let small = keyed(config_for(
        "straiker",
        &vendor,
        &json!({ "max_payload_bytes": 64 }),
    ));
    let result = run(&StraikerDriver::new(), &vendor, &small, &["hello"]).await;
    assert!(result.is_err());
    assert!(vendor.requests().is_empty());
    let zero = keyed(config_for(
        "straiker",
        &vendor,
        &json!({ "max_payload_bytes": 0 }),
    ));
    assert!(StraikerDriver::new().validate(&zero).await.is_err());
}

#[tokio::test]
async fn hiddenlayer_keeps_a_redaction_when_another_text_only_alerts() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.then(action("alert", json!({})));
    vendor.then(action(
        "redact",
        json!({ "choices": [{ "message": { "content": "SECOND" } }] }),
    ));
    let verdict = run_with(
        &HiddenLayerDriver::new(),
        &vendor,
        &cfg("hiddenlayer", &vendor),
        Direction::Response,
        Mode::PostCall,
        &["first", "second"],
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        replacements(&verdict),
        vec![("/messages/1/content".to_owned(), "SECOND".to_owned())]
    );
    vendor.then(action("alert", json!({})));
    vendor.then(action("allow", json!({})));
    let only_alert = run_with(
        &HiddenLayerDriver::new(),
        &vendor,
        &cfg("hiddenlayer", &vendor),
        Direction::Response,
        Mode::PostCall,
        &["first", "second"],
        None,
    )
    .await
    .unwrap();
    assert_eq!(word(&only_alert), "flag");
}
