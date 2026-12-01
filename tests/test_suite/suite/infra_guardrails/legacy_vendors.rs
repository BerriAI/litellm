//! The drivers of the legacy names that were still open (javelin, aim, cato_networks,
//! llm_shield_proxy) against the local fake vendor. The wires follow the reference
//! implementation cited in each driver (read 2026-12-01), they are not vendor-documented. The
//! assertions are about our invariants: which credential goes out and where, what a request
//! carries, when it is blocked, that an answer we cannot read never allows, that a rewrite is
//! applied only when it lines up with what was sent, and that the reversible session of
//! llm_shield_proxy belongs to one request.

use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, Role};
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_saas::aim::AimDriver;
use litellm_infra_guardrails_saas::cato_networks::CatoNetworksDriver;
use litellm_infra_guardrails_saas::crowdstrike_aidr::CrowdStrikeAidrDriver;
use litellm_infra_guardrails_saas::javelin::JavelinDriver;
use litellm_infra_guardrails_saas::llm_shield_proxy::LlmShieldProxyDriver;
use litellm_infra_guardrails_saas::pangea::PangeaDriver;
use litellm_ports::guardrail::{GuardrailDriver, PiiVault, ResolvedGuardrail};
use litellm_test_suite::fake_guardrail_vendor::{Behavior, FakeGuardrailVendor};
use serde_json::{Value, json};

use super::saas_s1::{at, base, body, instance, keyed, message, run, run_in, run_with};

const KEY: &str = "test-only-vendor-key";
const NAMES: [&str; 6] = [
    "javelin",
    "aim",
    "cato_networks",
    "llm_shield_proxy",
    "pangea",
    "crowdstrike_aidr",
];

fn driver_for(name: &str) -> Box<dyn GuardrailDriver> {
    match name {
        "javelin" => Box::new(JavelinDriver::new()),
        "aim" => Box::new(AimDriver::new()),
        "cato_networks" => Box::new(CatoNetworksDriver::new()),
        "llm_shield_proxy" => Box::new(LlmShieldProxyDriver::new()),
        "pangea" => Box::new(PangeaDriver::new()),
        "crowdstrike_aidr" => Box::new(CrowdStrikeAidrDriver::new()),
        other => panic!("{other}"),
    }
}

fn config_for(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    base(vendor, extra)
}

fn cfg(vendor: &FakeGuardrailVendor) -> ResolvedGuardrail {
    keyed(config_for(vendor, &json!({})))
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

async fn verdict_of(name: &str, vendor: &FakeGuardrailVendor, answer: Value) -> &'static str {
    vendor.always(Behavior::Json(answer));
    let result = run(driver_for(name).as_ref(), vendor, &cfg(vendor), &["hello"])
        .await
        .unwrap();
    word(&result)
}

#[tokio::test]
async fn an_answer_that_cannot_be_read_never_allows() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let common = [
        Behavior::Json(json!([1, 2])),
        Behavior::Raw(b"not json".to_vec()),
        Behavior::Status(500),
        Behavior::Status(401),
    ];
    let specific: [(&str, Vec<Value>); 6] = [
        ("pangea", vec![json!({}), json!({ "result": {} })]),
        ("crowdstrike_aidr", vec![json!({}), json!({ "result": {} })]),
        (
            "javelin",
            vec![
                json!({}),
                json!({ "assessments": "x" }),
                json!({ "assessments": [1] }),
                json!({ "assessments": [{ "trustsafety": 1 }] }),
                json!({ "assessments": [{ "trustsafety": { "request_reject": "yes" } }] }),
            ],
        ),
        (
            "aim",
            vec![
                json!({}),
                json!({ "required_action": null }),
                json!({ "required_action": "block_action" }),
                json!({ "required_action": { "action_type": 7 } }),
                json!({ "required_action": { "action_type": "surprise_action" } }),
            ],
        ),
        (
            "cato_networks",
            vec![
                json!("block_action"),
                json!({ "required_action": "block_action" }),
                json!({ "required_action": { "action_type": 7 } }),
                json!({ "required_action": { "action_type": "surprise_action" } }),
            ],
        ),
        (
            "llm_shield_proxy",
            vec![
                json!({}),
                json!({ "texts": "hello" }),
                json!({ "texts": ["a", "b"] }),
                json!({ "texts": [1] }),
            ],
        ),
    ];
    for (name, answers) in specific {
        let all = common
            .iter()
            .cloned()
            .chain(answers.into_iter().map(Behavior::Json));
        for behavior in all {
            vendor.always(behavior.clone());
            let result = run(
                driver_for(name).as_ref(),
                &vendor,
                &cfg(&vendor),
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
async fn an_unreachable_vendor_status_is_told_apart_from_a_refusal() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for name in NAMES {
        vendor.always(Behavior::Status(503));
        let down = run(
            driver_for(name).as_ref(),
            &vendor,
            &cfg(&vendor),
            &["hello"],
        )
        .await;
        assert!(matches!(down, Err(DriverFailure::Unreachable)), "{name}");
        vendor.always(Behavior::Status(403));
        let refused = run(
            driver_for(name).as_ref(),
            &vendor,
            &cfg(&vendor),
            &["hello"],
        )
        .await;
        assert!(matches!(refused, Err(DriverFailure::Error)), "{name}");
    }
}

#[tokio::test]
async fn nothing_is_sent_when_there_is_no_text() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for name in NAMES {
        let result = run(driver_for(name).as_ref(), &vendor, &cfg(&vendor), &["", ""])
            .await
            .unwrap();
        assert_eq!(word(&result), "allow", "{name}");
    }
    assert!(vendor.requests().is_empty());
}

#[tokio::test]
async fn an_instance_without_its_key_or_its_host_is_refused_at_validation() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for name in ["javelin", "aim", "cato_networks"] {
        let keyless = instance(config_for(&vendor, &json!({})), None);
        assert!(driver_for(name).validate(&keyless).await.is_err(), "{name}");
        assert!(
            driver_for(name).validate(&cfg(&vendor)).await.is_ok(),
            "{name}"
        );
    }
    let keyless = instance(config_for(&vendor, &json!({})), None);
    assert!(
        LlmShieldProxyDriver::new().validate(&keyless).await.is_ok(),
        "a self-hosted deployment may run without a key"
    );
    for name in ["javelin", "llm_shield_proxy"] {
        let hostless = keyed(json!({ "allow_insecure_http": true }));
        assert!(
            driver_for(name).validate(&hostless).await.is_err(),
            "{name} has no default host"
        );
    }
}

#[tokio::test]
async fn an_unknown_configuration_key_is_refused() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for name in NAMES {
        let cfg = keyed(config_for(&vendor, &json!({ "surprise": true })));
        assert!(driver_for(name).validate(&cfg).await.is_err(), "{name}");
    }
}

#[tokio::test]
async fn a_plain_http_endpoint_needs_the_instance_to_allow_it() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for name in NAMES {
        let cfg = keyed(config_for(
            &vendor,
            &json!({ "allow_insecure_http": false }),
        ));
        assert!(driver_for(name).validate(&cfg).await.is_err(), "{name}");
    }
}

#[tokio::test]
async fn no_verdict_or_failure_shows_the_key() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for name in NAMES {
        for answer in [
            json!({ "assessments": [{ "t": { "request_reject": true } }],
                    "required_action": { "action_type": "block_action" },
                    "texts": ["x"] }),
            json!({ "assessments": [], "texts": ["x"] }),
        ] {
            vendor.always(Behavior::Json(answer));
            let result = run(
                driver_for(name).as_ref(),
                &vendor,
                &cfg(&vendor),
                &["hello"],
            )
            .await;
            assert!(!format!("{result:?}").contains(KEY), "{name}");
        }
        vendor.always(Behavior::Status(500));
        let failed = run(
            driver_for(name).as_ref(),
            &vendor,
            &cfg(&vendor),
            &["hello"],
        )
        .await;
        assert!(!format!("{failed:?}").contains(KEY), "{name}");
    }
}

#[tokio::test]
async fn the_firewall_vendors_send_the_conversation_with_the_phase_and_no_identity() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for (name, hook) in [
        ("aim", "x-aim-litellm-hook"),
        ("cato_networks", "x-cato-litellm-hook"),
    ] {
        vendor.always(Behavior::Json(json!({ "required_action": {} })));
        let structured = vec![
            message(Role::System, "be brief"),
            message(Role::User, "hello"),
            message(Role::Tool, "tool output"),
        ];
        for (mode, phase) in [
            (Mode::PreCall, "pre_call"),
            (Mode::DuringCall, "moderation"),
        ] {
            run_with(
                driver_for(name).as_ref(),
                &vendor,
                &cfg(&vendor),
                Direction::Request,
                mode,
                &["be brief", "hello", "tool output"],
                Some(structured.clone()),
            )
            .await
            .unwrap();
            let seen = vendor.requests().pop().unwrap();
            assert_eq!(seen.path, at(&vendor, "fw/v1/analyze"), "{name}");
            assert_eq!(seen.headers[hook], phase, "{name}");
            assert_eq!(
                seen.headers["authorization"],
                format!("Bearer {KEY}").as_str(),
                "{name}"
            );
            assert_eq!(
                body(&seen),
                json!({ "messages": [
                    { "role": "system", "content": "be brief" },
                    { "role": "user", "content": "hello" },
                    { "role": "user", "content": "tool output" },
                ] }),
                "a role the vendor rejects goes out as user: {name}"
            );
            for header in seen.headers.keys() {
                let header = header.as_str();
                assert!(
                    !header.contains("email")
                        && !header.contains("alias")
                        && !header.contains("call-id"),
                    "{name} sent {header}"
                );
            }
        }
        run_with(
            driver_for(name).as_ref(),
            &vendor,
            &cfg(&vendor),
            Direction::Response,
            Mode::PostCall,
            &["the answer"],
            None,
        )
        .await
        .unwrap();
        let seen = vendor.requests().pop().unwrap();
        assert_eq!(seen.headers[hook], "output", "{name}");
        assert_eq!(
            body(&seen),
            json!({ "messages": [{ "role": "assistant", "content": "the answer" }] }),
            "{name}"
        );
    }
}

#[tokio::test]
async fn the_firewall_vendors_map_the_action_to_a_verdict() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for name in ["aim", "cato_networks"] {
        assert_eq!(
            verdict_of(name, &vendor, json!({ "required_action": {} })).await,
            "allow",
            "{name}"
        );
        assert_eq!(
            verdict_of(
                name,
                &vendor,
                json!({ "required_action": { "action_type": "monitor_action" } })
            )
            .await,
            "flag",
            "{name}"
        );
        assert_eq!(
            verdict_of(
                name,
                &vendor,
                json!({ "required_action": { "action_type": "block_action",
                                              "detection_message": "no" } })
            )
            .await,
            "block",
            "{name}"
        );
    }
    assert_eq!(
        verdict_of("cato_networks", &vendor, json!({})).await,
        "allow",
        "the cato schema lets an answer omit the action"
    );
    assert_eq!(
        verdict_of("cato_networks", &vendor, json!({ "required_action": null })).await,
        "allow"
    );
}

#[tokio::test]
async fn the_firewall_vendors_apply_only_a_rewrite_that_lines_up() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for name in ["aim", "cato_networks"] {
        let anonymize = |messages: Value| {
            json!({ "required_action": { "action_type": "anonymize_action" },
                    "redacted_chat": { "all_redacted_messages": messages } })
        };
        vendor.always(Behavior::Json(anonymize(json!([
            { "role": "user", "content": "one" },
            { "role": "user", "content": "TWO" },
        ]))));
        let texts = ["one", "two"];
        let verdict = run(driver_for(name).as_ref(), &vendor, &cfg(&vendor), &texts)
            .await
            .unwrap();
        assert_eq!(
            replacements(&verdict),
            vec![("/messages/1/content".to_owned(), "TWO".to_owned())],
            "{name}"
        );
        let during = run_with(
            driver_for(name).as_ref(),
            &vendor,
            &cfg(&vendor),
            Direction::Request,
            Mode::DuringCall,
            &texts,
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            word(&during),
            "flag",
            "a rewrite during the call cannot change it: {name}"
        );
        for misaligned in [
            anonymize(json!([{ "role": "user", "content": "one" }])),
            anonymize(json!([
                { "role": "user", "content": "one" },
                { "role": "user", "content": null },
            ])),
            anonymize(json!([
                { "role": "user", "content": "one" },
                { "role": "user" },
            ])),
            json!({ "required_action": { "action_type": "anonymize_action" } }),
            json!({ "required_action": { "action_type": "anonymize_action" },
                    "redacted_chat": { "all_redacted_messages": "x" } }),
        ] {
            vendor.always(Behavior::Json(misaligned.clone()));
            let result = run(driver_for(name).as_ref(), &vendor, &cfg(&vendor), &texts).await;
            assert!(result.is_err(), "{name} applied {misaligned}: {result:?}");
        }
    }
}

#[tokio::test]
async fn a_firewall_rewrite_of_a_structured_conversation_is_a_failure() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({
        "required_action": { "action_type": "anonymize_action" },
        "redacted_chat": { "all_redacted_messages": [
            { "role": "user", "content": "x" }, { "role": "user", "content": "y" } ] }
    })));
    for name in ["aim", "cato_networks"] {
        let result = run_with(
            driver_for(name).as_ref(),
            &vendor,
            &cfg(&vendor),
            Direction::Request,
            Mode::PreCall,
            &["a", "b"],
            Some(vec![message(Role::User, "a"), message(Role::User, "b")]),
        )
        .await;
        assert!(
            matches!(result, Err(DriverFailure::Error)),
            "texts cannot be mapped to messages: {name}"
        );
    }
}

fn javelin_cfg(vendor: &FakeGuardrailVendor, extra: &Value) -> ResolvedGuardrail {
    keyed(config_for(vendor, extra))
}

#[tokio::test]
async fn javelin_sends_the_last_user_message_to_the_named_guard() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "assessments": [] })));
    let extra = json!({
        "javelin_guard_name": "pii-guard",
        "api_version": "v2",
        "application": "app-1",
        "metadata": { "team": "t" },
        "config": { "threshold": 3 },
    });
    let structured = vec![
        message(Role::System, "rules"),
        message(Role::User, "first"),
        message(Role::Assistant, "reply"),
        message(Role::User, "last question"),
    ];
    run_with(
        &JavelinDriver::new(),
        &vendor,
        &javelin_cfg(&vendor, &extra),
        Direction::Request,
        Mode::PreCall,
        &["rules", "first", "reply", "last question"],
        Some(structured),
    )
    .await
    .unwrap();
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "v2/guardrail/pii-guard/apply"));
    assert_eq!(seen.headers["x-javelin-apikey"], KEY);
    assert_eq!(seen.headers["x-javelin-application"], "app-1");
    assert!(seen.headers.get("authorization").is_none());
    assert_eq!(
        body(&seen),
        json!({ "input": { "text": "last question" },
                "metadata": { "team": "t" }, "config": { "threshold": 3 } })
    );
}

#[tokio::test]
async fn javelin_defaults_the_guard_to_the_guardrail_name_and_the_version_to_v1() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "assessments": [] })));
    run(&JavelinDriver::new(), &vendor, &cfg(&vendor), &["hello"])
        .await
        .unwrap();
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "v1/guardrail/trustsafety/apply"));
    assert!(seen.headers.get("x-javelin-application").is_none());
    assert_eq!(
        body(&seen),
        json!({ "input": { "text": "hello" }, "metadata": {}, "config": {} })
    );
    run(
        &JavelinDriver::new(),
        &vendor,
        &javelin_cfg(&vendor, &json!({ "guardrail_name": "custom" })),
        &["hello"],
    )
    .await
    .unwrap();
    assert_eq!(
        vendor.requests()[1].path,
        at(&vendor, "v1/guardrail/custom/apply")
    );
}

#[tokio::test]
async fn javelin_blocks_only_on_an_explicit_rejection() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for (answer, expected) in [
        (json!({ "assessments": [] }), "allow"),
        (
            json!({ "assessments": [{ "trustsafety": { "request_reject": false } }] }),
            "allow",
        ),
        (
            json!({ "assessments": [{ "trustsafety": { "results": {} } }] }),
            "allow",
        ),
        (
            json!({ "assessments": [
                { "promptinjectiondetection": { "request_reject": false } },
                { "trustsafety": { "request_reject": true,
                                   "results": { "reject_prompt": "stop" } } } ] }),
            "block",
        ),
    ] {
        assert_eq!(
            verdict_of("javelin", &vendor, answer.clone()).await,
            expected,
            "{answer}"
        );
    }
}

#[tokio::test]
async fn javelin_refuses_a_name_that_would_change_the_path() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for key in ["guardrail_name", "javelin_guard_name", "api_version"] {
        let long = "x".repeat(65);
        for bad in ["a/b", "..", "a?b", "a#b", "a b", "", "a%2Fb", long.as_str()] {
            let mut extra = json!({});
            extra[key] = json!(bad);
            let cfg = javelin_cfg(&vendor, &extra);
            assert!(
                JavelinDriver::new().validate(&cfg).await.is_err(),
                "{key}={bad}"
            );
        }
    }
    let cfg = javelin_cfg(&vendor, &json!({ "application": "" }));
    assert!(JavelinDriver::new().validate(&cfg).await.is_err());
}

#[tokio::test]
async fn llm_shield_redacts_the_request_and_rehydrates_the_answer_under_one_session() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let vault = PiiVault::default();
    let config = keyed(config_for(&vendor, &json!({})));
    vendor.always(Behavior::Json(
        json!({ "texts": ["mail <EMAIL_1>", "plain"] }),
    ));
    let redacted = run_in(
        &LlmShieldProxyDriver::new(),
        &vendor,
        &config,
        &vault,
        (Direction::Request, Mode::PreCall),
        &["mail a@b.example", "plain"],
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        replacements(&redacted),
        vec![(
            "/messages/0/content".to_owned(),
            "mail <EMAIL_1>".to_owned()
        )],
        "only the text that changed is edited"
    );
    vendor.always(Behavior::Json(json!({ "texts": ["write to a@b.example"] })));
    let restored = run_in(
        &LlmShieldProxyDriver::new(),
        &vendor,
        &config,
        &vault,
        (Direction::Response, Mode::PostCall),
        &["write to <EMAIL_1>"],
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        replacements(&restored),
        vec![(
            "/messages/0/content".to_owned(),
            "write to a@b.example".to_owned()
        )]
    );
    let seen = vendor.requests();
    assert_eq!(seen[0].path, at(&vendor, "v1/guard/redact"));
    assert_eq!(seen[1].path, at(&vendor, "v1/guard/rehydrate"));
    assert_eq!(
        body(&seen[0]),
        json!({ "texts": ["mail a@b.example", "plain"] })
    );
    assert_eq!(body(&seen[1]), json!({ "texts": ["write to <EMAIL_1>"] }));
    let session = seen[0].headers["x-session-id"].to_str().unwrap().to_owned();
    assert!(
        session.starts_with("litellm-") && session.len() > 40,
        "{session}"
    );
    assert_eq!(seen[1].headers["x-session-id"], session.as_str());
    assert_eq!(
        seen[0].headers["authorization"],
        format!("Bearer {KEY}").as_str()
    );
}

#[tokio::test]
async fn llm_shield_gives_every_request_a_session_of_its_own() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "texts": ["x"] })));
    let config = keyed(config_for(&vendor, &json!({})));
    for _ in 0..2 {
        run_in(
            &LlmShieldProxyDriver::new(),
            &vendor,
            &config,
            &PiiVault::default(),
            (Direction::Request, Mode::PreCall),
            &["x"],
            None,
        )
        .await
        .unwrap();
    }
    let seen = vendor.requests();
    assert_ne!(
        seen[0].headers["x-session-id"],
        seen[1].headers["x-session-id"]
    );
}

#[tokio::test]
async fn llm_shield_never_rehydrates_a_request_it_did_not_redact() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let config = keyed(config_for(&vendor, &json!({})));
    let result = run_in(
        &LlmShieldProxyDriver::new(),
        &vendor,
        &config,
        &PiiVault::default(),
        (Direction::Response, Mode::PostCall),
        &["answer with <EMAIL_1>"],
        None,
    )
    .await
    .unwrap();
    assert_eq!(word(&result), "allow");
    assert!(
        vendor.requests().is_empty(),
        "no session was minted for this request"
    );
}

#[tokio::test]
async fn llm_shield_sends_no_authorization_without_a_key_and_allows_an_unchanged_answer() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "texts": ["same"] })));
    let config = instance(config_for(&vendor, &json!({})), None);
    let result = run(&LlmShieldProxyDriver::new(), &vendor, &config, &["same"])
        .await
        .unwrap();
    assert_eq!(word(&result), "allow");
    assert!(vendor.requests()[0].headers.get("authorization").is_none());
}

#[tokio::test]
async fn llm_shield_fails_when_the_answer_does_not_line_up_with_what_was_sent() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let config = keyed(config_for(&vendor, &json!({})));
    for answer in [
        json!({ "texts": [] }),
        json!({ "texts": ["a"] }),
        json!({ "texts": ["a", "b", "c"] }),
        json!({ "texts": ["a", 2] }),
        json!({ "texts": null }),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        let result = run(
            &LlmShieldProxyDriver::new(),
            &vendor,
            &config,
            &["one", "two"],
        )
        .await;
        assert!(
            matches!(result, Err(DriverFailure::Error)),
            "an unredacted prompt must not go on: {answer}"
        );
    }
}

#[test]
fn a_vault_mints_one_session_id_for_its_request_and_none_before() {
    let vault = PiiVault::default();
    assert_eq!(vault.minted_session_id(), None);
    let first = vault.session_id();
    assert_eq!(vault.session_id(), first);
    assert_eq!(vault.clone().minted_session_id(), Some(first.clone()));
    assert_ne!(PiiVault::default().session_id(), first);
    assert!(
        !format!("{vault:?}").contains(&first),
        "the id is not printed"
    );
}

fn aidr_cfg(vendor: &FakeGuardrailVendor, extra: &Value) -> ResolvedGuardrail {
    keyed(config_for(vendor, extra))
}

const AIDR: [(&str, &str, &str, &str); 2] = [
    ("pangea", "v1beta/guard", "input", "output"),
    (
        "crowdstrike_aidr",
        "v1/guard_chat_completions",
        "guard_input",
        "guard_output",
    ),
];

#[tokio::test]
async fn the_ai_guard_vendors_send_the_conversation_with_the_event_type() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for (name, path, field, _) in AIDR {
        vendor.always(Behavior::Json(json!({ "result": { "blocked": false } })));
        let extra = if name == "pangea" {
            json!({ "pangea_input_recipe": "in-r", "pangea_output_recipe": "out-r" })
        } else {
            json!({})
        };
        let structured = vec![message(Role::System, "rules"), message(Role::User, "hi")];
        run_with(
            driver_for(name).as_ref(),
            &vendor,
            &aidr_cfg(&vendor, &extra),
            Direction::Request,
            Mode::PreCall,
            &["rules", "hi"],
            Some(structured),
        )
        .await
        .unwrap();
        let seen = vendor.requests().pop().unwrap();
        assert_eq!(seen.path, at(&vendor, path), "{name}");
        assert_eq!(
            seen.headers["authorization"],
            format!("Bearer {KEY}").as_str(),
            "{name}"
        );
        let sent = body(&seen);
        assert_eq!(
            sent[field],
            json!({ "messages": [
                { "role": "system", "content": "rules" },
                { "role": "user", "content": "hi" } ] }),
            "{name}"
        );
        assert_eq!(sent["event_type"], "input", "{name}");
        assert!(
            sent.get("tools").is_none() && sent[field].get("tools").is_none(),
            "{name}"
        );
        if name == "pangea" {
            assert_eq!(sent["recipe"], "in-r");
            assert_eq!(sent["debug"], false);
        } else {
            assert!(sent.get("recipe").is_none());
        }
        run_with(
            driver_for(name).as_ref(),
            &vendor,
            &aidr_cfg(&vendor, &extra),
            Direction::Response,
            Mode::PostCall,
            &["the answer"],
            None,
        )
        .await
        .unwrap();
        let seen = vendor.requests().pop().unwrap();
        let sent = body(&seen);
        assert_eq!(sent["event_type"], "output", "{name}");
        assert_eq!(
            sent[field]["messages"],
            json!([{ "role": "assistant", "content": "the answer" }]),
            "{name}"
        );
        if name == "pangea" {
            assert_eq!(sent["recipe"], "out-r");
        }
    }
}

#[tokio::test]
async fn the_ai_guard_vendors_block_when_either_documented_location_says_blocked() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for (name, ..) in AIDR {
        for (answer, expected) in [
            (json!({ "result": { "blocked": false } }), "allow"),
            (
                json!({ "result": { "guard_output": { "blocked": false } } }),
                "allow",
            ),
            (json!({ "result": { "blocked": true } }), "block"),
            (
                json!({ "result": { "guard_output": { "blocked": true } } }),
                "block",
            ),
            (
                json!({ "result": { "blocked": false, "guard_output": { "blocked": true } } }),
                "block",
            ),
            (
                json!({ "result": { "blocked": true, "guard_output": { "blocked": false } } }),
                "block",
            ),
            (
                json!({ "result": { "blocked": null, "guard_output": { "blocked": false } } }),
                "allow",
            ),
        ] {
            assert_eq!(
                verdict_of(name, &vendor, answer.clone()).await,
                expected,
                "{name} {answer}"
            );
        }
    }
}

#[tokio::test]
async fn an_ai_guard_answer_without_a_readable_verdict_fails_closed() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for (name, ..) in AIDR {
        for answer in [
            json!({}),
            json!({ "result": null }),
            json!({ "result": [] }),
            json!({ "result": {} }),
            json!({ "result": { "transformed": false } }),
            json!({ "result": { "blocked": "no" } }),
            json!({ "result": { "blocked": 0 } }),
            json!({ "result": { "blocked": false, "guard_output": "x" } }),
            json!({ "result": { "guard_output": { "blocked": "no" } } }),
            json!({ "result": { "blocked": false, "transformed": "yes" } }),
        ] {
            vendor.always(Behavior::Json(answer.clone()));
            let result = run(
                driver_for(name).as_ref(),
                &vendor,
                &cfg(&vendor),
                &["hello"],
            )
            .await;
            assert!(
                matches!(result, Err(DriverFailure::Error)),
                "{name} {answer}: {result:?}"
            );
        }
    }
}

#[tokio::test]
async fn the_ai_guard_vendors_apply_only_a_transformation_that_lines_up() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for (name, _, _, out) in AIDR {
        let answer = |messages: Value| {
            let mut output = json!({});
            output["messages"] = messages;
            let mut result = json!({ "blocked": false, "transformed": true });
            result[out] = output;
            json!({ "result": result })
        };
        vendor.always(Behavior::Json(answer(json!([
            { "role": "user", "content": "one" },
            { "role": "user", "content": "REDACTED" },
        ]))));
        let texts = ["one", "two"];
        let verdict = run(driver_for(name).as_ref(), &vendor, &cfg(&vendor), &texts)
            .await
            .unwrap();
        assert_eq!(
            replacements(&verdict),
            vec![("/messages/1/content".to_owned(), "REDACTED".to_owned())],
            "{name}"
        );
        for misaligned in [
            answer(json!([{ "role": "user", "content": "one" }])),
            answer(json!([
                { "role": "user", "content": "one" },
                { "role": "user", "content": [{ "type": "text", "text": "x" }] },
            ])),
            answer(json!([
                { "role": "user", "content": "one" },
                { "role": "user", "content": null },
            ])),
            answer(json!("x")),
            json!({ "result": { "blocked": false, "transformed": true } }),
        ] {
            vendor.always(Behavior::Json(misaligned.clone()));
            let result = run(driver_for(name).as_ref(), &vendor, &cfg(&vendor), &texts).await;
            assert!(result.is_err(), "{name} applied {misaligned}: {result:?}");
        }
        vendor.always(Behavior::Json(answer(json!([
            { "role": "user", "content": "x" },
            { "role": "user", "content": "y" },
        ]))));
        let flagged = run_with(
            driver_for(name).as_ref(),
            &vendor,
            &cfg(&vendor),
            Direction::Request,
            Mode::PreCall,
            &["a", "b"],
            Some(vec![message(Role::User, "a"), message(Role::User, "b")]),
        )
        .await;
        assert!(
            flagged.is_err(),
            "structured conversation cannot be mapped: {name}"
        );
    }
}

#[tokio::test]
async fn an_ai_guard_block_wins_over_a_transformation() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for (name, ..) in AIDR {
        let verdict = verdict_of(
            name,
            &vendor,
            json!({ "result": { "blocked": true, "transformed": true } }),
        )
        .await;
        assert_eq!(verdict, "block", "{name}");
    }
}

#[tokio::test]
async fn only_pangea_has_recipes_and_only_crowdstrike_needs_its_host() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let recipe = aidr_cfg(&vendor, &json!({ "pangea_input_recipe": "r" }));
    assert!(driver_for("pangea").validate(&recipe).await.is_ok());
    assert!(
        driver_for("crowdstrike_aidr")
            .validate(&recipe)
            .await
            .is_err()
    );
    let empty = aidr_cfg(&vendor, &json!({ "pangea_output_recipe": "" }));
    assert!(driver_for("pangea").validate(&empty).await.is_err());
    let hostless = keyed(json!({}));
    assert!(
        driver_for("pangea").validate(&hostless).await.is_ok(),
        "pangea has a default host"
    );
    assert!(
        driver_for("crowdstrike_aidr")
            .validate(&hostless)
            .await
            .is_err()
    );
    for name in ["pangea", "crowdstrike_aidr"] {
        let keyless = instance(config_for(&vendor, &json!({})), None);
        assert!(driver_for(name).validate(&keyless).await.is_err(), "{name}");
    }
}
