//! The chat-style vendor drivers of plan Task 52 (aporia, dynamoai, lakera_v2, grayswan, design
//! §8.20.10) against the local fake vendor: the request each driver builds, how it reads the
//! answer and what it refuses to be configured with. Request shapes follow the public
//! references cited in each driver (read 2026-11-21). The assertions are about our invariants:
//! which credential goes out, when a request is blocked, that an answer we cannot read never
//! allows, and that a conversation reaches the vendor with its roles.

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, Message, RequestFacts, Role, TextPath, TextRef,
};
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::ids::{GuardrailId, ModelGroupId};
use litellm_infra_guardrails_saas::aporia::AporiaDriver;
use litellm_infra_guardrails_saas::dynamoai::DynamoAiDriver;
use litellm_infra_guardrails_saas::grayswan::GraySwanDriver;
use litellm_infra_guardrails_saas::lakera_v2::LakeraV2Driver;
use litellm_ports::guardrail::{
    GuardrailCx, GuardrailDriver, ModelCallError, ModelCallReply, ModelCallRequest, ModelCaller,
    PiiVault, ResolvedGuardrail, UnitMeter,
};
use litellm_test_suite::fake_guardrail_vendor::{Behavior, FakeGuardrailVendor, Received};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

use super::cloud_a::loopback;

const KEY: &str = "test-only-vendor-key";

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

pub(super) fn message(role: Role, text: &str) -> Message {
    Message {
        role,
        text: text.to_owned(),
    }
}

pub(super) fn with_extra(mut config: Value, extra: &Value) -> Value {
    for (key, value) in extra.as_object().unwrap() {
        config[key] = value.clone();
    }
    config
}

pub(super) fn base(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        json!({
            "api_base": vendor.base().unwrap().to_string(),
            "allow_insecure_http": true,
        }),
        extra,
    )
}

pub(super) fn instance(config: Value, secret: Option<(&str, &str)>) -> ResolvedGuardrail {
    ResolvedGuardrail {
        id: GuardrailId::new(Ulid::from_parts(1, 1)),
        driver: "test".to_owned(),
        config,
        secrets: secret
            .into_iter()
            .map(|(k, v)| (k.to_owned(), SecretValue::new(v)))
            .collect::<BTreeMap<_, _>>(),
    }
}

pub(super) fn keyed(config: Value) -> ResolvedGuardrail {
    instance(config, Some(("api_key", KEY)))
}

pub(super) async fn run_in(
    driver: &dyn GuardrailDriver,
    vendor: &FakeGuardrailVendor,
    cfg: &ResolvedGuardrail,
    vault: &PiiVault,
    (direction, mode): (Direction, Mode),
    texts: &[&str],
    structured: Option<Vec<Message>>,
) -> Result<Verdict, DriverFailure> {
    let input = GuardrailInput {
        direction,
        texts: texts
            .iter()
            .enumerate()
            .map(|(i, text)| TextRef {
                path: TextPath::new(format!("/messages/{i}/content")),
                text: (*text).to_owned(),
            })
            .collect(),
        images: Vec::new(),
        unscannable: Vec::new(),
        tools: Vec::new(),
        tool_calls: Vec::new(),
        structured_messages: structured,
        mcp: None,
        model: ModelGroupId::new(Ulid::from_parts(1, 1)),
        stream_holdback_chars: None,
    };
    let egress = loopback(vendor);
    let cx = GuardrailCx {
        cfg,
        mode,
        input: &input,
        egress: egress.as_ref(),
        models: &NoModels,
        request: &RequestFacts::default(),
        now: jiff::Timestamp::now(),
        units: &UnitMeter::default(),
        vault,
    };
    driver.check(&cx).await
}

pub(super) async fn run_with(
    driver: &dyn GuardrailDriver,
    vendor: &FakeGuardrailVendor,
    cfg: &ResolvedGuardrail,
    direction: Direction,
    mode: Mode,
    texts: &[&str],
    structured: Option<Vec<Message>>,
) -> Result<Verdict, DriverFailure> {
    run_in(
        driver,
        vendor,
        cfg,
        &PiiVault::default(),
        (direction, mode),
        texts,
        structured,
    )
    .await
}

pub(super) async fn run(
    driver: &dyn GuardrailDriver,
    vendor: &FakeGuardrailVendor,
    cfg: &ResolvedGuardrail,
    texts: &[&str],
) -> Result<Verdict, DriverFailure> {
    run_with(
        driver,
        vendor,
        cfg,
        Direction::Request,
        Mode::PreCall,
        texts,
        None,
    )
    .await
}

/// The path a request to `rest` has on the fake vendor, whose base carries a path of its own.
pub(super) fn at(vendor: &FakeGuardrailVendor, rest: &str) -> String {
    format!(
        "{}/{rest}",
        vendor.base().unwrap().path().trim_end_matches('/')
    )
}

pub(super) fn body(request: &Received) -> Value {
    serde_json::from_slice(&request.body).unwrap()
}

fn lakera_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    base(vendor, extra)
}

fn aporia_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        base(vendor, &json!({})),
        &with_extra(json!({ "project_id": "proj-1" }), extra),
    )
}

fn dynamo_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        base(vendor, &json!({})),
        &with_extra(json!({ "policy_ids": ["pol-1", "pol-2"] }), extra),
    )
}

fn gray_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        base(vendor, &json!({})),
        &with_extra(json!({ "policy_id": "cyg-1" }), extra),
    )
}

fn all(
    vendor: &FakeGuardrailVendor,
    extra: &Value,
) -> Vec<(Box<dyn GuardrailDriver>, ResolvedGuardrail)> {
    vec![
        (
            Box::new(AporiaDriver::new()),
            keyed(with_extra(aporia_config(vendor, &json!({})), extra)),
        ),
        (
            Box::new(DynamoAiDriver::new()),
            keyed(with_extra(dynamo_config(vendor, &json!({})), extra)),
        ),
        (
            Box::new(LakeraV2Driver::new()),
            keyed(with_extra(lakera_config(vendor, &json!({})), extra)),
        ),
        (
            Box::new(GraySwanDriver::new()),
            keyed(with_extra(gray_config(vendor, &json!({})), extra)),
        ),
    ]
}

#[tokio::test]
async fn lakera_v2_monitor_flags_without_blocking() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let block = keyed(lakera_config(&vendor, &json!({})));
    let monitor = keyed(lakera_config(&vendor, &json!({ "on_flagged": "monitor" })));
    let driver = LakeraV2Driver::new();
    for (answer, cfg, expect) in [
        (json!({ "flagged": false }), &block, "allow"),
        (json!({ "flagged": true }), &block, "block"),
        (json!({ "flagged": false }), &monitor, "allow"),
        (json!({ "flagged": true }), &monitor, "flag"),
    ] {
        vendor.always(Behavior::Json(answer));
        let verdict = run(&driver, &vendor, cfg, &["hello"]).await.unwrap();
        let seen = match verdict {
            Verdict::Allow => "allow",
            Verdict::Block(_) => "block",
            Verdict::Flag(_) => "flag",
            other => panic!("{other:?}"),
        };
        assert_eq!(seen, expect);
    }
}

#[tokio::test]
async fn lakera_v2_sends_the_conversation_with_roles_and_the_bearer_key() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "flagged": false })));
    let cfg = keyed(lakera_config(
        &vendor,
        &json!({ "project_id": "project-9" }),
    ));
    run_with(
        &LakeraV2Driver::new(),
        &vendor,
        &cfg,
        Direction::Request,
        Mode::PreCall,
        &["rules", "question", "result", "odd"],
        Some(vec![
            message(Role::System, "rules"),
            message(Role::User, "question"),
            message(Role::Tool, "result"),
            message(Role::Other, "odd"),
        ]),
    )
    .await
    .unwrap();
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "v2/guard"));
    assert_eq!(
        body(&seen),
        json!({ "project_id": "project-9", "messages": [
            { "role": "system", "content": "rules" },
            { "role": "user", "content": "question" },
            { "role": "tool", "content": "result" },
            { "role": "user", "content": "odd" },
        ] })
    );
    assert_eq!(
        seen.headers["authorization"],
        format!("Bearer {KEY}").as_str()
    );
}

#[tokio::test]
async fn a_lakera_answer_without_a_boolean_flag_never_allows() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(lakera_config(&vendor, &json!({})));
    for answer in [
        json!({}),
        json!({ "flagged": "no" }),
        json!({ "flagged": null }),
        json!([]),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            run(&LakeraV2Driver::new(), &vendor, &cfg, &["hello"]).await,
            Err(DriverFailure::Error),
            "{answer}"
        );
    }
}

#[tokio::test]
async fn a_conversation_without_text_makes_no_vendor_call() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "flagged": true })));
    for (driver, cfg) in all(&vendor, &json!({})) {
        for texts in [vec![], vec![""]] {
            let verdict = run(driver.as_ref(), &vendor, &cfg, &texts).await;
            assert!(matches!(verdict, Ok(Verdict::Allow)), "{}", driver.name());
        }
    }
    assert!(vendor.requests().is_empty());
}

#[tokio::test]
async fn dynamoai_does_not_declare_stream_checks() {
    let driver = DynamoAiDriver::new();
    assert!(!driver.capabilities().stream_incremental);
    assert!(driver.default_max_input_chars().is_some());
    for mode in [Mode::PreCall, Mode::PostCall, Mode::DuringCall] {
        assert!(driver.supported_modes().contains(mode));
    }
    assert!(!driver.supported_modes().contains(Mode::PreMcpCall));
}

#[tokio::test]
async fn dynamoai_sends_the_text_type_of_its_direction_and_the_policies() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "finalAction": "NONE" })));
    let cfg = keyed(dynamo_config(&vendor, &json!({ "model_id": "model-7" })));
    let driver = DynamoAiDriver::new();
    run(&driver, &vendor, &cfg, &["hello"]).await.unwrap();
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
    assert_eq!(seen[0].path, at(&vendor, "v1/moderation/analyze/"));
    assert_eq!(body(&seen[0])["textType"], "MODEL_INPUT");
    assert_eq!(body(&seen[1])["textType"], "MODEL_RESPONSE");
    assert_eq!(
        body(&seen[0])["messages"],
        json!([{ "role": "user", "content": "hello" }])
    );
    assert_eq!(
        body(&seen[1])["messages"],
        json!([{ "role": "assistant", "content": "reply" }])
    );
    for request in &seen {
        assert_eq!(body(request)["policyIds"], json!(["pol-1", "pol-2"]));
        assert_eq!(body(request)["modelId"], "model-7");
        assert_eq!(
            request.headers["authorization"],
            format!("Bearer {KEY}").as_str()
        );
    }
}

#[tokio::test]
async fn dynamoai_blocks_flags_or_allows_by_the_final_action_and_rejects_the_rest() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(dynamo_config(&vendor, &json!({})));
    let driver = DynamoAiDriver::new();
    for (action, expect) in [
        ("BLOCK", "block"),
        ("Block", "block"),
        ("WARN", "flag"),
        ("NONE", "allow"),
        ("none", "allow"),
    ] {
        vendor.always(Behavior::Json(json!({ "finalAction": action })));
        let verdict = run(&driver, &vendor, &cfg, &["hello"]).await.unwrap();
        let seen = match verdict {
            Verdict::Allow => "allow",
            Verdict::Block(_) => "block",
            Verdict::Flag(_) => "flag",
            other => panic!("{other:?}"),
        };
        assert_eq!(seen, expect, "{action}");
    }
    for answer in [
        json!({}),
        json!({ "finalAction": "SANITIZE" }),
        json!({ "finalAction": "REDACT" }),
        json!({ "finalAction": 3 }),
        json!({ "finalAction": "" }),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            run(&driver, &vendor, &cfg, &["hello"]).await,
            Err(DriverFailure::Error),
            "a rewrite whose shape is unknown is not applied: {answer}"
        );
    }
}

#[tokio::test]
async fn grayswan_threshold_boundary() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = GraySwanDriver::new();
    let plain = keyed(gray_config(&vendor, &json!({})));
    let tuned = keyed(gray_config(
        &vendor,
        &json!({ "violation_threshold": 0.25 }),
    ));
    let flagging = keyed(gray_config(&vendor, &json!({ "on_violation": "flag" })));
    for (cfg, violation, expect) in [
        (&plain, 0.49, "allow"),
        (&plain, 0.5, "block"),
        (&plain, 1.0, "block"),
        (&plain, 0.0, "allow"),
        (&tuned, 0.24, "allow"),
        (&tuned, 0.25, "block"),
        (&flagging, 0.5, "flag"),
        (&flagging, 0.1, "allow"),
    ] {
        vendor.always(Behavior::Json(json!({ "violation": violation })));
        let verdict = run(&driver, &vendor, cfg, &["hello"]).await.unwrap();
        let seen = match verdict {
            Verdict::Allow => "allow",
            Verdict::Block(_) => "block",
            Verdict::Flag(_) => "flag",
            other => panic!("{other:?}"),
        };
        assert_eq!(seen, expect, "{violation}");
    }
}

#[tokio::test]
async fn a_grayswan_answer_that_reports_an_error_or_no_score_never_allows() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(gray_config(&vendor, &json!({})));
    for answer in [
        json!({ "error": true, "error_message": "x" }),
        json!({ "error": true, "violation": 0.0 }),
        json!({ "error": "yes", "violation": 0.0 }),
        json!({}),
        json!({ "violation": "0.1" }),
        json!({ "violation": 1.5 }),
        json!({ "violation": -0.1 }),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            run(&GraySwanDriver::new(), &vendor, &cfg, &["hello"]).await,
            Err(DriverFailure::Error),
            "{answer}"
        );
    }
    vendor.always(Behavior::Json(json!({ "error": false, "violation": 0.0 })));
    assert!(matches!(
        run(&GraySwanDriver::new(), &vendor, &cfg, &["hello"]).await,
        Ok(Verdict::Allow)
    ));
}

#[tokio::test]
async fn grayswan_sends_its_own_key_header_the_policy_and_the_reasoning_mode() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "violation": 0.0 })));
    let cfg = keyed(gray_config(&vendor, &json!({ "reasoning_mode": "hybrid" })));
    run(&GraySwanDriver::new(), &vendor, &cfg, &["hello"])
        .await
        .unwrap();
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "cygnal/monitor"));
    assert_eq!(seen.headers["grayswan-api-key"], KEY);
    assert!(
        seen.headers.get("authorization").is_none(),
        "only the documented header carries the key"
    );
    assert_eq!(body(&seen)["policy_id"], "cyg-1");
    assert_eq!(body(&seen)["reasoning_mode"], "hybrid");
    assert_eq!(
        body(&seen)["messages"],
        json!([{ "role": "user", "content": "hello" }])
    );
}

fn aporia_sent(vendor: &FakeGuardrailVendor) -> Value {
    body(&vendor.requests().remove(0))
}

#[tokio::test]
async fn aporia_validates_prompts_and_responses_under_the_project_with_its_own_key_header() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(
        json!({ "action": "passthrough", "revised_response": "" }),
    ));
    let cfg = keyed(aporia_config(&vendor, &json!({})));
    let driver = AporiaDriver::new();
    run_with(
        &driver,
        &vendor,
        &cfg,
        Direction::Request,
        Mode::PreCall,
        &["question", "odd"],
        Some(vec![
            message(Role::User, "question"),
            message(Role::Other, "odd"),
        ]),
    )
    .await
    .unwrap();
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "proj-1/validate"));
    assert_eq!(seen.headers["x-aporia-api-key"], KEY);
    assert!(seen.headers.get("authorization").is_none());
    let sent = body(&seen);
    assert_eq!(sent["validation_target"], "prompt");
    assert_eq!(
        sent["messages"],
        json!([{ "role": "user", "content": "question" }, { "role": "other", "content": "odd" }])
    );
    assert!(sent.get("response").is_none());

    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(
        json!({ "action": "passthrough", "revised_response": "" }),
    ));
    let cfg = keyed(aporia_config(&vendor, &json!({})));
    run_with(
        &driver,
        &vendor,
        &cfg,
        Direction::Response,
        Mode::PostCall,
        &["the reply"],
        None,
    )
    .await
    .unwrap();
    let sent = aporia_sent(&vendor);
    assert_eq!(sent["validation_target"], "response");
    assert_eq!(sent["response"], "the reply");
}

#[tokio::test]
async fn aporia_actions_block_pass_or_rewrite_a_single_response_and_nothing_else() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(aporia_config(&vendor, &json!({})));
    let driver = AporiaDriver::new();
    vendor.always(Behavior::Json(
        json!({ "action": "block", "revised_response": "" }),
    ));
    assert!(matches!(
        run(&driver, &vendor, &cfg, &["hello"]).await,
        Ok(Verdict::Block(_))
    ));
    let rewrite = json!({ "action": "modify", "revised_response": "cleaned" });
    vendor.always(Behavior::Json(rewrite.clone()));
    let Ok(Verdict::Modify(edits)) = run_with(
        &driver,
        &vendor,
        &cfg,
        Direction::Response,
        Mode::PostCall,
        &["dirty"],
        None,
    )
    .await
    else {
        panic!("a revised single response is a rewrite");
    };
    assert_eq!(edits.texts.len(), 1);
    assert_eq!(edits.texts[0].path.as_str(), "/messages/0/content");
    assert_eq!(edits.texts[0].replacement, "cleaned");
    vendor.always(Behavior::Json(
        json!({ "action": "rephrase", "revised_response": "again" }),
    ));
    assert!(matches!(
        run_with(
            &driver,
            &vendor,
            &cfg,
            Direction::Response,
            Mode::PostCall,
            &["x"],
            None
        )
        .await,
        Ok(Verdict::Modify(_))
    ));
    for (direction, mode, texts) in [
        (Direction::Request, Mode::PreCall, vec!["dirty"]),
        (Direction::Response, Mode::DuringCall, vec!["dirty"]),
        (Direction::Response, Mode::PostCall, vec!["one", "two"]),
    ] {
        vendor.always(Behavior::Json(rewrite.clone()));
        assert_eq!(
            run_with(&driver, &vendor, &cfg, direction, mode, &texts, None).await,
            Err(DriverFailure::Error),
            "{mode:?} {texts:?}"
        );
    }
    for answer in [
        json!({}),
        json!({ "action": "allow" }),
        json!({ "action": "modify" }),
        json!({ "action": 1, "revised_response": "x" }),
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
async fn aporia_config_reads_only_the_new_credential_reference() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = AporiaDriver::new();
    let config = aporia_config(&vendor, &json!({}));
    assert!(
        driver
            .validate(&instance(config.clone(), Some(("APORIO_API_KEY", KEY))))
            .await
            .is_err(),
        "the misspelt reference of the old implementation is not a credential"
    );
    assert!(
        driver
            .validate(&instance(config.clone(), None))
            .await
            .is_err()
    );
    assert!(driver.validate(&keyed(config.clone())).await.is_ok());
    for key in ["APORIO_API_BASE", "aporio_api_base", "api_key"] {
        let cfg = keyed(with_extra(config.clone(), &json!({ key: "x" })));
        assert!(driver.validate(&cfg).await.is_err(), "{key}");
    }
    assert_eq!(
        run(
            &driver,
            &vendor,
            &instance(config, Some(("APORIO_API_KEY", KEY))),
            &["hello"]
        )
        .await,
        Err(DriverFailure::Error)
    );
    assert!(vendor.requests().is_empty());
}

#[tokio::test]
async fn an_unusable_config_is_refused_by_every_driver_of_the_batch() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cases: [(&str, Value); 12] = [
        ("aporia", json!({ "project_id": "a/b" })),
        ("aporia", json!({ "project_id": "" })),
        ("aporia", json!({ "surprise": 1 })),
        ("dynamoai", json!({ "policy_ids": [] })),
        ("dynamoai", json!({ "policy_ids": [""] })),
        ("dynamoai", json!({ "model_id": "" })),
        ("lakera_v2", json!({ "on_flagged": "mask" })),
        ("lakera_v2", json!({ "project_id": "" })),
        ("grayswan", json!({ "violation_threshold": 1.1 })),
        ("grayswan", json!({ "on_violation": "mask" })),
        ("grayswan", json!({ "reasoning_mode": "deep" })),
        ("grayswan", json!({ "policy_id": "" })),
    ];
    for (name, extra) in cases {
        let (driver, cfg) = all(&vendor, &extra)
            .into_iter()
            .find(|(driver, _)| driver.name() == name)
            .unwrap();
        assert!(
            driver.validate(&cfg).await.is_err(),
            "{name} accepted {extra}"
        );
    }
    for (driver, cfg) in all(&vendor, &json!({})) {
        let mut missing = cfg.config.clone();
        for key in ["project_id", "policy_ids", "policy_id"] {
            missing.as_object_mut().unwrap().remove(key);
        }
        let needs_one = ["aporia", "dynamoai", "grayswan"].contains(&driver.name());
        let stripped = instance(missing, Some(("api_key", KEY)));
        assert_eq!(
            driver.validate(&stripped).await.is_err(),
            needs_one,
            "{}",
            driver.name()
        );
        assert!(
            driver.validate(&cfg).await.is_ok(),
            "{} refused its own valid config",
            driver.name()
        );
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
async fn no_driver_of_the_batch_can_be_told_to_use_the_identity_of_the_host() {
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
}

#[tokio::test]
async fn a_driver_without_its_own_key_sends_nothing() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "flagged": false })));
    for (driver, mut cfg) in all(&vendor, &json!({})) {
        for secrets in [vec![], vec![("api_key", "")], vec![("hmac_secret", "x")]] {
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
async fn an_oversized_structured_conversation_reaches_no_vendor_beyond_the_character_bound() {
    use litellm_domain::guardrails::input::OversizeOutcome;
    use litellm_domain::guardrails::input::{OnOversize, ScanScope, apply_oversize};
    let big = "x".repeat(400);
    let input = GuardrailInput {
        direction: Direction::Request,
        texts: vec![
            TextRef {
                path: TextPath::new("/messages/0/content"),
                text: big.clone(),
            },
            TextRef {
                path: TextPath::new("/messages/1/content"),
                text: big.clone(),
            },
        ],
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
            "flagged": false, "finalAction": "NONE", "action": "passthrough",
            "revised_response": "", "violation": 0.0,
        })));
        let cfg = ResolvedGuardrail {
            config: with_extra(
                cfg.config.clone(),
                &json!({ "api_base": vendor.base().unwrap().to_string() }),
            ),
            ..cfg
        };
        let egress = loopback(&vendor);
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
            .map(|r| content_chars(&body(r)))
            .sum();
        assert!(
            (1..=500).contains(&sent),
            "{} sent {sent} characters under a bound of 500",
            driver.name()
        );
    }
}
