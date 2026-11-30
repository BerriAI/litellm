//! The drivers of plan Tasks 59 and 60 that speak HTTP (openai_moderation and its enterprise
//! preset, conduct; design §8.20.10, §8.20.11) against the local fake vendor. The OpenAI request
//! follows the public reference (read 2026-11-21), the Conduct wire follows the pinned client
//! source (`tests/test_suite/fixtures/guardrails/conduct/SOURCE.toml`). The assertions are about
//! our invariants: when a request is blocked, that an envelope or answer we cannot read never
//! allows, and that nothing leaves without the instance's own credential.

use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, McpCall, McpPayload, Message, RequestFacts, Role, TextPath, TextRef,
};
use litellm_domain::guardrails::verdict::{BlockPresentation, BlockStatus, Verdict};
use litellm_domain::ids::ModelGroupId;
use litellm_infra_guardrails_saas::conduct::ConductDriver;
use litellm_infra_guardrails_saas::openai_moderation::{
    OpenAiModerationDriver, OpenAiModerationsEnterpriseDriver,
};
use litellm_ports::guardrail::{GuardrailCx, GuardrailDriver, ResolvedGuardrail, UnitMeter};
use litellm_test_suite::fake_guardrail_vendor::{Behavior, FakeGuardrailVendor};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

use super::cloud_a::loopback;
use super::saas_s1::{at, base, body, instance, keyed, message, run, run_with, with_extra};

const TOKEN: &str = "test-only-agent-token";

fn moderation_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(base(vendor, &json!({})), extra)
}

fn conduct_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(base(vendor, &json!({})), extra)
}

fn conduct_instance(config: Value) -> ResolvedGuardrail {
    let mut cfg = instance(config, None);
    cfg.secrets
        .insert("agent_token".to_owned(), SecretValue::new(TOKEN));
    cfg
}

fn all(
    vendor: &FakeGuardrailVendor,
    extra: &Value,
) -> Vec<(Box<dyn GuardrailDriver>, ResolvedGuardrail)> {
    vec![
        (
            Box::new(OpenAiModerationDriver::new()),
            keyed(with_extra(moderation_config(vendor, &json!({})), extra)),
        ),
        (
            Box::new(OpenAiModerationsEnterpriseDriver::new()),
            keyed(with_extra(moderation_config(vendor, &json!({})), extra)),
        ),
        (
            Box::new(ConductDriver::new()),
            conduct_instance(with_extra(conduct_config(vendor, &json!({})), extra)),
        ),
    ]
}

fn word(verdict: &Verdict) -> &'static str {
    match verdict {
        Verdict::Allow => "allow",
        Verdict::Block(_) => "block",
        Verdict::Flag(_) => "flag",
        _ => "other",
    }
}

fn results(flags: &[Value]) -> Value {
    json!({ "id": "modr-1", "model": "m", "results": flags
        .iter()
        .map(|f| json!({ "flagged": f, "categories": {}, "category_scores": {} }))
        .collect::<Vec<_>>() })
}

#[tokio::test]
async fn moderation_sends_every_text_as_one_input_list_with_the_model_and_the_key() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(results(&[json!(false), json!(false)])));
    let cfg = keyed(moderation_config(&vendor, &json!({ "model": "omni-test" })));
    run(
        &OpenAiModerationDriver::new(),
        &vendor,
        &cfg,
        &["one", "two"],
    )
    .await
    .unwrap();
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "moderations"));
    assert_eq!(
        seen.headers["authorization"],
        format!("Bearer {}", "test-only-vendor-key").as_str()
    );
    assert_eq!(
        body(&seen),
        json!({ "input": ["one", "two"], "model": "omni-test" })
    );
    let plain = keyed(moderation_config(&vendor, &json!({})));
    vendor.always(Behavior::Json(results(&[json!(false)])));
    run(&OpenAiModerationDriver::new(), &vendor, &plain, &["one"])
        .await
        .unwrap();
    assert!(
        body(&vendor.requests()[1])["model"]
            .as_str()
            .is_some_and(|m| !m.is_empty()),
        "a default model is sent"
    );
}

#[tokio::test]
async fn any_flagged_result_blocks_and_the_preset_presents_it_as_403() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(moderation_config(&vendor, &json!({})));
    for (flags, blocks) in [
        (vec![json!(false), json!(false)], false),
        (vec![json!(false), json!(true)], true),
        (vec![json!(true), json!(false)], true),
    ] {
        vendor.always(Behavior::Json(results(&flags)));
        let core = run(&OpenAiModerationDriver::new(), &vendor, &cfg, &["a", "b"])
            .await
            .unwrap();
        let preset = run(
            &OpenAiModerationsEnterpriseDriver::new(),
            &vendor,
            &cfg,
            &["a", "b"],
        )
        .await
        .unwrap();
        assert_eq!(
            word(&core),
            if blocks { "block" } else { "allow" },
            "{flags:?}"
        );
        assert_eq!(word(&preset), word(&core), "{flags:?}");
        if let (Verdict::Block(core), Verdict::Block(preset)) = (&core, &preset) {
            assert!(matches!(
                core.presentation,
                BlockPresentation::Error {
                    status: BlockStatus::BadRequest
                }
            ));
            assert!(matches!(
                preset.presentation,
                BlockPresentation::Error {
                    status: BlockStatus::Forbidden
                }
            ));
            assert_eq!(preset.reason, "Violated content safety policy");
        }
    }
}

#[tokio::test]
async fn a_moderation_answer_that_does_not_match_the_input_never_allows() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(moderation_config(&vendor, &json!({})));
    for answer in [
        json!({}),
        json!({ "results": [] }),
        results(&[json!(false)]),
        results(&[json!(false), json!(false), json!(false)]),
        results(&[json!(false), json!("no")]),
        results(&[json!(false), Value::Null]),
        json!({ "results": "none" }),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            run(&OpenAiModerationDriver::new(), &vendor, &cfg, &["a", "b"]).await,
            Err(DriverFailure::Error),
            "{answer}"
        );
    }
}

#[tokio::test]
async fn moderation_needs_its_own_key_and_a_usable_config() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = OpenAiModerationDriver::new();
    assert!(
        driver
            .validate(&instance(moderation_config(&vendor, &json!({})), None))
            .await
            .is_err()
    );
    for extra in [
        json!({ "model": "" }),
        json!({ "max_chunk_chars": 99 }),
        json!({ "surprise": 1 }),
    ] {
        assert!(
            driver
                .validate(&keyed(moderation_config(&vendor, &extra)))
                .await
                .is_err(),
            "{extra}"
        );
    }
    let mut no_base = moderation_config(&vendor, &json!({}));
    for key in ["api_base", "allow_insecure_http"] {
        no_base.as_object_mut().unwrap().remove(key);
    }
    assert!(
        driver.validate(&keyed(no_base)).await.is_err(),
        "an instance whose driver has no manifest default has no host of its own"
    );
}

fn conduct_answer(text: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": "x", "result": {
        "content": [{ "type": "text", "text": text }], "isError": false } })
}

#[allow(clippy::too_many_arguments)]
async fn conduct(
    vendor: &FakeGuardrailVendor,
    cfg: &ResolvedGuardrail,
    direction: Direction,
    texts: &[&str],
    structured: Option<Vec<Message>>,
    mcp: Option<McpCall>,
    facts: &RequestFacts,
    mode: Mode,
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
        mcp,
        model: ModelGroupId::new(Ulid::from_parts(1, 1)),
        stream_holdback_chars: None,
    };
    let egress = loopback(vendor);
    let models = NoModels;
    let cx = GuardrailCx {
        cfg,
        mode,
        input: &input,
        egress: egress.as_ref(),
        models: &models,
        request: facts,
        now: jiff::Timestamp::now(),
        units: &UnitMeter::default(),
        vault: &litellm_ports::guardrail::PiiVault::default(),
    };
    ConductDriver::new().check(&cx).await
}

struct NoModels;

impl litellm_ports::guardrail::ModelCaller for NoModels {
    fn call<'a>(
        &'a self,
        _group: &'a str,
        _req: litellm_ports::guardrail::ModelCallRequest,
    ) -> futures_util::future::BoxFuture<
        'a,
        Result<litellm_ports::guardrail::ModelCallReply, litellm_ports::guardrail::ModelCallError>,
    > {
        Box::pin(async { Err(litellm_ports::guardrail::ModelCallError::Unavailable) })
    }
}

async fn ask(
    vendor: &FakeGuardrailVendor,
    cfg: &ResolvedGuardrail,
    prompt: &str,
) -> Result<Verdict, DriverFailure> {
    conduct(
        vendor,
        cfg,
        Direction::Request,
        &[prompt],
        None,
        None,
        &RequestFacts::default(),
        Mode::PreCall,
    )
    .await
}

#[tokio::test]
async fn conduct_sends_one_stateless_tools_call_with_the_documented_headers() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(conduct_answer("ok")));
    let cfg = conduct_instance(conduct_config(&vendor, &json!({ "workspace_id": "ws-7" })));
    let facts = RequestFacts {
        model: Some("gpt-test".to_owned()),
        ..RequestFacts::default()
    };
    conduct(
        &vendor,
        &cfg,
        Direction::Request,
        &["first", "second"],
        Some(vec![
            message(Role::User, "first"),
            message(Role::User, "second"),
        ]),
        None,
        &facts,
        Mode::PreCall,
    )
    .await
    .unwrap();
    let seen = vendor.requests();
    assert_eq!(seen.len(), 1, "no handshake and no second call");
    assert_eq!(seen[0].path, at(&vendor, "mcp"));
    assert_eq!(
        seen[0].headers["authorization"],
        format!("Bearer {TOKEN}").as_str()
    );
    assert_eq!(seen[0].headers["x-workspace-id"], "ws-7");
    assert!(
        seen[0].headers["accept"]
            .to_str()
            .unwrap()
            .contains("application/json")
    );
    assert!(
        seen[0].headers["x-conduct-session-id"]
            .to_str()
            .is_ok_and(|id| !id.is_empty())
    );
    let sent = body(&seen[0]);
    assert_eq!(sent["jsonrpc"], "2.0");
    assert_eq!(sent["method"], "tools/call");
    assert!(sent["id"].as_str().is_some_and(|id| !id.is_empty()));
    assert_eq!(sent["params"]["name"], "guard_check_prompt");
    assert_eq!(
        sent["params"]["arguments"],
        json!({ "prompt": "second", "model": "gpt-test" }),
        "only the last user message is sent"
    );
}

#[tokio::test]
async fn conduct_envelope_words_map_to_verdicts_and_the_rule_is_read() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = conduct_instance(conduct_config(&vendor, &json!({})));
    for (text, expect, rule) in [
        ("ok", "allow", None),
        ("OK - nothing found", "allow", None),
        (
            "BLOCKED \u{2014} secrets [rule:no-secrets]",
            "block",
            Some("no-secrets"),
        ),
        (
            "PENDING approval \u{2014} needs a human [rule:needs-approval]",
            "block",
            Some("needs-approval"),
        ),
        ("WARNING \u{2014} careful [rule:pii]", "flag", Some("pii")),
        ("advisory: heads up", "flag", None),
        (
            "[ws:team-1] BLOCKED \u{2014} stop [rule:r1]",
            "block",
            Some("r1"),
        ),
        ("  blocked", "block", None),
    ] {
        vendor.always(Behavior::Json(conduct_answer(text)));
        let verdict = ask(&vendor, &cfg, "hello").await.unwrap();
        assert_eq!(word(&verdict), expect, "{text}");
        if let (Verdict::Block(blocked), Some(rule)) = (&verdict, rule) {
            assert_eq!(blocked.categories[0].as_str(), rule, "{text}");
        }
        if let (Verdict::Flag(report), Some(rule)) = (&verdict, rule) {
            assert_eq!(report.categories[0].as_str(), rule, "{text}");
        }
    }
}

#[tokio::test]
async fn conduct_envelope_failures_are_never_allow() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = conduct_instance(conduct_config(&vendor, &json!({})));
    let rpc = |result: Value| json!({ "jsonrpc": "2.0", "id": "x", "result": result });
    let cases: Vec<(Behavior, &str)> = vec![
        (Behavior::Raw(b"not json".to_vec()), "non-JSON body"),
        (Behavior::Raw(Vec::new()), "empty body"),
        (Behavior::Json(json!({})), "no result"),
        (Behavior::Json(json!([])), "not an object"),
        (Behavior::Json(rpc(json!({}))), "no content"),
        (
            Behavior::Json(rpc(json!({ "content": [] }))),
            "empty content",
        ),
        (
            Behavior::Json(rpc(
                json!({ "content": [{ "type": "image", "data": "x" }] }),
            )),
            "no text item",
        ),
        (
            Behavior::Json(rpc(json!({ "content": [{ "type": "text" }] }))),
            "text item without text",
        ),
        (Behavior::Json(conduct_answer("")), "empty text"),
        (Behavior::Json(conduct_answer("   ")), "blank text"),
        (
            Behavior::Json(conduct_answer("everything is fine")),
            "unknown word",
        ),
        (Behavior::Json(conduct_answer("[ws:team-1")), "unclosed tag"),
        (
            Behavior::Json(
                json!({ "jsonrpc": "2.0", "id": "x", "error": { "code": -32602, "message": "bad" } }),
            ),
            "json-rpc error",
        ),
        (
            Behavior::Json(
                json!({ "jsonrpc": "2.0", "id": "x", "error": {}, "result": { "content": [{ "type": "text", "text": "ok" }] } }),
            ),
            "error next to a result",
        ),
        (
            Behavior::Json(rpc(
                json!({ "isError": true, "content": [{ "type": "text", "text": "ok" }] }),
            )),
            "isError",
        ),
    ];
    for (behavior, name) in cases {
        vendor.always(behavior);
        assert_eq!(
            ask(&vendor, &cfg, "hello").await,
            Err(DriverFailure::Unreachable),
            "{name}"
        );
    }
}

#[tokio::test]
async fn conduct_status_codes_map_to_their_failure() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = conduct_instance(conduct_config(&vendor, &json!({})));
    for (status, failure) in [
        (401, DriverFailure::ForcedClosed),
        (403, DriverFailure::ForcedClosed),
        (400, DriverFailure::Error),
        (404, DriverFailure::Error),
        (429, DriverFailure::Error),
        (500, DriverFailure::Error),
        (503, DriverFailure::Unreachable),
    ] {
        vendor.always(Behavior::Status(status));
        assert_eq!(ask(&vendor, &cfg, "hello").await, Err(failure), "{status}");
    }
}

#[tokio::test]
async fn conduct_checks_mcp_actions_with_guard_check_and_skips_responses_and_results() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(conduct_answer(
        "BLOCKED \u{2014} no [rule:r]",
    )));
    let cfg = conduct_instance(conduct_config(&vendor, &json!({})));
    let call = |payload: McpPayload| McpCall {
        server: "srv".to_owned(),
        tool: "delete_file".to_owned(),
        payload,
    };
    let verdict = conduct(
        &vendor,
        &cfg,
        Direction::Request,
        &[],
        None,
        Some(call(McpPayload::Arguments(json!({ "path": "/tmp/x" })))),
        &RequestFacts::default(),
        Mode::PreMcpCall,
    )
    .await
    .unwrap();
    assert_eq!(word(&verdict), "block");
    let sent = body(&vendor.requests()[0]);
    assert_eq!(sent["params"]["name"], "guard_check");
    assert_eq!(
        sent["params"]["arguments"],
        json!({ "tool_name": "delete_file", "tool_input": { "path": "/tmp/x" } })
    );
    for (direction, mcp) in [
        (Direction::Response, None),
        (
            Direction::Request,
            Some(call(McpPayload::Result(json!({ "ok": true })))),
        ),
    ] {
        let verdict = conduct(
            &vendor,
            &cfg,
            direction,
            &["reply"],
            None,
            mcp,
            &RequestFacts::default(),
            Mode::PreMcpCall,
        )
        .await;
        assert!(matches!(verdict, Ok(Verdict::Allow)));
    }
    assert_eq!(
        vendor.requests().len(),
        1,
        "no call for a response or a result"
    );
}

#[tokio::test]
async fn conduct_session_header_is_stable_per_conversation_and_named_by_the_request() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(conduct_answer("ok")));
    let cfg = conduct_instance(conduct_config(&vendor, &json!({})));
    let facts = |user: &str| RequestFacts {
        end_user: Some(user.to_owned()),
        ..RequestFacts::default()
    };
    let session = |user: &str, first: &str, last: &str| {
        let vendor = &vendor;
        let cfg = &cfg;
        let facts = facts(user);
        let messages = vec![message(Role::User, first), message(Role::User, last)];
        let first = first.to_owned();
        let last = last.to_owned();
        async move {
            conduct(
                vendor,
                cfg,
                Direction::Request,
                &[first.as_str(), last.as_str()],
                Some(messages),
                None,
                &facts,
                Mode::PreCall,
            )
            .await
            .unwrap();
            vendor.requests().last().unwrap().headers["x-conduct-session-id"]
                .to_str()
                .unwrap()
                .to_owned()
        }
    };
    let a = session("alice", "start", "one").await;
    let same = session("alice", "start", "two").await;
    let other_user = session("bob", "start", "one").await;
    let other_chat = session("alice", "another start", "one").await;
    assert_eq!(a, same, "the same conversation keeps one session");
    assert_ne!(a, other_user);
    assert_ne!(a, other_chat);
    assert!(a.starts_with("litellm-") && a.len() == "litellm-".len() + 16);

    let mut named = RequestFacts::default();
    named
        .metadata
        .insert("trace_id".to_owned(), "trace-123".to_owned());
    conduct(
        &vendor,
        &cfg,
        Direction::Request,
        &["hello"],
        None,
        None,
        &named,
        Mode::PreCall,
    )
    .await
    .unwrap();
    assert_eq!(
        vendor.requests().last().unwrap().headers["x-conduct-session-id"],
        "trace-123"
    );
}

#[tokio::test]
async fn conduct_needs_its_agent_token_and_a_usable_config() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = ConductDriver::new();
    assert!(
        driver
            .validate(&instance(conduct_config(&vendor, &json!({})), None))
            .await
            .is_err()
    );
    let mut wrong = instance(conduct_config(&vendor, &json!({})), None);
    wrong
        .secrets
        .insert("api_key".to_owned(), SecretValue::new("x"));
    assert!(driver.validate(&wrong).await.is_err());
    let mut extra = conduct_instance(conduct_config(&vendor, &json!({})));
    extra
        .secrets
        .insert("api_key".to_owned(), SecretValue::new("x"));
    assert!(driver.validate(&extra).await.is_err());
    let mut empty = instance(conduct_config(&vendor, &json!({})), None);
    empty
        .secrets
        .insert("agent_token".to_owned(), SecretValue::new(""));
    assert!(driver.validate(&empty).await.is_err());
    for extra in [
        json!({ "workspace_id": "" }),
        json!({ "workspace_id": "bad\nvalue" }),
        json!({ "surprise": 1 }),
    ] {
        assert!(
            driver
                .validate(&conduct_instance(conduct_config(&vendor, &extra)))
                .await
                .is_err(),
            "{extra}"
        );
    }
}

#[tokio::test]
async fn a_vendor_failure_never_allows_on_the_moderation_drivers() {
    for (behavior, failure) in [
        (Behavior::Status(401), DriverFailure::Error),
        (Behavior::Status(429), DriverFailure::Error),
        (Behavior::Status(503), DriverFailure::Unreachable),
        (Behavior::Raw(b"not json".to_vec()), DriverFailure::Error),
    ] {
        let vendor = FakeGuardrailVendor::start().await.unwrap();
        vendor.always(behavior.clone());
        for (driver, cfg) in all(&vendor, &json!({})).into_iter().take(2) {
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
async fn a_redirect_never_carries_the_credential_of_a_driver_to_another_address() {
    let count = all(&FakeGuardrailVendor::start().await.unwrap(), &json!({})).len();
    for index in 0..count {
        let vendor = FakeGuardrailVendor::start().await.unwrap();
        let landing = FakeGuardrailVendor::start().await.unwrap();
        vendor.always(Behavior::Redirect(landing.base().unwrap().to_string()));
        let (driver, cfg) = all(&vendor, &json!({})).into_iter().nth(index).unwrap();
        let got = run_with(
            driver.as_ref(),
            &vendor,
            &cfg,
            Direction::Request,
            Mode::PreCall,
            &["hello"],
            None,
        )
        .await;
        assert!(got.is_err(), "{}", driver.name());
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
    vendor.always(Behavior::Json(results(&[json!(true)])));
    for (driver, cfg) in all(&vendor, &json!({})) {
        for texts in [vec![], vec![""]] {
            let verdict = run(driver.as_ref(), &vendor, &cfg, &texts).await;
            assert!(matches!(verdict, Ok(Verdict::Allow)), "{}", driver.name());
        }
    }
    assert!(vendor.requests().is_empty());
}

mod openai_moderations_license {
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
    async fn unlicensed_openai_moderations_preset_blocks_in_scope_requests_with_403() {
        bounded(async {
            let mut w = GuardrailWorld::new("gr_openai_moderations_license").await;
            let mut spec =
                InstanceSpec::new("platform-openai-moderations", "openai_moderations", None);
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
                    feature: FeatureId::EntGuardrailOpenaiModeration
                }
            );
            assert_eq!(
                (refused.status(), refused.code()),
                (403, "license_required")
            );

            w.kit.grant(&["ent_guardrail.openai_moderation"]).await;
            let resolved = resolve(&w, &w.a.ctx()).await.unwrap();
            assert_eq!(resolved.set.members().len(), 1);
            w.close().await;
        })
        .await;
    }
}
