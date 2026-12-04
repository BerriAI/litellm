use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ::xtask::gen_integrations::{DriverEntry, GUARDRAIL_MANIFEST, parse_manifest};
use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::cel_cost::{
    ALLOWED_FUNCTIONS, CelLimits, CelRejection, check_program,
};
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, ImageRef, McpCall, McpPayload, Message, RequestFacts, Role,
    TextPath, TextRef, ToolCall,
};
use litellm_domain::guardrails::verdict::{BlockPresentation, BlockStatus, Verdict};
use litellm_domain::ids::{GuardrailId, ModelGroupId, UserId};
use litellm_infra_guardrails_local::cel::{CelRuleDriver, EvalPool, PoolConfig, PoolError};
use litellm_ports::egress::{Egress, EgressError, EgressResponse};
use litellm_ports::guardrail::{
    GuardrailCx, GuardrailDriver, ModelCallError, ModelCallReply, ModelCallRequest, ModelCaller,
    ResolvedGuardrail, UnitMeter,
};
use litellm_ports::integration::ConfigError;
use litellm_test_suite::workspace_root;
use serde_json::{Value, json};
use ulid::Ulid;

use crate::support::capture_logs;

struct NoEgress;

impl Egress for NoEgress {
    fn send<'a>(
        &'a self,
        _req: http::Request<Bytes>,
    ) -> BoxFuture<'a, Result<EgressResponse, EgressError>> {
        Box::pin(async { Err(EgressError::Policy) })
    }
}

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

fn cfg(id: u64, config: Value) -> ResolvedGuardrail {
    ResolvedGuardrail {
        id: GuardrailId::new(Ulid::from_parts(id, 1)),
        driver: "cel_rule".to_owned(),
        config,
        secrets: BTreeMap::new(),
    }
}

fn input(texts: &[&str]) -> GuardrailInput {
    GuardrailInput {
        direction: Direction::Request,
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
        structured_messages: None,
        mcp: None,
        model: ModelGroupId::new(Ulid::from_parts(1, 1)),
        stream_holdback_chars: None,
    }
}

async fn check_as(
    driver: &CelRuleDriver,
    cfg: &ResolvedGuardrail,
    mode: Mode,
    (input, facts): (&GuardrailInput, &RequestFacts),
) -> Result<Verdict, DriverFailure> {
    let cx = GuardrailCx {
        cfg,
        mode,
        input,
        egress: &NoEgress,
        models: &NoModels,
        request: facts,
        now: jiff::Timestamp::UNIX_EPOCH,
        units: &UnitMeter::default(),
        vault: &litellm_ports::guardrail::PiiVault::default(),
    };
    driver.check(&cx).await
}

async fn check_on(
    driver: &CelRuleDriver,
    config: Value,
    input: &GuardrailInput,
) -> Result<Verdict, DriverFailure> {
    check_as(
        driver,
        &cfg(1, config),
        Mode::PreCall,
        (input, &RequestFacts::default()),
    )
    .await
}

async fn run(config: Value, input: &GuardrailInput) -> Result<Verdict, DriverFailure> {
    check_on(&CelRuleDriver::new(), config, input).await
}

async fn validate(config: Value) -> Result<(), ConfigError> {
    CelRuleDriver::new().validate(&cfg(1, config)).await
}

fn program(src: &str) -> Value {
    json!({ "program": src })
}

fn decide(condition: &str) -> Value {
    program(&format!(
        r#"{{"action": {condition} ? "block" : "allow", "reason": "matched"}}"#
    ))
}

fn assert_block(verdict: Result<Verdict, DriverFailure>, reason: &str) {
    match verdict {
        Ok(Verdict::Block(blocked)) => assert_eq!(blocked.reason, reason),
        other => panic!("expected a block, got {other:?}"),
    }
}

fn edits(verdict: Result<Verdict, DriverFailure>) -> Vec<(String, String, bool)> {
    match verdict {
        Ok(Verdict::Modify(edits)) => edits
            .texts
            .into_iter()
            .map(|edit| {
                (
                    edit.path.as_str().to_owned(),
                    edit.replacement,
                    edit.span.is_some(),
                )
            })
            .collect(),
        other => panic!("expected an edit, got {other:?}"),
    }
}

fn manifest_entry(id: &str) -> DriverEntry {
    let manifest = parse_manifest(
        &std::fs::read_to_string(workspace_root().join(GUARDRAIL_MANIFEST)).unwrap(),
    )
    .unwrap();
    manifest
        .driver
        .into_iter()
        .find(|entry| entry.id == id)
        .unwrap()
}

fn pool(threads: usize, soft_ms: u64, hard_ms: u64) -> Arc<EvalPool> {
    Arc::new(EvalPool::new(PoolConfig {
        threads,
        soft_deadline: Duration::from_millis(soft_ms),
        hard_deadline: Duration::from_millis(hard_ms),
    }))
}

async fn eventually(mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !done() {
        assert!(Instant::now() < deadline, "condition not reached in time");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn rule_list_first_match_and_map_form() {
    let rules = json!({"rules": [
        {"when": r#"input.texts.exists(t, t.contains("alpha"))"#, "action": "flag", "reason": "first"},
        {"when": r#"input.texts.exists(t, t.contains("beta"))"#, "action": "block", "reason": "second"},
    ]});
    let both = run(rules.clone(), &input(&["alpha beta"])).await;
    assert!(matches!(both, Ok(Verdict::Flag(_))), "{both:?}");
    assert_block(run(rules.clone(), &input(&["only beta"])).await, "second");
    assert!(matches!(
        run(rules.clone(), &input(&["neither"])).await,
        Ok(Verdict::Allow)
    ));

    let map_form = program(
        r#"input.texts.exists(t, t.contains("x")) ? {"action": "block", "reason": "map form"} : {"action": "allow"}"#,
    );
    assert_block(run(map_form.clone(), &input(&["an x"])).await, "map form");
    assert!(matches!(
        run(map_form, &input(&["none"])).await,
        Ok(Verdict::Allow)
    ));
}

#[tokio::test]
async fn block_and_flag_report_only_a_category() {
    let blocked = run(
        json!({"rules": [{"when": "true", "action": "block"}]}),
        &input(&["secret text"]),
    )
    .await;
    let Ok(Verdict::Block(blocked)) = blocked else {
        panic!("expected a block");
    };
    assert!(!blocked.reason.is_empty());
    assert!(blocked.detection.is_none());
    let labels: Vec<&str> = blocked.categories.iter().map(|c| c.as_str()).collect();
    assert_eq!(labels, ["cel_rule"]);
    assert_eq!(
        blocked.presentation,
        BlockPresentation::Error {
            status: BlockStatus::BadRequest
        }
    );
    let flagged = run(
        json!({"rules": [{"when": "true", "action": "flag", "reason": "secret text"}]}),
        &input(&["secret text"]),
    )
    .await;
    let Ok(Verdict::Flag(found)) = flagged else {
        panic!("expected a flag");
    };
    assert!(found.entities.is_empty() && found.score.is_none());
    assert_eq!(found.categories.len(), 1);
}

#[tokio::test]
async fn modify_only_writes_inspected_positions() {
    let upper = program(r#"{"action": "modify", "texts": input.texts.map(t, text.upper(t))}"#);
    let changed = edits(run(upper.clone(), &input(&["abc", "QRS", "xyz"])).await);
    assert_eq!(
        changed
            .iter()
            .map(|(path, text, _)| (path.as_str(), text.as_str()))
            .collect::<Vec<_>>(),
        [
            ("/messages/0/content", "ABC"),
            ("/messages/2/content", "XYZ")
        ]
    );

    let unchanged = run(upper, &input(&["ABC", "QRS"])).await;
    assert!(matches!(unchanged, Ok(Verdict::Allow)), "{unchanged:?}");

    let misaligned = program(r#"{"action": "modify", "texts": ["only one"]}"#);
    assert_eq!(
        run(misaligned, &input(&["a", "b"])).await.unwrap_err(),
        DriverFailure::Error
    );
}

#[tokio::test]
async fn modify_with_a_longer_list_is_an_error() {
    let result = run(
        program(r#"{"action": "modify", "texts": ["one", "two", "three"]}"#),
        &input(&["abc", "xyz"]),
    )
    .await;
    assert_eq!(result.unwrap_err(), DriverFailure::Error);
}

#[tokio::test]
async fn modify_of_a_prefix_leaves_the_unseen_tail_untouched() {
    let long = "a".repeat(300 * 1024);
    let source = input(&[&long]);
    let config = json!({
        "program": r#"{"action": "modify", "texts": input.texts.map(t, text.upper(t))}"#,
        "on_oversize": "evaluate_prefix",
    });
    let verdict = run(config, &source).await;
    let Ok(Verdict::Modify(edits)) = verdict else {
        panic!("expected an edit, got {verdict:?}");
    };
    assert_eq!(edits.texts.len(), 1);
    assert!(edits.texts[0].span.is_some());
    let applied = edits.apply(&source).unwrap();
    let text = &applied.texts[0].text;
    assert_eq!(text.len(), long.len());
    let seen = CelLimits::default().texts_total_bytes as usize;
    assert!(text[..seen].bytes().all(|b| b == b'A'));
    assert!(text[seen..].bytes().all(|b| b == b'a'));
}

#[tokio::test]
async fn no_http_function_exists() {
    for src in [
        r#"{"action": http.get("http://a.example") ? "block" : "allow"}"#,
        r#"{"action": http_get("http://a.example") ? "block" : "allow"}"#,
        r#"{"action": http.request("GET", "http://a.example") ? "block" : "allow"}"#,
        r#"{"action": url.fetch("http://a.example") ? "block" : "allow"}"#,
        r#"{"action": input.texts[0].fetch("x") ? "block" : "allow"}"#,
    ] {
        match validate(program(src)).await {
            Err(ConfigError::Rejected { path, .. }) => assert_eq!(path, "program", "{src}"),
            other => panic!("{src} was not rejected: {other:?}"),
        }
    }
}

#[tokio::test]
async fn every_allowed_function_is_implemented() {
    let fence = "\u{60}\u{60}\u{60}";
    let samples: [(&str, String); 19] = [
        ("re.match", r#"re.match("^a+$", "aaa")"#.into()),
        ("re.find_all", r#"size(re.find_all("[0-9]+", "a1b22")) == 2"#.into()),
        ("re.replace", r##"re.replace("[0-9]", "a1b2", "#") == "a#b#""##.into()),
        ("json.parse", r#"json.parse("{\"k\": [1, 2]}").k[1] == 2"#.into()),
        ("json.stringify", r#"json.stringify({"a": 1}) == "{\"a\":1}""#.into()),
        (
            "json.schema_valid",
            r#"json.schema_valid("{\"type\":\"object\",\"required\":[\"k\"]}", json.parse("{\"k\":1}"))"#.into(),
        ),
        (
            "url.extract",
            r#"size(url.extract("see https://a.example/x and http://b.example")) == 2"#.into(),
        ),
        ("url.is_valid", r#"url.is_valid("https://a.example/x")"#.into()),
        ("url.domain", r#"url.domain("https://a.example:8080/x") == "a.example""#.into()),
        (
            "code.detect",
            format!(r#"size(code.detect("{fence}python\nprint(1)\n{fence}")) == 1"#),
        ),
        (
            "code.languages",
            format!(r#"size(code.languages("{fence}python\nprint(1)\n{fence}")) >= 1"#),
        ),
        (
            "code.contains_language",
            format!(r#"code.contains_language("{fence}python\nx\n{fence}", ["python"])"#),
        ),
        ("text.contains_any", r#"text.contains_any("hello world", ["zzz", "world"])"#.into()),
        ("text.contains_all", r#"text.contains_all("hello world", ["hello", "world"])"#.into()),
        ("text.word_count", r#"text.word_count("a b  c") == 3"#.into()),
        ("text.char_count", r#"text.char_count("héllo") == 5"#.into()),
        ("text.lower", r#"text.lower("ABC") == "abc""#.into()),
        ("text.upper", r#"text.upper("abc") == "ABC""#.into()),
        ("text.trim", r#"text.trim("  x ") == "x""#.into()),
    ];
    let mut covered: Vec<&str> = samples.iter().map(|(name, _)| *name).collect();
    covered.sort_unstable();
    let mut allowed = ALLOWED_FUNCTIONS.to_vec();
    allowed.sort_unstable();
    assert_eq!(covered, allowed);
    for (name, expression) in &samples {
        let src = format!(
            r#"{{"action": ({expression}) ? "allow" : "block", "reason": "{name} misbehaved"}}"#
        );
        let verdict = run(program(&src), &input(&["x"])).await;
        assert!(matches!(verdict, Ok(Verdict::Allow)), "{name}: {verdict:?}");
    }
}

#[tokio::test]
async fn function_semantics_at_their_edges() {
    let cases: [(&str, &str); 11] = [
        (
            "replacement is literal",
            r#"re.replace("a", "banana", "$0") == "b$0n$0n$0""#,
        ),
        (
            "find_all is capped",
            r#"size(re.find_all("a", input.texts[0])) == 1000"#,
        ),
        ("bad json is null", r#"json.parse("not json") == null"#),
        (
            "schema type mismatch",
            r#"!json.schema_valid("{\"type\":\"string\"}", json.parse("1"))"#,
        ),
        (
            "schema nested property",
            r#"!json.schema_valid("{\"properties\":{\"a\":{\"type\":\"integer\"}}}", json.parse("{\"a\":\"x\"}"))"#,
        ),
        (
            "schema items",
            r#"!json.schema_valid("{\"items\":{\"type\":\"integer\"}}", json.parse("[1,\"x\"]"))"#,
        ),
        (
            "schema enum",
            r#"json.schema_valid("{\"enum\":[1,2]}", json.parse("2")) && !json.schema_valid("{\"enum\":[1,2]}", json.parse("3"))"#,
        ),
        (
            "schema required missing",
            r#"!json.schema_valid("{\"required\":[\"k\"]}", json.parse("{}"))"#,
        ),
        (
            "url without host",
            r#"!url.is_valid("mailto:a@b.example") && !url.is_valid("not a url")"#,
        ),
        (
            "domain of garbage is empty",
            r#"url.domain("not a url") == """#,
        ),
        ("matches method", r#"input.texts[0].matches("^a+$")"#),
    ];
    let many_a = "a".repeat(5000);
    for (name, condition) in cases {
        let verdict = run(decide(condition), &input(&[&many_a])).await;
        assert!(
            matches!(&verdict, Ok(Verdict::Block(_))),
            "{name}: {verdict:?}"
        );
    }
}

#[tokio::test]
async fn unsupported_schema_keywords_are_refused_when_the_rule_is_saved() {
    for schema in [
        r#"{\"pattern\":\"x\"}"#,
        r#"{\"properties\":{\"a\":{\"minLength\":1}}}"#,
        r#"{\"items\":{\"format\":\"date\"}}"#,
    ] {
        let rule = decide(&format!(
            r#"json.schema_valid("{schema}", json.parse("\"y\""))"#
        ));
        assert!(
            matches!(validate(rule).await, Err(ConfigError::Rejected { .. })),
            "{schema}"
        );
    }
    let supported = decide(
        r#"json.schema_valid("{\"title\":\"t\",\"properties\":{\"a\":{\"type\":\"string\",\"enum\":[\"x\"]}},\"required\":[\"a\"]}", json.parse("{\"a\":\"x\"}"))"#,
    );
    assert_eq!(validate(supported).await, Ok(()));
}

#[tokio::test]
async fn json_parse_is_bounded_in_size_and_depth() {
    let nested = |depth: usize| format!("{}{}", "[".repeat(depth), "]".repeat(depth));
    let parse = decide("json.parse(input.texts[0]) != null");
    let at_limit = nested(CelLimits::default().json_parse_depth as usize);
    assert_block(run(parse.clone(), &input(&[&at_limit])).await, "matched");
    let over = nested(CelLimits::default().json_parse_depth as usize + 1);
    assert_eq!(
        run(parse.clone(), &input(&[&over])).await.unwrap_err(),
        DriverFailure::Error
    );
    let huge = format!(
        "\"{}\"",
        "a".repeat(CelLimits::default().json_arg_bytes as usize)
    );
    assert_eq!(
        run(parse, &input(&[&huge])).await.unwrap_err(),
        DriverFailure::Error
    );
}

#[tokio::test]
async fn variables_expose_the_input_and_the_direction() {
    let mut source = input(&["hi"]);
    source.direction = Direction::Response;
    source.tool_calls = vec![ToolCall {
        id: None,
        name: "write".to_owned(),
        arguments: json!({"path": "/etc", "count": 3, "ratio": 1.5, "nested": {"ok": true}, "list": [1, 2]}),
        kind: None,
        server: None,
        path: TextPath::new("/tool_calls/0"),
    }];
    source.structured_messages = Some(vec![Message {
        role: Role::User,
        text: "hello".to_owned(),
    }]);
    source.images = vec![ImageRef {
        path: TextPath::new("/images/0"),
        media_type: Some("image/png".to_owned()),
        size_bytes: Some(7),
        content: None,
    }];
    source.mcp = Some(McpCall {
        server: "srv".to_owned(),
        tool: "lookup".to_owned(),
        payload: McpPayload::Arguments(json!({"q": "x"})),
    });
    let verdict = run(
        decide(
            r#"input.tool_calls[0].name == "write" && input.tool_calls[0].arguments.path == "/etc"
            && input.tool_calls[0].arguments.count == 3 && input.tool_calls[0].arguments.ratio == 1.5
            && input.tool_calls[0].arguments.nested.ok && input.tool_calls[0].arguments.list[1] == 2
            && input.structured_messages[0].role == "user" && input.structured_messages[0].content == "hello"
            && input.images[0].media_type == "image/png" && input.images[0].size_bytes == 7
            && input.mcp.server == "srv" && input.mcp.tool == "lookup" && input.mcp.arguments.q == "x"
            && direction == "response" && input.texts[0] == "hi""#,
        ),
        &source,
    )
    .await;
    assert_block(verdict, "matched");
}

#[tokio::test]
async fn request_variable_exposes_only_allowlisted_metadata_keys() {
    let source = input(&["x"]);
    let user = UserId::new(Ulid::from_parts(7, 7));
    let facts = RequestFacts {
        user: Some(user),
        end_user: Some("end-1".to_owned()),
        email: Some("a@b.example".to_owned()),
        metadata: BTreeMap::from([
            ("tier".to_owned(), "gold".to_owned()),
            ("internal".to_owned(), "s3".to_owned()),
        ]),
        ..RequestFacts::default()
    };
    let driver = CelRuleDriver::new();
    let allowed = cfg(
        2,
        json!({
            "request_metadata_keys": ["tier"],
            "program": format!(
                r#"{{"action": request.metadata.tier == "gold" && !("internal" in request.metadata)
                    && request.user_id == "{user}" && request.end_user_id == "end-1" ? "block" : "allow",
                    "reason": "ok"}}"#
            ),
        }),
    );
    let verdict = check_as(&driver, &allowed, Mode::PreCall, (&source, &facts)).await;
    assert_block(verdict, "ok");

    let none = cfg(
        3,
        decide("has(request.metadata.tier) || has(request.metadata.internal)"),
    );
    let verdict = check_as(&driver, &none, Mode::PreCall, (&source, &facts)).await;
    assert!(matches!(verdict, Ok(Verdict::Allow)), "{verdict:?}");

    for field in ["email", "key", "org", "org_id", "headers", "key_id"] {
        let leaked = validate(decide(&format!(r#"request.{field} == "x""#))).await;
        assert!(
            matches!(leaked, Err(ConfigError::Rejected { .. })),
            "request.{field}: {leaked:?}"
        );
    }
}

#[tokio::test]
async fn oversize_input_follows_on_oversize_policy() {
    let long = "a".repeat(300 * 1024);
    let cut = format!(
        r#"{{"action": size(input.texts[0]) == {} ? "block" : "allow", "reason": "prefix"}}"#,
        CelLimits::default().texts_total_bytes
    );
    let with = |policy: Option<&str>| {
        let mut config = json!({ "program": cut });
        if let Some(policy) = policy {
            config["on_oversize"] = json!(policy);
        }
        config
    };
    let source = input(&[&long]);
    assert_eq!(
        run(with(None), &source).await.unwrap_err(),
        DriverFailure::ForcedClosed
    );
    assert_eq!(
        run(with(Some("fail_closed")), &source).await.unwrap_err(),
        DriverFailure::ForcedClosed
    );
    assert!(matches!(
        run(with(Some("skip")), &source).await,
        Ok(Verdict::Allow)
    ));
    assert_block(run(with(Some("evaluate_prefix")), &source).await, "prefix");

    let many: Vec<&str> = vec!["x"; CelLimits::default().list_len as usize + 1];
    let count = decide(&format!(
        "size(input.texts) == {}",
        CelLimits::default().list_len
    ));
    let mut prefix = count.clone();
    prefix["on_oversize"] = json!("evaluate_prefix");
    assert_eq!(
        run(count, &input(&many)).await.unwrap_err(),
        DriverFailure::ForcedClosed
    );
    assert_block(run(prefix, &input(&many)).await, "matched");

    let mut calls = input(&["x"]);
    calls.tool_calls = vec![ToolCall {
        id: None,
        name: "t".to_owned(),
        arguments: json!({"blob": "b".repeat(CelLimits::default().json_arg_bytes as usize)}),
        kind: None,
        server: None,
        path: TextPath::new("/tool_calls/0"),
    }];
    for policy in ["fail_closed", "evaluate_prefix"] {
        let mut config = decide("true");
        config["on_oversize"] = json!(policy);
        assert_eq!(
            run(config, &calls).await.unwrap_err(),
            DriverFailure::ForcedClosed,
            "{policy}"
        );
    }
    let mut skip = decide("true");
    skip["on_oversize"] = json!("skip");
    assert!(matches!(run(skip, &calls).await, Ok(Verdict::Allow)));
}

#[tokio::test]
async fn within_limits_input_is_never_truncated() {
    let at_limit = "a".repeat(CelLimits::default().texts_total_bytes as usize);
    let config = decide(&format!(
        "size(input.texts[0]) == {}",
        CelLimits::default().texts_total_bytes
    ));
    assert_block(run(config, &input(&[&at_limit])).await, "matched");
}

#[tokio::test]
async fn soft_deadline_counts_and_hard_deadline_discards_result() {
    let slow_soft = pool(1, 20, 5_000);
    let value = slow_soft
        .run(|| {
            std::thread::sleep(Duration::from_millis(80));
            7
        })
        .await;
    assert_eq!(value, Ok(7));
    let stats = slow_soft.stats();
    assert_eq!(
        (stats.soft_deadline_exceeded, stats.hard_deadline_exceeded),
        (1, 0)
    );

    let quick = slow_soft.run(|| 1).await;
    assert_eq!(quick, Ok(1));
    assert_eq!(slow_soft.stats().soft_deadline_exceeded, 1);

    let hard = pool(1, 10, 60);
    let started = Instant::now();
    let late = hard
        .run(|| {
            std::thread::sleep(Duration::from_millis(600));
            1
        })
        .await;
    assert_eq!(late, Err(PoolError::HardDeadline));
    assert!(started.elapsed() < Duration::from_millis(500));
    let stats = hard.stats();
    assert_eq!(
        (stats.hard_deadline_exceeded, stats.soft_deadline_exceeded),
        (1, 1)
    );

    let busy = pool(1, 10, 150);
    let driver = CelRuleDriver::with_pool(Arc::clone(&busy));
    let blocker = {
        let busy = Arc::clone(&busy);
        tokio::spawn(async move {
            busy.run_within(Duration::from_secs(5), || {
                std::thread::sleep(Duration::from_millis(600))
            })
            .await
        })
    };
    tokio::time::sleep(Duration::from_millis(80)).await;
    let verdict = check_on(&driver, decide("true"), &input(&["x"])).await;
    assert_eq!(verdict.unwrap_err(), DriverFailure::Error);
    let stats = busy.stats();
    assert_eq!((stats.hard_deadline_exceeded, stats.runaway_total), (1, 0));
    assert_eq!(blocker.await.unwrap(), Ok(()));
    let after = check_on(&driver, decide("true"), &input(&["x"])).await;
    assert!(matches!(after, Ok(Verdict::Block(_))), "{after:?}");
}

#[tokio::test]
async fn runaway_threads_are_replaced_and_pool_cap_triggers_unreachable_policy() {
    let wide = pool(2, 10, 50);
    let started = wide
        .run(|| std::thread::sleep(Duration::from_millis(500)))
        .await;
    assert_eq!(started, Err(PoolError::HardDeadline));
    let stats = wide.stats();
    assert_eq!(
        (
            stats.runaway_total,
            stats.runaway_threads,
            stats.live_threads
        ),
        (1, 1, 3)
    );
    assert_eq!(wide.run(|| 5).await, Ok(5));
    eventually(|| wide.stats().runaway_threads == 0).await;
    assert_eq!(wide.stats().live_threads, 2);

    let narrow = pool(1, 10, 50);
    let driver = CelRuleDriver::with_pool(Arc::clone(&narrow));
    assert_eq!(
        narrow
            .run(|| std::thread::sleep(Duration::from_millis(600)))
            .await,
        Err(PoolError::HardDeadline)
    );
    for id in [10, 11] {
        let refused = check_as(
            &driver,
            &cfg(id, decide("true")),
            Mode::PreCall,
            (&input(&["x"]), &RequestFacts::default()),
        )
        .await;
        assert_eq!(
            refused.unwrap_err(),
            DriverFailure::Unreachable,
            "instance {id}"
        );
    }
    assert_eq!(narrow.stats().saturated, 2);
    let mut served = false;
    let deadline = Instant::now() + Duration::from_secs(10);
    while !served && Instant::now() < deadline {
        served = matches!(
            check_on(&driver, decide("true"), &input(&["x"])).await,
            Ok(Verdict::Block(_))
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(served, "the pool must recover once the runaway thread ends");
}

#[tokio::test]
async fn a_caller_that_gives_up_does_not_leak_a_running_thread() {
    let shared = pool(1, 10, 5_000);
    let first = {
        let shared = Arc::clone(&shared);
        tokio::spawn(async move {
            shared
                .run(|| std::thread::sleep(Duration::from_millis(300)))
                .await
        })
    };
    tokio::time::sleep(Duration::from_millis(80)).await;
    first.abort();
    eventually(|| shared.stats().runaway_threads == 1).await;
    eventually(|| shared.stats().runaway_threads == 0).await;
    assert_eq!(shared.run(|| 3).await, Ok(3));
}

#[test]
fn default_pool_matches_the_design() {
    let cfg = PoolConfig::default();
    assert_eq!(cfg.soft_deadline, Duration::from_millis(50));
    assert_eq!(cfg.hard_deadline, Duration::from_secs(1));
    assert!((1..=4).contains(&cfg.threads));
}

#[tokio::test]
async fn regex_is_linear_time_on_pathological_input() {
    let pathological = format!("{}b", "a".repeat(200_000));
    let driver = CelRuleDriver::new();
    for condition in [
        r#"re.match("(a+)+$", input.texts[0])"#,
        r#"input.texts[0].matches("(a+)+$")"#,
    ] {
        let verdict = check_on(&driver, decide(condition), &input(&[&pathological])).await;
        assert!(
            matches!(verdict, Ok(Verdict::Allow)),
            "{condition}: {verdict:?}"
        );
    }
    let verdict = check_on(
        &driver,
        decide(r#"re.match("(a+)+$", input.texts[0])"#),
        &input(&[&"a".repeat(200_000)]),
    )
    .await;
    assert_block(verdict, "matched");
    assert_eq!(driver.pool_stats().hard_deadline_exceeded, 0);
}

#[tokio::test]
async fn result_over_one_mib_is_rejected() {
    let blob = "x".repeat(200 * 1024);
    let copies = |n: usize| {
        let sum = vec!["input.texts[0]"; n].join(" + ");
        program(&format!(r#"{{"action": "modify", "texts": [{sum}]}}"#))
    };
    let source = input(&[&blob]);
    let within = edits(run(copies(4), &source).await);
    assert_eq!(within[0].1.len(), 4 * blob.len());
    let over = run(copies(6), &source).await;
    assert_eq!(over.unwrap_err(), DriverFailure::Error);
}

#[tokio::test]
async fn save_time_cost_rejection_is_422_with_numbers() {
    let heavy = r#"{"action": input.texts.all(a, input.texts.all(b, re.match("x+", a + b))) ? "block" : "allow"}"#;
    let Err(CelRejection::CostExceeded { cost, max }) = check_program(heavy, &CelLimits::default())
    else {
        panic!("the fixture program must exceed the default cost");
    };
    match validate(program(heavy)).await {
        Err(ConfigError::Rejected { path, reason }) => {
            assert_eq!(path, "program");
            assert!(reason.contains(&cost.to_string()), "{reason}");
            assert!(reason.contains(&max.to_string()), "{reason}");
        }
        other => panic!("expected a rejection, got {other:?}"),
    }

    let cheap = r#"input.texts.exists(t, t.contains("x"))"#;
    let cost = check_program(cheap, &CelLimits::default()).unwrap().cost;
    let with_limit = |max: u64| json!({"program": format!(r#"{{"action": {cheap} ? "block" : "allow"}}"#), "max_cost": max});
    assert!(validate(with_limit(cost + 1_000)).await.is_ok());
    match validate(with_limit(1)).await {
        Err(ConfigError::Rejected { reason, .. }) => {
            assert!(reason.contains("maximum 1"), "{reason}")
        }
        other => panic!("expected a rejection, got {other:?}"),
    }
    let ceiling = CelLimits::default().max_cost + 1;
    assert!(matches!(
        validate(with_limit(ceiling)).await,
        Err(ConfigError::InvalidField { path }) if path == "max_cost"
    ));

    let one_rule = |n: usize| {
        let rule = json!({"when": cheap, "action": "flag"});
        json!({"rules": vec![rule; n], "max_cost": cost})
    };
    assert!(validate(one_rule(1)).await.is_ok());
    assert!(matches!(
        validate(one_rule(2)).await,
        Err(ConfigError::Rejected { path, .. }) if path == "rules"
    ));
}

#[tokio::test]
async fn invalid_configuration_is_refused_at_save_time() {
    let ok = r#"{"action": "allow"}"#;
    let cases: [(&str, Value, &str); 10] = [
        ("neither", json!({}), "program"),
        (
            "both",
            json!({"program": ok, "rules": [{"when": "true", "action": "flag"}]}),
            "program",
        ),
        ("blank program", json!({"program": "  "}), "program"),
        ("empty rules", json!({"rules": []}), "rules"),
        (
            "modify rule",
            json!({"rules": [{"when": "true", "action": "modify"}]}),
            "rules[0].action",
        ),
        (
            "unknown key",
            json!({"program": ok, "language": "python"}),
            "language",
        ),
        (
            "bad policy",
            json!({"program": ok, "on_oversize": "truncate"}),
            "on_oversize",
        ),
        (
            "zero cost",
            json!({"program": ok, "max_cost": 0}),
            "max_cost",
        ),
        (
            "empty metadata key",
            json!({"program": ok, "request_metadata_keys": [""]}),
            "request_metadata_keys",
        ),
        (
            "rule typo",
            json!({"rules": [{"when": "true", "action": "flag", "why": "x"}]}),
            "rules[0].why",
        ),
    ];
    for (name, config, path) in cases {
        match validate(config).await {
            Err(ConfigError::InvalidField { path: got }) => assert_eq!(got, path, "{name}"),
            other => panic!("{name}: {other:?}"),
        }
    }
    match validate(json!({"rules": [{"when": "1 +", "action": "flag"}]})).await {
        Err(ConfigError::Rejected { path, .. }) => assert_eq!(path, "rules[0].when"),
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn unknown_or_malformed_result_is_a_failure_not_allow() {
    for src in [
        r#"{"action": "permit"}"#,
        r#""allow""#,
        r#"{"action": "allow", "extra": 1}"#,
        r#"{"action": "modify"}"#,
        r#"{"action": "block", "texts": ["a"]}"#,
        r#"{"reason": "no action"}"#,
        r#"{"action": 1}"#,
        r#"{"action": "modify", "texts": [1]}"#,
    ] {
        let verdict = run(program(src), &input(&["x"])).await;
        assert_eq!(verdict.unwrap_err(), DriverFailure::Error, "{src}");
    }
    assert!(matches!(
        run(program(r#"{"action": "allow"}"#), &input(&["x"])).await,
        Ok(Verdict::Allow)
    ));
    let not_bool = run(
        json!({"rules": [{"when": "1", "action": "block"}]}),
        &input(&["x"]),
    )
    .await;
    assert_eq!(not_bool.unwrap_err(), DriverFailure::Error);
}

#[tokio::test]
async fn evaluation_failures_are_errors_that_do_not_leak_input() {
    let (logs, _guard) = capture_logs();
    let secret = "sk-very-secret-input-text";
    let mut source = input(&[secret]);
    source.mcp = Some(McpCall {
        server: "s".to_owned(),
        tool: "t".to_owned(),
        payload: McpPayload::Arguments(json!(secret)),
    });
    let driver = CelRuleDriver::new();
    for condition in [
        "input.texts[0] + 1 == 2",
        r#"input.mcp.arguments.all(x, true)"#,
        "1 / 0 == 1",
        "int(input.texts[0]) == 1",
    ] {
        assert!(
            validate(decide(condition)).await.is_ok(),
            "{condition} must reach the interpreter"
        );
        let verdict = check_on(&driver, decide(condition), &source).await;
        assert_eq!(verdict.unwrap_err(), DriverFailure::Error, "{condition}");
    }
    assert_eq!(driver.pool_stats().panicked, 0);
    assert!(!logs.text().contains(secret), "the log carries the input");
}

#[tokio::test]
async fn an_edited_instance_never_runs_its_previous_program() {
    let driver = CelRuleDriver::new();
    let source = input(&["x"]);
    let before = cfg(5, decide("true"));
    let after = cfg(5, decide("false"));
    let facts = RequestFacts::default();
    assert_block(
        check_as(&driver, &before, Mode::PreCall, (&source, &facts)).await,
        "matched",
    );
    let verdict = check_as(&driver, &after, Mode::PreCall, (&source, &facts)).await;
    assert!(matches!(verdict, Ok(Verdict::Allow)), "{verdict:?}");
}

#[tokio::test]
async fn custom_code_names_are_not_imported() {
    let manifest = parse_manifest(
        &std::fs::read_to_string(workspace_root().join(GUARDRAIL_MANIFEST)).unwrap(),
    )
    .unwrap();
    for entry in &manifest.driver {
        for name in std::iter::once(&entry.id)
            .chain(&entry.aliases)
            .chain(&entry.legacy_names)
        {
            assert!(!name.contains("custom_code"), "{name} is registered");
        }
    }
    for config in [
        json!({"custom_code": "def apply_guardrail(inputs, request_data, input_type):\n    return allow()"}),
        json!({"program": r#"{"action": "allow"}"#, "code": "allow()"}),
    ] {
        assert!(matches!(
            validate(config).await,
            Err(ConfigError::InvalidField { .. })
        ));
    }
}

#[test]
fn modes_and_inspects_match_the_manifest() {
    let entry = manifest_entry("cel_rule");
    let driver = CelRuleDriver::new();
    for mode in Mode::ALL {
        assert_eq!(
            driver.supported_modes().contains(mode),
            entry.supported_modes.iter().any(|name| name == mode.name()),
            "{mode:?}"
        );
    }
    let caps = driver.capabilities();
    for (name, declared) in [
        ("block", caps.block),
        ("mask", caps.mask),
        ("modify", caps.modify),
        ("route", caps.route),
        ("flag", caps.flag),
    ] {
        assert_eq!(
            declared,
            entry.capabilities.iter().any(|c| c == name),
            "{name}"
        );
    }
    assert_eq!(driver.name(), entry.id);
    assert!(entry.secrets.is_empty() && entry.cost_units.is_empty());
}

#[tokio::test]
async fn request_variable_carries_the_tags_and_the_model_name_the_client_asked_for() {
    let source = input(&["x"]);
    let facts = RequestFacts {
        tags: vec!["prod".to_owned(), "eu".to_owned()],
        model: Some("gpt-4o-mini".to_owned()),
        ..RequestFacts::default()
    };
    let driver = CelRuleDriver::new();
    let named = cfg(
        8,
        decide(r#"request.model == "gpt-4o-mini" && request.tags == ["prod", "eu"]"#),
    );
    let verdict = check_as(&driver, &named, Mode::PreCall, (&source, &facts)).await;
    assert_block(verdict, "matched");

    let bare = check_as(
        &driver,
        &named,
        Mode::PreCall,
        (&source, &RequestFacts::default()),
    )
    .await;
    assert!(
        matches!(bare, Ok(Verdict::Allow)),
        "without a producer the tags are empty and the model is the group id: {bare:?}"
    );
}

#[tokio::test]
async fn max_cost_can_only_lower_the_default() {
    let lowered = |max: u64| {
        let mut config = decide("true");
        config["max_cost"] = json!(max);
        config
    };
    assert_eq!(validate(lowered(100)).await, Ok(()));
    assert!(validate(lowered(0)).await.is_err());
    assert_eq!(
        validate(lowered(u64::MAX)).await,
        Err(ConfigError::InvalidField {
            path: "max_cost".to_owned()
        })
    );
}
