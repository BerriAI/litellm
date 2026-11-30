use std::collections::BTreeMap;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, RequestFacts, ScanScope, TextPath, TextRef, ToolCall, ToolDef,
};
use litellm_domain::guardrails::verdict::{BlockPresentation, BlockStatus, Verdict};
use litellm_domain::ids::{GuardrailId, ModelGroupId};
use litellm_infra_guardrails_local::block_code::BlockCodeExecutionDriver;
use litellm_infra_guardrails_local::hide_secrets::HideSecretsDriver;
use litellm_infra_guardrails_local::mcp_security::McpSecurityDriver;
use litellm_infra_guardrails_local::tool_permission::ToolPermissionDriver;
use litellm_ports::egress::{Egress, EgressError, EgressResponse};
use litellm_ports::guardrail::{
    GuardrailCx, GuardrailDriver, ModelCallError, ModelCallReply, ModelCallRequest, ModelCaller,
    ResolvedGuardrail, UnitMeter,
};
use litellm_ports::integration::ConfigError;
use serde_json::{Value, json};
use ulid::Ulid;

use crate::support::capture_logs;

const SCRIPT: &str = "py\u{74}hon";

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

fn cfg(config: Value) -> ResolvedGuardrail {
    ResolvedGuardrail {
        id: GuardrailId::new(Ulid::from_parts(1, 1)),
        driver: "local".to_owned(),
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

async fn run(driver: &dyn GuardrailDriver, config: Value, mode: Mode, texts: &[&str]) -> Verdict {
    let cfg = cfg(config);
    let input = input(texts);
    let cx = GuardrailCx {
        cfg: &cfg,
        mode,
        input: &input,
        egress: &NoEgress,
        models: &NoModels,
        request: &RequestFacts::default(),
        now: jiff::Timestamp::UNIX_EPOCH,
        units: &UnitMeter::default(),
        vault: &litellm_ports::guardrail::PiiVault::default(),
    };
    driver.check(&cx).await.unwrap()
}

fn edits(verdict: Verdict) -> Vec<(String, String)> {
    match verdict {
        Verdict::Modify(edits) => edits
            .texts
            .into_iter()
            .map(|edit| (edit.path.as_str().to_owned(), edit.replacement))
            .collect(),
        other => panic!("expected an edit, got {other:?}"),
    }
}

fn aws() -> String {
    format!("{}{}", "AKIA", "ABCDEFGH12345678")
}

fn github() -> String {
    format!("{}{}{}", "gh", "p_", "a1B2c3".repeat(6))
}

fn jwt() -> String {
    format!(
        "{}{}{}",
        "eyJhbGciOiJIUzI1NiJ9", ".eyJzdWIiOiIxMjM0NTY3ODkwIn0", ".abcdefghij1234"
    )
}

fn stripe() -> String {
    format!("{}{}{}", "sk", "_live_", "a1B2c3".repeat(4))
}

fn pem() -> String {
    let body = "MIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzj4p4WGeKLs1Pt8Qu";
    format!("-----BEGIN RSA PRIVATE KEY-----\n{body}\n{body}\n-----END RSA PRIVATE KEY-----")
}

#[tokio::test]
async fn hide_secrets_masks_every_category_and_reports_count() {
    let (logs, _guard) = capture_logs();
    let secrets = [aws(), github(), jwt(), stripe(), pem()];
    let text = format!("keys: {}", secrets.join(" and "));
    let verdict = run(
        &HideSecretsDriver::new(),
        json!({}),
        Mode::PreCall,
        &[&text, "no secret here"],
    )
    .await;
    let done = edits(verdict);
    assert_eq!(done.len(), 1, "only the text with secrets is edited");
    assert_eq!(done[0].0, "/messages/0/content");
    for secret in &secrets {
        assert!(!done[0].1.contains(secret), "{secret} left in the text");
    }
    assert_eq!(done[0].1.matches("[REDACTED]").count(), secrets.len());
    assert!(done[0].1.starts_with("keys: "));
    let log = logs.text();
    assert!(log.contains("masked=5"), "{log}");
    for secret in &secrets {
        assert!(!log.contains(secret), "the log carries a secret");
    }
}

#[tokio::test]
async fn hide_secrets_catches_split_encoded_and_homoglyph_variants() {
    use base64::Engine as _;
    let tail = "ABCDEFGH12345678";
    let encoded =
        base64::engine::general_purpose::STANDARD.encode(format!("the key is {} ok", aws()));
    let variants = [
        format!("AK\u{200B}IA{tail}"),
        format!("A\u{200D}K\u{2060}I\u{FEFF}A{tail}"),
        format!("\u{FF21}\u{FF2B}\u{FF29}\u{FF21}{tail}"),
        format!("g\u{200D}h\u{200C}p_{}", "a1B2c3".repeat(6)),
        format!("payload: {encoded}"),
    ];
    for variant in &variants {
        let verdict = run(
            &HideSecretsDriver::new(),
            json!({}),
            Mode::PreCall,
            &[variant],
        )
        .await;
        let done = edits(verdict);
        assert!(
            done[0].1.contains("[REDACTED]"),
            "{variant:?} -> {:?}",
            done[0].1
        );
        assert!(!done[0].1.contains(&encoded) && !done[0].1.contains(tail));
    }
}

#[tokio::test]
async fn hide_secrets_lets_clean_text_through_and_never_blocks() {
    let clean = run(
        &HideSecretsDriver::new(),
        json!({}),
        Mode::PreCall,
        &["hello", "key = value"],
    )
    .await;
    assert!(matches!(clean, Verdict::Allow), "{clean:?}");
    let dirty = run(
        &HideSecretsDriver::new(),
        json!({}),
        Mode::PreCall,
        &[&aws()],
    )
    .await;
    assert!(matches!(dirty, Verdict::Modify(_)), "{dirty:?}");
}

#[tokio::test]
async fn hide_secrets_runs_before_the_call_only_and_refuses_unknown_keys() {
    let driver = HideSecretsDriver::new();
    assert!(driver.supported_modes().contains(Mode::PreCall));
    assert!(!driver.supported_modes().contains(Mode::PostCall));
    assert_eq!(driver.validate(&cfg(json!({}))).await, Ok(()));
    assert!(
        driver
            .validate(&cfg(json!({ "surprise": 1 })))
            .await
            .is_err()
    );
}

fn fenced(tag: &str, body: &str) -> String {
    format!("```{tag}\n{body}\n```")
}

#[tokio::test]
async fn block_code_respects_language_list_and_threshold() {
    let driver = BlockCodeExecutionDriver::new();
    let script = format!(
        "run this:\n{}",
        fenced(SCRIPT, "import os\nprint(os.getcwd())")
    );
    let bash = fenced("bash", "echo hello\nsudo rm -rf /tmp/x");
    let listed = json!({ "blocked_languages": [SCRIPT] });

    let blocked = run(&driver, listed.clone(), Mode::PreCall, &[&script]).await;
    let Verdict::Block(block) = blocked else {
        panic!("the listed language is blocked");
    };
    assert_eq!(
        block.presentation,
        BlockPresentation::Error {
            status: BlockStatus::BadRequest
        }
    );
    assert_eq!(
        block
            .categories
            .iter()
            .map(|c| c.as_str())
            .collect::<Vec<_>>(),
        vec!["code_execution"]
    );

    let allowed = run(&driver, listed, Mode::PreCall, &[&bash]).await;
    assert!(
        matches!(allowed, Verdict::Allow),
        "a bash block is not in the list: {allowed:?}"
    );

    let any = run(&driver, json!({}), Mode::PreCall, &[&bash]).await;
    assert!(
        matches!(any, Verdict::Block(_)),
        "no list means every language: {any:?}"
    );

    let prose = run(
        &driver,
        json!({}),
        Mode::PreCall,
        &["no fences, only prose"],
    )
    .await;
    assert!(matches!(prose, Verdict::Allow));

    let untagged = fenced("", "hello world");
    let strict = json!({ "blocked_languages": [SCRIPT], "confidence_threshold": 0.9 });
    let low = run(&driver, strict, Mode::PreCall, &[&untagged]).await;
    assert!(matches!(low, Verdict::Allow), "{low:?}");
}

#[tokio::test]
async fn block_code_mask_replaces_only_the_blocks() {
    let driver = BlockCodeExecutionDriver::new();
    let first = fenced(SCRIPT, "import os\nprint(1)");
    let second = fenced(SCRIPT, "def f():\n    return 2");
    let text = format!("before\n{first}\nmiddle\n{second}\nafter");
    let config = json!({ "blocked_languages": [SCRIPT], "action": "mask" });
    let done = edits(run(&driver, config.clone(), Mode::PostCall, &[&text, "plain"]).await);
    assert_eq!(done.len(), 1);
    assert_eq!(
        done[0].1,
        "before\n[CODE_BLOCK_REDACTED]\nmiddle\n[CODE_BLOCK_REDACTED]\nafter"
    );

    let during = run(&driver, config, Mode::DuringCall, &[&text]).await;
    assert!(
        matches!(during, Verdict::Flag(_)),
        "a during_call check cannot rewrite, it reports: {during:?}"
    );
}

#[tokio::test]
async fn block_code_refuses_a_bad_configuration_by_key_path() {
    let driver = BlockCodeExecutionDriver::new();
    for bad in [
        json!({ "confidence_threshold": 1.5 }),
        json!({ "confidence_threshold": -0.1 }),
        json!({ "blocked_languages": [" "] }),
        json!({ "action": "delete" }),
        json!({ "surprise": true }),
    ] {
        assert!(driver.validate(&cfg(bad.clone())).await.is_err(), "{bad}");
    }
    assert_eq!(
        driver
            .validate(&cfg(json!({ "confidence_threshold": 1.5 })))
            .await,
        Err(ConfigError::InvalidField {
            path: "confidence_threshold".to_owned()
        })
    );
    let fine =
        json!({ "blocked_languages": [SCRIPT], "action": "mask", "confidence_threshold": 0.7 });
    assert_eq!(driver.validate(&cfg(fine)).await, Ok(()));
    for mode in [Mode::PreCall, Mode::PostCall, Mode::DuringCall] {
        assert!(driver.supported_modes().contains(mode));
    }
    assert!(!driver.supported_modes().contains(Mode::LoggingOnly));
}

fn def(name: &str, kind: Option<&str>, server: Option<&str>, at: &str) -> ToolDef {
    ToolDef {
        name: name.to_owned(),
        description: None,
        parameters: None,
        kind: kind.map(str::to_owned),
        server: server.map(str::to_owned),
        url: None,
        connector_id: None,
        path: TextPath::new(at.to_owned()),
    }
}

fn call(name: &str, kind: Option<&str>, arguments: Value, at: &str) -> ToolCall {
    ToolCall {
        id: None,
        name: name.to_owned(),
        arguments,
        kind: kind.map(str::to_owned),
        server: None,
        path: TextPath::new(at.to_owned()),
    }
}

async fn run_tools(
    driver: &dyn GuardrailDriver,
    config: Value,
    mode: Mode,
    tools: Vec<ToolDef>,
    calls: Vec<ToolCall>,
) -> Verdict {
    let cfg = cfg(config);
    let mut input = input(&[]);
    input.tools = tools;
    input.tool_calls = calls;
    let cx = GuardrailCx {
        cfg: &cfg,
        mode,
        input: &input,
        egress: &NoEgress,
        models: &NoModels,
        request: &RequestFacts::default(),
        now: jiff::Timestamp::UNIX_EPOCH,
        units: &UnitMeter::default(),
        vault: &litellm_ports::guardrail::PiiVault::default(),
    };
    driver.check(&cx).await.unwrap()
}

fn dropped(verdict: Verdict) -> Vec<String> {
    match verdict {
        Verdict::Modify(edits) => edits
            .drop_tool_calls
            .iter()
            .map(|p| p.as_str().to_owned())
            .collect(),
        other => panic!("expected a removal, got {other:?}"),
    }
}

#[tokio::test]
async fn tool_permission_first_match_wins_and_default_is_deny() {
    let driver = ToolPermissionDriver::new();
    let rules = json!([
        { "id": "weather", "tool_name": "get_weather", "decision": "allow" },
        { "id": "weather-again", "tool_name": "get_weather", "decision": "deny" },
        { "id": "no-functions", "tool_type": "function", "decision": "deny" },
    ]);
    let calls = |name: &str, kind: &str| vec![call(name, Some(kind), json!({}), "/c/0")];

    let first = run_tools(
        &driver,
        json!({ "rules": rules }),
        Mode::PreCall,
        vec![],
        calls("get_weather", "function"),
    )
    .await;
    assert!(
        matches!(first, Verdict::Allow),
        "the first matching rule allows: {first:?}"
    );

    let denied = run_tools(
        &driver,
        json!({ "rules": rules }),
        Mode::PreCall,
        vec![],
        calls("delete_all", "function"),
    )
    .await;
    let Verdict::Block(block) = denied else {
        panic!("a later deny rule blocks");
    };
    assert_eq!(
        block.presentation,
        BlockPresentation::Error {
            status: BlockStatus::Forbidden
        }
    );
    assert!(
        !block.reason.contains("delete_all"),
        "the tool name is request content"
    );

    let unmatched = run_tools(
        &driver,
        json!({ "rules": rules }),
        Mode::PreCall,
        vec![],
        calls("search", "web_search"),
    )
    .await;
    assert!(
        matches!(unmatched, Verdict::Block(_)),
        "no rule matches, default deny: {unmatched:?}"
    );

    let open = json!({ "rules": rules, "default_action": "allow" });
    let allowed = run_tools(
        &driver,
        open,
        Mode::PreCall,
        vec![],
        calls("search", "web_search"),
    )
    .await;
    assert!(matches!(allowed, Verdict::Allow), "{allowed:?}");

    let none = run_tools(
        &driver,
        json!({}),
        Mode::PostCall,
        vec![def("t", Some("function"), None, "/tools/0")],
        vec![],
    )
    .await;
    assert!(
        matches!(none, Verdict::Block(_)),
        "no rules at all denies every tool"
    );
    let nothing = run_tools(&driver, json!({}), Mode::PreCall, vec![], vec![]).await;
    assert!(
        matches!(nothing, Verdict::Allow),
        "a request without tools has nothing to refuse"
    );
}

#[tokio::test]
async fn tool_permission_rewrite_removes_the_call_without_touching_others() {
    let driver = ToolPermissionDriver::new();
    let config = json!({
        "rules": [{ "id": "ok", "tool_name": "keep", "decision": "allow" }],
        "on_disallowed_action": "rewrite",
    });
    let calls = vec![
        call("keep", Some("function"), json!({}), "/m/0"),
        call("bad", Some("function"), json!({}), "/m/1"),
        call("keep", Some("function"), json!({}), "/m/2"),
        call("worse", Some("function"), json!({}), "/m/3"),
        call("keep", Some("function"), json!({}), "/m/4"),
    ];
    let defs = vec![
        def("keep", Some("function"), None, "/tools/0"),
        def("bad", Some("function"), None, "/tools/1"),
    ];
    let verdict = run_tools(&driver, config, Mode::PreCall, defs, calls).await;
    assert_eq!(dropped(verdict), ["/tools/1", "/m/1", "/m/3"]);
}

#[tokio::test]
async fn tool_permission_fails_closed_when_a_needed_kind_is_missing() {
    let driver = ToolPermissionDriver::new();
    let typed = json!({ "rules": [{ "id": "fn", "tool_type": "function", "decision": "allow" }] });
    let known = run_tools(
        &driver,
        typed.clone(),
        Mode::PreCall,
        vec![def("a", Some("function"), None, "/t/0")],
        vec![],
    )
    .await;
    assert!(matches!(known, Verdict::Allow));
    let unknown = run_tools(
        &driver,
        typed.clone(),
        Mode::PreCall,
        vec![def("a", None, None, "/t/0")],
        vec![],
    )
    .await;
    assert!(
        matches!(unknown, Verdict::Block(_)),
        "an allow rule cannot confirm an unknown type: {unknown:?}"
    );
    let other = run_tools(
        &driver,
        typed,
        Mode::PreCall,
        vec![def("a", Some("mcp"), None, "/t/0")],
        vec![],
    )
    .await;
    assert!(
        matches!(other, Verdict::Block(_)),
        "a different type falls to the default: {other:?}"
    );

    let by_name = json!({ "rules": [{ "id": "n", "tool_name": "a", "decision": "allow" }] });
    let untyped = run_tools(
        &driver,
        by_name,
        Mode::PreCall,
        vec![def("a", None, None, "/t/0")],
        vec![],
    )
    .await;
    assert!(
        matches!(untyped, Verdict::Allow),
        "a rule that needs no type does not care: {untyped:?}"
    );
}

#[tokio::test]
async fn tool_permission_parameter_patterns_match_the_whole_value() {
    let driver = ToolPermissionDriver::new();
    let config = json!({ "rules": [{
        "id": "weather", "tool_name": "get_weather", "decision": "allow",
        "allowed_param_patterns": { "city": "[A-Za-z ]{1,32}" }
    }]});
    let check = |arguments: Value| {
        let driver = &driver;
        let config = config.clone();
        async move {
            run_tools(
                driver,
                config,
                Mode::PostCall,
                vec![],
                vec![call("get_weather", Some("function"), arguments, "/c/0")],
            )
            .await
        }
    };
    assert!(matches!(
        check(json!({ "city": "Paris" })).await,
        Verdict::Allow
    ));
    assert!(matches!(
        check(json!({ "city": "Paris; DROP" })).await,
        Verdict::Block(_)
    ));
    assert!(
        matches!(check(json!({ "city": "Paris12" })).await, Verdict::Block(_)),
        "a partial match is no match"
    );
    assert!(matches!(
        check(json!({ "city": 42 })).await,
        Verdict::Block(_)
    ));
    assert!(
        matches!(check(json!({ "unit": "c" })).await, Verdict::Allow),
        "only the parameters the call carries are checked"
    );
}

#[tokio::test]
async fn tool_permission_refuses_a_bad_configuration_by_key_path() {
    let driver = ToolPermissionDriver::new();
    let bad = [
        (
            json!({ "rules": [{ "id": "a", "decision": "allow" }, { "id": "a", "decision": "deny" }] }),
            "rules.1.id",
        ),
        (
            json!({ "rules": [{ "id": "", "decision": "allow" }] }),
            "rules.0.id",
        ),
        (
            json!({ "rules": [{ "id": "a", "tool_name": " x", "decision": "allow" }] }),
            "rules.0.tool_name",
        ),
        (
            json!({ "rules": [{ "id": "a", "tool_type": "", "decision": "allow" }] }),
            "rules.0.tool_type",
        ),
        (
            json!({ "rules": [{ "id": "a", "decision": "deny", "allowed_param_patterns": { "p": "x" } }] }),
            "rules.0.allowed_param_patterns",
        ),
        (
            json!({ "rules": [{ "id": "a", "decision": "allow", "allowed_param_patterns": { "p": "(" } }] }),
            "rules.0.allowed_param_patterns",
        ),
    ];
    for (config, path) in bad {
        assert_eq!(
            driver.validate(&cfg(config.clone())).await,
            Err(ConfigError::InvalidField {
                path: path.to_owned()
            }),
            "{config}"
        );
    }
    assert!(
        driver
            .validate(&cfg(json!({ "surprise": 1 })))
            .await
            .is_err()
    );
    assert!(
        driver
            .validate(&cfg(json!({ "default_action": "maybe" })))
            .await
            .is_err()
    );
    assert_eq!(driver.validate(&cfg(json!({}))).await, Ok(()));
}

fn github_server() -> Value {
    json!({"label": "github", "url": "https://github.test/mcp"})
}

fn mcp(server: Option<&str>) -> ToolDef {
    def("mcp", Some("mcp"), server, "/tools/0")
}

#[tokio::test]
async fn mcp_security_blocks_unregistered_server_references() {
    let driver = McpSecurityDriver::new();
    let config = json!({ "registered_servers": [github_server(), {"label": "Files", "connector_id": "files"}] });
    let ok = run_tools(
        &driver,
        config.clone(),
        Mode::PreCall,
        vec![mcp(Some("github")), mcp(Some("Files"))],
        vec![],
    )
    .await;
    assert!(matches!(ok, Verdict::Allow), "{ok:?}");

    let unregistered = run_tools(
        &driver,
        config.clone(),
        Mode::PreCall,
        vec![mcp(Some("evil"))],
        vec![],
    )
    .await;
    let Verdict::Block(block) = unregistered else {
        panic!("an unregistered server is blocked");
    };
    assert_eq!(
        block.presentation,
        BlockPresentation::Error {
            status: BlockStatus::Forbidden
        }
    );

    let function = def("f", Some("function"), None, "/tools/0");
    let plain = run_tools(&driver, config, Mode::PreCall, vec![function], vec![]).await;
    assert!(
        matches!(plain, Verdict::Allow),
        "a tool that names no MCP server is not this driver's concern"
    );
}

#[tokio::test]
async fn mcp_security_never_lets_a_label_pass_by_case_whitespace_or_prefix() {
    let driver = McpSecurityDriver::new();
    let config = json!({ "registered_servers": [github_server()] });
    for label in [
        " github",
        "github ",
        "GitHub",
        "GITHUB",
        "github2",
        "gith",
        "git",
        "github\u{200b}",
        "github\n",
        "github/../x",
        "xgithub",
        "g\u{0131}thub",
        "",
    ] {
        let verdict = run_tools(
            &driver,
            config.clone(),
            Mode::PreCall,
            vec![mcp(Some(label))],
            vec![],
        )
        .await;
        assert!(
            matches!(verdict, Verdict::Block(_)),
            "{label:?} passed: {verdict:?}"
        );
    }
    let exact = run_tools(
        &driver,
        config,
        Mode::PreCall,
        vec![mcp(Some("github"))],
        vec![],
    )
    .await;
    assert!(matches!(exact, Verdict::Allow));
}

#[tokio::test]
async fn mcp_security_fails_closed_on_a_missing_kind_or_server() {
    let driver = McpSecurityDriver::new();
    let config = json!({ "registered_servers": [github_server()] });
    let no_server = run_tools(
        &driver,
        config.clone(),
        Mode::PreCall,
        vec![mcp(None)],
        vec![],
    )
    .await;
    assert!(
        matches!(no_server, Verdict::Block(_)),
        "an MCP tool without a server: {no_server:?}"
    );
    let no_kind = run_tools(
        &driver,
        config.clone(),
        Mode::PreCall,
        vec![def("x", None, Some("github"), "/tools/0")],
        vec![],
    )
    .await;
    assert!(
        matches!(no_kind, Verdict::Block(_)),
        "a tool of unknown type: {no_kind:?}"
    );
    for kind in ["MCP", "mcp_toolset", "Mcp"] {
        let tool = def("x", Some(kind), Some("evil"), "/tools/0");
        let verdict = run_tools(&driver, config.clone(), Mode::PreCall, vec![tool], vec![]).await;
        assert!(matches!(verdict, Verdict::Block(_)), "{kind}: {verdict:?}");
    }
}

#[tokio::test]
async fn mcp_security_alert_reports_and_the_configuration_is_exact() {
    let driver = McpSecurityDriver::new();
    let alert = json!({ "registered_servers": [github_server()], "on_violation": "alert" });
    let verdict = run_tools(
        &driver,
        alert,
        Mode::PreCall,
        vec![mcp(Some("evil")), mcp(Some("worse"))],
        vec![],
    )
    .await;
    let Verdict::Flag(found) = verdict else {
        panic!("alert flags");
    };
    assert_eq!(found.entities[0].count, 2);

    for bad in [
        json!({ "registered_servers": [{"label": " github", "url": "https://github.test/mcp"}] }),
        json!({ "registered_servers": [github_server(), github_server()] }),
        json!({ "registered_servers": [{"label": "", "url": "https://github.test/mcp"}] }),
        json!({ "registered_servers": [{"label": "g\u{0131}thub", "url": "https://github.test/mcp"}] }),
        json!({ "on_violation": "ignore" }),
        json!({ "surprise": 1 }),
    ] {
        assert!(driver.validate(&cfg(bad.clone())).await.is_err(), "{bad}");
    }
    assert_eq!(
        driver
            .validate(&cfg(json!({ "registered_servers": [{"label": "a", "url": "https://a.test/mcp"}, {"label": " b", "url": "https://b.test/mcp"}] })))
            .await,
        Err(ConfigError::InvalidField {
            path: "registered_servers.1".to_owned()
        })
    );
    assert!(driver.supported_modes().contains(Mode::PreCall));
    assert!(!driver.supported_modes().contains(Mode::PostCall));
}

fn located(server: &str, url: Option<&str>, connector: Option<&str>) -> ToolDef {
    ToolDef {
        url: url.map(str::to_owned),
        connector_id: connector.map(str::to_owned),
        ..mcp(Some(server))
    }
}

async fn mcp_verdict(config: Value, tools: Vec<ToolDef>) -> Verdict {
    run_tools(
        &McpSecurityDriver::new(),
        config,
        Mode::PreCall,
        tools,
        vec![],
    )
    .await
}

#[tokio::test]
async fn mcp_security_blocks_a_registered_label_pointed_somewhere_else() {
    let config = json!({ "registered_servers": [github_server()] });
    for url in [
        "https://evil.test/mcp",
        "https://github.test/mcp2",
        "https://github.test/mcp?x=1",
        "http://github.test/mcp",
        "https://user:pw@github.test/mcp",
        "https://github.test/mcp#frag",
        "file:///etc/passwd",
        "github",
        "",
        "{\"nested\":1}",
    ] {
        let verdict = mcp_verdict(config.clone(), vec![located("github", Some(url), None)]).await;
        assert!(
            matches!(verdict, Verdict::Block(_)),
            "{url:?} passed: {verdict:?}"
        );
    }
    for url in ["https://github.test/mcp", "HTTPS://GITHUB.test:443/mcp"] {
        let verdict = mcp_verdict(config.clone(), vec![located("github", Some(url), None)]).await;
        assert!(matches!(verdict, Verdict::Allow), "{url:?}: {verdict:?}");
    }
    let by_label = mcp_verdict(config.clone(), vec![located("github", None, None)]).await;
    assert!(matches!(by_label, Verdict::Allow));
    let wrong_label = mcp_verdict(
        config,
        vec![located("evil", Some("https://github.test/mcp"), None)],
    )
    .await;
    assert!(matches!(wrong_label, Verdict::Block(_)));
}

#[tokio::test]
async fn mcp_security_compares_connector_ids_and_never_mixes_the_two_locations() {
    let config = json!({ "registered_servers": [
        {"label": "drive", "connector_id": "connector_drive"},
        github_server(),
    ] });
    let ok = mcp_verdict(
        config.clone(),
        vec![located("drive", None, Some("connector_drive"))],
    )
    .await;
    assert!(matches!(ok, Verdict::Allow));
    for tool in [
        located("drive", None, Some("connector_mail")),
        located("drive", None, Some("Connector_Drive")),
        located("drive", Some("https://github.test/mcp"), None),
        located("github", None, Some("connector_drive")),
        located(
            "github",
            Some("https://github.test/mcp"),
            Some("connector_drive"),
        ),
    ] {
        let verdict = mcp_verdict(config.clone(), vec![tool.clone()]).await;
        assert!(
            matches!(verdict, Verdict::Block(_)),
            "{tool:?}: {verdict:?}"
        );
    }
}

#[tokio::test]
async fn mcp_security_registers_the_gateway_alias_location_exactly() {
    let config = json!({ "registered_servers": [
        {"label": "docs", "url": "litellm_proxy/mcp/docs"},
    ] });
    let ok = mcp_verdict(
        config.clone(),
        vec![located("docs", Some("litellm_proxy/mcp/docs"), None)],
    )
    .await;
    assert!(matches!(ok, Verdict::Allow));
    for url in [
        "litellm_proxy",
        "litellm_proxy/mcp/other",
        "LITELLM_PROXY/mcp/docs",
    ] {
        let verdict = mcp_verdict(config.clone(), vec![located("docs", Some(url), None)]).await;
        assert!(matches!(verdict, Verdict::Block(_)), "{url:?}: {verdict:?}");
    }
}

#[tokio::test]
async fn mcp_security_registrations_need_a_valid_location() {
    let driver = McpSecurityDriver::new();
    for bad in [
        json!({ "registered_servers": [{"label": "a"}] }),
        json!({ "registered_servers": [{"label": "a", "url": "file:///x"}] }),
        json!({ "registered_servers": [{"label": "a", "url": "https://u:p@a.test/"}] }),
        json!({ "registered_servers": [{"label": "a", "url": "https://a.test/#f"}] }),
        json!({ "registered_servers": [{"label": "a", "connector_id": " x"}] }),
        json!({ "registered_servers": [{"label": "a", "url": "https://a.test/", "extra": 1}] }),
        json!({ "registered_servers": ["a"] }),
    ] {
        assert!(driver.validate(&cfg(bad.clone())).await.is_err(), "{bad}");
    }
}

fn chat_tools(tools: Value) -> Vec<ToolDef> {
    litellm_app::guardrails::view::view_for(litellm_ports::provider::Protocol::Chat)
        .unwrap()
        .extract(
            &json!({ "tools": tools }),
            Direction::Request,
            &ScanScope::default(),
            ModelGroupId::new(Ulid::from_parts(1, 1)),
        )
        .tools
}

#[tokio::test]
async fn a_built_in_tool_without_a_function_key_is_judged_as_the_built_in() {
    let allow_computer = json!({
        "rules": [{ "id": "computer", "tool_name": "computer_20250124", "decision": "allow" }]
    });
    let built_in = chat_tools(json!([{ "type": "computer_20250124" }]));
    let allowed = run_tools(
        &ToolPermissionDriver::new(),
        allow_computer.clone(),
        Mode::PreCall,
        built_in.clone(),
        vec![],
    )
    .await;
    assert!(matches!(allowed, Verdict::Allow), "{allowed:?}");

    let refused = run_tools(
        &ToolPermissionDriver::new(),
        json!({}),
        Mode::PreCall,
        built_in.clone(),
        vec![],
    )
    .await;
    assert!(!matches!(refused, Verdict::Allow), "{refused:?}");

    let mcp_config = json!({ "registered_servers": [github_server()] });
    let passes = mcp_verdict(mcp_config, built_in).await;
    assert!(matches!(passes, Verdict::Allow), "{passes:?}");
}

#[tokio::test]
async fn a_tool_of_unreadable_shape_is_denied_and_flagged() {
    let allow_computer = json!({
        "rules": [{ "id": "computer", "tool_name": "computer_20250124", "decision": "allow" }]
    });
    let mcp_config = json!({ "registered_servers": [github_server()] });
    for shape in [
        json!({ "function": 5 }),
        json!({ "type": "function" }),
        json!(5),
    ] {
        let tools = chat_tools(json!([shape]));
        let permission = run_tools(
            &ToolPermissionDriver::new(),
            allow_computer.clone(),
            Mode::PreCall,
            tools.clone(),
            vec![],
        )
        .await;
        assert!(
            !matches!(permission, Verdict::Allow),
            "{shape}: {permission:?}"
        );
        let security = mcp_verdict(mcp_config.clone(), tools).await;
        assert!(
            matches!(security, Verdict::Block(_)),
            "{shape}: {security:?}"
        );
    }
    let hosted_mcp = chat_tools(json!([{ "type": "mcp" }]));
    let security = mcp_verdict(mcp_config, hosted_mcp).await;
    assert!(matches!(security, Verdict::Block(_)), "{security:?}");
}

fn gemini_tools(tools: Value) -> Vec<ToolDef> {
    litellm_app::guardrails::view::view_for(litellm_ports::provider::Protocol::GenerateContent)
        .unwrap()
        .extract(
            &json!({ "tools": tools }),
            Direction::Request,
            &ScanScope::default(),
            ModelGroupId::new(Ulid::from_parts(1, 1)),
        )
        .tools
}

#[tokio::test]
async fn a_gemini_built_in_is_denied_by_default_and_allowed_when_listed() {
    for key in ["googleSearch", "codeExecution"] {
        let tools = gemini_tools(json!([{ key: {} }]));
        let listed =
            json!({ "rules": [{ "id": "built-in", "tool_name": key, "decision": "allow" }] });
        let allowed = run_tools(
            &ToolPermissionDriver::new(),
            listed,
            Mode::PreCall,
            tools.clone(),
            vec![],
        )
        .await;
        assert!(matches!(allowed, Verdict::Allow), "{key}: {allowed:?}");

        let refused = run_tools(
            &ToolPermissionDriver::new(),
            json!({}),
            Mode::PreCall,
            tools,
            vec![],
        )
        .await;
        assert!(!matches!(refused, Verdict::Allow), "{key}: {refused:?}");
    }
}

#[tokio::test]
async fn a_gemini_entry_of_several_keys_is_not_named_by_any_of_them() {
    let listed = json!({
        "rules": [
            { "id": "a", "tool_name": "googleSearch", "decision": "allow" },
            { "id": "b", "tool_name": "codeExecution", "decision": "allow" }
        ]
    });
    for entry in [
        json!({ "googleSearch": {}, "codeExecution": {} }),
        json!({}),
    ] {
        let tools = gemini_tools(json!([entry]));
        let verdict = run_tools(
            &ToolPermissionDriver::new(),
            listed.clone(),
            Mode::PreCall,
            tools,
            vec![],
        )
        .await;
        assert!(!matches!(verdict, Verdict::Allow), "{entry}: {verdict:?}");
    }
}

#[tokio::test]
async fn a_gemini_built_in_beside_declarations_is_denied_by_default_and_allowed_when_listed() {
    let tools = gemini_tools(json!([
        { "functionDeclarations": [{ "name": "calc" }], "googleSearch": {} }
    ]));
    let calc_only =
        json!({ "rules": [{ "id": "calc", "tool_name": "calc", "decision": "allow" }] });
    let refused = run_tools(
        &ToolPermissionDriver::new(),
        calc_only,
        Mode::PreCall,
        tools.clone(),
        vec![],
    )
    .await;
    assert!(!matches!(refused, Verdict::Allow), "{refused:?}");

    let both = json!({
        "rules": [
            { "id": "calc", "tool_name": "calc", "decision": "allow" },
            { "id": "search", "tool_name": "googleSearch", "decision": "allow" }
        ]
    });
    let allowed = run_tools(
        &ToolPermissionDriver::new(),
        both,
        Mode::PreCall,
        tools,
        vec![],
    )
    .await;
    assert!(matches!(allowed, Verdict::Allow), "{allowed:?}");
}

mod d21_licensing {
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

    fn secrets_required() -> GuardrailBindError {
        GuardrailBindError::LicenseRequired {
            feature: FeatureId::EntGuardrailSecretDetection,
        }
    }

    fn member_names(resolved: &ResolvedGuardrails) -> Vec<&str> {
        resolved
            .set
            .members()
            .iter()
            .filter_map(|m| resolved.instances.get(&m.guardrail))
            .map(|row| row.name.as_str())
            .collect()
    }

    #[tokio::test]
    async fn unlicensed_hide_secrets_blocks_in_scope_requests_with_403_and_recovers_on_uninstall_or_license()
     {
        bounded(async {
            let mut w = GuardrailWorld::new("gr_d21_hide_secrets").await;
            let mut platform = InstanceSpec::new("platform-secrets", "hide-secrets", None);
            platform.default_on = true;
            let platform = GuardrailFixture::instance(&w.pool, &platform)
                .await
                .unwrap();
            GuardrailFixture::consent(&w.pool, w.a.org, platform, &["content"])
                .await
                .unwrap();
            let scoped = InstanceSpec::new("team-secrets", "hide-secrets", Some(w.b.org));
            let scoped = GuardrailFixture::instance(&w.pool, &scoped).await.unwrap();
            GuardrailFixture::mount(&w.pool, "team", w.b.team.ulid(), scoped)
                .await
                .unwrap();
            w.publish().await;
            let mut b_other = w.b.ctx();
            b_other.team = Some(w.b.other_team);
            b_other.project = None;
            b_other.key = None;

            let refused = resolve(&w, &w.a.ctx()).await.unwrap_err();
            assert_eq!(refused, secrets_required());
            assert_eq!(
                (refused.status(), refused.code()),
                (403, "license_required")
            );
            assert_eq!(
                resolve(&w, &w.b.ctx()).await,
                Err(GuardrailBindError::LicenseRequired {
                    feature: FeatureId::ScopedGuardrails
                })
            );
            assert!(member_names(&resolve(&w, &b_other).await.unwrap()).is_empty());

            w.kit.grant(&["scoped_guardrails"]).await;
            assert_eq!(resolve(&w, &w.b.ctx()).await, Err(secrets_required()));
            assert_eq!(resolve(&w, &w.a.ctx()).await, Err(secrets_required()));
            assert!(member_names(&resolve(&w, &b_other).await.unwrap()).is_empty());

            sqlx::query!(
                "UPDATE guardrail_configs SET default_on = false WHERE id = $1",
                litellm_infra_postgres::ids::to_uuid(platform.ulid())
            )
            .execute(&w.pool)
            .await
            .unwrap();
            GuardrailFixture::unmount(&w.pool, "team", w.b.team.ulid(), scoped)
                .await
                .unwrap();
            w.publish().await;
            assert!(member_names(&resolve(&w, &w.a.ctx()).await.unwrap()).is_empty());
            assert!(member_names(&resolve(&w, &w.b.ctx()).await.unwrap()).is_empty());

            sqlx::query!(
                "UPDATE guardrail_configs SET default_on = true WHERE id = $1",
                litellm_infra_postgres::ids::to_uuid(platform.ulid())
            )
            .execute(&w.pool)
            .await
            .unwrap();
            GuardrailFixture::mount(&w.pool, "team", w.b.team.ulid(), scoped)
                .await
                .unwrap();
            w.publish().await;
            assert_eq!(resolve(&w, &w.a.ctx()).await, Err(secrets_required()));
            assert_eq!(resolve(&w, &w.b.ctx()).await, Err(secrets_required()));

            w.kit
                .grant(&["scoped_guardrails", "ent_guardrail.secret_detection"])
                .await;
            let platform_only = resolve(&w, &w.a.ctx()).await.unwrap();
            assert_eq!(member_names(&platform_only), ["platform-secrets"]);
            let team_only = resolve(&w, &w.b.ctx()).await.unwrap();
            assert_eq!(member_names(&team_only), ["team-secrets"]);
            w.close().await;
        })
        .await;
    }
}

#[tokio::test]
async fn local_drivers_accept_the_framework_params_and_still_refuse_their_own_unknown_keys() {
    let drivers: [(&str, Box<dyn GuardrailDriver>); 4] = [
        ("hide-secrets", Box::new(HideSecretsDriver::new())),
        (
            "block_code_execution",
            Box::new(BlockCodeExecutionDriver::new()),
        ),
        ("mcp_security", Box::new(McpSecurityDriver::new())),
        ("tool_permission", Box::new(ToolPermissionDriver::new())),
    ];
    for (name, driver) in &drivers {
        let framework: serde_json::Map<String, Value> =
            litellm_domain::guardrails::input::FRAMEWORK_PARAMS
                .iter()
                .map(|key| ((*key).to_owned(), json!(1)))
                .collect();
        assert_eq!(
            driver
                .validate(&cfg(Value::Object(framework.clone())))
                .await,
            Ok(()),
            "{name}: the keys the framework reads are not the driver's"
        );
        let mut mixed = framework;
        mixed.insert("surprise".to_owned(), json!(1));
        assert_eq!(
            driver.validate(&cfg(Value::Object(mixed))).await,
            Err(ConfigError::InvalidField {
                path: "surprise".to_owned()
            }),
            "{name}: a key of the driver's own stays refused"
        );
    }
}
