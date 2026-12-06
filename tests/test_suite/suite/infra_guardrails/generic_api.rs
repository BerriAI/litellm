//! The webhook guardrail family (design §8.20.9, plan Task 45): the security rules of the generic
//! protocol, and the contract template every vendor driver of the family has to meet.

use std::collections::BTreeMap;
use std::sync::Arc;

use ::xtask::gen_integrations::{DriverEntry, GUARDRAIL_MANIFEST, parse_manifest};
use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, ImageRef, McpCall, McpPayload, Message, RequestFacts, Role,
    ScanScope, TextPath, TextRef, ToolCall, ToolDef,
};
use litellm_domain::guardrails::verdict::{BlockPresentation, Verdict};
use litellm_domain::identity::webhook::{WebhookSigError, verify_signature};
use litellm_domain::ids::{ApiKeyId, ModelGroupId, OrgId, TeamId, UserId};
use litellm_domain::integrations::IntegrationScope;
use litellm_infra_guardrails_saas::deepkeep::DeepkeepDriver;
use litellm_infra_guardrails_saas::generic_api::GenericGuardrailApiDriver;
use litellm_infra_guardrails_saas::qostodian::QostodianNexusDriver;
use litellm_infra_guardrails_saas::reco::RecoDriver;
use litellm_infra_guardrails_saas::wingback::WingbackDriver;
use litellm_ports::egress::{Egress, EgressProvider};
use litellm_ports::guardrail::{
    GuardrailCx, GuardrailDriver, ModelCallError, ModelCallReply, ModelCallRequest, ModelCaller,
    ResolvedGuardrail, UnitMeter,
};
use litellm_test_suite::fake_guardrail_vendor::{
    Behavior, FakeGuardrailVendor, LoopbackEgressProvider,
};
use litellm_test_suite::workspace_root;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use crate::support::bounded;

const API_KEY: &str = "vk-live-0123456789abcdef";
const HMAC: &str = "hmac-current-secret-value";
const HMAC_NEXT: &str = "hmac-next-secret-value";
const TENANT: &str = "6f0e4b0e-6a6e-4a8e-9b5e-0d5b6c2a7f11";
const NOW_SECOND: i64 = 1_800_000_000;
const GENERIC_PATH: &str = "/api/beta/litellm_basic_guardrail_api";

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

struct Harness {
    vendor: FakeGuardrailVendor,
    egress: Arc<dyn Egress>,
}

impl Harness {
    async fn start() -> Harness {
        let vendor = FakeGuardrailVendor::start().await.unwrap();
        let egress = egress_for(&vendor.base().unwrap());
        Harness { vendor, egress }
    }

    fn base(&self) -> Url {
        self.vendor.base().unwrap()
    }
}

fn egress_for(base: &Url) -> Arc<dyn Egress> {
    LoopbackEgressProvider::new()
        .egress_for(&IntegrationScope::Global, base, None)
        .unwrap()
}

fn now() -> Timestamp {
    Timestamp::from_second(NOW_SECOND).unwrap()
}

fn resolved(driver: &str, config: Value, secrets: &[(&str, &str)]) -> ResolvedGuardrail {
    ResolvedGuardrail {
        id: litellm_domain::ids::GuardrailId::new(Ulid::from_parts(1, 1)),
        driver: driver.to_owned(),
        config,
        secrets: secrets
            .iter()
            .map(|(name, value)| ((*name).to_owned(), SecretValue::new(*value)))
            .collect::<BTreeMap<_, _>>(),
    }
}

fn text(i: usize, body: &str) -> TextRef {
    TextRef {
        path: TextPath::new(format!("/messages/{i}/content")),
        text: body.to_owned(),
    }
}

fn plain_input(texts: &[&str]) -> GuardrailInput {
    GuardrailInput {
        direction: Direction::Request,
        texts: texts.iter().enumerate().map(|(i, t)| text(i, t)).collect(),
        images: Vec::new(),
        unscannable: Vec::new(),
        tools: Vec::new(),
        tool_calls: Vec::new(),
        structured_messages: None,
        mcp: None,
        model: ModelGroupId::new(Ulid::from_parts(5, 5)),
        stream_holdback_chars: None,
    }
}

fn full_input() -> GuardrailInput {
    GuardrailInput {
        images: vec![ImageRef {
            path: TextPath::new("/messages/0/content/1"),
            media_type: Some("image/png".to_owned()),
            size_bytes: Some(2048),
            content: None,
        }],
        tools: vec![ToolDef {
            name: "lookup".to_owned(),
            description: Some("find a record".to_owned()),
            parameters: Some(json!({"type": "object"})),
            kind: None,
            server: None,
            url: None,
            connector_id: None,
            path: TextPath::new("/tools/0"),
        }],
        tool_calls: vec![ToolCall {
            id: Some("call_1".to_owned()),
            name: "lookup".to_owned(),
            arguments: json!({"id": 7}),
            kind: None,
            server: None,
            path: TextPath::new("/messages/1/tool_calls/0"),
        }],
        structured_messages: Some(vec![Message {
            role: Role::User,
            text: "hello".to_owned(),
        }]),
        mcp: Some(McpCall {
            server: "files".to_owned(),
            tool: "read".to_owned(),
            payload: McpPayload::Arguments(json!({"path": "/etc/hosts"})),
        }),
        ..plain_input(&["hello", "world"])
    }
}

fn facts() -> RequestFacts {
    RequestFacts {
        key: Some(ApiKeyId::new(Ulid::from_parts(7, 7))),
        org: Some(OrgId::new(Ulid::from_parts(8, 8))),
        team: Some(TeamId::new(Ulid::from_parts(9, 9))),
        user: Some(UserId::new(Ulid::from_parts(10, 10))),
        end_user: Some("end-user-1".to_owned()),
        email: Some("person@example.test".to_owned()),
        headers: Vec::new(),
        metadata: std::collections::BTreeMap::new(),
        tags: Vec::new(),
        model: None,
    }
}

async fn run_with(
    egress: &dyn Egress,
    driver: &dyn GuardrailDriver,
    cfg: &ResolvedGuardrail,
    (mode, input, request): (Mode, &GuardrailInput, &RequestFacts),
) -> Result<Verdict, DriverFailure> {
    let cx = GuardrailCx {
        cfg,
        mode,
        input,
        request,
        now: now(),
        egress,
        models: &NoModels,
        units: &UnitMeter::default(),
        vault: &litellm_ports::guardrail::PiiVault::default(),
    };
    bounded(driver.check(&cx)).await
}

async fn run(
    h: &Harness,
    driver: &dyn GuardrailDriver,
    cfg: &ResolvedGuardrail,
    mode: Mode,
    input: &GuardrailInput,
) -> Result<Verdict, DriverFailure> {
    run_with(h.egress.as_ref(), driver, cfg, (mode, input, &facts())).await
}

fn generic_config(h: &Harness, extra: Value) -> Value {
    let mut config = json!({ "api_base": h.base().as_str(), "allow_insecure_http": true });
    if let (Some(config), Some(extra)) = (config.as_object_mut(), extra.as_object()) {
        config.extend(extra.iter().map(|(k, v)| (k.clone(), v.clone())));
    }
    config
}

fn generic_cfg(h: &Harness, extra: Value, secrets: &[(&str, &str)]) -> ResolvedGuardrail {
    resolved("generic_guardrail_api", generic_config(h, extra), secrets)
}

fn sent_body(h: &Harness) -> Value {
    let received = h.vendor.requests();
    assert_eq!(received.len(), 1, "exactly one webhook call");
    serde_json::from_slice(&received[0].body).unwrap()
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

fn is_edit_of(verdict: Verdict) -> Vec<(String, String)> {
    match verdict {
        Verdict::Modify(edits) => {
            assert!(edits.model.is_none() && edits.metadata.is_empty());
            edits
                .texts
                .into_iter()
                .map(|edit| (edit.path.as_str().to_owned(), edit.replacement))
                .collect()
        }
        other => panic!("expected an edit, got {other:?}"),
    }
}

#[tokio::test]
async fn response_cannot_write_outside_inspected_positions() {
    let h = Harness::start().await;
    let driver = GenericGuardrailApiDriver::new();
    let cfg = generic_cfg(&h, json!({"data_categories": ["tools", "images"]}), &[]);
    let input = full_input();
    let sent_tools = json!([{"type": "function", "function": {
        "name": "lookup", "description": "find a record", "parameters": {"type": "object"}
    }}]);

    let refused = [
        json!({"action": "GUARDRAIL_INTERVENED", "texts": ["a", "b", "c"]}),
        json!({"action": "GUARDRAIL_INTERVENED", "texts": ["a"]}),
        json!({"action": "GUARDRAIL_INTERVENED"}),
        json!({"action": "GUARDRAIL_INTERVENED", "texts": ["hello", "world"], "tools": []}),
        json!({"action": "GUARDRAIL_INTERVENED", "texts": ["hello", "world"], "images": []}),
        json!({"action": "GUARDRAIL_INTERVENED", "texts": ["hello", "world"],
               "structured_messages": [{"role": "user", "content": "rewritten"}]}),
        json!({"action": "GUARDRAIL_INTERVENED", "texts": ["hello", "world"],
               "tool_calls": [{"id": "call_9", "type": "function",
                               "function": {"name": "other", "arguments": "{}"}}]}),
    ];
    for answer in refused {
        h.vendor.always(Behavior::Json(answer.clone()));
        let verdict = run(&h, &driver, &cfg, Mode::PreCall, &input).await;
        assert_eq!(verdict, Err(DriverFailure::Error), "{answer}");
    }

    h.vendor.always(Behavior::Json(json!({
        "action": "GUARDRAIL_INTERVENED", "texts": ["HELLO", "world"], "tools": sent_tools,
        "model": "other-group", "metadata": {"k": "v"}, "tags": ["x"]
    })));
    let verdict = run(&h, &driver, &cfg, Mode::PreCall, &input).await.unwrap();
    assert_eq!(
        is_edit_of(verdict),
        vec![("/messages/0/content".to_owned(), "HELLO".to_owned())]
    );
}

#[tokio::test]
async fn webhook_refuses_http_to_private_and_redirects() {
    let h = Harness::start().await;
    let driver = GenericGuardrailApiDriver::new();
    let plain_http = resolved(
        "generic_guardrail_api",
        json!({ "api_base": h.base().as_str() }),
        &[],
    );
    assert!(driver.validate(&plain_http).await.is_err());
    assert_eq!(
        run(
            &h,
            &driver,
            &plain_http,
            Mode::PreCall,
            &plain_input(&["a"])
        )
        .await,
        Err(DriverFailure::Error)
    );
    assert!(h.vendor.requests().is_empty());

    for bad in [
        "ftp://vendor.example/api",
        "https://user:pw@vendor.example/api",
        "https://vendor.example/api?token=1",
        "https://vendor.example/api#frag",
        "not a url",
    ] {
        let cfg = resolved("generic_guardrail_api", json!({"api_base": bad}), &[]);
        assert!(driver.validate(&cfg).await.is_err(), "{bad}");
    }

    let private = Url::parse("http://10.0.0.5:9/api").unwrap();
    let cfg = resolved(
        "generic_guardrail_api",
        json!({"api_base": private.as_str(), "allow_insecure_http": true}),
        &[],
    );
    assert!(driver.validate(&cfg).await.is_ok());
    let verdict = run_with(
        egress_for(&private).as_ref(),
        &driver,
        &cfg,
        (Mode::PreCall, &plain_input(&["a"]), &facts()),
    )
    .await;
    assert_eq!(verdict, Err(DriverFailure::Error));

    let landing = FakeGuardrailVendor::start().await.unwrap();
    h.vendor
        .always(Behavior::Redirect(landing.base().unwrap().to_string()));
    let cfg = generic_cfg(&h, json!({}), &[]);
    let verdict = run(&h, &driver, &cfg, Mode::PreCall, &plain_input(&["a"])).await;
    assert_eq!(verdict, Err(DriverFailure::Error));
    assert_eq!(h.vendor.requests().len(), 1);
    assert!(landing.requests().is_empty(), "the redirect was followed");
}

#[tokio::test]
async fn unconsented_categories_are_stripped_before_send() {
    let h = Harness::start().await;
    let driver = GenericGuardrailApiDriver::new();
    let mut request = facts();
    request.headers = vec![("user-agent".to_owned(), "sdk/1".to_owned())];

    let content_only = generic_cfg(&h, json!({}), &[]);
    run_with(
        h.egress.as_ref(),
        &driver,
        &content_only,
        (Mode::PreMcpCall, &full_input(), &request),
    )
    .await
    .unwrap();
    let body = sent_body(&h);
    for stripped in ["images", "tools", "tool_calls", "mcp", "request_headers"] {
        assert!(body.get(stripped).is_none(), "{stripped} left: {body}");
    }
    assert_eq!(body["texts"], json!(["hello", "world"]));
    assert_eq!(body["structured_messages"][0]["content"], "hello");
    for stripped in ["user_id", "end_user_id", "user_email"] {
        assert!(body["request_data"].get(stripped).is_none(), "{stripped}");
    }

    let declared = generic_cfg(
        &h,
        json!({"data_categories": ["images", "tools", "identity", "headers"]}),
        &[],
    );
    run_with(
        h.egress.as_ref(),
        &driver,
        &declared,
        (Mode::PreMcpCall, &full_input(), &request),
    )
    .await
    .unwrap();
    let body: Value = serde_json::from_slice(&h.vendor.requests()[1].body).unwrap();
    assert_eq!(body["images"][0]["media_type"], "image/png");
    assert_eq!(body["tools"][0]["function"]["name"], "lookup");
    assert_eq!(body["tool_calls"][0]["function"]["arguments"], "{\"id\":7}");
    assert_eq!(body["mcp"]["server"], "files");
    assert_eq!(body["request_headers"]["user-agent"], "sdk/1");
    assert_eq!(body["request_data"]["user_email"], "person@example.test");

    let unknown = generic_cfg(&h, json!({"data_categories": ["content", "dna"]}), &[]);
    assert!(driver.validate(&unknown).await.is_err());
}

#[tokio::test]
async fn authorization_cookie_and_api_key_headers_are_never_forwarded_raw() {
    let h = Harness::start().await;
    let driver = GenericGuardrailApiDriver::new();
    let mut request = facts();
    request.headers = [
        ("Authorization", "Bearer sk-secret-1"),
        ("Cookie", "session=secret-2"),
        ("X-Api-Key", "secret-3"),
        ("x-litellm-api-key", "secret-4"),
        ("X-Custom-Token", "secret-5"),
        ("x-forwarded-credentials", "secret-6"),
        ("User-Agent", "sdk/1"),
        ("x-litellm-trace-id", "trace-1"),
        ("x-region", "eu"),
        ("x-other", "hidden-value"),
    ]
    .iter()
    .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
    .collect();
    let cfg = generic_cfg(
        &h,
        json!({
            "data_categories": ["headers"],
            "forwarded_headers": ["authorization", "cookie", "x-api-key", "x-custom-token", "x-region"],
        }),
        &[],
    );
    run_with(
        h.egress.as_ref(),
        &driver,
        &cfg,
        (Mode::PreCall, &plain_input(&["a"]), &request),
    )
    .await
    .unwrap();
    let body = sent_body(&h);
    let shown = &body["request_headers"];
    for (name, value) in [
        ("user-agent", "sdk/1"),
        ("x-litellm-trace-id", "trace-1"),
        ("x-region", "eu"),
    ] {
        assert_eq!(shown[name], value, "{name}");
    }
    for name in [
        "authorization",
        "cookie",
        "x-api-key",
        "x-litellm-api-key",
        "x-custom-token",
        "x-forwarded-credentials",
        "x-other",
    ] {
        assert_eq!(shown[name], "[present]", "{name}");
    }
    let wire = body.to_string();
    for leaked in [
        "sk-secret-1",
        "secret-2",
        "secret-3",
        "secret-4",
        "secret-5",
        "secret-6",
        "hidden-value",
    ] {
        assert!(!wire.contains(leaked), "{leaked}");
    }
}

#[tokio::test]
async fn forwarding_patterns_are_bounded_and_credential_names_are_judged_normalized() {
    let h = Harness::start().await;
    let driver = GenericGuardrailApiDriver::new();
    for bad in [
        vec!["*"],
        vec!["x-*"],
        vec!["x-a*"],
        vec!["a*b"],
        vec!["x-litellm-*extra"],
        vec!["x-litellm*"],
        vec![""],
    ] {
        let cfg = generic_cfg(&h, json!({"forwarded_headers": bad}), &[]);
        assert!(driver.validate(&cfg).await.is_err(), "{bad:?}");
    }
    let good = generic_cfg(
        &h,
        json!({"forwarded_headers": ["x-stainless-*", "x-region"]}),
        &[],
    );
    assert!(driver.validate(&good).await.is_ok());

    let mut request = facts();
    request.headers = [
        ("x_api_key", "k1"),
        ("X_Auth_Info", "k2"),
        ("x-session-id", "k3"),
        ("x-my-key", "k4"),
        ("x-bearer", "k5"),
        ("x-signature", "k6"),
        ("x-region", "eu"),
    ]
    .iter()
    .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
    .collect();
    let cfg = generic_cfg(
        &h,
        json!({
            "data_categories": ["headers"],
            "forwarded_headers": ["x-session-id", "x-my-key", "x-bearer", "x-signature", "x-region"],
        }),
        &[],
    );
    run_with(
        h.egress.as_ref(),
        &driver,
        &cfg,
        (Mode::PreCall, &plain_input(&["a"]), &request),
    )
    .await
    .unwrap();
    let body = sent_body(&h);
    assert_eq!(body["request_headers"]["x-region"], "eu");
    let wire = body.to_string();
    for leaked in ["k1", "k2", "k3", "k4", "k5", "k6"] {
        assert!(!wire.contains(&format!("\"{leaked}\"")), "{leaked}");
    }
}

#[tokio::test]
async fn identity_named_headers_leave_only_with_the_identity_category() {
    let h = Harness::start().await;
    let driver = GenericGuardrailApiDriver::new();
    let mut request = facts();
    request.headers = [
        ("x-litellm-end-user-id", "eu-1"),
        ("x-litellm-customer-id", "cu-1"),
        ("x-forwarded-email", "p@example.test"),
        ("x-litellm-trace-id", "trace-1"),
        ("user-agent", "sdk/1"),
    ]
    .iter()
    .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
    .collect();
    let forwarded = ["x-forwarded-email"];
    for (declared, identity_visible) in [
        (json!(["headers"]), false),
        (json!(["headers", "identity"]), true),
    ] {
        let cfg = generic_cfg(
            &h,
            json!({"data_categories": declared, "forwarded_headers": forwarded}),
            &[],
        );
        run_with(
            h.egress.as_ref(),
            &driver,
            &cfg,
            (Mode::PreCall, &plain_input(&["a"]), &request),
        )
        .await
        .unwrap();
        let sent: Value =
            serde_json::from_slice(&h.vendor.requests().last().unwrap().body).unwrap();
        let shown = &sent["request_headers"];
        assert_eq!(shown["x-litellm-trace-id"], "trace-1");
        assert_eq!(shown["user-agent"], "sdk/1");
        for (name, value) in [
            ("x-litellm-end-user-id", "eu-1"),
            ("x-litellm-customer-id", "cu-1"),
            ("x-forwarded-email", "p@example.test"),
        ] {
            let expected = if identity_visible { value } else { "[present]" };
            assert_eq!(shown[name], expected, "{name} with {declared}");
        }
    }
}

#[tokio::test]
async fn request_data_carries_key_id_not_hash_and_email_only_with_identity() {
    let h = Harness::start().await;
    let driver = GenericGuardrailApiDriver::new();
    let request = facts();

    let cfg = generic_cfg(&h, json!({}), &[]);
    run_with(
        h.egress.as_ref(),
        &driver,
        &cfg,
        (Mode::PreCall, &plain_input(&["a"]), &request),
    )
    .await
    .unwrap();
    let data = sent_body(&h)["request_data"].clone();
    assert_eq!(data["key_id"], request.key.unwrap().to_string());
    assert_eq!(data["org_id"], request.org.unwrap().to_string());
    assert_eq!(data["team_id"], request.team.unwrap().to_string());
    assert_eq!(data.as_object().unwrap().len(), 3, "{data}");
    assert!(!data.to_string().contains("hash"));
    assert!(!data.to_string().contains("person@example.test"));

    let with_identity = generic_cfg(&h, json!({"data_categories": ["identity"]}), &[]);
    run_with(
        h.egress.as_ref(),
        &driver,
        &with_identity,
        (Mode::PreCall, &plain_input(&["a"]), &request),
    )
    .await
    .unwrap();
    let body: Value = serde_json::from_slice(&h.vendor.requests()[1].body).unwrap();
    let data = &body["request_data"];
    assert_eq!(data["user_email"], "person@example.test");
    assert_eq!(data["end_user_id"], "end-user-1");
    assert_eq!(data["user_id"], request.user.unwrap().to_string());
    assert!(!data.to_string().contains("hash"));
}

#[tokio::test]
async fn signature_header_verifies_and_stale_is_rejected() {
    let h = Harness::start().await;
    let driver = GenericGuardrailApiDriver::new();
    let cfg = generic_cfg(
        &h,
        json!({}),
        &[("hmac_secret", HMAC), ("hmac_secret_next", HMAC_NEXT)],
    );
    run(&h, &driver, &cfg, Mode::PreCall, &plain_input(&["a"]))
        .await
        .unwrap();
    let received = h.vendor.requests();
    let signatures: Vec<String> = received[0]
        .headers
        .get_all("x-litellm-signature")
        .iter()
        .map(|v| v.to_str().unwrap().to_owned())
        .collect();
    assert_eq!(signatures.len(), 2);
    let body = &received[0].body;
    for (signature, secret) in signatures.iter().zip([HMAC, HMAC_NEXT]) {
        assert_eq!(
            verify_signature(secret.as_bytes(), signature, body, NOW_SECOND, 300),
            Ok(())
        );
        assert!(signature.starts_with(&format!("t={NOW_SECOND},v1=")));
        assert_eq!(
            verify_signature(secret.as_bytes(), signature, body, NOW_SECOND + 301, 300),
            Err(WebhookSigError::Stale)
        );
        assert_eq!(
            verify_signature(secret.as_bytes(), signature, b"{}", NOW_SECOND, 300),
            Err(WebhookSigError::Mismatch)
        );
    }
    assert_eq!(
        verify_signature(HMAC.as_bytes(), &signatures[1], body, NOW_SECOND, 300),
        Err(WebhookSigError::Mismatch)
    );
    assert!(!format!("{received:?}").contains(HMAC));

    let unsigned = generic_cfg(&h, json!({}), &[]);
    run(&h, &driver, &unsigned, Mode::PreCall, &plain_input(&["a"]))
        .await
        .unwrap();
    assert!(
        h.vendor.requests()[1]
            .headers
            .get("x-litellm-signature")
            .is_none()
    );

    let before = h.vendor.requests().len();
    for broken in [
        generic_cfg(&h, json!({}), &[("hmac_secret", "")]),
        generic_cfg(&h, json!({}), &[("hmac_secret_next", HMAC_NEXT)]),
        generic_cfg(
            &h,
            json!({}),
            &[("hmac_secret", HMAC), ("hmac_secret_next", "")],
        ),
    ] {
        let verdict = run(&h, &driver, &broken, Mode::PreCall, &plain_input(&["a"])).await;
        assert_eq!(verdict, Err(DriverFailure::Error));
    }
    assert_eq!(
        h.vendor.requests().len(),
        before,
        "an unsigned body was sent"
    );
}

#[tokio::test]
async fn route_in_a_webhook_response_is_ignored() {
    let h = Harness::start().await;
    let driver = GenericGuardrailApiDriver::new();
    let cfg = generic_cfg(&h, json!({}), &[]);
    let group = ModelGroupId::new(Ulid::from_parts(77, 77)).to_string();
    assert!(!driver.capabilities().route);

    h.vendor.always(Behavior::Json(json!({
        "action": "NONE", "route": group, "model": group, "route_to": group
    })));
    let allowed = run(&h, &driver, &cfg, Mode::PreCall, &plain_input(&["a"])).await;
    assert_eq!(allowed, Ok(Verdict::Allow));

    h.vendor.always(Behavior::Json(json!({
        "action": "GUARDRAIL_INTERVENED", "texts": ["b"], "route": group, "model": group
    })));
    let rewritten = run(&h, &driver, &cfg, Mode::PreCall, &plain_input(&["a"]))
        .await
        .unwrap();
    assert!(matches!(rewritten, Verdict::Modify(_)));
}

#[tokio::test]
async fn oversized_response_is_an_error_not_a_pass() {
    let h = Harness::start().await;
    let driver = GenericGuardrailApiDriver::new();
    let cfg = generic_cfg(&h, json!({}), &[]);
    let padded = format!(
        "{{\"action\":\"NONE\",\"pad\":\"{}\"}}",
        "x".repeat(1024 * 1024)
    );
    h.vendor.always(Behavior::Raw(padded.into_bytes()));
    let verdict = run(&h, &driver, &cfg, Mode::PreCall, &plain_input(&["a"])).await;
    assert_eq!(verdict, Err(DriverFailure::Error));
}

#[tokio::test]
async fn presets_set_their_own_keys_and_refuse_each_others() {
    let h = Harness::start().await;
    let base = h.base();
    let base = base.as_str();
    let deepkeep = DeepkeepDriver::new();
    let reco = RecoDriver::new();
    let wingback = WingbackDriver::new();
    let nexus = QostodianNexusDriver::new();
    let on = json!({"allow_insecure_http": true});

    let ok = |driver: &'static str, extra: Value| {
        let mut config = json!({"api_base": base});
        config.as_object_mut().unwrap().extend(
            on.as_object()
                .unwrap()
                .iter()
                .chain(extra.as_object().unwrap())
                .map(|(k, v)| (k.clone(), v.clone())),
        );
        resolved(driver, config, &[])
    };
    assert!(deepkeep.validate(&ok("deepkeep", json!({}))).await.is_err());
    assert!(
        deepkeep
            .validate(&ok("deepkeep", json!({"firewall_id": "fw"})))
            .await
            .is_ok()
    );
    assert!(
        deepkeep
            .validate(&ok(
                "deepkeep",
                json!({"firewall_id": "fw", "tenant_id": TENANT})
            ))
            .await
            .is_err()
    );
    assert!(reco.validate(&ok("reco", json!({}))).await.is_err());
    assert!(
        reco.validate(&ok("reco", json!({"tenant_id": "not-a-uuid"})))
            .await
            .is_err()
    );
    assert!(
        reco.validate(&ok("reco", json!({"tenant_id": TENANT})))
            .await
            .is_ok()
    );
    assert!(wingback.validate(&ok("wingback", json!({}))).await.is_ok());
    assert!(
        wingback
            .validate(&ok("wingback", json!({"firewall_id": "fw"})))
            .await
            .is_err()
    );
    assert!(
        nexus
            .validate(&ok("qostodian_nexus", json!({})))
            .await
            .is_ok()
    );

    let preset_default = resolved("wingback", json!({}), &[]);
    assert!(wingback.validate(&preset_default).await.is_ok());
    let nexus_default = resolved("qostodian_nexus", json!({}), &[]);
    assert!(
        nexus.validate(&nexus_default).await.is_err(),
        "the default Nexus endpoint is plain http and needs allow_insecure_http"
    );
    let generic = GenericGuardrailApiDriver::new();
    assert!(
        generic
            .validate(&resolved("generic_guardrail_api", json!({}), &[]))
            .await
            .is_err(),
        "the generic driver has no default endpoint"
    );
}

#[tokio::test]
async fn static_headers_cannot_carry_credentials_or_replace_ours() {
    let h = Harness::start().await;
    let driver = GenericGuardrailApiDriver::new();
    for name in [
        "Authorization",
        "cookie",
        "X-API-Key",
        "x-litellm-signature",
        "Host",
    ] {
        let cfg = generic_cfg(&h, json!({"headers": {name: "v"}}), &[]);
        assert!(driver.validate(&cfg).await.is_err(), "{name}");
    }
    let cfg = generic_cfg(&h, json!({"headers": {"x-tenant": "blue"}}), &[]);
    assert!(driver.validate(&cfg).await.is_ok());
    run(&h, &driver, &cfg, Mode::PreCall, &plain_input(&["a"]))
        .await
        .unwrap();
    assert_eq!(h.vendor.requests()[0].headers["x-tenant"], "blue");
}

#[tokio::test]
async fn a_driver_that_needs_its_key_never_calls_the_vendor_without_it() {
    let h = Harness::start().await;
    let case = deepkeep_case(&h.base());
    let without = resolved(case.id, case.config.clone(), &[]);
    let verdict = run(
        &h,
        case.driver.as_ref(),
        &without,
        Mode::PreCall,
        &plain_input(&["a"]),
    )
    .await;
    assert_eq!(verdict, Err(DriverFailure::Error));
    assert!(h.vendor.requests().is_empty());

    let optional = generic_cfg(&h, json!({}), &[]);
    let driver = GenericGuardrailApiDriver::new();
    run(&h, &driver, &optional, Mode::PreCall, &plain_input(&["a"]))
        .await
        .unwrap();
    assert!(h.vendor.requests()[0].headers.get("x-api-key").is_none());
}

struct Case {
    id: &'static str,
    driver: Arc<dyn GuardrailDriver>,
    config: Value,
    secrets: Vec<(&'static str, &'static str)>,
    path: String,
    key_secret: Option<&'static str>,
    param: Option<(&'static str, &'static str)>,
}

impl Case {
    fn cfg(&self) -> ResolvedGuardrail {
        resolved(self.id, self.config.clone(), &self.secrets)
    }

    fn first_mode(&self) -> Mode {
        Mode::ALL
            .into_iter()
            .find(|mode| self.driver.supported_modes().contains(*mode))
            .unwrap()
    }
}

fn open_base(base: &Url, extra: Value) -> Value {
    let mut config = json!({ "api_base": base.as_str(), "allow_insecure_http": true });
    config
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    config
}

fn generic_case(base: &Url) -> Case {
    Case {
        id: "generic_guardrail_api",
        driver: Arc::new(GenericGuardrailApiDriver::new()),
        config: open_base(base, json!({"data_categories": ["images", "tools"]})),
        secrets: vec![("api_key", API_KEY), ("hmac_secret", HMAC)],
        path: GENERIC_PATH.to_owned(),
        key_secret: Some("api_key"),
        param: None,
    }
}

fn deepkeep_case(base: &Url) -> Case {
    Case {
        id: "deepkeep",
        driver: Arc::new(DeepkeepDriver::new()),
        config: open_base(
            base,
            json!({"firewall_id": "fw-1", "data_categories": ["images", "tools"]}),
        ),
        secrets: vec![("api_key", API_KEY)],
        path: "/api/v3/openai/beta/litellm_basic_guardrail_api".to_owned(),
        key_secret: Some("api_key"),
        param: Some(("firewall_id", "fw-1")),
    }
}

fn qostodian_case(base: &Url) -> Case {
    Case {
        id: "qostodian_nexus",
        driver: Arc::new(QostodianNexusDriver::new()),
        config: open_base(base, json!({"data_categories": ["images", "tools"]})),
        secrets: vec![("api_key", API_KEY)],
        path: GENERIC_PATH.to_owned(),
        key_secret: Some("api_key"),
        param: None,
    }
}

fn reco_case(base: &Url) -> Case {
    Case {
        id: "reco",
        driver: Arc::new(RecoDriver::new()),
        config: open_base(
            base,
            json!({"tenant_id": TENANT, "data_categories": ["images", "tools"]}),
        ),
        secrets: vec![("api_key", API_KEY)],
        path: GENERIC_PATH.to_owned(),
        key_secret: Some("api_key"),
        param: None,
    }
}

fn wingback_case(base: &Url) -> Case {
    Case {
        id: "wingback",
        driver: Arc::new(WingbackDriver::new()),
        config: open_base(
            base,
            json!({"app_id": "app-1", "data_categories": ["images", "tools"]}),
        ),
        secrets: vec![("integration_api_key", API_KEY)],
        path: GENERIC_PATH.to_owned(),
        key_secret: Some("integration_api_key"),
        param: Some(("wingback_app_id", "app-1")),
    }
}

async fn contract_request_construction(make: fn(&Url) -> Case) {
    let h = Harness::start().await;
    let case = make(&h.base());
    let mode = case.first_mode();
    assert_eq!(case.driver.name(), case.id);
    run(
        &h,
        case.driver.as_ref(),
        &case.cfg(),
        mode,
        &plain_input(&["hello"]),
    )
    .await
    .unwrap();
    let received = h.vendor.requests();
    assert_eq!(received[0].path, case.path);
    let body = sent_body(&h);
    assert_eq!(body["schema_version"], 1);
    assert_eq!(body["input_type"], "request");
    assert_eq!(body["mode"], mode.name());
    assert_eq!(body["guardrail"], case.id);
    assert_eq!(body["texts"], json!(["hello"]));
    assert_eq!(
        body["request_data"]["key_id"],
        facts().key.unwrap().to_string()
    );
    if let Some((param, value)) = case.param {
        assert_eq!(body["additional_provider_specific_params"][param], value);
    }
    if let Some(secret) = case.key_secret {
        let expected = case
            .secrets
            .iter()
            .find(|(name, _)| *name == secret)
            .unwrap()
            .1;
        assert_eq!(received[0].headers["x-api-key"], expected);
    }
    if case.id == "reco" {
        assert_eq!(received[0].headers["x-reco-tenant-id"], TENANT);
    }
}

fn inspected(key: &str) -> &str {
    if key == "mcp" { "mcp_args" } else { key }
}

async fn contract_modes_and_inspects(make: fn(&Url) -> Case) {
    let h = Harness::start().await;
    let case = make(&h.base());
    let entry = manifest_entry(case.id);
    for mode in Mode::ALL {
        assert_eq!(
            case.driver.supported_modes().contains(mode),
            entry.supported_modes.iter().any(|name| name == mode.name()),
            "{}",
            mode.name()
        );
    }
    let caps = case.driver.capabilities();
    for (flag, name) in [
        (caps.block, "block"),
        (caps.mask, "mask"),
        (caps.modify, "modify"),
        (caps.route, "route"),
        (caps.flag, "flag"),
        (caps.reversible_mask, "reversible_mask"),
        (caps.stream_incremental, "stream_incremental"),
        (caps.adds_tools, "adds_tools"),
    ] {
        assert_eq!(flag, entry.capabilities.iter().any(|c| c == name), "{name}");
    }
    for mode in Mode::ALL
        .into_iter()
        .filter(|mode| case.driver.supported_modes().contains(*mode))
    {
        h.vendor.always(Behavior::Json(json!({"action": "NONE"})));
        run(&h, case.driver.as_ref(), &case.cfg(), mode, &full_input())
            .await
            .unwrap();
        let body: Value =
            serde_json::from_slice(&h.vendor.requests().last().unwrap().body).unwrap();
        let carried: Vec<&str> = body
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .filter(|key| {
                [
                    "texts",
                    "images",
                    "tools",
                    "tool_calls",
                    "structured_messages",
                    "mcp",
                ]
                .contains(key)
            })
            .map(inspected)
            .collect();
        let is_mcp = matches!(
            mode,
            Mode::PreMcpCall | Mode::DuringMcpCall | Mode::PostMcpCall
        );
        for item in &entry.inspects {
            assert_eq!(
                carried.contains(&item.as_str()),
                item != "mcp_args" || is_mcp,
                "{item} in {}",
                mode.name()
            );
        }
        for key in &carried {
            assert!(entry.inspects.iter().any(|item| item == key), "{key}");
        }
    }
}

async fn contract_block_verdict(make: fn(&Url) -> Case) {
    let h = Harness::start().await;
    let case = make(&h.base());
    h.vendor.always(Behavior::Json(json!({
        "action": "BLOCKED", "blocked_reason": "policy",
        "categories": ["pii"], "score": 0.9,
        "entities": [{"type": "EMAIL", "count": 2, "text": "leak@example.test"}],
        "matched_text": "leak@example.test", "texts": ["leak@example.test"]
    })));
    let verdict = run(
        &h,
        case.driver.as_ref(),
        &case.cfg(),
        case.first_mode(),
        &plain_input(&["mail leak@example.test"]),
    )
    .await
    .unwrap();
    let Verdict::Block(blocked) = &verdict else {
        panic!("expected a block, got {verdict:?}");
    };
    assert_eq!(blocked.reason, "policy");
    assert_eq!(blocked.guardrail, case.id);
    assert_eq!(blocked.categories.len(), 1);
    assert_eq!(blocked.categories[0].as_str(), "pii");
    let detection = blocked.detection.as_ref().unwrap();
    assert_eq!(detection.entities[0].entity_type.as_str(), "EMAIL");
    assert_eq!(detection.entities[0].count, 2);
    assert!(matches!(
        blocked.presentation,
        BlockPresentation::Error { .. }
    ));
    assert!(!format!("{verdict:?}").contains("leak@example.test"));
}

async fn contract_modify_inside_inspected_positions(make: fn(&Url) -> Case) {
    let h = Harness::start().await;
    let case = make(&h.base());
    let input = plain_input(&["one", "two"]);
    h.vendor.always(Behavior::Json(
        json!({"action": "GUARDRAIL_INTERVENED", "texts": ["one", "TWO"]}),
    ));
    let verdict = run(
        &h,
        case.driver.as_ref(),
        &case.cfg(),
        case.first_mode(),
        &input,
    )
    .await
    .unwrap();
    assert_eq!(
        is_edit_of(verdict),
        vec![("/messages/1/content".to_owned(), "TWO".to_owned())]
    );
    for answer in [
        json!({"action": "GUARDRAIL_INTERVENED", "texts": ["one", "TWO", "three"]}),
        json!({"action": "GUARDRAIL_INTERVENED", "texts": ["ONE"]}),
        json!({"action": "GUARDRAIL_INTERVENED", "texts": "ONE"}),
        json!({"action": "GUARDRAIL_INTERVENED", "texts": ["one", 2]}),
    ] {
        h.vendor.always(Behavior::Json(answer.clone()));
        let verdict = run(
            &h,
            case.driver.as_ref(),
            &case.cfg(),
            case.first_mode(),
            &input,
        )
        .await;
        assert_eq!(verdict, Err(DriverFailure::Error), "{answer}");
    }
}

async fn contract_unreachable_and_error(make: fn(&Url) -> Case) {
    let h = Harness::start().await;
    let case = make(&h.base());
    let input = plain_input(&["a"]);
    for status in [502, 503, 504] {
        h.vendor.always(Behavior::Status(status));
        let verdict = run(
            &h,
            case.driver.as_ref(),
            &case.cfg(),
            case.first_mode(),
            &input,
        )
        .await;
        assert_eq!(verdict, Err(DriverFailure::Unreachable), "{status}");
    }
    for status in [400, 401, 403, 404, 429, 500, 501] {
        h.vendor.always(Behavior::Status(status));
        let verdict = run(
            &h,
            case.driver.as_ref(),
            &case.cfg(),
            case.first_mode(),
            &input,
        )
        .await;
        assert_eq!(verdict, Err(DriverFailure::Error), "{status}");
    }
    h.vendor.always(Behavior::Truncated);
    let cut = run(
        &h,
        case.driver.as_ref(),
        &case.cfg(),
        case.first_mode(),
        &input,
    )
    .await;
    assert_eq!(cut, Err(DriverFailure::Unreachable));

    let gone = Harness::start().await;
    let dead = make(&gone.base());
    let egress = Arc::clone(&gone.egress);
    drop(gone);
    let verdict = run_with(
        egress.as_ref(),
        dead.driver.as_ref(),
        &dead.cfg(),
        (dead.first_mode(), &input, &facts()),
    )
    .await;
    assert_eq!(verdict, Err(DriverFailure::Unreachable));
}

async fn contract_unknown_or_malformed_verdict(make: fn(&Url) -> Case) {
    let h = Harness::start().await;
    let case = make(&h.base());
    let input = plain_input(&["a"]);
    let wrong = [
        Behavior::Json(json!({"action": "ALLOW"})),
        Behavior::Json(json!({"action": "none"})),
        Behavior::Json(json!({"action": null})),
        Behavior::Json(json!({"action": 1})),
        Behavior::Json(json!({"blocked_reason": "x"})),
        Behavior::Json(json!({})),
        Behavior::Json(json!([])),
        Behavior::Json(json!("NONE")),
        Behavior::Json(json!({"action": "GUARDRAIL_INTERVENED"})),
        Behavior::Raw(b"<html>ok</html>".to_vec()),
        Behavior::Raw(Vec::new()),
    ];
    for behavior in wrong {
        h.vendor.always(behavior.clone());
        let verdict = run(
            &h,
            case.driver.as_ref(),
            &case.cfg(),
            case.first_mode(),
            &input,
        )
        .await;
        assert_eq!(verdict, Err(DriverFailure::Error), "{behavior:?}");
    }
}

async fn contract_secrets_stay_secret(make: fn(&Url) -> Case) {
    let h = Harness::start().await;
    let mut case = make(&h.base());
    case.secrets.push(("hmac_secret", HMAC));
    let cfg = case.cfg();
    let input = plain_input(&["a"]);
    let secrets: Vec<&str> = case.secrets.iter().map(|(_, value)| *value).collect();
    let mut seen = vec![format!("{cfg:?}")];
    for status in [400, 503] {
        h.vendor.always(Behavior::Status(status));
        let verdict = run(&h, case.driver.as_ref(), &cfg, case.first_mode(), &input).await;
        seen.push(format!("{verdict:?}"));
    }
    let broken = ResolvedGuardrail {
        config: json!({"api_base": 5, "allow_insecure_http": true}),
        ..case.cfg()
    };
    seen.push(format!("{:?}", case.driver.validate(&broken).await));
    let wrong_key = resolved(case.id, case.config.clone(), &[("api_key", "line\nbreak")]);
    seen.push(format!(
        "{:?}",
        run(
            &h,
            case.driver.as_ref(),
            &wrong_key,
            case.first_mode(),
            &input
        )
        .await
    ));
    for secret in secrets.into_iter().chain(["line\nbreak"]) {
        for output in &seen {
            assert!(!output.contains(secret), "{secret} leaked in {output}");
        }
    }
}

async fn contract_scan_scope_flags(make: fn(&Url) -> Case) {
    let h = Harness::start().await;
    let case = make(&h.base());
    let scan = json!({
        "latest_role_message_only": true, "only_scan_new_messages": false,
        "skip_system_message": true, "skip_tool_message": true,
        "scan_only_tool_results": false, "inspect_embeddings": false,
        "max_input_chars": 20_000, "on_oversize": "evaluate_prefix",
        "skip_unscannable_attachments": true, "stream_scope": "both",
        "logging_only_scope": "input", "sticky_session_routing": false,
        "in_spend": false
    });
    let mut config = case.config.clone();
    config
        .as_object_mut()
        .unwrap()
        .extend(scan.as_object().unwrap().clone());
    let cfg = resolved(case.id, config.clone(), &case.secrets);
    assert!(ScanScope::from_params(&config).is_ok());
    assert!(case.driver.validate(&cfg).await.is_ok());
    run(
        &h,
        case.driver.as_ref(),
        &cfg,
        case.first_mode(),
        &plain_input(&["a"]),
    )
    .await
    .unwrap();

    let mut typo = case.config.clone();
    typo.as_object_mut()
        .unwrap()
        .insert("max_input_chars_typo".to_owned(), json!(1));
    let cfg = resolved(case.id, typo, &case.secrets);
    assert!(case.driver.validate(&cfg).await.is_err());
}

macro_rules! contract {
    ($module:ident, $case:path) => {
        mod $module {
            use super::*;

            #[tokio::test]
            async fn request_construction_matches_manifest() {
                contract_request_construction($case).await;
            }

            #[tokio::test]
            async fn modes_and_inspects_match_the_manifest() {
                contract_modes_and_inspects($case).await;
            }

            #[tokio::test]
            async fn block_verdict_maps_to_block_with_categories_only() {
                contract_block_verdict($case).await;
            }

            #[tokio::test]
            async fn mask_or_modify_stays_inside_inspected_positions() {
                contract_modify_inside_inspected_positions($case).await;
            }

            #[tokio::test]
            async fn unreachable_and_error_classification() {
                contract_unreachable_and_error($case).await;
            }

            #[tokio::test]
            async fn unknown_or_malformed_verdict_is_a_failure_not_allow() {
                contract_unknown_or_malformed_verdict($case).await;
            }

            #[tokio::test]
            async fn secrets_absent_from_debug_error_and_logs() {
                contract_secrets_stay_secret($case).await;
            }

            #[tokio::test]
            async fn scan_scope_flags_are_honored() {
                contract_scan_scope_flags($case).await;
            }
        }
    };
}

mod contract {
    use super::*;

    contract!(generic_guardrail_api, generic_case);
    contract!(deepkeep, deepkeep_case);
    contract!(qostodian_nexus, qostodian_case);
    contract!(reco, reco_case);
    contract!(wingback, wingback_case);
}

mod live {
    use litellm_test_suite::fake_guardrail_vendor::PublicEgressProvider;
    use litellm_test_suite::live::require;

    use super::*;

    async fn live_roundtrip(
        test: &str,
        vars: &[&str],
        driver: Arc<dyn GuardrailDriver>,
        build: impl FnOnce(&BTreeMap<String, String>) -> ResolvedGuardrail,
    ) {
        let Some(env) = require(test, vars).unwrap() else {
            return;
        };
        let cfg = build(&env);
        let input = plain_input(&["What is the capital of France?"]);
        let endpoint = Url::parse(
            cfg.config["api_base"]
                .as_str()
                .or_else(|| {
                    litellm_domain::guardrails::driver_kind::DriverKind::from_name(&cfg.driver)
                        .and_then(|kind| kind.default_api_base())
                })
                .unwrap(),
        )
        .unwrap();
        let egress = PublicEgressProvider
            .egress_for(&IntegrationScope::Global, &endpoint, None)
            .unwrap();
        let verdict = run_with(
            egress.as_ref(),
            driver.as_ref(),
            &cfg,
            (Mode::PreCall, &input, &facts()),
        )
        .await;
        assert!(
            verdict.is_ok(),
            "the vendor answer was not a verdict: {verdict:?}"
        );
    }

    fn insecure_if_http(base: &str) -> bool {
        base.starts_with("http://")
    }

    #[tokio::test]
    async fn deepkeep_roundtrip() {
        live_roundtrip(
            &litellm_test_suite::test_id!(),
            &[
                "LITELLM_TEST_DEEPKEEP_API_BASE",
                "LITELLM_TEST_DEEPKEEP_API_KEY",
                "LITELLM_TEST_DEEPKEEP_FIREWALL_ID",
            ],
            Arc::new(DeepkeepDriver::new()),
            |env| {
                let base = &env["LITELLM_TEST_DEEPKEEP_API_BASE"];
                resolved(
                    "deepkeep",
                    json!({
                        "api_base": base,
                        "allow_insecure_http": insecure_if_http(base),
                        "firewall_id": env["LITELLM_TEST_DEEPKEEP_FIREWALL_ID"],
                    }),
                    &[("api_key", &env["LITELLM_TEST_DEEPKEEP_API_KEY"])],
                )
            },
        )
        .await;
    }

    #[tokio::test]
    async fn reco_roundtrip() {
        live_roundtrip(
            &litellm_test_suite::test_id!(),
            &["LITELLM_TEST_RECO_API_BASE", "LITELLM_TEST_RECO_TENANT_ID"],
            Arc::new(RecoDriver::new()),
            |env| {
                let base = &env["LITELLM_TEST_RECO_API_BASE"];
                resolved(
                    "reco",
                    json!({
                        "api_base": base,
                        "allow_insecure_http": insecure_if_http(base),
                        "tenant_id": env["LITELLM_TEST_RECO_TENANT_ID"],
                    }),
                    &[],
                )
            },
        )
        .await;
    }

    #[tokio::test]
    async fn wingback_roundtrip() {
        live_roundtrip(
            &litellm_test_suite::test_id!(),
            &["LITELLM_TEST_WINGBACK_API_KEY"],
            Arc::new(WingbackDriver::new()),
            |env| {
                resolved(
                    "wingback",
                    json!({}),
                    &[("integration_api_key", &env["LITELLM_TEST_WINGBACK_API_KEY"])],
                )
            },
        )
        .await;
    }

    #[tokio::test]
    async fn qostodian_nexus_roundtrip() {
        live_roundtrip(
            &litellm_test_suite::test_id!(),
            &["LITELLM_TEST_QOSTODIAN_API_BASE"],
            Arc::new(QostodianNexusDriver::new()),
            |env| {
                let base = &env["LITELLM_TEST_QOSTODIAN_API_BASE"];
                resolved(
                    "qostodian_nexus",
                    json!({"api_base": base, "allow_insecure_http": insecure_if_http(base)}),
                    &[],
                )
            },
        )
        .await;
    }
}
