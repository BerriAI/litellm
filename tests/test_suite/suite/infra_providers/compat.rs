//! Task 11b: the compat adapter's request direction, the six built-in specs and their hooks. Every
//! upstream is local: a `FaultProxy` that records the request and resets (D2), a closed port, or the
//! HTTP fixture. Client requests are written here; no provider response is fabricated.

use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use bytes::Bytes;
use ipnet::IpNet;
use litellm_domain::cost::catalog::{CatalogDocument, CatalogEntry, parse_document};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, DeploymentId, ModelGroupId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint, UnsupportedPolicy};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::adapter::{CompatAdapter, CompatDeps};
use litellm_infra_providers_compat::params::{apply, to_upstream_json};
use litellm_infra_providers_compat::quirks::{
    CompatQuirks, MAGISTRAL_REASONING_PROMPT, QuirkCx, QuirkError, QuirkRegistry, QuirkReport,
    UpstreamRequest, builtin_registry,
};
use litellm_infra_providers_compat::spec::{
    Family, KnownIds, ProviderSpec, ServerTools, SpecProtocol, StreamUsage, ValidatedSpec,
    spec_hash,
};
use litellm_infra_providers_compat::validate::{SpecSet, validate};
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, ChatProvider, CompletionProvider, CostBoundProvider, DeploymentView, EmbeddingsProvider,
    FrozenBody, FrozenRequest, MessagesProvider, ModelListingProvider, PriceLookup, Protocol,
    ProtocolSet, ProviderId, ResolvedCredentials, ResponsesProvider, UpstreamError,
};
use litellm_protocol::{chat, completions, embeddings, messages, responses};
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_test_suite::http_fixture::HttpFixture;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

const KEY: &str = "test-key";
const PART_D_QUIRKS: [&str; 17] = [
    "bigmodel",
    "chatgpt",
    "deepinfra",
    "docker_model_runner",
    "friendliai",
    "github_copilot",
    "heroku",
    "hosted_vllm",
    "modelscope",
    "moonshot",
    "ovhcloud",
    "perplexity",
    "sambanova",
    "snowflake",
    "tencent",
    "text-completion-codestral",
    "zai",
];

const IDS: [&str; 6] = [
    "mistral",
    "deepseek",
    "xai",
    "groq",
    "fireworks_ai",
    "together_ai",
];

fn catalog() -> &'static CatalogDocument {
    static DOC: OnceLock<CatalogDocument> = OnceLock::new();
    DOC.get_or_init(|| {
        let bytes = std::fs::read(litellm_test_suite::catalog_path()).unwrap();
        parse_document(&bytes).unwrap()
    })
}

/// Prices from the real catalog JSON (the production `PriceLookup` is Task 21's).
struct RealCatalog;

impl PriceLookup for RealCatalog {
    fn model(&self, _: &PriceVersion, _: &ProviderId, model: &str) -> Option<Arc<CatalogEntry>> {
        catalog().entry(model).cloned().map(Arc::new)
    }
}

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> jiff::Timestamp {
        "2026-11-03T02:00:00Z".parse().unwrap()
    }
}

fn loopback() -> UrlPolicy {
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    UrlPolicy::with_allowed(vec![net])
}

fn deps(quirks: &'static QuirkRegistry) -> CompatDeps {
    CompatDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        quirks,
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        estimate_margin_permille: 100,
        ids: Arc::new(litellm_app::UlidGen),
    }
}

const TOKENIZERS: [&str; 2] = litellm_infra_providers_openai::adapter::TOKENIZERS;
static NATIVE_QUIRKS: &QuirkRegistry = &litellm_infra_providers_openai::QUIRKS;

fn registry_of(id: &str) -> &'static QuirkRegistry {
    if builtin_registry().contains_key(id) {
        builtin_registry()
    } else {
        NATIVE_QUIRKS
    }
}

fn builtins() -> &'static SpecSet {
    static SET: OnceLock<SpecSet> = OnceLock::new();
    SET.get_or_init(|| SpecSet::builtin(&TOKENIZERS, NATIVE_QUIRKS).unwrap())
}

fn builtin(id: &str) -> Arc<ValidatedSpec> {
    Arc::clone(builtins().get(id).unwrap())
}

fn adapter(id: &str) -> CompatAdapter {
    CompatAdapter::new(deps(builtin_registry()), builtin(id)).unwrap()
}

fn row(provider: &str, base_url: &str, model: &str, params: DeploymentParams) -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: None,
        provider: provider.to_owned(),
        endpoint: Endpoint::Url {
            base_url: Url::parse(base_url).unwrap(),
        },
        upstream_model: model.to_owned(),
        protocol: None,
        weight: 1,
        region: None,
        tags: Vec::new(),
        params,
        credential_id: None,
        enabled: true,
        version: 1,
        rpm: None,
        tpm: None,
        ptu_count: None,
        cost_per_ptu_per_hour: None,
        subscription_account: None,

        lar1_type: None,
    }
}

fn base_of(row: &DeploymentRow) -> Url {
    match &row.endpoint {
        Endpoint::Url { base_url } => base_url.clone(),
        Endpoint::K8sService(_) => panic!("url endpoints only"),
    }
}

enum Body {
    Chat(chat::Request),
    Completions(completions::Request),
    Responses(responses::Request),
    Messages(messages::Request),
    Embeddings(embeddings::Request),
}

fn chat_req(body: Value) -> Body {
    Body::Chat(serde_json::from_str(&body.to_string()).unwrap())
}

fn completions_req(body: Value) -> Body {
    Body::Completions(serde_json::from_str(&body.to_string()).unwrap())
}

fn responses_req(body: Value) -> Body {
    Body::Responses(serde_json::from_str(&body.to_string()).unwrap())
}

fn messages_req(body: Value) -> Body {
    Body::Messages(serde_json::from_str(&body.to_string()).unwrap())
}

fn embeddings_req(body: Value) -> Body {
    Body::Embeddings(serde_json::from_str(&body.to_string()).unwrap())
}

fn call<'a, R>(
    request: R,
    deployment: &'a DeploymentView<'a>,
    credentials: &'a ResolvedCredentials,
    span: &'a tracing::Span,
) -> Call<'a, R> {
    Call {
        request,
        deployment,
        credentials,
        timeouts: Timeouts::default(),
        request_budget: Instant::now() + Duration::from_secs(60),
        cancel: CancellationToken::new(),
        span,
        attempt_index: 0,
        session_id: None,
        client_headers: litellm_ports::provider::ClientHeaders::default(),
    }
}

async fn send(
    adapter: &CompatAdapter,
    row: &DeploymentRow,
    body: Body,
) -> Result<(), UpstreamError> {
    let base = base_of(row);
    let view = DeploymentView {
        row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let protocol = match &body {
        Body::Chat(_) => SpecProtocol::Chat,
        Body::Completions(_) => SpecProtocol::TextCompletion,
        Body::Responses(_) => SpecProtocol::Responses,
        Body::Messages(_) => SpecProtocol::Messages,
        Body::Embeddings(_) => SpecProtocol::Embeddings,
    };
    let creds = adapter
        .credentials_for(Some(protocol), &SecretValue::new(KEY))
        .unwrap();
    let span = tracing::Span::none();
    match body {
        Body::Chat(req) => adapter
            .chat(call(req, &view, &creds, &span))
            .await
            .map(|_| ()),
        Body::Completions(req) => adapter
            .complete(call(req, &view, &creds, &span))
            .await
            .map(|_| ()),
        Body::Responses(req) => adapter
            .responses(call(req, &view, &creds, &span))
            .await
            .map(|_| ()),
        Body::Messages(req) => adapter
            .messages(call(req, &view, &creds, &span))
            .await
            .map(|_| ()),
        Body::Embeddings(req) => adapter
            .embed(call(req, &view, &creds, &span))
            .await
            .map(|_| ()),
    }
}

/// One request as it reached the wire.
struct Sent {
    head: String,
    body: Value,
}

fn parsed(raw: &Bytes) -> Sent {
    let text = std::str::from_utf8(raw).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    Sent {
        head: head.to_owned(),
        body: serde_json::from_str(body).unwrap(),
    }
}

fn unused_target() -> SocketAddr {
    "127.0.0.1:9".parse().unwrap()
}

/// Sends `body` through the adapter of `id` to a proxy that records it and resets.
async fn capture_with(
    adapter: &CompatAdapter,
    id: &str,
    model: &str,
    params: DeploymentParams,
    body: Body,
) -> (Result<(), UpstreamError>, Vec<Sent>) {
    let proxy = FaultProxy::start(unused_target(), Fault::CaptureThenReset)
        .await
        .unwrap();
    let row = row(id, &format!("http://{}/v1", proxy.addr()), model, params);
    let result = send(adapter, &row, body).await;
    (
        result,
        proxy.captured_requests().iter().map(parsed).collect(),
    )
}

async fn capture(id: &str, model: &str, body: Body) -> (Result<(), UpstreamError>, Vec<Sent>) {
    capture_with(&adapter(id), id, model, DeploymentParams::default(), body).await
}

/// The one upstream request of a call that the proxy then reset.
async fn sent(id: &str, model: &str, body: Body) -> Sent {
    let (result, mut requests) = capture(id, model, body).await;
    let err = result.unwrap_err();
    assert_eq!(
        (err.class, err.sent),
        (UpstreamErrorClass::Connection, true),
        "{err:?}"
    );
    assert_eq!(requests.len(), 1);
    requests.remove(0)
}

/// A call refused before anything was sent.
async fn refused(id: &str, model: &str, body: Body) -> UpstreamError {
    let (result, requests) = capture(id, model, body).await;
    assert!(requests.is_empty(), "nothing may reach the upstream");
    let err = result.unwrap_err();
    assert!(!err.sent, "{err:?}");
    err
}

#[test]
fn builtin_specs_validate() {
    let set = builtins();
    let ids: BTreeSet<&str> = set
        .iter()
        .filter(|s| s.spec().family == Family::CompatQuirks)
        .map(|s| s.spec().id.as_str())
        .collect();
    let expected: BTreeSet<&str> = IDS.into_iter().chain(PART_D_QUIRKS).collect();
    assert_eq!(ids, expected);
    assert_eq!(builtin_registry().len(), expected.len());
    for (id, text) in BUILTIN_SPECS.iter().filter(|(id, _)| IDS.contains(id)) {
        let spec = set.get(id).unwrap();
        assert_eq!(spec.spec().family, Family::CompatQuirks);
        assert_eq!(spec.spec().quirks.as_deref(), Some(*id));
        let canonical = spec.spec().canonical_toml().unwrap();
        assert_eq!(spec.hash(), spec_hash(&canonical), "{id}");
        let again = validate(
            ProviderSpec::from_toml(text).unwrap(),
            &KnownIds::default(),
            &TOKENIZERS,
            registry_of(id),
        )
        .unwrap();
        assert_eq!(again.hash(), spec.hash(), "{id}: the hash is stable");
        let reparsed = validate(
            ProviderSpec::from_toml(&canonical).unwrap(),
            &KnownIds::default(),
            &TOKENIZERS,
            registry_of(id),
        )
        .unwrap();
        assert_eq!(
            reparsed.hash(),
            spec.hash(),
            "{id}: the canonical text hashes the same"
        );
        assert!(IDS.contains(id) <= !spec.unboundable(), "{id}");
    }
    let stored = set.stored();
    assert_eq!(stored.len(), BUILTIN_SPECS.len());
    for row in &stored {
        assert_eq!(row.spec_hash, set.get(&row.spec_id).unwrap().hash());
    }
}

#[test]
fn builtin_cost_bounds_follow_the_matrix() {
    let cap = |id: &str, p: SpecProtocol| builtin(id).output_cap_param(p).map(str::to_owned);
    assert_eq!(
        cap("xai", SpecProtocol::Chat).as_deref(),
        Some("max_completion_tokens")
    );
    assert_eq!(
        cap("xai", SpecProtocol::Responses).as_deref(),
        Some("max_output_tokens")
    );
    assert_eq!(
        cap("groq", SpecProtocol::Chat).as_deref(),
        Some("max_completion_tokens")
    );
    for id in ["mistral", "deepseek", "fireworks_ai", "together_ai"] {
        assert_eq!(
            cap(id, SpecProtocol::Chat).as_deref(),
            Some("max_tokens"),
            "{id}"
        );
    }
    for id in ["fireworks_ai", "together_ai"] {
        assert_eq!(
            cap(id, SpecProtocol::TextCompletion).as_deref(),
            Some("max_tokens"),
            "{id}"
        );
    }
    let reasoning_counted: BTreeSet<&str> = IDS
        .into_iter()
        .filter(|id| builtin(id).spec().cost_bound.reasoning_in_cap)
        .collect();
    assert_eq!(reasoning_counted, BTreeSet::from(["together_ai"]));
    let no_server_tools: BTreeSet<&str> = IDS
        .into_iter()
        .filter(|id| builtin(id).spec().cost_bound.server_tools == ServerTools::None)
        .collect();
    assert_eq!(
        no_server_tools,
        BTreeSet::from(["deepseek", "fireworks_ai", "together_ai"])
    );
    let declared = |id: &str| builtin(id).declared();
    assert!(declared("fireworks_ai").contains(Protocol::TextCompletion));
    assert!(declared("together_ai").contains(Protocol::TextCompletion));
    assert!(declared("xai").contains(Protocol::Responses));
    assert!(declared("deepseek").contains(Protocol::Messages));
}

fn price_version() -> PriceVersion {
    PriceVersion {
        catalog: CatalogVersionId::new(Ulid::new()),
        overrides: OverridesRevision(1),
    }
}

fn frozen(body: FrozenBody) -> FrozenRequest {
    FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body,
        raw: Bytes::new(),
        input_tokens: None,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    }
}

#[test]
fn deepseek_messages_cap_is_unboundable_while_chat_is_bounded() {
    let adapter = adapter("deepseek");
    let row = row(
        "deepseek",
        "https://api.deepseek.com",
        "deepseek/deepseek-chat",
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let chat: chat::Request =
        serde_json::from_str(r#"{"model":"m","messages":[],"max_tokens":40}"#).unwrap();
    assert!(
        adapter
            .bound(&view, &frozen(FrozenBody::Chat(chat)), &price_version())
            .is_ok()
    );
    let msg: messages::Request =
        serde_json::from_str(r#"{"model":"m","max_tokens":40,"messages":[]}"#).unwrap();
    let err = adapter
        .bound(&view, &frozen(FrozenBody::Messages(msg)), &price_version())
        .unwrap_err();
    assert_eq!(
        (err.unit, err.reason),
        ("output_text", "output_cap_not_enforced")
    );
}

#[tokio::test]
async fn spec_matrix_parameterized() {
    for id in IDS {
        let spec = builtin(id);
        let cap = spec
            .output_cap_param(SpecProtocol::Chat)
            .unwrap()
            .to_owned();
        let body = chat_req(json!({
            "model": "client-name",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 50,
            "temperature": 0.5,
            "stream": true,
        }));
        let request = sent(id, "upstream-model", body).await;
        let wire = &request.body;
        let model = if id == "fireworks_ai" {
            "accounts/fireworks/models/upstream-model"
        } else {
            "upstream-model"
        };
        assert_eq!(wire["model"], model, "{id}");
        assert_eq!(wire[cap.as_str()], 50, "{id}: the cap goes out as {cap}");
        let other = if cap == "max_tokens" {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        assert!(wire.get(other).is_none(), "{id}: only one cap field");
        assert_eq!(wire["temperature"], 0.5, "{id}");
        assert_eq!(wire["stream"], true, "{id}");
        let injects = spec.spec().protocols.stream_usage(SpecProtocol::Chat)
            == Some(StreamUsage::StreamOptions);
        assert_eq!(
            wire.pointer("/stream_options/include_usage") == Some(&json!(true)),
            injects,
            "{id}: include_usage only where the spec reads streamed usage"
        );
        let head = request.head.to_ascii_lowercase();
        let path = spec.spec().endpoint.paths.path(SpecProtocol::Chat);
        assert!(
            head.starts_with(&format!("post /v1{path} http/1.1")),
            "{id}: {head}"
        );
        assert!(
            head.contains(&format!("authorization: bearer {KEY}")),
            "{id}"
        );
        assert!(head.contains("content-type: application/json"), "{id}");
    }
}

#[tokio::test]
async fn unsupported_params_follow_the_deployment_policy() {
    let body = || chat_req(json!({"model": "m", "messages": [], "logit_bias": {"1": 1}}));
    let err = refused("mistral", "mistral-small-latest", body()).await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
    let drop = DeploymentParams {
        unsupported_params: UnsupportedPolicy::Drop,
        ..DeploymentParams::default()
    };
    let (_, requests) = capture_with(
        &adapter("mistral"),
        "mistral",
        "mistral-small-latest",
        drop,
        body(),
    )
    .await;
    assert!(requests[0].body.get("logit_bias").is_none());
    let seeded = sent(
        "mistral",
        "mistral-small-latest",
        chat_req(json!({"model": "m", "messages": [], "seed": 7})),
    )
    .await;
    assert_eq!(seeded.body["random_seed"], 7, "spec rename");
    assert!(seeded.body.get("seed").is_none());
}

#[tokio::test]
async fn deployment_removing_the_cap_is_refused() {
    let params = DeploymentParams {
        params_remove: BTreeSet::from(["max_completion_tokens".to_owned()]),
        ..DeploymentParams::default()
    };
    let body = chat_req(json!({"model": "m", "messages": [], "max_tokens": 5}));
    let (result, requests) = capture_with(
        &adapter("mistral"),
        "mistral",
        "mistral-small-latest",
        params,
        body,
    )
    .await;
    assert!(requests.is_empty());
    let err = result.unwrap_err();
    assert_eq!((err.class, err.sent), (UpstreamErrorClass::Server, false));
}

#[tokio::test]
async fn connection_refused_through_adapter() {
    let port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    };
    let row = row(
        "groq",
        &format!("http://127.0.0.1:{port}/v1"),
        "llama-3.3-70b-versatile",
        DeploymentParams::default(),
    );
    let body = chat_req(json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}));
    let err = send(&adapter("groq"), &row, body).await.unwrap_err();
    assert_eq!(err.class, UpstreamErrorClass::Connection);
    assert!(!err.sent);
    assert_eq!(err.status, None);
}

#[tokio::test]
async fn outbound_body_via_fault_proxy() {
    let text = json!({
        "model": "client-name",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        "max_tokens": 64,
        "top_p": 0.9,
        "user": "u-1",
    })
    .to_string();
    let request = sent(
        "xai",
        "grok-3",
        chat_req(serde_json::from_str(&text).unwrap()),
    )
    .await;
    let spec = builtin("xai");
    let mut expected: chat::Request = serde_json::from_str(&text).unwrap();
    expected.model = "grok-3".to_owned();
    let d = DeploymentParams::default();
    let flags = litellm_ports::provider::ModelFlags::default();
    let matrix = spec.param_matrix(SpecProtocol::Chat, "grok-3", &d, flags);
    let report = apply(
        &spec,
        "grok-3",
        &mut expected,
        &d,
        &matrix,
        UnsupportedPolicy::Reject,
        flags,
    )
    .unwrap();
    let expected: Value =
        serde_json::from_slice(&to_upstream_json(&expected, &report).unwrap()).unwrap();
    assert_eq!(request.body, expected);
    assert_eq!(request.body["max_completion_tokens"], 64);
}

#[tokio::test]
async fn responses_are_never_stored_upstream() {
    let request = sent(
        "xai",
        "grok-4",
        responses_req(json!({"model": "m", "input": "hi", "store": true, "max_output_tokens": 9})),
    )
    .await;
    assert_eq!(request.body["store"], false);
    assert_eq!(request.body["max_output_tokens"], 9);
    assert!(request.head.starts_with("POST /v1/responses "));
}

#[tokio::test]
async fn other_protocols_reach_their_paths() {
    let tc = sent(
        "fireworks_ai",
        "llama-v3p1-8b-instruct",
        completions_req(json!({"model": "m", "prompt": "a", "max_tokens": 3})),
    )
    .await;
    assert!(tc.head.starts_with("POST /v1/completions "));
    let emb = sent(
        "together_ai",
        "BAAI/bge-large-en-v1.5",
        embeddings_req(json!({"model": "m", "input": "a"})),
    )
    .await;
    assert!(emb.head.starts_with("POST /v1/embeddings "));
    assert_eq!(emb.body["model"], "BAAI/bge-large-en-v1.5");
    let msg = sent(
        "deepseek",
        "deepseek-chat",
        messages_req(
            json!({"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}),
        ),
    )
    .await;
    assert!(msg.head.starts_with("POST /v1/anthropic/v1/messages "));
    assert_eq!(msg.body["max_tokens"], 8);
    let err = refused(
        "groq",
        "llama-3.3-70b-versatile",
        embeddings_req(json!({"model": "m", "input": "a"})),
    )
    .await;
    assert_eq!(
        err.class,
        UpstreamErrorClass::BadRequest,
        "groq declares no embeddings"
    );
}

#[tokio::test]
async fn upstream_status_is_classified() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let base = format!("http://127.0.0.1:{}/v1", fixture.port());
    let row = row(
        "mistral",
        &base,
        "mistral-small-latest",
        DeploymentParams::default(),
    );
    let body = chat_req(json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}));
    let err = send(&adapter("mistral"), &row, body).await.unwrap_err();
    assert_eq!(
        (err.class, err.status, err.sent),
        (UpstreamErrorClass::NotFound, Some(404), true)
    );
    let view_base = base_of(&row);
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &view_base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let adapter = adapter("mistral");
    let creds = adapter
        .credentials_for(None, &SecretValue::new(KEY))
        .unwrap();
    let err = adapter.list_models(&view, &creds).await.unwrap_err();
    assert_eq!(
        (err.class, err.status),
        (UpstreamErrorClass::NotFound, Some(404))
    );
}

const LISTING_SPEC: &str = r#"
schema_version = 1
id = "acme_ai"
family = "compat_config"
trust = "unverified"

[endpoint]
base_url = "https://api.acme.test"
base_url_override = "deployment"
paths = { models = "/big" }

[auth]
kind = "none"

[protocols.chat]

[params.chat]
output_cap = "max_tokens"
supported = ["max_tokens"]

[usage]
source = "upstream"
mapping = "openai_chat"

[cost_bound]
input = "context_window"
output_cap_enforced = true
default_output_cap = "catalog"
image_input = "unbounded"
tool_schema_overhead = "context_window"

[model_listing]
kind = "openai_models"
"#;

#[tokio::test]
async fn a_body_that_is_not_the_protocol_shape_is_a_sent_server_error() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let spec = validate(
        ProviderSpec::from_toml(LISTING_SPEC).unwrap(),
        &KnownIds::default(),
        &[],
        builtin_registry(),
    )
    .unwrap();
    let adapter = CompatAdapter::new(deps(builtin_registry()), Arc::new(spec)).unwrap();
    let ports = adapter.ports();
    assert!(ports.chat.is_some() && ports.models.is_some() && ports.embeddings.is_none());
    let row = row(
        "acme_ai",
        &format!("http://127.0.0.1:{}", fixture.port()),
        "m",
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let err = ports
        .models
        .unwrap()
        .list_models(&view, &ResolvedCredentials::None)
        .await
        .unwrap_err();
    assert_eq!(
        (err.class, err.status, err.sent),
        (UpstreamErrorClass::Server, None, true)
    );
}

#[tokio::test]
async fn mistral_quirk_reasoning_prompt() {
    let body = |messages: Value| {
        chat_req(json!({"model": "m", "messages": messages, "reasoning_effort": "high"}))
    };
    let with_system = sent(
        "mistral",
        "magistral-medium-latest",
        body(
            json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]),
        ),
    )
    .await;
    let messages = with_system.body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(
        messages[0]["content"],
        format!("{MAGISTRAL_REASONING_PROMPT}\n\nBe brief.")
    );
    assert!(
        with_system.body.get("reasoning_effort").is_none(),
        "Magistral takes no effort"
    );

    let without = sent(
        "mistral",
        "magistral-small-latest",
        body(json!([{"role": "user", "content": "hi"}])),
    )
    .await;
    let messages = without.body["messages"].as_array().unwrap();
    assert_eq!(
        messages[0],
        json!({"role": "system", "content": MAGISTRAL_REASONING_PROMPT})
    );
    assert_eq!(messages[1]["role"], "user");

    let other = sent(
        "mistral",
        "mistral-medium-latest",
        body(json!([{"role": "user", "content": "hi"}])),
    )
    .await;
    assert_eq!(other.body["reasoning_effort"], "high");
    assert_eq!(other.body["messages"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn mistral_quirk_tool_schema_cleanup() {
    let schema = json!({
        "$schema": "http://json-schema.org/draft-07/schema#",
        "$id": "urn:weather",
        "type": "object",
        "properties": {"city": {"$id": "urn:city", "type": "string"}},
        "required": ["city"],
    });
    let body = chat_req(json!({
        "model": "m",
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": [{"type": "function", "function": {"name": "weather", "parameters": schema}}],
    }));
    let request = sent("mistral", "mistral-small-latest", body).await;
    assert_eq!(
        request.body["tools"][0]["function"]["parameters"],
        json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        })
    );
}

#[tokio::test]
async fn mistral_quirk_empty_content() {
    let call =
        json!([{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]);
    let body = chat_req(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "again"},
            {"role": "assistant", "content": null, "tool_calls": call},
            {"role": "tool", "tool_call_id": "c1"},
            {"role": "tool", "tool_call_id": "c1", "content": ""},
        ],
    }));
    let request = sent("mistral", "mistral-small-latest", body).await;
    let messages = request.body["messages"].as_array().unwrap();
    let roles: Vec<&str> = messages
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, ["user", "user", "assistant", "tool"]);
    assert_eq!(
        messages[3],
        json!({"role": "tool", "tool_call_id": "c1", "content": ""})
    );
}

#[tokio::test]
async fn deepseek_quirk_reasoning_content_backfill() {
    let history = json!([
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2", "provider_specific_fields": {"reasoning_content": "kept", "other": 1}},
        {"role": "user", "content": "q3"},
    ]);
    let request = sent(
        "deepseek",
        "deepseek-reasoner",
        chat_req(json!({"model": "m", "messages": history.clone(), "reasoning_effort": "high"})),
    )
    .await;
    assert_eq!(request.body["thinking"], json!({"type": "enabled"}));
    assert_eq!(request.body["reasoning_effort"], "high");
    let messages = request.body["messages"].as_array().unwrap();
    assert_eq!(messages[1]["reasoning_content"], " ");
    assert_eq!(messages[3]["reasoning_content"], "kept");
    assert_eq!(messages[3]["provider_specific_fields"], json!({"other": 1}));

    let off = sent(
        "deepseek",
        "deepseek-chat",
        chat_req(json!({"model": "m", "messages": history, "reasoning_effort": "none"})),
    )
    .await;
    assert_eq!(off.body["thinking"], json!({"type": "disabled"}));
    assert!(off.body.get("reasoning_effort").is_none());
    assert!(off.body["messages"][1].get("reasoning_content").is_none());
}

#[tokio::test]
async fn deepseek_quirk_vision_trimming() {
    let image = json!({"type": "image_url", "image_url": {"url": "https://example.test/cat.png"}});
    let body = chat_req(json!({
        "model": "m",
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "Be "}, {"type": "text", "text": "brief."}]},
            {"role": "user", "content": [{"type": "text", "text": "what is this?"}, image]},
        ],
    }));
    let request = sent("deepseek", "deepseek-chat", body).await;
    let messages = request.body["messages"].as_array().unwrap();
    assert_eq!(messages[0]["content"], "Be brief.");
    assert_eq!(
        messages[1]["content"],
        json!([{"type": "text", "text": "what is this?"}, image])
    );

    let dropped_image = chat_req(json!({
        "model": "m",
        "messages": [{"role": "assistant", "content": [{"type": "text", "text": "x"}, image]}],
    }));
    let err = refused("deepseek", "deepseek-chat", dropped_image).await;
    assert_eq!(
        err.class,
        UpstreamErrorClass::BadRequest,
        "an image is never silently dropped"
    );
    let unknown_part = chat_req(json!({
        "model": "m",
        "messages": [{"role": "user", "content": [{"type": "x_custom", "data": 1}]}],
    }));
    assert_eq!(
        refused("deepseek", "deepseek-chat", unknown_part)
            .await
            .class,
        UpstreamErrorClass::BadRequest
    );
}

#[tokio::test]
async fn xai_quirk_tools_and_names() {
    let body = chat_req(json!({
        "model": "m",
        "messages": [{"role": "user", "name": "alice", "content": "hi"}],
        "tools": [{"type": "function", "strict": true, "function": {"name": "f", "strict": true, "parameters": {"type": "object"}}}],
    }));
    let request = sent("xai", "grok-4", body).await;
    assert_eq!(
        request.body["tools"],
        json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}])
    );
    assert_eq!(
        request.body["messages"][0],
        json!({"role": "user", "content": "hi"})
    );
}

#[tokio::test]
async fn groq_quirk_response_format_tool() {
    let schema = json!({"type": "object", "properties": {"a": {"type": "integer"}}});
    let format = json!({"type": "json_schema", "json_schema": {"name": "out", "schema": schema}});
    let body = || {
        chat_req(
            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "response_format": format}),
        )
    };
    let request = sent("groq", "llama-3.3-70b-versatile", body()).await;
    assert!(request.body.get("response_format").is_none());
    assert_eq!(
        request.body["tools"],
        json!([{"type": "function", "function": {"name": "litellm_json_response", "parameters": schema}}])
    );
    assert_eq!(
        request.body["tool_choice"],
        json!({"type": "function", "function": {"name": "litellm_json_response"}})
    );
    let native = sent("groq", "openai/gpt-oss-120b", body()).await;
    assert_eq!(native.body["response_format"], format);
    assert!(native.body.get("tools").is_none());

    let with_tools = chat_req(json!({
        "model": "m",
        "messages": [],
        "response_format": format,
        "tools": [{"type": "function", "function": {"name": "f"}}],
    }));
    assert_eq!(
        refused("groq", "llama-3.3-70b-versatile", with_tools)
            .await
            .class,
        UpstreamErrorClass::BadRequest
    );
}

#[tokio::test]
async fn groq_quirk_fake_stream() {
    let request = sent(
        "groq",
        "openai/gpt-oss-20b",
        chat_req(json!({
            "model": "m",
            "messages": [],
            "stream": true,
            "stream_options": {"include_usage": true},
            "response_format": {"type": "json_object"},
        })),
    )
    .await;
    assert_eq!(
        request.body["stream"], false,
        "structured output cannot stream"
    );
    assert!(request.body.get("stream_options").is_none());
    let head = request.head.to_ascii_lowercase();
    assert!(head.contains("accept: application/json"), "{head}");

    let plain = sent(
        "groq",
        "openai/gpt-oss-20b",
        chat_req(json!({"model": "m", "messages": [], "stream": true})),
    )
    .await;
    assert_eq!(plain.body["stream"], true);
    assert!(
        plain
            .head
            .to_ascii_lowercase()
            .contains("accept: text/event-stream")
    );
}

#[tokio::test]
async fn fireworks_quirk_model_id() {
    let chat = |model: &'static str| async move {
        sent(
            "fireworks_ai",
            model,
            chat_req(json!({"model": "m", "messages": []})),
        )
        .await
        .body["model"]
            .clone()
    };
    assert_eq!(
        chat("llama-v3p1-8b-instruct").await,
        "accounts/fireworks/models/llama-v3p1-8b-instruct"
    );
    assert_eq!(
        chat("models/llama-v3p1-8b-instruct").await,
        "accounts/fireworks/models/llama-v3p1-8b-instruct"
    );
    assert_eq!(
        chat("glm-4p6-fast").await,
        "accounts/fireworks/routers/glm-4p6-fast"
    );
    assert_eq!(
        chat("accounts/acme/models/custom").await,
        "accounts/acme/models/custom"
    );
    assert_eq!(
        chat("accounts/fireworks/models/qwen3#accounts/acme/deployments/d1").await,
        "accounts/fireworks/models/qwen3#accounts/acme/deployments/d1"
    );
    assert_eq!(
        chat("qwen3#acme/d1").await,
        "qwen3#acme/d1",
        "an id with `#` names a deployment"
    );
    let tc = sent(
        "fireworks_ai",
        "llama-v3p1-8b-instruct",
        completions_req(json!({"model": "m", "prompt": "a"})),
    )
    .await;
    assert_eq!(
        tc.body["model"],
        "accounts/fireworks/models/llama-v3p1-8b-instruct"
    );
    let emb = sent(
        "fireworks_ai",
        "nomic-ai/nomic-embed-text-v1.5",
        embeddings_req(json!({"model": "m", "input": "a", "dimensions": 64})),
    )
    .await;
    assert_eq!(
        emb.body["model"], "nomic-ai/nomic-embed-text-v1.5",
        "embedding ids are sent as they are"
    );
    assert_eq!(emb.body["dimensions"], 64);
}

#[tokio::test]
async fn fireworks_quirk_tools() {
    let body = chat_req(json!({
        "model": "m",
        "messages": [],
        "tools": [{"type": "function", "function": {"name": "f", "strict": true}}],
        "tool_choice": "required",
    }));
    let request = sent("fireworks_ai", "llama-v3p1-8b-instruct", body).await;
    assert_eq!(
        request.body["tools"],
        json!([{"type": "function", "function": {"name": "f"}}])
    );
    assert_eq!(request.body["tool_choice"], "any");
}

#[tokio::test]
async fn together_quirk_reasoning_switch() {
    let effort = |model: &'static str, effort: &'static str| async move {
        sent(
            "together_ai",
            model,
            chat_req(json!({"model": "m", "messages": [], "reasoning_effort": effort})),
        )
        .await
        .body
    };
    let hybrid_off = effort("zai-org/GLM-5.2", "none").await;
    assert_eq!(hybrid_off["reasoning"], json!({"enabled": false}));
    assert!(hybrid_off.get("reasoning_effort").is_none());
    assert_eq!(
        effort("openai/gpt-oss-120b", "none").await["reasoning_effort"],
        "low"
    );
    assert_eq!(
        effort("openai/gpt-oss-120b", "xhigh").await["reasoning_effort"],
        "high"
    );
    assert_eq!(
        effort("deepseek-ai/DeepSeek-V4-Pro", "medium").await["reasoning_effort"],
        "high"
    );
    assert_eq!(
        effort("deepseek-ai/DeepSeek-V4-Pro", "high").await["reasoning_effort"],
        "max"
    );
    assert_eq!(
        effort("moonshotai/Kimi-K3", "minimal").await["reasoning_effort"],
        "low"
    );
    let default = effort("moonshotai/Kimi-K3", "default").await;
    assert!(default.get("reasoning_effort").is_none() && default.get("reasoning").is_none());
}

#[tokio::test]
async fn together_quirk_overflow_behavior_is_pinned() {
    let request = sent(
        "together_ai",
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        chat_req(json!({"model": "m", "messages": [], "max_tokens": 10})),
    )
    .await;
    assert_eq!(request.body["context_length_exceeded_behavior"], "error");
    let drop = DeploymentParams {
        unsupported_params: UnsupportedPolicy::Drop,
        ..DeploymentParams::default()
    };
    let truncate = completions_req(
        json!({"model": "m", "prompt": "a", "max_tokens": 10, "context_length_exceeded_behavior": "truncate"}),
    );
    let (_, requests) = capture_with(
        &adapter("together_ai"),
        "together_ai",
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        drop,
        truncate,
    )
    .await;
    assert_eq!(
        requests[0].body["context_length_exceeded_behavior"], "error",
        "truncate would replace max_tokens"
    );
    assert_eq!(requests[0].body["max_tokens"], 10);
}

#[tokio::test]
async fn together_quirk_structured_output() {
    let format = json!({"type": "json_schema", "json_schema": {"name": "voice_note", "schema": {"type": "object"}, "strict": true}});
    let request = sent(
        "together_ai",
        "deepseek-ai/DeepSeek-V4-Pro",
        chat_req(json!({"model": "m", "messages": [], "response_format": format})),
    )
    .await;
    assert_eq!(
        request.body["response_format"], format,
        "the upstream takes the OpenAI shape"
    );
}

/// A hook that breaks the §7.4.4 rules, to prove the adapter checks them after any hook.
struct Rogue;

impl CompatQuirks for Rogue {
    fn id(&self) -> &'static str {
        "rogue"
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY.with(Protocol::Chat)
    }

    fn rewrite_request(
        &self,
        cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        let FrozenBody::Chat(body) = &mut req.body else {
            return Ok(QuirkReport::NONE);
        };
        match cx.model {
            "widen" => body.logit_bias = Some(BTreeMap::new()),
            "raise" => body.max_tokens = body.max_tokens.map(|cap| cap * 2),
            "native" => {
                body.extra.insert("upstream_only".to_owned(), json!(true));
            }
            _ => {}
        }
        Ok(QuirkReport::NONE)
    }
}

static ROGUE: Rogue = Rogue;

static ROGUE_QUIRKS: QuirkRegistry = phf::phf_map! { "rogue" => &ROGUE };

#[tokio::test]
async fn quirk_cannot_widen_params_or_touch_the_cap() {
    let text = LISTING_SPEC.replace(
        "family = \"compat_config\"",
        "family = \"compat_quirks\"\nquirks = \"rogue\"",
    );
    let spec = validate(
        ProviderSpec::from_toml(&text).unwrap(),
        &KnownIds::default(),
        &[],
        &ROGUE_QUIRKS,
    )
    .unwrap();
    let adapter = CompatAdapter::new(deps(&ROGUE_QUIRKS), Arc::new(spec)).unwrap();
    for model in ["widen", "raise"] {
        let body = chat_req(json!({"model": "m", "messages": [], "max_tokens": 10}));
        let (result, requests) = capture_with(
            &adapter,
            "acme_ai",
            model,
            DeploymentParams::default(),
            body,
        )
        .await;
        assert!(requests.is_empty(), "{model}");
        let err = result.unwrap_err();
        assert_eq!(
            (err.class, err.sent),
            (UpstreamErrorClass::Server, false),
            "{model}"
        );
    }
    let body = chat_req(json!({"model": "m", "messages": [], "max_tokens": 10}));
    let (_, requests) = capture_with(
        &adapter,
        "acme_ai",
        "native",
        DeploymentParams::default(),
        body,
    )
    .await;
    assert_eq!(
        requests[0].body["upstream_only"], true,
        "an upstream-only field is not a parameter"
    );

    assert!(
        CompatAdapter::new(
            deps(builtin_registry()),
            Arc::new(
                validate(
                    ProviderSpec::from_toml(&text).unwrap(),
                    &KnownIds::default(),
                    &[],
                    &ROGUE_QUIRKS
                )
                .unwrap()
            )
        )
        .is_err()
    );
}

#[test]
fn builtin_settlement_and_streamed_usage_follow_the_matrix() {
    let proven = |id: &str| {
        builtin(id)
            .spec()
            .settlement
            .proven_zero
            .iter()
            .copied()
            .collect::<Vec<u16>>()
    };
    assert_eq!(proven("mistral"), Vec::<u16>::new());
    assert_eq!(proven("deepseek"), [400, 401, 402, 422, 429]);
    assert_eq!(proven("xai"), [400, 422]);
    assert_eq!(proven("groq"), [400, 401, 403, 404, 413, 429, 498]);
    assert_eq!(proven("fireworks_ai"), [422]);
    assert_eq!(proven("together_ai"), [400, 401, 404, 429]);
    for id in IDS {
        assert!(
            builtin(id).spec().settlement.proven_zero_5xx.is_empty(),
            "{id}"
        );
    }
    let streamed = |id: &str, p: SpecProtocol| builtin(id).spec().protocols.stream_usage(p);
    let none = Some(StreamUsage::None);
    let options = Some(StreamUsage::StreamOptions);
    let always = Some(StreamUsage::Always);
    assert_eq!(streamed("mistral", SpecProtocol::Chat), none);
    assert_eq!(streamed("deepseek", SpecProtocol::Chat), options);
    assert_eq!(streamed("deepseek", SpecProtocol::Messages), none);
    assert_eq!(streamed("xai", SpecProtocol::Chat), options);
    assert_eq!(streamed("groq", SpecProtocol::Chat), none);
    assert_eq!(streamed("fireworks_ai", SpecProtocol::Chat), always);
    assert_eq!(
        streamed("fireworks_ai", SpecProtocol::TextCompletion),
        always
    );
    assert_eq!(streamed("together_ai", SpecProtocol::Chat), none);
    assert_eq!(streamed("together_ai", SpecProtocol::TextCompletion), none);
}

#[tokio::test]
async fn deepseek_messages_use_anthropic_auth_and_untyped_custom_tools() {
    let body = messages_req(json!({
        "model": "m",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {"type": "custom", "name": "f", "input_schema": {"type": "object"}},
            {"name": "g", "input_schema": {"type": "object"}},
        ],
    }));
    let request = sent("deepseek", "deepseek-chat", body).await;
    let head = request.head.to_ascii_lowercase();
    assert!(head.contains(&format!("x-api-key: {KEY}")), "{head}");
    assert!(head.contains("anthropic-version: 2023-06-01"), "{head}");
    assert!(!head.contains("authorization:"), "{head}");
    assert_eq!(
        request.body["tools"],
        json!([
            {"name": "f", "input_schema": {"type": "object"}},
            {"name": "g", "input_schema": {"type": "object"}},
        ])
    );
    let chat = sent(
        "deepseek",
        "deepseek-chat",
        chat_req(json!({"model": "m", "messages": []})),
    )
    .await;
    let head = chat.head.to_ascii_lowercase();
    assert!(head.contains(&format!("authorization: bearer {KEY}")));
    assert!(!head.contains("anthropic-version"));
}

#[tokio::test]
async fn deepseek_quirk_drops_non_function_tools() {
    let function = json!({"type": "function", "function": {"name": "f"}});
    let mixed = chat_req(json!({
        "model": "m",
        "messages": [],
        "tools": [{"type": "namespace", "name": "codex"}, function],
        "tool_choice": {"type": "function", "function": {"name": "codex"}},
    }));
    let request = sent("deepseek", "deepseek-chat", mixed).await;
    assert_eq!(request.body["tools"], json!([function]));
    assert!(
        request.body.get("tool_choice").is_none(),
        "it named a dropped tool"
    );
    let only = chat_req(json!({
        "model": "m",
        "messages": [],
        "tools": [{"type": "namespace", "name": "codex"}],
        "tool_choice": "auto",
        "parallel_tool_calls": true,
    }));
    let drop = DeploymentParams {
        unsupported_params: UnsupportedPolicy::Drop,
        ..DeploymentParams::default()
    };
    let (_, requests) = capture_with(
        &adapter("deepseek"),
        "deepseek",
        "deepseek-chat",
        drop,
        only,
    )
    .await;
    let wire = &requests[0].body;
    assert!(
        wire.get("tools").is_none() && wire.get("tool_choice").is_none(),
        "{wire}"
    );
    assert!(wire.get("parallel_tool_calls").is_none());
}

#[tokio::test]
async fn mistral_quirk_names() {
    let body = chat_req(json!({
        "model": "m",
        "messages": [
            {"role": "user", "name": "alice", "content": "hi"},
            {"role": "assistant", "name": "bot", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "name": "f", "tool_call_id": "c1", "content": "ok"},
            {"role": "tool", "name": " ", "tool_call_id": "c1", "content": "again"},
        ],
    }));
    let request = sent("mistral", "mistral-small-latest", body).await;
    let names: Vec<Option<&str>> = request.body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m.get("name").and_then(Value::as_str))
        .collect();
    assert_eq!(names, [None, None, Some("f"), None]);
}

#[tokio::test]
async fn fireworks_quirk_inlines_legacy_definitions() {
    let schema = json!({
        "type": "object",
        "properties": {"home": {"$ref": "#/definitions/Address"}, "work": {"$ref": "#/components/schemas/Office"}},
        "definitions": {"Address": {"type": "object", "properties": {"city": {"type": "string"}}}},
        "components": {"schemas": {"Office": {"type": "object", "properties": {"site": {"$ref": "#/definitions/Address"}}}}},
    });
    let body = chat_req(json!({
        "model": "m",
        "messages": [],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": schema}}],
    }));
    let request = sent("fireworks_ai", "llama-v3p1-8b-instruct", body).await;
    let address = json!({"type": "object", "properties": {"city": {"type": "string"}}});
    assert_eq!(
        request.body["tools"][0]["function"]["parameters"],
        json!({
            "type": "object",
            "properties": {"home": address, "work": {"type": "object", "properties": {"site": address}}},
        })
    );
    let defs_only = json!({"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}, "$defs": {"A": {"type": "string"}}});
    let untouched = sent(
        "fireworks_ai",
        "llama-v3p1-8b-instruct",
        chat_req(json!({"model": "m", "messages": [], "tools": [{"type": "function", "function": {"name": "f", "parameters": defs_only}}]})),
    )
    .await;
    assert_eq!(
        untouched.body["tools"][0]["function"]["parameters"], defs_only,
        "`$defs` alone stays"
    );
}

#[tokio::test]
async fn fireworks_quirk_refuses_a_definitions_bomb() {
    let big = "x".repeat(2_000_000);
    let refs: serde_json::Map<String, Value> = (0..6)
        .map(|i| (format!("p{i}"), json!({"$ref": "#/definitions/Big"})))
        .collect();
    let schema = json!({"type": "object", "properties": refs, "definitions": {"Big": {"type": "string", "description": big}}});
    let body = chat_req(json!({
        "model": "m",
        "messages": [],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": schema}}],
    }));
    let err = refused("fireworks_ai", "llama-v3p1-8b-instruct", body).await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
}

#[tokio::test]
async fn fireworks_quirk_response_format_beside_tools() {
    let function = json!({"type": "function", "function": {"name": "f"}});
    let schema = json!({"type": "object"});
    let body = chat_req(json!({
        "model": "m",
        "messages": [],
        "tools": [function],
        "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}},
    }));
    let request = sent("fireworks_ai", "llama-v3p1-8b-instruct", body).await;
    assert!(request.body.get("response_format").is_none());
    assert_eq!(
        request.body["tools"],
        json!([function, {"type": "function", "function": {"name": "litellm_json_response", "parameters": schema}}])
    );
    assert!(
        request.body.get("tool_choice").is_none(),
        "the model may still call its own tools"
    );
    let alone = sent(
        "fireworks_ai",
        "llama-v3p1-8b-instruct",
        chat_req(json!({"model": "m", "messages": [], "response_format": {"type": "json_object"}})),
    )
    .await;
    assert_eq!(
        alone.body["response_format"],
        json!({"type": "json_object"}),
        "without tools it is sent"
    );
}

#[tokio::test]
async fn embeddings_take_encoding_format() {
    for (id, model) in [
        ("mistral", "mistral-embed"),
        ("together_ai", "BAAI/bge-large-en-v1.5"),
    ] {
        let request = sent(
            id,
            model,
            embeddings_req(json!({"model": "m", "input": "a", "encoding_format": "base64"})),
        )
        .await;
        assert_eq!(request.body["encoding_format"], "base64", "{id}");
    }
}

const ROGUE_COST_SPEC: &str = r#"
schema_version = 1
id = "acme_ai"
family = "compat_quirks"
quirks = "costly"
trust = "unverified"

[endpoint]
base_url = "https://api.acme.test"
base_url_override = "deployment"

[auth]
kind = "none"

[protocols.chat]

[protocols.responses]

[params.chat]
output_cap = "max_tokens"
supported = ["max_tokens", "n", "tools"]

[params.responses]
output_cap = "max_output_tokens"
supported = ["max_output_tokens", "previous_response_id"]

[usage]
source = "upstream"
mapping = "openai_chat"

[cost_bound]
input = "context_window"
output_cap_enforced = true
default_output_cap = "catalog"
image_input = "unbounded"
tool_schema_overhead = "context_window"
"#;

/// A hook that raises the cost of a call through each input the bound reads.
struct Costly;

impl CompatQuirks for Costly {
    fn id(&self) -> &'static str {
        "costly"
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY
            .with(Protocol::Chat)
            .with(Protocol::Responses)
    }

    fn rewrite_request(
        &self,
        cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        match (&mut req.body, cx.model) {
            (FrozenBody::Chat(body), "n") => body.n = Some(4),
            (FrozenBody::Chat(body), "server_tool") => {
                let web: chat::Tool =
                    serde_json::from_value(json!({"type": "web_search"})).unwrap();
                body.tools.get_or_insert_with(Vec::new).push(web);
            }
            (FrozenBody::Chat(body), "thinking") => {
                body.extra
                    .insert("thinking".to_owned(), json!({"type": "enabled"}));
            }
            (FrozenBody::Chat(body), "reasoning") => {
                body.extra
                    .insert("reasoning".to_owned(), json!({"enabled": true}));
            }
            (FrozenBody::Chat(body), "file") => {
                let part = json!([{"type": "file", "file": {"file_id": "f"}}]);
                body.messages[0].content = litellm_protocol::Nullable::Value(
                    serde_json::value::to_raw_value(&part).unwrap(),
                );
            }
            (FrozenBody::Responses(body), "stored") => {
                body.previous_response_id = Some("resp_1".to_owned())
            }
            _ => {}
        }
        Ok(QuirkReport::NONE)
    }
}

static COSTLY: Costly = Costly;

static COSTLY_QUIRKS: QuirkRegistry = phf::phf_map! { "costly" => &COSTLY };

#[tokio::test]
async fn quirk_cannot_widen_the_cost_bound() {
    let spec = validate(
        ProviderSpec::from_toml(ROGUE_COST_SPEC).unwrap(),
        &KnownIds::default(),
        &[],
        &COSTLY_QUIRKS,
    )
    .unwrap();
    let adapter = CompatAdapter::new(deps(&COSTLY_QUIRKS), Arc::new(spec)).unwrap();
    let chat = || {
        chat_req(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10,
            "tools": [{"type": "function", "function": {"name": "f"}}],
        }))
    };
    for model in ["n", "server_tool", "thinking", "reasoning", "file"] {
        let (result, requests) = capture_with(
            &adapter,
            "acme_ai",
            model,
            DeploymentParams::default(),
            chat(),
        )
        .await;
        assert!(requests.is_empty(), "{model}");
        let err = result.unwrap_err();
        assert_eq!(
            (err.class, err.sent),
            (UpstreamErrorClass::Server, false),
            "{model}"
        );
    }
    let responses = || responses_req(json!({"model": "m", "input": "hi", "max_output_tokens": 10}));
    let (result, requests) = capture_with(
        &adapter,
        "acme_ai",
        "stored",
        DeploymentParams::default(),
        responses(),
    )
    .await;
    assert!(requests.is_empty());
    assert_eq!(result.unwrap_err().class, UpstreamErrorClass::Server);
    let (_, requests) = capture_with(
        &adapter,
        "acme_ai",
        "plain",
        DeploymentParams::default(),
        chat(),
    )
    .await;
    assert_eq!(requests.len(), 1, "a hook that changes nothing passes");
}

fn fireworks_tool(schema: Value) -> Body {
    chat_req(json!({
        "model": "m",
        "messages": [],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": schema}}],
    }))
}

/// `A0 -> A1 -> … -> A{len-1}`, the last a string.
fn ref_chain(len: usize) -> Value {
    let defs: serde_json::Map<String, Value> = (0..len)
        .map(|i| {
            let def = if i + 1 == len {
                json!({"type": "string"})
            } else {
                json!({"$ref": format!("#/definitions/A{}", i + 1)})
            };
            (format!("A{i}"), def)
        })
        .collect();
    json!({"type": "object", "properties": {"a": {"$ref": "#/definitions/A0"}}, "definitions": defs})
}

#[tokio::test]
async fn fireworks_quirk_refuses_a_deep_ref_chain() {
    let err = refused(
        "fireworks_ai",
        "llama-v3p1-8b-instruct",
        fireworks_tool(ref_chain(10_000)),
    )
    .await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
    let request = sent(
        "fireworks_ai",
        "llama-v3p1-8b-instruct",
        fireworks_tool(ref_chain(64)),
    )
    .await;
    assert_eq!(
        request.body["tools"][0]["function"]["parameters"],
        json!({"type": "object", "properties": {"a": {"type": "string"}}})
    );
}

#[tokio::test]
async fn fireworks_quirk_refuses_a_ref_cycle() {
    let cycle = json!({
        "type": "object",
        "properties": {"a": {"$ref": "#/definitions/A"}},
        "definitions": {"A": {"type": "object", "properties": {"b": {"$ref": "#/definitions/B"}}}, "B": {"$ref": "#/definitions/A"}},
    });
    let err = refused(
        "fireworks_ai",
        "llama-v3p1-8b-instruct",
        fireworks_tool(cycle),
    )
    .await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
    let own = json!({
        "type": "object",
        "properties": {"a": {"$ref": "#/definitions/A"}},
        "definitions": {"A": {"type": "array", "items": {"$ref": "#/definitions/A"}}},
    });
    let err = refused(
        "fireworks_ai",
        "llama-v3p1-8b-instruct",
        fireworks_tool(own),
    )
    .await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
}

#[tokio::test]
async fn fireworks_quirk_refuses_a_scope_bomb() {
    let big = json!({"type": "string", "description": "x".repeat(1_000_000)});
    let nested = (0..50).fold(json!({"type": "integer"}), |inner, _| {
        json!({
            "type": "object",
            "$defs": {"s": {"type": "integer"}},
            "properties": {"big": {"$ref": "#/definitions/Big"}, "small": {"$ref": "#/$defs/s"}, "next": inner},
        })
    });
    let schema =
        json!({"type": "object", "properties": {"root": nested}, "definitions": {"Big": big}});
    let err = refused(
        "fireworks_ai",
        "llama-v3p1-8b-instruct",
        fireworks_tool(schema),
    )
    .await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
}

#[tokio::test]
async fn fireworks_quirk_unknown_ref_siblings_count_toward_the_budget() {
    let props: serde_json::Map<String, Value> = (0..50)
        .map(|i| (format!("p{i}"), json!({"$ref": "#/definitions/X"})))
        .collect();
    let schema = json!({
        "type": "object",
        "properties": props,
        "definitions": {"X": {"$ref": "#/nope/Y", "description": "x".repeat(500_000)}},
    });
    let err = refused(
        "fireworks_ai",
        "llama-v3p1-8b-instruct",
        fireworks_tool(schema),
    )
    .await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);

    let unknown =
        json!({"$ref": "#/nope/Z", "description": "kept", "items": {"$ref": "#/definitions/A"}});
    let schema = json!({
        "type": "object",
        "properties": {"a": {"$ref": "#/definitions/A"}, "u": unknown},
        "definitions": {"A": {"type": "string"}},
    });
    let request = sent(
        "fireworks_ai",
        "llama-v3p1-8b-instruct",
        fireworks_tool(schema),
    )
    .await;
    assert_eq!(
        request.body["tools"][0]["function"]["parameters"],
        json!({
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "u": {"$ref": "#/nope/Z", "description": "kept", "items": {"type": "string"}},
            },
        }),
        "an unknown ref keeps its node; refs among its siblings are inlined"
    );
    let plain = json!({"type": "object", "properties": {"u": {"$ref": "#/nope/Z", "description": "kept"}}, "definitions": {"A": {"type": "string"}}});
    let request = sent(
        "fireworks_ai",
        "llama-v3p1-8b-instruct",
        fireworks_tool(plain),
    )
    .await;
    assert_eq!(
        request.body["tools"][0]["function"]["parameters"]["properties"]["u"],
        json!({"$ref": "#/nope/Z", "description": "kept"})
    );
}

/// Nested scopes over a large unreferenced definitions map cost nothing to expand: no scope is
/// copied (the round-1 code cloned the whole map at every nested `$defs`, about 50 × 200 000
/// entries here, which takes many seconds).
#[tokio::test]
async fn fireworks_quirk_nested_scopes_are_not_copied() {
    let definitions: serde_json::Map<String, Value> =
        (0..200_000).map(|i| (format!("D{i}"), json!(i))).collect();
    let nested = (0..50).fold(json!({"type": "integer"}), |inner, i| {
        json!({"type": "object", "$defs": {format!("s{i}"): {"type": "integer"}}, "properties": {"next": inner}})
    });
    let schema =
        json!({"type": "object", "properties": {"root": nested}, "definitions": definitions});
    let started = Instant::now();
    let request = sent(
        "fireworks_ai",
        "llama-v3p1-8b-instruct",
        fireworks_tool(schema),
    )
    .await;
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );
    let parameters = &request.body["tools"][0]["function"]["parameters"];
    assert!(parameters.get("definitions").is_none());
    assert_eq!(
        parameters["properties"]["root"]["$defs"],
        json!({"s49": {"type": "integer"}})
    );
}

#[test]
fn proven_zero_statuses_are_exactly_the_specs_declared_sets() {
    use litellm_ports::provider::Provider;
    for id in IDS {
        let adapter = adapter(id);
        let spec = builtin(id);
        let declared: std::collections::BTreeSet<u16> = spec
            .spec()
            .settlement
            .proven_zero
            .union(&spec.spec().settlement.proven_zero_5xx)
            .copied()
            .collect();
        let row = row(
            id,
            "http://127.0.0.1:9/v1",
            "m",
            DeploymentParams::default(),
        );
        let base = base_of(&row);
        let view = DeploymentView {
            row: &row,
            captured_model: None,
            base_url: &base,
            provider_params: &row.params.provider,
            flags: None,
        };
        assert_eq!(adapter.proven_zero_statuses(&view), declared, "{id}");
    }
    let fireworks = adapter("fireworks_ai");
    let row = row(
        "fireworks_ai",
        "http://127.0.0.1:9/v1",
        "m",
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    assert!(
        fireworks.proven_zero_statuses(&view).contains(&422),
        "fireworks_ai declares 422 as unbilled"
    );
}

/// A local server that answers every request with `wire` as an SSE body and closes cleanly. The
/// events are written here from this repository's protocol types: the cases below check only
/// what the adapter makes of the end of a stream, not a provider's bytes.
async fn serve_sse(wire: Vec<u8>) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = axum::Router::new().fallback(move || {
        let wire = wire.clone();
        async move {
            (
                [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                Bytes::from(wire),
            )
        }
    });
    let server = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            eprintln!("sse server stopped: {err}");
        }
    });
    (addr, server)
}

fn sse_event(name: Option<&str>, data: Value) -> Vec<u8> {
    litellm_protocol::sse::encode_event(name, &data.to_string())
        .unwrap()
        .to_vec()
}

fn chat_event(delta: Value, finish: Option<&str>) -> Vec<u8> {
    sse_event(
        None,
        json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}),
    )
}

type Items<C> = Vec<Result<litellm_ports::provider::StreamItem<C>, UpstreamError>>;

async fn chat_stream(wire: Vec<u8>) -> Items<chat::Chunk> {
    let (addr, server) = serve_sse(wire).await;
    let adapter = adapter("mistral");
    let row = row(
        "mistral",
        &format!("http://{addr}/v1"),
        "m",
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Chat), &SecretValue::new(KEY))
        .unwrap();
    let span = tracing::Span::none();
    let request = serde_json::from_value(
        json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "hi"}]}),
    )
    .unwrap();
    let outcome = adapter
        .chat(call(request, &view, &creds, &span))
        .await
        .unwrap();
    let litellm_ports::provider::Outcome::Stream(stream) = outcome else {
        panic!("a stream was expected");
    };
    let items = futures_util::StreamExt::collect(stream).await;
    server.abort();
    items
}

async fn messages_stream(wire: Vec<u8>) -> Items<messages::StreamEvent> {
    let (addr, server) = serve_sse(wire).await;
    let adapter = adapter("deepseek");
    let row = row(
        "deepseek",
        &format!("http://{addr}/v1"),
        "deepseek-chat",
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Messages), &SecretValue::new(KEY))
        .unwrap();
    let span = tracing::Span::none();
    let request = serde_json::from_value(json!({
        "model": "deepseek-chat", "max_tokens": 5, "stream": true,
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .unwrap();
    let outcome = adapter
        .messages(call(request, &view, &creds, &span))
        .await
        .unwrap();
    let litellm_ports::provider::Outcome::Stream(stream) = outcome else {
        panic!("a stream was expected");
    };
    let items = futures_util::StreamExt::collect(stream).await;
    server.abort();
    items
}

fn cut_error<C>(items: &Items<C>) -> Option<&UpstreamError> {
    items.iter().find_map(|item| item.as_ref().err())
}

#[tokio::test]
async fn a_chat_stream_closed_without_a_finish_or_done_marker_is_a_connection_error() {
    let mut wire = chat_event(json!({"role": "assistant", "content": ""}), None);
    wire.extend(chat_event(json!({"content": "partial"}), None));
    let items = chat_stream(wire).await;
    let error = cut_error(&items).expect("the cut is an error");
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Connection, true)
    );
    assert_eq!(
        items.iter().filter(|item| item.is_ok()).count(),
        2,
        "what arrived is kept"
    );
    assert!(
        items.last().is_some_and(Result::is_err),
        "the error ends the stream"
    );
}

#[tokio::test]
async fn a_chat_stream_that_shows_its_finish_is_complete_with_or_without_done() {
    let mut finished = chat_event(json!({"content": "whole"}), None);
    finished.extend(chat_event(json!({}), Some("stop")));
    let items = chat_stream(finished.clone()).await;
    assert!(cut_error(&items).is_none(), "{items:?}");
    assert!(
        matches!(
            items.last(),
            Some(Ok(litellm_ports::provider::StreamItem::Usage(_)))
        ),
        "the stream ends with its usage"
    );
    finished.extend(litellm_protocol::sse::DONE.iter().copied());
    assert!(cut_error(&chat_stream(finished).await).is_none());
    let mut done_only = chat_event(json!({"content": "whole"}), None);
    done_only.extend(litellm_protocol::sse::DONE.iter().copied());
    assert!(
        cut_error(&chat_stream(done_only).await).is_none(),
        "the done marker alone also ends the stream"
    );
}

#[tokio::test]
async fn a_messages_stream_needs_message_stop() {
    let start = sse_event(
        Some("message_start"),
        json!({"type": "message_start", "message": {"id": "m", "type": "message",
               "role": "assistant", "model": "deepseek-chat", "content": [],
               "stop_reason": null, "usage": {"input_tokens": 3, "output_tokens": 1}}}),
    );
    let delta = sse_event(
        Some("content_block_delta"),
        json!({"type": "content_block_delta", "index": 0,
               "delta": {"type": "text_delta", "text": "hi"}}),
    );
    let mut cut = start.clone();
    cut.extend(delta.clone());
    let items = messages_stream(cut.clone()).await;
    assert_eq!(
        cut_error(&items).map(|e| e.class),
        Some(UpstreamErrorClass::Connection)
    );
    cut.extend(sse_event(
        Some("message_stop"),
        json!({"type": "message_stop"}),
    ));
    assert!(cut_error(&messages_stream(cut).await).is_none());
}

async fn completions_stream(wire: Vec<u8>) -> Items<completions::Chunk> {
    let (addr, server) = serve_sse(wire).await;
    let adapter = adapter("fireworks_ai");
    let row = row(
        "fireworks_ai",
        &format!("http://{addr}/v1"),
        "m",
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let creds = adapter
        .credentials_for(Some(SpecProtocol::TextCompletion), &SecretValue::new(KEY))
        .unwrap();
    let span = tracing::Span::none();
    let request =
        serde_json::from_value(json!({"model": "m", "prompt": "hi", "stream": true})).unwrap();
    let outcome = adapter
        .complete(call(request, &view, &creds, &span))
        .await
        .unwrap();
    let litellm_ports::provider::Outcome::Stream(stream) = outcome else {
        panic!("a stream was expected");
    };
    let items = futures_util::StreamExt::collect(stream).await;
    server.abort();
    items
}

async fn responses_stream(wire: Vec<u8>) -> Items<responses::StreamEvent> {
    let (addr, server) = serve_sse(wire).await;
    let adapter = adapter("xai");
    let row = row(
        "xai",
        &format!("http://{addr}/v1"),
        "m",
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Responses), &SecretValue::new(KEY))
        .unwrap();
    let span = tracing::Span::none();
    let request =
        serde_json::from_value(json!({"model": "m", "input": "hi", "stream": true})).unwrap();
    let outcome = adapter
        .responses(call(request, &view, &creds, &span))
        .await
        .unwrap();
    let litellm_ports::provider::Outcome::Stream(stream) = outcome else {
        panic!("a stream was expected");
    };
    let items = futures_util::StreamExt::collect(stream).await;
    server.abort();
    items
}

fn completion_event(text: &str, finish: Option<&str>) -> Vec<u8> {
    sse_event(
        None,
        json!({"id": "c", "object": "text_completion", "created": 1, "model": "m",
               "choices": [{"index": 0, "text": text, "finish_reason": finish}]}),
    )
}

#[tokio::test]
async fn a_completions_stream_needs_its_finish_reason() {
    let cut = completion_event("par", None);
    let items = completions_stream(cut.clone()).await;
    assert_eq!(
        cut_error(&items).map(|e| e.class),
        Some(UpstreamErrorClass::Connection)
    );
    let mut finished = cut;
    finished.extend(completion_event("", Some("stop")));
    assert!(cut_error(&completions_stream(finished).await).is_none());
}

#[tokio::test]
async fn a_responses_stream_needs_a_terminal_event() {
    let delta = sse_event(
        Some("response.output_text.delta"),
        json!({"type": "response.output_text.delta", "delta": "hi"}),
    );
    let items = responses_stream(delta.clone()).await;
    assert_eq!(
        cut_error(&items).map(|e| e.class),
        Some(UpstreamErrorClass::Connection)
    );
    let mut completed = delta;
    completed.extend(sse_event(
        Some("response.completed"),
        json!({"type": "response.completed", "response": {"id": "r", "status": "completed"}}),
    ));
    assert!(cut_error(&responses_stream(completed).await).is_none());
}

#[test]
fn bound_prices_the_highest_tier_the_request_may_resolve_to() {
    // `writer.palmyra-vision-7b` carries distinct flex and priority rates in the embedded catalog
    // (checked 2026-11-09); only the order of the bounds is asserted, never an amount.
    let adapter = adapter("mistral");
    let model = "writer.palmyra-vision-7b";
    let row = row(
        "mistral",
        "https://api.mistral.ai",
        model,
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let bound = |tier: Option<&str>| {
        let mut body = json!({"model": model, "messages": [], "max_tokens": 40});
        if let Some(tier) = tier {
            body["service_tier"] = json!(tier);
        }
        let chat: chat::Request = serde_json::from_value(body).unwrap();
        adapter
            .bound(&view, &frozen(FrozenBody::Chat(chat)), &price_version())
            .unwrap()
            .amount
    };
    let standard = bound(None);
    let priority = bound(Some("priority"));
    assert!(priority > standard);
    assert_eq!(bound(Some("auto")), priority);
    assert_eq!(bound(Some("fast")), priority);
    assert!(bound(Some("flex")) < standard);
}
