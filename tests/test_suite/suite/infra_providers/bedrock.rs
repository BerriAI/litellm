//! Task 36: the bedrock adapter (design §7.3.8 #5, D23): the Converse, InvokeModel and
//! CountTokens requests it sends, SigV4 signing of an overridden runtime endpoint, the replies and
//! event-streams it reads, its failure classes, its stream bounds and its cost bound.
//!
//! The upstream is `Fake`, a local server whose replies these tests write (narrow D2 exception:
//! the adapter's mapping, signing and bounds are checked against a real socket, no bytes are
//! claimed to be Bedrock's). Reply fixtures marked "doc example, not recorded" follow the AWS
//! documentation pages named next to them, read on 2026-11-06; recordings replace them in
//! `e2e::recorded::bedrock` (E-LIVE-1).

use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use aws_smithy_eventstream::frame::write_message_to;
use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::Response;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::stream::BoxStream;
use futures_util::{StreamExt, stream};
use hmac::{Hmac, Mac};
use ipnet::IpNet;
use litellm_domain::cost::catalog::{CatalogDocument, CatalogEntry, parse_document};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, DeploymentId, ModelGroupId, OrgId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint, UnsupportedPolicy};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_aws::event_stream::MAX_EVENT_PAYLOAD_BYTES;
use litellm_infra_providers_aws::{BedrockAdapter, BedrockDeps, PROVIDER_ID};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, ChatProvider, CostBoundProvider, CountTokensProvider, DeploymentView, FrozenBody,
    FrozenRequest, MessagesProvider, Outcome, PriceLookup, Protocol, Provider, ProviderId,
    ResolvedCredentials, StreamItem, UpstreamError,
};
use litellm_protocol::{chat, messages};
use litellm_util::framer::aws_event_stream::{Header, HeaderValue, Message};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

mod agentcore;
mod decider;
mod listing;
mod nova_sonic;
mod p5_aws_services;
mod p5_s4a;
mod p5_s4b;
mod sagemaker_chat;
mod transcription;
mod vector_stores;

const CLAUDE: &str = "anthropic.claude-3-5-sonnet-20241022-v2:0";
const NOVA: &str = "amazon.nova-lite-v1:0";
/// AWS Signature V4 test suite credentials
/// (https://docs.aws.amazon.com/general/latest/gr/signature-v4-test-suite.html, read 2026-11-06).
const ACCESS_KEY: &str = "AKIDEXAMPLE";
const SECRET_KEY: &str = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY";

fn catalog() -> &'static CatalogDocument {
    static DOC: OnceLock<CatalogDocument> = OnceLock::new();
    DOC.get_or_init(|| {
        let bytes = std::fs::read(litellm_test_suite::catalog_path()).unwrap();
        parse_document(&bytes).unwrap()
    })
}

/// Prices from the real catalog JSON, the way the production `SnapshotPrices` finds a model.
struct RealCatalog;

impl PriceLookup for RealCatalog {
    fn model(
        &self,
        _: &PriceVersion,
        provider: &ProviderId,
        model: &str,
    ) -> Option<Arc<CatalogEntry>> {
        litellm_app::catalog::lookup(catalog(), &provider.0, model)
            .cloned()
            .map(Arc::new)
    }
}

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> jiff::Timestamp {
        "2026-11-05T09:00:00Z".parse().unwrap()
    }
}

struct Ulids;

impl IdGen for Ulids {
    fn ulid(&self) -> Ulid {
        Ulid::new()
    }
}

fn loopback() -> UrlPolicy {
    UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse::<IpNet>().unwrap()])
}

fn adapter() -> BedrockAdapter {
    BedrockAdapter::new(BedrockDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
        estimate_margin_permille: 0,
    })
    .unwrap()
}

fn price() -> PriceVersion {
    PriceVersion {
        catalog: CatalogVersionId::new(Ulid::new()),
        overrides: OverridesRevision(1),
    }
}

fn sigv4() -> ResolvedCredentials {
    let auth = AwsAuth::new(AwsAuthConfig {
        region: "us-east-1".to_owned(),
        static_keys: Some((ACCESS_KEY.to_owned(), SecretValue::new(SECRET_KEY), None)),
        role_arn: None,
        external_id: None,
    })
    .unwrap();
    BedrockAdapter::sigv4_credentials(Arc::new(auth))
}

fn timeouts() -> Timeouts {
    Timeouts {
        connect: Duration::from_secs(2),
        ttft: Duration::from_secs(5),
        idle: Duration::from_secs(5),
        total_non_stream: Duration::from_secs(5),
    }
}

// ---- The fake upstream ----

#[derive(Clone)]
enum Behavior {
    Reply {
        status: u16,
        headers: Vec<(&'static str, String)>,
        body: Vec<u8>,
    },
    Stream(Vec<Vec<u8>>),
}

fn json_reply(body: &Value) -> Behavior {
    Behavior::Reply {
        status: 200,
        headers: vec![("content-type", "application/json".to_owned())],
        body: serde_json::to_vec(body).unwrap(),
    }
}

fn error_reply(status: u16, error_type: &str, body: &str) -> Behavior {
    Behavior::Reply {
        status,
        headers: vec![
            ("content-type", "application/json".to_owned()),
            (
                "x-amzn-errortype",
                format!("{error_type}:http://internal.amazon.com/coral/com.amazon.bedrock/"),
            ),
        ],
        body: body.as_bytes().to_vec(),
    }
}

#[derive(Debug, Clone)]
struct Recorded {
    method: String,
    path: String,
    query: Option<String>,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

impl Recorded {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap()
    }
}

#[derive(Default)]
struct Shared {
    seen: Mutex<Vec<Recorded>>,
    script: Mutex<VecDeque<Behavior>>,
}

struct Fake {
    base: String,
    shared: Arc<Shared>,
    task: tokio::task::JoinHandle<()>,
}

impl Fake {
    async fn start(script: Vec<Behavior>) -> Fake {
        let shared = Arc::new(Shared {
            seen: Mutex::new(Vec::new()),
            script: Mutex::new(script.into()),
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new()
            .fallback(handle)
            .with_state(Arc::clone(&shared));
        let task = tokio::spawn(async move {
            if let Err(error) = axum::serve(listener, app).await {
                eprintln!("fake bedrock stopped: {error}");
            }
        });
        Fake {
            base: format!("http://{addr}"),
            shared,
            task,
        }
    }

    fn requests(&self) -> Vec<Recorded> {
        self.shared
            .seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn only(&self) -> Recorded {
        let seen = self.requests();
        assert_eq!(seen.len(), 1, "{seen:?}");
        seen[0].clone()
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn handle(State(shared): State<Arc<Shared>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let body = axum::body::to_bytes(body, usize::MAX)
        .await
        .unwrap_or_default();
    shared
        .seen
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Recorded {
            method: parts.method.to_string(),
            path: parts.uri.path().to_owned(),
            query: parts.uri.query().map(str::to_owned),
            headers: parts
                .headers
                .iter()
                .map(|(name, value)| {
                    (
                        name.as_str().to_owned(),
                        value.to_str().unwrap_or_default().to_owned(),
                    )
                })
                .collect(),
            body: body.to_vec(),
        });
    let behavior = {
        let mut script = shared.script.lock().unwrap_or_else(PoisonError::into_inner);
        if script.len() > 1 {
            script.pop_front()
        } else {
            script.front().cloned()
        }
    };
    match behavior {
        Some(Behavior::Reply {
            status,
            headers,
            body,
        }) => {
            let mut response = Response::new(Body::from(body));
            *response.status_mut() = axum::http::StatusCode::from_u16(status).unwrap();
            for (name, value) in headers {
                response
                    .headers_mut()
                    .insert(name, axum::http::HeaderValue::from_str(&value).unwrap());
            }
            response
        }
        Some(Behavior::Stream(chunks)) => {
            let mut response = Response::new(Body::from_stream(stream::iter(
                chunks
                    .into_iter()
                    .map(|chunk| Ok::<_, Infallible>(Bytes::from(chunk))),
            )));
            response.headers_mut().insert(
                "content-type",
                axum::http::HeaderValue::from_static("application/vnd.amazon.eventstream"),
            );
            response
        }
        None => {
            let mut response = Response::new(Body::empty());
            *response.status_mut() = axum::http::StatusCode::NOT_IMPLEMENTED;
            response
        }
    }
}

// ---- Event-stream frames ----

fn message(message_type: &str, name_header: &str, name: &str, payload: &[u8]) -> Vec<u8> {
    let message = Message::new(Bytes::copy_from_slice(payload))
        .add_header(Header::new(
            ":message-type",
            HeaderValue::String(message_type.to_owned().into()),
        ))
        .add_header(Header::new(
            name_header.to_owned(),
            HeaderValue::String(name.to_owned().into()),
        ))
        .add_header(Header::new(
            ":content-type",
            HeaderValue::String("application/json".to_owned().into()),
        ));
    let mut out = Vec::new();
    write_message_to(&message, &mut out).unwrap();
    out
}

fn event(name: &str, payload: &Value) -> Vec<u8> {
    message(
        "event",
        ":event-type",
        name,
        &serde_json::to_vec(payload).unwrap(),
    )
}

fn exception(name: &str) -> Vec<u8> {
    message(
        "exception",
        ":exception-type",
        name,
        br#"{"message":"boom"}"#,
    )
}

/// A `chunk` event of InvokeModelWithResponseStream: one Anthropic event, base64 encoded.
fn chunk(anthropic: &Value) -> Vec<u8> {
    let bytes = STANDARD.encode(serde_json::to_vec(anthropic).unwrap());
    event("chunk", &json!({ "bytes": bytes }))
}

/// A complete ConverseStream: documented event syntax
/// (https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ConverseStream.html,
/// read 2026-11-06), doc example, not recorded.
fn converse_stream(text: &[&str], usage: Value) -> Vec<Vec<u8>> {
    let mut frames = vec![event("messageStart", &json!({ "role": "assistant" }))];
    frames.extend(text.iter().map(|piece| {
        event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0, "delta": { "text": piece } }),
        )
    }));
    frames.push(event(
        "contentBlockStop",
        &json!({ "contentBlockIndex": 0 }),
    ));
    frames.push(event("messageStop", &json!({ "stopReason": "end_turn" })));
    frames.push(event(
        "metadata",
        &json!({ "usage": usage, "metrics": { "latencyMs": 100 } }),
    ));
    frames
}

fn usage_json(input: u64, output: u64) -> Value {
    json!({ "inputTokens": input, "outputTokens": output, "totalTokens": input + output })
}

// ---- The adapter under test ----

struct Target {
    adapter: BedrockAdapter,
    row: DeploymentRow,
    base: Url,
}

impl Target {
    fn new(base: &str, model: &str, provider: &[(&str, &str)]) -> Target {
        Target::with_policy(base, model, provider, UnsupportedPolicy::Reject)
    }

    fn with_policy(
        base: &str,
        model: &str,
        provider: &[(&str, &str)],
        policy: UnsupportedPolicy,
    ) -> Target {
        let base = Url::parse(base).unwrap();
        let params = DeploymentParams {
            unsupported_params: policy,
            provider: provider
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
            ..DeploymentParams::default()
        };
        Target {
            adapter: adapter(),
            row: DeploymentRow {
                id: DeploymentId::new(Ulid::new()),
                model_group_id: ModelGroupId::new(Ulid::new()),
                owner_org: None,
                provider: PROVIDER_ID.to_owned(),
                endpoint: Endpoint::Url {
                    base_url: base.clone(),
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
            },
            base,
        }
    }

    fn view(&self) -> DeploymentView<'_> {
        DeploymentView {
            row: &self.row,
            captured_model: None,
            base_url: &self.base,
            provider_params: &self.row.params.provider,
            flags: None,
        }
    }

    async fn chat(
        &self,
        body: Value,
        credentials: &ResolvedCredentials,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let view = self.view();
        let span = tracing::Span::none();
        self.adapter
            .chat(call(
                serde_json::from_value(body).unwrap(),
                &view,
                credentials,
                &span,
            ))
            .await
    }

    async fn messages(
        &self,
        body: Value,
        credentials: &ResolvedCredentials,
    ) -> Result<Outcome<messages::Response, messages::StreamEvent>, UpstreamError> {
        let view = self.view();
        let span = tracing::Span::none();
        self.adapter
            .messages(call(
                serde_json::from_value(body).unwrap(),
                &view,
                credentials,
                &span,
            ))
            .await
    }

    async fn count(&self, body: Value) -> Result<messages::CountTokensResponse, UpstreamError> {
        let view = self.view();
        let span = tracing::Span::none();
        self.adapter
            .count_tokens(call(
                serde_json::from_value(body).unwrap(),
                &view,
                &ResolvedCredentials::None,
                &span,
            ))
            .await
    }

    fn bound(
        &self,
        body: FrozenBody,
        input_tokens: Option<u64>,
    ) -> Result<litellm_domain::cost::bound::UpperBound, litellm_domain::cost::bound::Unboundable>
    {
        let request = FrozenRequest {
            priced_at: jiff::Timestamp::UNIX_EPOCH,
            body,
            raw: Bytes::new(),
            input_tokens,
            n: 1,
            has_images: false,
            image_count: 0,
            tool_schema_bytes: 0,
            streaming: false,
        };
        self.adapter.bound(&self.view(), &request, &price())
    }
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
        timeouts: timeouts(),
        request_budget: Instant::now() + Duration::from_secs(60),
        cancel: CancellationToken::new(),
        span,
        attempt_index: 0,
        session_id: None,
        client_headers: litellm_ports::provider::ClientHeaders::default(),
    }
}

fn complete<R, C>(outcome: Result<Outcome<R, C>, UpstreamError>) -> (R, Usage) {
    match outcome {
        Ok(Outcome::Complete(response, usage)) => (response, usage),
        Ok(Outcome::Stream(_)) => panic!("a stream, not a response"),
        Err(error) => panic!("failed: {error:?}"),
    }
}

fn streaming<R, C>(
    outcome: Result<Outcome<R, C>, UpstreamError>,
) -> BoxStream<'static, Result<StreamItem<C>, UpstreamError>> {
    match outcome {
        Ok(Outcome::Stream(stream)) => stream,
        Ok(Outcome::Complete(..)) => panic!("a response, not a stream"),
        Err(error) => panic!("failed: {error:?}"),
    }
}

fn failure<R, C>(outcome: Result<Outcome<R, C>, UpstreamError>) -> UpstreamError {
    match outcome {
        Err(error) => error,
        Ok(_) => panic!("expected a failure"),
    }
}

struct Drained<C> {
    chunks: Vec<C>,
    usage: Option<Usage>,
    error: Option<UpstreamError>,
}

async fn drain<C>(
    mut stream: BoxStream<'static, Result<StreamItem<C>, UpstreamError>>,
) -> Drained<C> {
    let mut drained = Drained {
        chunks: Vec::new(),
        usage: None,
        error: None,
    };
    while let Some(item) = stream.next().await {
        match item {
            Ok(StreamItem::Event(chunk)) => drained.chunks.push(chunk),
            Ok(StreamItem::Usage(usage)) => drained.usage = Some(usage),
            Err(error) => {
                drained.error = Some(error);
                break;
            }
        }
    }
    drained
}

fn stream_request(model: &str) -> Value {
    json!({ "model": model, "stream": true, "max_tokens": 50,
            "messages": [{ "role": "user", "content": "hi" }] })
}

fn simple_request(model: &str) -> Value {
    json!({ "model": model, "max_tokens": 50,
            "messages": [{ "role": "user", "content": "hi" }] })
}

/// The Converse reply of the documentation's first example
/// (https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html, read
/// 2026-11-06), doc example, not recorded.
fn doc_reply() -> Value {
    json!({
        "output": { "message": { "content": [{ "text": "<text generated by the model>" }],
                                 "role": "assistant" } },
        "stopReason": "end_turn",
        "usage": { "inputTokens": 30, "outputTokens": 628, "totalTokens": 658 },
        "metrics": { "latencyMs": 1275 }
    })
}

// ---- SigV4 ----

fn hmac_sha256(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut mac = Hmac::<Sha256>::new_from_slice(key).unwrap();
    mac.update(data);
    mac.finalize().into_bytes().to_vec()
}

struct Authorization {
    scope: String,
    signed: Vec<String>,
    signature: String,
}

fn parse_authorization(value: &str) -> Authorization {
    let rest = value.strip_prefix("AWS4-HMAC-SHA256 ").unwrap();
    let mut scope = String::new();
    let mut signed = Vec::new();
    let mut signature = String::new();
    for part in rest.split(", ") {
        if let Some(found) = part.strip_prefix("Credential=") {
            scope = found.to_owned();
        } else if let Some(found) = part.strip_prefix("SignedHeaders=") {
            signed = found.split(';').map(str::to_owned).collect();
        } else if let Some(found) = part.strip_prefix("Signature=") {
            signature = found.to_owned();
        }
    }
    Authorization {
        scope,
        signed,
        signature,
    }
}

/// Every byte but an unreserved one and `/` percent-encoded: the canonical URI of a service that
/// is not S3 encodes the path a second time.
fn double_encode(path: &str) -> String {
    path.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b'/' => {
                char::from(b).to_string()
            }
            other => format!("%{other:02X}"),
        })
        .collect()
}

/// An independent SigV4 implementation written from the AWS specification: the signature the
/// received request must carry.
fn expected_signature(
    method: &str,
    path: &str,
    query: &str,
    headers: &BTreeMap<String, String>,
    body: &[u8],
    secret: &str,
    authorization: &Authorization,
) -> String {
    let fields: Vec<&str> = authorization.scope.split('/').collect();
    let (date, region, service) = (fields[1], fields[2], fields[3]);
    let canonical_headers: String = authorization
        .signed
        .iter()
        .map(|name| format!("{name}:{}\n", headers[name].trim()))
        .collect();
    let canonical = format!(
        "{method}\n{}\n{query}\n{canonical_headers}\n{}\n{}",
        double_encode(path),
        authorization.signed.join(";"),
        hex::encode(Sha256::digest(body))
    );
    let to_sign = format!(
        "AWS4-HMAC-SHA256\n{}\n{date}/{region}/{service}/aws4_request\n{}",
        headers["x-amz-date"],
        hex::encode(Sha256::digest(canonical.as_bytes()))
    );
    let key = [date, region, service, "aws4_request"]
        .iter()
        .fold(format!("AWS4{secret}").into_bytes(), |key, scope| {
            hmac_sha256(&key, scope.as_bytes())
        });
    hex::encode(hmac_sha256(&key, to_sign.as_bytes()))
}

fn expected_for(recorded: &Recorded, authorization: &Authorization) -> String {
    expected_signature(
        "POST",
        &recorded.path,
        "",
        &recorded.headers,
        &recorded.body,
        SECRET_KEY,
        authorization,
    )
}

#[test]
fn sigv4_reference_verifier_matches_the_aws_vector() {
    // AWS Signature V4 test suite, `get-vanilla` (https://docs.aws.amazon.com/general/latest/gr/signature-v4-test-suite.html,
    // read 2026-11-06): the verifier the adapter tests rely on must reproduce AWS's signature.
    let authorization = parse_authorization(
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, \
         SignedHeaders=host;x-amz-date, \
         Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31",
    );
    let headers = BTreeMap::from([
        ("host".to_owned(), "example.amazonaws.com".to_owned()),
        ("x-amz-date".to_owned(), "20150830T123600Z".to_owned()),
    ]);
    assert_eq!(
        expected_signature("GET", "/", "", &headers, b"", SECRET_KEY, &authorization),
        authorization.signature
    );
}

#[tokio::test]
async fn sigv4_signs_overridden_endpoint() {
    let fake = Fake::start(vec![json_reply(&doc_reply())]).await;
    let target = Target::new(&fake.base, CLAUDE, &[("region", "us-east-2")]);
    let (_, usage) = complete(target.chat(simple_request(CLAUDE), &sigv4()).await);
    assert_eq!(usage.usage_source, UsageSource::Upstream);
    let recorded = fake.only();
    assert_eq!(
        recorded.path,
        "/model/anthropic.claude-3-5-sonnet-20241022-v2%3A0/converse"
    );
    let authorization = parse_authorization(&recorded.headers["authorization"]);
    assert_eq!(
        authorization.scope,
        "AKIDEXAMPLE/20261105/us-east-2/bedrock/aws4_request"
    );
    for header in ["host", "x-amz-date", "content-type"] {
        assert!(authorization.signed.iter().any(|s| s == header), "{header}");
    }
    assert_eq!(
        recorded.headers["host"],
        fake.base.trim_start_matches("http://")
    );
    assert_eq!(recorded.headers["x-amz-date"], "20261105T090000Z");
    assert_eq!(
        expected_for(&recorded, &authorization),
        authorization.signature
    );
}

#[tokio::test]
async fn sigv4_region_falls_back_to_the_model_arn_and_encodes_it() {
    let arn = "arn:aws:bedrock:eu-west-1:123456789012:inference-profile/eu.anthropic.claude-3-5-sonnet-20241022-v2:0";
    let fake = Fake::start(vec![json_reply(&doc_reply())]).await;
    let target = Target::new(&fake.base, arn, &[]);
    complete(target.chat(simple_request(arn), &sigv4()).await);
    let recorded = fake.only();
    assert_eq!(
        recorded.path,
        "/model/arn%3Aaws%3Abedrock%3Aeu-west-1%3A123456789012%3Ainference-profile%2Feu.anthropic.claude-3-5-sonnet-20241022-v2%3A0/converse"
    );
    let authorization = parse_authorization(&recorded.headers["authorization"]);
    assert_eq!(
        authorization.scope,
        "AKIDEXAMPLE/20261105/eu-west-1/bedrock/aws4_request"
    );
    assert_eq!(
        expected_for(&recorded, &authorization),
        authorization.signature
    );
}

#[tokio::test]
async fn sigv4_without_a_region_or_with_an_invalid_one_sends_nothing() {
    let fake = Fake::start(vec![json_reply(&doc_reply())]).await;
    for provider in [&[][..], &[("region", "us east")][..]] {
        let target = Target::new(&fake.base, CLAUDE, provider);
        let error = failure(target.chat(simple_request(CLAUDE), &sigv4()).await);
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, false)
        );
    }
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn bearer_key_is_sent_unsigned() {
    let fake = Fake::start(vec![json_reply(&doc_reply())]).await;
    let target = Target::new(&fake.base, CLAUDE, &[]);
    let credentials = target
        .adapter
        .credentials_for(&SecretValue::new("bedrock-api-key"))
        .unwrap();
    complete(target.chat(simple_request(CLAUDE), &credentials).await);
    let recorded = fake.only();
    assert_eq!(recorded.headers["authorization"], "Bearer bedrock-api-key");
    assert!(!recorded.headers.contains_key("x-amz-date"));
}

// ---- The Converse request ----

#[tokio::test]
async fn converse_maps_cache_point() {
    let fake = Fake::start(vec![json_reply(&json!({
        "output": { "message": { "role": "assistant", "content": [{ "text": "ok" }] } },
        "stopReason": "end_turn",
        "usage": { "inputTokens": 10, "outputTokens": 5, "totalTokens": 65,
                   "cacheWriteInputTokens": 50, "cacheReadInputTokens": 7 }
    }))])
    .await;
    let target = Target::new(&fake.base, CLAUDE, &[]);
    let schema = json!({ "type": "object", "properties": { "q": { "type": "string" } } });
    let request = json!({
        "model": CLAUDE, "max_tokens": 100,
        "messages": [
            { "role": "system", "content": [{ "type": "text", "text": "be brief",
                                              "cache_control": { "type": "ephemeral" } }] },
            { "role": "user", "content": [{ "type": "text", "text": "hello",
                                            "cache_control": { "type": "ephemeral", "ttl": "1h" } }] }
        ],
        "tools": [{ "type": "function", "cache_control": { "type": "ephemeral" },
                    "function": { "name": "lookup", "description": "d", "parameters": schema } }]
    });
    let (response, usage) = complete(target.chat(request, &none()).await);
    assert_eq!(
        fake.only().json(),
        json!({
            "system": [{ "text": "be brief" }, { "cachePoint": { "type": "default" } }],
            "messages": [{ "role": "user",
                           "content": [{ "text": "hello" },
                                       { "cachePoint": { "type": "default", "ttl": "1h" } }] }],
            "inferenceConfig": { "maxTokens": 100 },
            "toolConfig": { "tools": [
                { "toolSpec": { "name": "lookup", "description": "d",
                                "inputSchema": { "json": schema } } },
                { "cachePoint": { "type": "default" } }] }
        })
    );
    assert_eq!(
        (
            usage.input_uncached,
            usage.cache_read,
            usage.cache_write_1h,
            usage.cache_write_5m
        ),
        (10, 7, 50, 0),
        "the write is metered under the TTL the request asked for"
    );
    let wire = match &response.usage {
        litellm_protocol::Nullable::Value(usage) => usage,
        _ => panic!("no usage"),
    };
    assert_eq!(wire.prompt_tokens, Some(67));
    assert_eq!(wire.completion_tokens, Some(5));
}

fn none() -> ResolvedCredentials {
    ResolvedCredentials::None
}

#[tokio::test]
async fn converse_cache_point_without_ttl_meters_the_five_minute_write() {
    let fake = Fake::start(vec![json_reply(&json!({
        "output": { "message": { "role": "assistant", "content": [{ "text": "ok" }] } },
        "stopReason": "end_turn",
        "usage": { "inputTokens": 10, "outputTokens": 5, "cacheWriteInputTokens": 50 }
    }))])
    .await;
    let target = Target::new(&fake.base, CLAUDE, &[]);
    let request = json!({ "model": CLAUDE, "max_tokens": 10, "messages": [
        { "role": "user", "content": [{ "type": "text", "text": "hello",
                                        "cache_control": { "type": "ephemeral" } }] }] });
    let (_, usage) = complete(target.chat(request, &none()).await);
    assert_eq!((usage.cache_write_5m, usage.cache_write_1h), (50, 0));
}

#[tokio::test]
async fn converse_maps_roles_tools_and_inference_config() {
    let fake = Fake::start(vec![json_reply(&doc_reply())]).await;
    let target = Target::new(&fake.base, NOVA, &[]);
    let request = json!({
        "model": NOVA, "max_tokens": 50, "temperature": 0.2, "top_p": 0.9, "stop": ["x"],
        "messages": [
            { "role": "system", "content": "s" },
            { "role": "user", "content": "q" },
            { "role": "assistant", "content": null,
              "tool_calls": [{ "id": "call.1", "type": "function",
                               "function": { "name": "f", "arguments": "{\"a\":1}" } }] },
            { "role": "tool", "tool_call_id": "call.1", "content": "ok" },
            { "role": "user", "content": "next" }
        ],
        "tools": [{ "type": "function", "function": { "name": "f",
                    "parameters": { "type": "object", "properties": { "a": { "type": "integer" } } } } }],
        "tool_choice": { "type": "function", "function": { "name": "f" } }
    });
    complete(target.chat(request, &none()).await);
    assert_eq!(
        fake.only().json(),
        json!({
            "system": [{ "text": "s" }],
            "messages": [
                { "role": "user", "content": [{ "text": "q" }] },
                { "role": "assistant", "content": [{ "toolUse": {
                    "toolUseId": "call_1", "name": "f", "input": { "a": 1 } } }] },
                { "role": "user", "content": [
                    { "toolResult": { "toolUseId": "call_1", "content": [{ "text": "ok" }] } },
                    { "text": "next" }] }
            ],
            "inferenceConfig": { "maxTokens": 50, "temperature": 0.2, "topP": 0.9,
                                 "stopSequences": ["x"] },
            "toolConfig": {
                "tools": [{ "toolSpec": { "name": "f", "inputSchema": { "json": {
                    "type": "object", "properties": { "a": { "type": "integer" } } } } } }],
                "toolChoice": { "tool": { "name": "f" } } }
        })
    );
}

#[tokio::test]
async fn converse_claude_thinking_top_k_and_signature_round_trip() {
    let fake = Fake::start(vec![json_reply(&doc_reply())]).await;
    let target = Target::new(&fake.base, CLAUDE, &[]);
    let request = json!({
        "model": CLAUDE, "max_tokens": 4096, "reasoning_effort": "medium", "top_k": 40,
        "messages": [
            { "role": "user", "content": "q" },
            { "role": "assistant", "content": "a",
              "thinking_blocks": [
                  { "type": "thinking", "thinking": "hm", "signature": "sig-1" },
                  { "type": "redacted_thinking", "data": "cmVk" }] },
            { "role": "user", "content": "more" }]
    });
    complete(target.chat(request, &none()).await);
    let body = fake.only().json();
    assert_eq!(
        body["additionalModelRequestFields"],
        json!({ "top_k": 40, "thinking": { "type": "enabled", "budget_tokens": 2048 } })
    );
    assert_eq!(
        body["messages"][1]["content"],
        json!([
            { "reasoningContent": { "reasoningText": { "text": "hm", "signature": "sig-1" } } },
            { "reasoningContent": { "redactedContent": "cmVk" } },
            { "text": "a" }])
    );
}

#[tokio::test]
async fn converse_images_and_documents_must_be_inline() {
    let fake = Fake::start(vec![json_reply(&doc_reply())]).await;
    let target = Target::new(&fake.base, NOVA, &[]);
    let inline = json!({ "model": NOVA, "max_tokens": 5, "messages": [{ "role": "user", "content": [
        { "type": "image_url", "image_url": { "url": "data:image/png;base64,iVBOR" } },
        { "type": "file", "file": { "file_data": "data:application/pdf;base64,JVBER",
                                    "filename": "my report.pdf" } }] }] });
    complete(target.chat(inline, &none()).await);
    assert_eq!(
        fake.only().json()["messages"][0]["content"],
        json!([
            { "image": { "format": "png", "source": { "bytes": "iVBOR" } } },
            { "document": { "format": "pdf", "name": "my reportpdf",
                            "source": { "bytes": "JVBER" } } }])
    );
    let remote = json!({ "model": NOVA, "max_tokens": 5, "messages": [{ "role": "user", "content": [
        { "type": "image_url", "image_url": { "url": "https://example.com/a.png" } }] }] });
    let error = failure(target.chat(remote, &none()).await);
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert_eq!(fake.requests().len(), 1, "a refused request is never sent");
}

#[tokio::test]
async fn converse_refuses_unsupported_parameters_and_n_but_drops_under_drop() {
    let fake = Fake::start(vec![json_reply(&doc_reply())]).await;
    let mut request = simple_request(NOVA);
    request["logprobs"] = json!(true);
    request["reasoning_effort"] = json!("low");
    let reject = Target::new(&fake.base, NOVA, &[]);
    let error = failure(reject.chat(request.clone(), &none()).await);
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert!(fake.requests().is_empty());

    let drop = Target::with_policy(&fake.base, NOVA, &[], UnsupportedPolicy::Drop);
    complete(drop.chat(request.clone(), &none()).await);
    let body = fake.only().json();
    assert!(body.get("logprobs").is_none() && body.get("additionalModelRequestFields").is_none());

    request["n"] = json!(2);
    let error = failure(drop.chat(request, &none()).await);
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false),
        "n is never dropped"
    );
    assert_eq!(fake.requests().len(), 1);
}

// ---- The Converse reply ----

#[tokio::test]
async fn converse_reply_maps_text_usage_and_finish_reason() {
    let fake = Fake::start(vec![json_reply(&doc_reply())]).await;
    let target = Target::new(&fake.base, NOVA, &[]);
    let (response, usage) = complete(target.chat(simple_request(NOVA), &none()).await);
    let choice = &response.choices[0];
    assert_eq!(choice.message.role, "assistant");
    assert_eq!(
        choice.message.content.value().map(String::as_str),
        Some("<text generated by the model>")
    );
    assert_eq!(
        choice.finish_reason.value().map(String::as_str),
        Some("stop")
    );
    assert_eq!(response.model, NOVA);
    assert_eq!(
        usage,
        Usage {
            input_uncached: 30,
            output_text: 628,
            requests: 1,
            usage_source: UsageSource::Upstream,
            ..Usage::default()
        }
    );
}

#[tokio::test]
async fn converse_reply_maps_tool_use_reasoning_and_stop_reasons() {
    let reply = |stop: &str| {
        json_reply(&json!({
            "output": { "message": { "role": "assistant", "content": [
                { "reasoningContent": { "reasoningText": { "text": "think", "signature": "sig-9" } } },
                { "reasoningContent": { "redactedContent": "cmVk" } },
                { "toolUse": { "toolUseId": "tooluse_1", "name": "f", "input": { "a": 1 } } }] } },
            "stopReason": stop,
            "usage": { "inputTokens": 3, "outputTokens": 4, "cacheReadInputTokens": 2 }
        }))
    };
    let fake = Fake::start(vec![
        reply("tool_use"),
        reply("max_tokens"),
        reply("content_filtered"),
    ])
    .await;
    let target = Target::new(&fake.base, CLAUDE, &[]);
    let mut reasons = Vec::new();
    for _ in 0..3 {
        let (response, usage) = complete(target.chat(simple_request(CLAUDE), &none()).await);
        let choice = &response.choices[0];
        reasons.push(choice.finish_reason.value().cloned().unwrap());
        let call = &choice.message.tool_calls.as_ref().unwrap()[0];
        assert_eq!(
            (
                call.id.as_str(),
                call.function.name.as_str(),
                call.function.arguments.as_str()
            ),
            ("tooluse_1", "f", r#"{"a":1}"#)
        );
        assert!(matches!(
            choice.message.content,
            litellm_protocol::Nullable::Null
        ));
        assert_eq!(choice.message.reasoning_content.as_deref(), Some("think"));
        let blocks =
            serde_json::to_value(choice.message.thinking_blocks.as_ref().unwrap()).unwrap();
        assert_eq!(
            blocks,
            json!([{ "type": "thinking", "thinking": "think", "signature": "sig-9" },
                   { "type": "redacted_thinking", "data": "cmVk" }])
        );
        assert_eq!(
            (usage.input_uncached, usage.cache_read, usage.output_text),
            (3, 2, 4)
        );
    }
    assert_eq!(reasons, ["tool_calls", "length", "content_filter"]);
}

#[tokio::test]
async fn converse_reply_without_usage_is_estimated_and_malformed_body_is_an_error() {
    let fake = Fake::start(vec![
        json_reply(
            &json!({ "output": { "message": { "role": "assistant", "content": [{ "text": "x" }] } },
                            "stopReason": "end_turn" }),
        ),
        Behavior::Reply {
            status: 200,
            headers: vec![],
            body: b"{not json".to_vec(),
        },
    ])
    .await;
    let target = Target::new(&fake.base, NOVA, &[]);
    let (_, usage) = complete(target.chat(simple_request(NOVA), &none()).await);
    assert_eq!(usage.usage_source, UsageSource::Estimated);
    let error = failure(target.chat(simple_request(NOVA), &none()).await);
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

// ---- Failures ----

#[tokio::test]
async fn http_failures_are_classified_with_their_error_type() {
    let cases = [
        (
            429,
            "ThrottlingException",
            "{\"message\":\"slow down\"}",
            UpstreamErrorClass::RateLimited,
        ),
        (
            403,
            "AccessDeniedException",
            "{\"message\":\"no\"}",
            UpstreamErrorClass::Auth,
        ),
        (
            404,
            "ResourceNotFoundException",
            "{\"message\":\"gone\"}",
            UpstreamErrorClass::NotFound,
        ),
        (
            400,
            "ValidationException",
            "{\"message\":\"bad\"}",
            UpstreamErrorClass::BadRequest,
        ),
        (
            400,
            "ValidationException",
            "{\"message\":\"Input is too long for requested model.\"}",
            UpstreamErrorClass::ContextWindow,
        ),
        (
            424,
            "ModelErrorException",
            "{\"message\":\"model\"}",
            UpstreamErrorClass::Server,
        ),
        (
            408,
            "ModelTimeoutException",
            "{\"message\":\"slow\"}",
            UpstreamErrorClass::Timeout,
        ),
        (
            503,
            "ServiceUnavailableException",
            "{\"message\":\"down\"}",
            UpstreamErrorClass::Overloaded,
        ),
        (
            500,
            "InternalServerException",
            "{\"message\":\"oops\"}",
            UpstreamErrorClass::Server,
        ),
    ];
    for (status, kind, body, class) in cases {
        let fake = Fake::start(vec![error_reply(status, kind, body)]).await;
        let target = Target::new(&fake.base, NOVA, &[]);
        let error = failure(target.chat(simple_request(NOVA), &none()).await);
        assert_eq!(
            (
                error.class,
                error.status,
                error.provider_code.as_deref(),
                error.sent
            ),
            (class, Some(status), Some(kind), true),
            "{status} {kind}"
        );
    }
}

#[tokio::test]
async fn proven_zero_statuses_are_the_documented_unbilled_ones() {
    let target = Target::new("http://127.0.0.1:1", NOVA, &[]);
    let statuses = target.adapter.proven_zero_statuses(&target.view());
    assert_eq!(
        statuses.into_iter().collect::<Vec<_>>(),
        [400, 403, 404, 429]
    );
}

// ---- Event-streams ----

#[tokio::test]
async fn converse_stream_maps_events_and_ends_with_usage() {
    let fake = Fake::start(vec![Behavior::Stream(converse_stream(
        &["hel", "lo"],
        usage_json(30, 7),
    ))])
    .await;
    let target = Target::new(&fake.base, NOVA, &[]);
    let drained = drain(streaming(target.chat(stream_request(NOVA), &none()).await)).await;
    assert!(drained.error.is_none(), "{:?}", drained.error);
    let rendered: Vec<Value> = drained
        .chunks
        .iter()
        .map(|chunk| serde_json::to_value(&chunk.choices[0]).unwrap())
        .collect();
    assert_eq!(rendered[0]["delta"]["role"], "assistant");
    assert_eq!(rendered[1]["delta"]["content"], "hel");
    assert_eq!(rendered[2]["delta"]["content"], "lo");
    assert_eq!(rendered[3]["finish_reason"], "stop");
    assert_eq!(rendered.len(), 4);
    assert!(
        drained
            .chunks
            .iter()
            .all(|c| c.model.as_deref() == Some(NOVA))
    );
    let usage = drained.usage.unwrap();
    assert_eq!((usage.input_uncached, usage.output_text), (30, 7));
    assert_eq!(
        fake.only().path,
        "/model/amazon.nova-lite-v1%3A0/converse-stream"
    );
}

#[tokio::test]
async fn converse_stream_maps_tool_use_and_reasoning() {
    let frames = vec![
        event("messageStart", &json!({ "role": "assistant" })),
        event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0,
              "delta": { "reasoningContent": { "text": "th" } } }),
        ),
        event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 0,
              "delta": { "reasoningContent": { "signature": "sig" } } }),
        ),
        event("contentBlockStop", &json!({ "contentBlockIndex": 0 })),
        event(
            "contentBlockStart",
            &json!({ "contentBlockIndex": 1,
              "start": { "toolUse": { "toolUseId": "t1", "name": "f" } } }),
        ),
        event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 1,
              "delta": { "toolUse": { "input": "{\"a\"" } } }),
        ),
        event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 1,
              "delta": { "toolUse": { "input": ":1}" } } }),
        ),
        event("contentBlockStop", &json!({ "contentBlockIndex": 1 })),
        event("messageStop", &json!({ "stopReason": "tool_use" })),
        event("metadata", &json!({ "usage": usage_json(5, 6) })),
    ];
    let fake = Fake::start(vec![Behavior::Stream(frames)]).await;
    let target = Target::new(&fake.base, CLAUDE, &[]);
    let drained = drain(streaming(
        target.chat(stream_request(CLAUDE), &none()).await,
    ))
    .await;
    assert!(drained.error.is_none(), "{:?}", drained.error);
    let delta = |i: usize| serde_json::to_value(&drained.chunks[i].choices[0].delta).unwrap();
    assert_eq!(delta(1)["reasoning_content"], "th");
    assert_eq!(delta(2)["thinking_blocks"][0]["signature"], "sig");
    assert_eq!(
        delta(3)["tool_calls"][0],
        json!({ "index": 0, "id": "t1", "type": "function",
                "function": { "name": "f", "arguments": "" } })
    );
    assert_eq!(
        delta(4)["tool_calls"][0],
        json!({ "index": 0, "function": { "arguments": "{\"a\"" } })
    );
    assert_eq!(delta(5)["tool_calls"][0]["function"]["arguments"], ":1}");
    assert_eq!(
        serde_json::to_value(&drained.chunks[6].choices[0]).unwrap()["finish_reason"],
        "tool_calls"
    );
    assert_eq!(drained.usage.unwrap().output_text, 6);
}

#[tokio::test]
async fn converse_stream_tool_delta_for_another_block_is_malformed() {
    let frames = vec![
        event("messageStart", &json!({ "role": "assistant" })),
        event(
            "contentBlockStart",
            &json!({ "contentBlockIndex": 1,
              "start": { "toolUse": { "toolUseId": "t1", "name": "f" } } }),
        ),
        event(
            "contentBlockDelta",
            &json!({ "contentBlockIndex": 2,
              "delta": { "toolUse": { "input": "{}" } } }),
        ),
    ];
    let fake = Fake::start(vec![Behavior::Stream(frames)]).await;
    let target = Target::new(&fake.base, NOVA, &[]);
    let drained = drain(streaming(target.chat(stream_request(NOVA), &none()).await)).await;
    let error = drained.error.unwrap();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

#[tokio::test]
async fn stream_exceptions_map_to_their_classes() {
    let cases = [
        ("throttlingException", UpstreamErrorClass::RateLimited, 429),
        (
            "serviceUnavailableException",
            UpstreamErrorClass::Overloaded,
            503,
        ),
        ("modelTimeoutException", UpstreamErrorClass::Timeout, 408),
        ("validationException", UpstreamErrorClass::BadRequest, 400),
        ("modelStreamErrorException", UpstreamErrorClass::Server, 424),
        ("internalServerException", UpstreamErrorClass::Server, 500),
    ];
    for (name, class, status) in cases {
        let frames = vec![
            event("messageStart", &json!({ "role": "assistant" })),
            exception(name),
        ];
        let fake = Fake::start(vec![Behavior::Stream(frames)]).await;
        let target = Target::new(&fake.base, NOVA, &[]);
        let drained = drain(streaming(target.chat(stream_request(NOVA), &none()).await)).await;
        assert_eq!(drained.chunks.len(), 1);
        let error = drained.error.unwrap();
        assert_eq!(
            (
                error.class,
                error.status,
                error.provider_code.as_deref(),
                error.sent
            ),
            (class, Some(status), Some(name), true),
            "{name}"
        );
    }
}

#[tokio::test]
async fn stream_ended_before_usage_is_a_connection_failure() {
    let mut frames = converse_stream(&["a"], usage_json(1, 1));
    frames.pop();
    let fake = Fake::start(vec![Behavior::Stream(frames)]).await;
    let target = Target::new(&fake.base, NOVA, &[]);
    let drained = drain(streaming(target.chat(stream_request(NOVA), &none()).await)).await;
    assert!(drained.usage.is_none());
    let error = drained.error.unwrap();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Connection, true)
    );
}

async fn error_of_bytes(bytes: Vec<u8>) -> (usize, UpstreamError) {
    let fake = Fake::start(vec![Behavior::Stream(vec![bytes])]).await;
    let target = Target::new(&fake.base, NOVA, &[]);
    let drained = drain(streaming(target.chat(stream_request(NOVA), &none()).await)).await;
    (
        drained.chunks.len(),
        drained.error.expect("the stream must fail"),
    )
}

#[tokio::test]
async fn malformed_frames_fail_the_stream_without_panicking() {
    let valid = event("messageStart", &json!({ "role": "assistant" }));
    let mut corrupt_message_crc = valid.clone();
    *corrupt_message_crc.last_mut().unwrap() ^= 0xFF;
    let mut corrupt_prelude_crc = valid.clone();
    corrupt_prelude_crc[8] ^= 0xFF;
    let mut corrupt_payload = valid.clone();
    let payload_at = corrupt_payload.len() - 6;
    corrupt_payload[payload_at] ^= 0x01;
    let declared_huge = {
        let mut bytes = vec![0xFF, 0xFF, 0xFF, 0xFF];
        bytes.extend([0u8; 12]);
        bytes
    };
    let declared_tiny = {
        let mut bytes = vec![0, 0, 0, 8];
        bytes.extend([0u8; 12]);
        bytes
    };
    let cut_inside = valid[..valid.len() - 3].to_vec();
    for (name, bytes) in [
        ("message crc", corrupt_message_crc),
        ("prelude crc", corrupt_prelude_crc),
        ("payload bit flip", corrupt_payload),
        ("declared length above the bound", declared_huge),
        ("declared length below a frame", declared_tiny),
        ("cut inside a frame", cut_inside),
    ] {
        let (chunks, error) = error_of_bytes(bytes).await;
        assert_eq!(chunks, 0, "{name}");
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{name}"
        );
    }
}

#[tokio::test]
async fn frames_without_the_headers_bedrock_sends_are_malformed() {
    let no_message_type = {
        let message = Message::new(Bytes::from_static(b"{}"));
        let mut out = Vec::new();
        write_message_to(&message, &mut out).unwrap();
        out
    };
    let no_event_type = message("event", ":content-type", "application/json", b"{}");
    let unknown_type = message("surprise", ":event-type", "messageStart", b"{}");
    let bad_json = message("event", ":event-type", "messageStop", b"{nope");
    for (name, bytes) in [
        ("no :message-type", no_message_type),
        ("no :event-type", no_event_type),
        ("unknown :message-type", unknown_type),
        ("payload that is not json", bad_json),
    ] {
        let (_, error) = error_of_bytes(bytes).await;
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{name}"
        );
    }
}

/// A `contentBlockDelta` whose payload is exactly `payload_len` bytes.
fn delta_of_len(payload_len: usize) -> Vec<u8> {
    let wrapper = br#"{"contentBlockIndex":0,"delta":{"text":""}}"#.len();
    let text = "a".repeat(payload_len - wrapper);
    let payload = format!(r#"{{"contentBlockIndex":0,"delta":{{"text":"{text}"}}}}"#);
    assert_eq!(payload.len(), payload_len);
    message(
        "event",
        ":event-type",
        "contentBlockDelta",
        payload.as_bytes(),
    )
}

#[tokio::test]
async fn event_payload_bound_is_inclusive() {
    let mut frames = vec![delta_of_len(MAX_EVENT_PAYLOAD_BYTES)];
    frames.extend(converse_stream(&[], usage_json(1, 1)).into_iter().skip(1));
    let fake = Fake::start(vec![Behavior::Stream(frames)]).await;
    let target = Target::new(&fake.base, NOVA, &[]);
    let drained = drain(streaming(target.chat(stream_request(NOVA), &none()).await)).await;
    assert!(drained.error.is_none(), "{:?}", drained.error);
    assert_eq!(drained.usage.unwrap().input_uncached, 1);
}

#[tokio::test]
async fn event_payload_above_the_bound_is_malformed() {
    let (chunks, error) = error_of_bytes(delta_of_len(MAX_EVENT_PAYLOAD_BYTES + 1)).await;
    assert_eq!(chunks, 0);
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

// ---- InvokeModel (messages) ----

fn claude_messages(extra: Value) -> Value {
    let mut request = json!({ "model": CLAUDE, "max_tokens": 10,
        "messages": [{ "role": "user", "content": "hi" }] });
    for (key, value) in extra.as_object().unwrap() {
        request[key] = value.clone();
    }
    request
}

/// The Anthropic message of the AWS documentation's response shape
/// (https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-anthropic-claude-messages-request-response.html,
/// read 2026-11-06), cache counters added from Anthropic's usage object, doc example, not recorded.
fn anthropic_reply() -> Value {
    json!({ "id": "msg_bdrk_1", "type": "message", "role": "assistant", "model": CLAUDE,
            "content": [{ "type": "text", "text": "hi" }],
            "stop_reason": "end_turn", "stop_sequence": null,
            "usage": { "input_tokens": 12, "output_tokens": 7,
                       "cache_creation_input_tokens": 4, "cache_read_input_tokens": 3,
                       "cache_creation": { "ephemeral_5m_input_tokens": 1,
                                           "ephemeral_1h_input_tokens": 3 } } })
}

#[tokio::test]
async fn invoke_body_drops_model_and_stream_and_names_the_anthropic_version() {
    let fake = Fake::start(vec![json_reply(&anthropic_reply())]).await;
    let target = Target::new(&fake.base, CLAUDE, &[]);
    let request = claude_messages(json!({ "stream": false, "temperature": 0.1,
        "metadata": { "user_id": "u" }, "service_tier": "auto" }));
    let (response, usage) = complete(target.messages(request, &none()).await);
    let recorded = fake.only();
    assert_eq!(
        recorded.path,
        "/model/anthropic.claude-3-5-sonnet-20241022-v2%3A0/invoke"
    );
    assert_eq!(
        recorded.json(),
        json!({ "anthropic_version": "bedrock-2023-05-31", "max_tokens": 10,
                "messages": [{ "role": "user", "content": "hi" }], "temperature": 0.1 })
    );
    assert_eq!(response.id, "msg_bdrk_1");
    assert_eq!(
        (
            usage.input_uncached,
            usage.cache_read,
            usage.cache_write_5m,
            usage.cache_write_1h,
            usage.output_text
        ),
        (12, 3, 1, 3, 7)
    );
}

#[tokio::test]
async fn invoke_refuses_unsupported_fields_and_non_claude_models() {
    let fake = Fake::start(vec![json_reply(&anthropic_reply())]).await;
    let request = claude_messages(json!({ "speed": "fast" }));
    let reject = Target::new(&fake.base, CLAUDE, &[]);
    let error = failure(reject.messages(request.clone(), &none()).await);
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert!(fake.requests().is_empty());

    let drop = Target::with_policy(&fake.base, CLAUDE, &[], UnsupportedPolicy::Drop);
    complete(drop.messages(request, &none()).await);
    assert!(fake.only().json().get("speed").is_none());

    let nova = Target::new(&fake.base, NOVA, &[]);
    let error = failure(
        nova.messages(claude_messages(json!({ "model": NOVA })), &none())
            .await,
    );
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert_eq!(fake.requests().len(), 1);
}

#[tokio::test]
async fn invoke_stream_forwards_events_and_merges_cumulative_usage() {
    let frames = vec![
        chunk(&json!({ "type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": CLAUDE, "content": [],
            "stop_reason": null, "usage": { "input_tokens": 12, "output_tokens": 1 } } })),
        chunk(&json!({ "type": "content_block_start", "index": 0,
                       "content_block": { "type": "text", "text": "" } })),
        chunk(&json!({ "type": "content_block_delta", "index": 0,
                       "delta": { "type": "text_delta", "text": "hi" } })),
        chunk(&json!({ "type": "content_block_stop", "index": 0 })),
        chunk(
            &json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" },
                       "usage": { "output_tokens": 9 } }),
        ),
        chunk(&json!({ "type": "message_stop",
                       "amazon-bedrock-invocationMetrics": { "inputTokenCount": 12 } })),
    ];
    let fake = Fake::start(vec![Behavior::Stream(frames)]).await;
    let target = Target::new(&fake.base, CLAUDE, &[]);
    let drained = drain(streaming(
        target.messages(stream_request(CLAUDE), &none()).await,
    ))
    .await;
    assert!(drained.error.is_none(), "{:?}", drained.error);
    let kinds: Vec<String> = drained
        .chunks
        .iter()
        .map(|event| {
            serde_json::to_value(event).unwrap()["type"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_eq!(
        kinds,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    let usage = drained.usage.unwrap();
    assert_eq!((usage.input_uncached, usage.output_text), (12, 9));
    assert_eq!(
        fake.only().path,
        "/model/anthropic.claude-3-5-sonnet-20241022-v2%3A0/invoke-with-response-stream"
    );
}

#[tokio::test]
async fn invoke_stream_error_event_and_bad_chunks_end_the_stream() {
    let overloaded = vec![chunk(&json!({ "type": "error",
        "error": { "type": "overloaded_error", "message": "busy" } }))];
    let not_base64 = vec![event("chunk", &json!({ "bytes": "!!!" }))];
    let not_json = vec![event(
        "chunk",
        &json!({ "bytes": STANDARD.encode("{nope") }),
    )];
    for (name, frames, class) in [
        ("error event", overloaded, UpstreamErrorClass::Overloaded),
        ("base64", not_base64, UpstreamErrorClass::Server),
        ("json", not_json, UpstreamErrorClass::Server),
    ] {
        let fake = Fake::start(vec![Behavior::Stream(frames)]).await;
        let target = Target::new(&fake.base, CLAUDE, &[]);
        let drained = drain(streaming(
            target.messages(stream_request(CLAUDE), &none()).await,
        ))
        .await;
        let error = drained
            .error
            .unwrap_or_else(|| panic!("{name}: no failure"));
        assert_eq!((error.class, error.sent), (class, true), "{name}");
    }
}

// ---- CountTokens ----

#[tokio::test]
async fn count_tokens_sends_the_invoke_body_and_reads_the_count() {
    let fake = Fake::start(vec![json_reply(&json!({ "inputTokens": 321 }))]).await;
    let target = Target::new(&fake.base, CLAUDE, &[]);
    let counted = target
        .count(json!({ "model": CLAUDE, "system": "be brief",
                       "messages": [{ "role": "user", "content": "hi" }],
                       "thinking": { "type": "enabled", "budget_tokens": 5000 } }))
        .await
        .unwrap();
    assert_eq!(counted.input_tokens, 321);
    let recorded = fake.only();
    assert_eq!(
        recorded.path,
        "/model/anthropic.claude-3-5-sonnet-20241022-v2%3A0/count-tokens"
    );
    let body = recorded.json();
    let encoded = body["input"]["invokeModel"]["body"].as_str().unwrap();
    let inner: Value = serde_json::from_slice(&STANDARD.decode(encoded).unwrap()).unwrap();
    assert_eq!(
        inner,
        json!({ "anthropic_version": "bedrock-2023-05-31", "max_tokens": 5001,
                "system": "be brief", "messages": [{ "role": "user", "content": "hi" }],
                "thinking": { "type": "enabled", "budget_tokens": 5000 } })
    );
    let nova = Target::new(&fake.base, NOVA, &[]);
    let error = nova
        .count(json!({ "model": NOVA, "messages": [{ "role": "user", "content": "hi" }] }))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
}

// ---- Capabilities and the cost bound ----

#[test]
fn capabilities_follow_the_model_family() {
    let claude = Target::new("http://127.0.0.1:1", CLAUDE, &[]);
    let nova = Target::new("http://127.0.0.1:1", NOVA, &[]);
    let on_claude = claude.adapter.capabilities(&claude.view());
    let on_nova = nova.adapter.capabilities(&nova.view());
    assert!(
        on_claude.native.contains(Protocol::Chat) && on_claude.native.contains(Protocol::Messages)
    );
    assert!(
        on_nova.native.contains(Protocol::Chat) && !on_nova.native.contains(Protocol::Messages)
    );
    assert!(on_claude.count_tokens_native && !on_nova.count_tokens_native);
    assert!(
        on_claude.params.supported.contains("top_k")
            && on_claude.params.supported.contains("thinking")
    );
    assert!(!on_claude.params.supported.contains("n"));
}

fn chat_frozen(extra: Value) -> FrozenBody {
    let mut request = simple_request("m");
    for (key, value) in extra.as_object().unwrap() {
        request[key] = value.clone();
    }
    FrozenBody::Chat(serde_json::from_value(request).unwrap())
}

fn reason(
    result: Result<
        litellm_domain::cost::bound::UpperBound,
        litellm_domain::cost::bound::Unboundable,
    >,
) -> (&'static str, &'static str) {
    let error = result.unwrap_err();
    (error.unit, error.reason)
}

#[test]
fn cost_bound_counts_claude_input_and_falls_back_to_the_window_for_other_models() {
    let claude = Target::new("http://127.0.0.1:1", CLAUDE, &[]);
    let nova = Target::new("http://127.0.0.1:1", NOVA, &[]);
    let counted = claude.bound(chat_frozen(json!({})), Some(1000)).unwrap();
    let windowed = claude.bound(chat_frozen(json!({})), None).unwrap();
    assert!(
        counted.amount < windowed.amount,
        "an exact count tightens the bound"
    );
    let ignored = nova.bound(chat_frozen(json!({})), Some(1000)).unwrap();
    let nova_window = nova.bound(chat_frozen(json!({})), None).unwrap();
    assert_eq!(
        ignored.amount, nova_window.amount,
        "the gateway cannot count a Nova input"
    );
    let more_output = claude
        .bound(chat_frozen(json!({ "max_tokens": 4000 })), Some(1000))
        .unwrap();
    assert!(more_output.amount > counted.amount);
}

#[test]
fn cost_bound_output_is_the_model_maximum_when_the_call_has_no_cap() {
    let claude = Target::new("http://127.0.0.1:1", CLAUDE, &[]);
    let mut uncapped = simple_request("m");
    uncapped.as_object_mut().unwrap().remove("max_tokens");
    let uncapped = claude
        .bound(
            FrozenBody::Chat(serde_json::from_value(uncapped).unwrap()),
            Some(1000),
        )
        .unwrap();
    let at_maximum = claude
        .bound(chat_frozen(json!({ "max_tokens": 8192 })), Some(1000))
        .unwrap();
    assert_eq!(uncapped.amount, at_maximum.amount);
    let default_cap = Target::new(
        "http://127.0.0.1:1",
        CLAUDE,
        &[("default_max_tokens", "100")],
    );
    let mut without = simple_request("m");
    without.as_object_mut().unwrap().remove("max_tokens");
    let by_default = default_cap
        .bound(
            FrozenBody::Chat(serde_json::from_value(without).unwrap()),
            Some(1000),
        )
        .unwrap();
    let at_100 = claude
        .bound(chat_frozen(json!({ "max_tokens": 100 })), Some(1000))
        .unwrap();
    assert_eq!(by_default.amount, at_100.amount);
}

#[test]
fn cost_bound_fails_closed() {
    let claude = Target::new("http://127.0.0.1:1", CLAUDE, &[]);
    let nova = Target::new("http://127.0.0.1:1", NOVA, &[]);
    assert_eq!(
        reason(claude.bound(chat_frozen(json!({ "max_tokens": 100_000 })), None)),
        ("output_text", "cap_above_model_limit")
    );
    assert_eq!(
        reason(nova.bound(chat_frozen(json!({ "reasoning_effort": "low" })), None)),
        ("output_reasoning", "reasoning_not_in_cap")
    );
    let missing = Target::new("http://127.0.0.1:1", "amazon.not-a-model-v1:0", &[]);
    assert_eq!(
        reason(missing.bound(chat_frozen(json!({})), None)),
        ("cost", "price_missing")
    );
    let web_search = FrozenBody::Messages(
        serde_json::from_value(claude_messages(json!({
            "tools": [{ "type": "web_search_20250305", "name": "web_search" }] })))
        .unwrap(),
    );
    assert_eq!(
        reason(claude.bound(web_search, None)),
        ("server_tool_calls", "unbounded")
    );
    let computer = FrozenBody::Messages(
        serde_json::from_value(claude_messages(json!({
            "tools": [{ "type": "computer_20241022", "name": "computer" }] })))
        .unwrap(),
    );
    assert!(
        claude.bound(computer, Some(100)).is_ok(),
        "a client-run tool is not a server tool"
    );
    let request = FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: chat_frozen(json!({})),
        raw: Bytes::new(),
        input_tokens: None,
        n: 1,
        has_images: true,
        image_count: 1,
        tool_schema_bytes: 0,
        streaming: false,
    };
    let error = nova
        .adapter
        .bound(&nova.view(), &request, &price())
        .unwrap_err();
    assert_eq!((error.unit, error.reason), ("image_in", "unbounded"));
    assert!(
        claude
            .adapter
            .bound(&claude.view(), &request, &price())
            .is_ok()
    );
}

// ---- Tenant boundaries ----

fn org_target(base: &str, provider: &[(&str, &str)]) -> Target {
    let mut target = Target::new(base, CLAUDE, provider);
    target.row.owner_org = Some(OrgId::new(Ulid::new()));
    target
}

#[tokio::test]
async fn organization_deployment_without_credentials_never_falls_back() {
    let fake = Fake::start(vec![json_reply(&doc_reply())]).await;
    let target = org_target("https://bedrock-runtime.us-east-1.amazonaws.com", &[]);
    let error = failure(target.chat(simple_request(CLAUDE), &none()).await);
    assert_eq!((error.class, error.sent), (UpstreamErrorClass::Auth, false));
    let platform = Target::new(&fake.base, CLAUDE, &[]);
    complete(platform.chat(simple_request(CLAUDE), &none()).await);
    assert_eq!(
        fake.requests().len(),
        1,
        "only a platform deployment may send unsigned"
    );
}

#[tokio::test]
async fn organization_deployment_reaches_only_official_runtime_hosts() {
    let hosts = [
        "https://evil.example.com",
        "https://bedrock-runtime.us-east-1.amazonaws.com.evil.example.com",
        "http://bedrock-runtime.us-east-1.amazonaws.com",
        "https://bedrock-runtime.us-east-1.amazonaws.com:8443",
        "https://user:pw@bedrock-runtime.us-east-1.amazonaws.com",
        "https://bedrock.us-east-1.amazonaws.com",
    ];
    for host in hosts {
        let target = org_target(host, &[("region", "us-east-1")]);
        let error = failure(target.chat(simple_request(CLAUDE), &sigv4()).await);
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, false),
            "{host}"
        );
    }
    let mismatch = org_target(
        "https://bedrock-runtime.us-east-1.amazonaws.com",
        &[("region", "eu-west-1")],
    );
    let error = failure(mismatch.chat(simple_request(CLAUDE), &sigv4()).await);
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, false)
    );
}

#[tokio::test]
async fn client_supplied_storage_locations_are_never_forwarded() {
    let fake = Fake::start(vec![json_reply(&doc_reply())]).await;
    let target = Target::new(&fake.base, NOVA, &[]);
    let contents = [
        json!({ "type": "image_url", "image_url": { "url": "s3://bucket/key.png" } }),
        json!({ "type": "image_url", "image_url": { "url": "https://bucket.s3.amazonaws.com/k.png" } }),
        json!({ "type": "file", "file": { "file_id": "s3://bucket/doc.pdf" } }),
        json!({ "type": "file", "file": { "file_data": "s3://bucket/doc.pdf" } }),
        json!({ "type": "document", "source": { "type": "url", "url": "s3://bucket/doc.pdf" } }),
        json!({ "type": "s3Location", "uri": "s3://bucket/doc.pdf" }),
    ];
    for part in contents {
        let request = json!({ "model": NOVA, "max_tokens": 5,
            "messages": [{ "role": "user", "content": [part.clone()] }] });
        let error = failure(target.chat(request, &none()).await);
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{part}"
        );
    }
    assert!(fake.requests().is_empty());
}

// ---- Betas of hosted Claude (design 8.23.19) ----

const BETAS_ASKED: &str =
    "computer-use-2025-01-24, advanced-tool-use-2025-11-20, bash_20241022, not-in-the-catalog";

fn converse_reply() -> Value {
    json!({
        "output": { "message": { "role": "assistant", "content": [{ "text": "ok" }] } },
        "stopReason": "end_turn",
        "usage": { "inputTokens": 10, "outputTokens": 5 }
    })
}

impl Target {
    fn with_betas(mut self) -> Target {
        self.adapter = self
            .adapter
            .with_betas(super::anthropic::embedded_placements());
        self
    }

    fn forwarding_beta_header(mut self) -> Target {
        self.row
            .params
            .forward_headers
            .insert("anthropic-beta".to_owned());
        self
    }

    async fn messages_from_client(
        &self,
        body: Value,
        client_beta: &str,
    ) -> Result<Outcome<messages::Response, messages::StreamEvent>, UpstreamError> {
        let view = self.view();
        let span = tracing::Span::none();
        let credentials = none();
        let mut c = call(
            serde_json::from_value(body).unwrap(),
            &view,
            &credentials,
            &span,
        );
        c.client_headers.anthropic_beta = Some(client_beta.to_owned());
        self.adapter.messages(c).await
    }

    async fn chat_from_client(
        &self,
        body: Value,
        client_beta: &str,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let view = self.view();
        let span = tracing::Span::none();
        let credentials = none();
        let mut c = call(
            serde_json::from_value(body).unwrap(),
            &view,
            &credentials,
            &span,
        );
        c.client_headers.anthropic_beta = Some(client_beta.to_owned());
        self.adapter.chat(c).await
    }
}

#[tokio::test]
async fn invoke_sends_only_the_betas_the_catalog_names_for_bedrock_in_the_body() {
    let fake = Fake::start(vec![json_reply(&anthropic_reply())]).await;
    let target = Target::new(&fake.base, CLAUDE, &[("anthropic_beta", BETAS_ASKED)]).with_betas();
    complete(target.messages(claude_messages(json!({})), &none()).await);
    let recorded = fake.only();
    assert_eq!(
        recorded.json()["anthropic_beta"],
        json!(["computer-use-2025-01-24", "tool-search-tool-2025-10-19"]),
        "null and unknown betas are dropped, a renamed beta is sent under the provider's name"
    );
    assert!(
        !recorded.headers.contains_key("anthropic-beta"),
        "{:?}",
        recorded.headers
    );
}

#[tokio::test]
async fn invoke_without_a_catalog_sends_no_beta() {
    let fake = Fake::start(vec![json_reply(&anthropic_reply())]).await;
    let target = Target::new(&fake.base, CLAUDE, &[("anthropic_beta", BETAS_ASKED)]);
    complete(target.messages(claude_messages(json!({})), &none()).await);
    assert!(fake.only().json().get("anthropic_beta").is_none());
}

#[tokio::test]
async fn invoke_client_beta_header_without_forward_headers_adds_nothing() {
    let fake = Fake::start(vec![json_reply(&anthropic_reply())]).await;
    let target = Target::new(&fake.base, CLAUDE, &[]).with_betas();
    complete(
        target
            .messages_from_client(claude_messages(json!({})), "computer-use-2025-01-24")
            .await,
    );
    assert!(fake.only().json().get("anthropic_beta").is_none());
}

#[tokio::test]
async fn invoke_forwarded_client_beta_header_is_still_narrowed_by_the_catalog() {
    let fake = Fake::start(vec![json_reply(&anthropic_reply())]).await;
    let target = Target::new(&fake.base, CLAUDE, &[])
        .with_betas()
        .forwarding_beta_header();
    complete(
        target
            .messages_from_client(claude_messages(json!({})), BETAS_ASKED)
            .await,
    );
    assert_eq!(
        fake.only().json()["anthropic_beta"],
        json!(["computer-use-2025-01-24", "tool-search-tool-2025-10-19"])
    );
}

#[tokio::test]
async fn invoke_client_body_beta_field_never_reaches_the_provider() {
    let fake = Fake::start(vec![json_reply(&anthropic_reply())]).await;
    let target = Target::new(&fake.base, CLAUDE, &[]).with_betas();
    let request = claude_messages(json!({ "anthropic_beta": ["advisor-tool-2026-03-01"] }));
    let outcome = target.messages(request, &none()).await;
    if let Ok(Outcome::Complete(..)) = outcome {
        assert!(fake.only().json().get("anthropic_beta").is_none());
    } else {
        assert!(
            fake.requests().is_empty(),
            "a refused field sends nothing upstream"
        );
    }
}

#[tokio::test]
async fn converse_sends_only_the_betas_the_catalog_names_for_converse_in_the_additional_fields() {
    let fake = Fake::start(vec![json_reply(&converse_reply())]).await;
    let target = Target::new(&fake.base, CLAUDE, &[("anthropic_beta", BETAS_ASKED)]).with_betas();
    complete(target.chat(simple_request(CLAUDE), &none()).await);
    let recorded = fake.only();
    assert!(recorded.path.ends_with("/converse"), "{}", recorded.path);
    assert_eq!(
        recorded.json()["additionalModelRequestFields"]["anthropic_beta"],
        json!(["computer-use-2025-01-24"]),
        "advanced-tool-use is null for bedrock_converse"
    );
}

#[tokio::test]
async fn converse_client_beta_header_needs_forward_headers_and_the_catalog() {
    let fake = Fake::start(vec![
        json_reply(&converse_reply()),
        json_reply(&converse_reply()),
    ])
    .await;
    let closed = Target::new(&fake.base, CLAUDE, &[]).with_betas();
    complete(
        closed
            .chat_from_client(simple_request(CLAUDE), "computer-use-2025-01-24")
            .await,
    );
    let open = Target::new(&fake.base, CLAUDE, &[]).forwarding_beta_header();
    complete(
        open.chat_from_client(simple_request(CLAUDE), "computer-use-2025-01-24")
            .await,
    );
    for recorded in fake.requests() {
        assert!(
            recorded
                .json()
                .pointer("/additionalModelRequestFields/anthropic_beta")
                .is_none(),
            "{recorded:?}"
        );
    }
}
