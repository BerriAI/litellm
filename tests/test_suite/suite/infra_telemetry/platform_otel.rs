//! The platform OTLP trace export and the Sentry reporting (plan Task 36, design §8.9, §8.19.2,
//! §8.19.7). What may leave the process is an allow-list, so the tests plant canary strings in
//! every place a request or a credential could leak from and look for them in what a local
//! collector receives. The collector is a plain local HTTP receiver: it records bytes and imitates
//! no product. The OTLP payloads are decoded with the official `opentelemetry-proto` types.

use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::{Request, State};
use axum::http::HeaderMap;
use axum::response::Response;
use axum::routing::post;
use bytes::Bytes;
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_telemetry::export::ExportStats;
use litellm_infra_telemetry::otlp::{
    LegacyOtel, OTLP_KEYS, OtlpConfig, OtlpError, OtlpExporter, OtlpHeaders, OtlpTarget,
    SPAN_NAMES, legacy_otel,
};
use litellm_infra_telemetry::sentry::{
    Sanitizer, SentryClient, SentryConfig, SentryDsn, SentryError, install_panic_hook,
};
use litellm_infra_telemetry::{LogConfig, LogHandle, build_subscriber};
use litellm_test_suite::server::{ServerProcess, run};
use litellm_test_suite::spans::set_thread_default;
use litellm_test_suite::{dist_dir, workspace_root};
use litellm_util::secret::SecretValue;
use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use opentelemetry_proto::tonic::common::v1::any_value::Value as AnyValue;
use prost::Message;
use serial_test::serial;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tracing::info_span;

use crate::server::p3_wiring::{Gateway, post_request, send};
use crate::server::{Fixture, STARTUP, is_step, set, str_field};

const CHAT: &str = "/v1/chat/completions";
const CANARY_HEADER: &str = "HEADER-CANARY-8c41e7f0";
const ALLOWED_ATTRIBUTES: [&str; 8] = [
    "litellm.request_id",
    "litellm.attempt",
    "gen_ai.operation.name",
    "gen_ai.provider.name",
    "gen_ai.request.model",
    "gen_ai.response.id",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
];

#[derive(Clone)]
enum Mode {
    Ok,
    Status(u16),
    Hang,
}

#[derive(Clone)]
struct Hit {
    path: String,
    headers: HeaderMap,
    body: Bytes,
}

struct Shared {
    mode: Mutex<Mode>,
    hits: Mutex<Vec<Hit>>,
}

/// A local HTTP receiver that records every request and answers as programmed.
struct Collector {
    addr: SocketAddr,
    shared: Arc<Shared>,
    task: JoinHandle<()>,
}

async fn receive(State(shared): State<Arc<Shared>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let body = to_bytes(body, 16 * 1024 * 1024).await.unwrap_or_default();
    shared
        .hits
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Hit {
            path: parts.uri.path().to_owned(),
            headers: parts.headers,
            body,
        });
    let mode = shared
        .mode
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    match mode {
        Mode::Ok => Response::new(Body::empty()),
        Mode::Status(code) => Response::builder()
            .status(code)
            .body(Body::empty())
            .unwrap(),
        Mode::Hang => std::future::pending::<Response>().await,
    }
}

impl Collector {
    async fn start(mode: Mode) -> Collector {
        let shared = Arc::new(Shared {
            mode: Mutex::new(mode),
            hits: Mutex::new(Vec::new()),
        });
        let app = Router::new()
            .fallback(receive)
            .with_state(Arc::clone(&shared));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Collector { addr, shared, task }
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn hits(&self) -> Vec<Hit> {
        self.shared
            .hits
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Drop for Collector {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn clients() -> HttpClients {
    HttpClients::new(HttpConfig::default()).unwrap()
}

fn loopback() -> UrlPolicy {
    UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse().unwrap()])
}

fn text(value: &str) -> toml::Value {
    toml::Value::String(value.to_owned())
}

fn otlp_config(collector: &Collector, protocol: &str, header: Option<&str>) -> OtlpConfig {
    let target = OtlpTarget::parse(&collector.url(), protocol, false, false).unwrap();
    let headers = OtlpHeaders::new(
        header
            .into_iter()
            .map(|value| ("x-collector-token".to_owned(), SecretValue::new(value))),
    )
    .unwrap();
    OtlpConfig::new(target, headers, "litellm-test", "test").unwrap()
}

struct Decoded {
    name: String,
    trace: Vec<u8>,
    id: Vec<u8>,
    parent: Vec<u8>,
    attributes: BTreeMap<String, String>,
}

fn decode(hit: &Hit) -> Vec<Decoded> {
    let json = hit
        .headers
        .get("content-type")
        .is_some_and(|value| value == "application/json");
    let request = if json {
        serde_json::from_slice::<ExportTraceServiceRequest>(&hit.body).unwrap()
    } else {
        ExportTraceServiceRequest::decode(hit.body.as_ref()).unwrap()
    };
    request
        .resource_spans
        .into_iter()
        .flat_map(|resource| resource.scope_spans)
        .flat_map(|scope| scope.spans)
        .map(|span| Decoded {
            name: span.name,
            trace: span.trace_id,
            id: span.span_id,
            parent: span.parent_span_id,
            attributes: span
                .attributes
                .into_iter()
                .map(|pair| {
                    let value = match pair.value.and_then(|value| value.value) {
                        Some(AnyValue::StringValue(text)) => text,
                        Some(AnyValue::IntValue(number)) => number.to_string(),
                        other => panic!("unexpected attribute value {other:?}"),
                    };
                    (pair.key, value)
                })
                .collect(),
        })
        .collect()
}

fn decoded(hits: &[Hit]) -> Vec<Decoded> {
    hits.iter().flat_map(decode).collect()
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle.as_bytes())
}

fn start_otlp(
    collector: &Collector,
    handle: &LogHandle,
    protocol: &str,
    header: Option<&str>,
) -> OtlpExporter {
    OtlpExporter::start(
        &otlp_config(collector, protocol, header),
        &clients(),
        loopback(),
        handle.otlp_slot(),
    )
    .unwrap()
}

/// Spans of every kind with canaries in every field, closed under a subscriber whose log level
/// is `error`, and what the collector received once the exporter was shut down.
async fn export_spans(protocol: &str) -> Vec<Hit> {
    let collector = Collector::start(Mode::Ok).await;
    let (subscriber, handle) = build_subscriber(
        &LogConfig {
            level: "error".to_owned(),
        },
        std::io::sink,
    )
    .unwrap();
    let _guard = set_thread_default(subscriber);
    let exporter = start_otlp(&collector, &handle, protocol, Some(CANARY_HEADER));
    let request = info_span!(
        "request",
        request_id = "01REQUESTID",
        body = "BODY-CANARY-1",
        prompt = "PROMPT-CANARY-2",
        api_key = "sk-KEY-CANARY-3333333333333333"
    );
    request.in_scope(|| {
        info_span!("admission", authorization = "Bearer AUTH-CANARY-4444444444").in_scope(|| {});
        info_span!(
            "router.attempt",
            attempt_index = 1u64,
            tool_arguments = "TOOL-CANARY-5"
        )
        .in_scope(|| {
            let call = info_span!(
                "provider.call",
                attempt = 1u64,
                "gen_ai.operation.name" = "chat",
                "gen_ai.provider.name" = "openai",
                "gen_ai.request.model" = "chat-main",
                "gen_ai.usage.input_tokens" = tracing::field::Empty,
                "gen_ai.usage.output_tokens" = tracing::field::Empty,
                "gen_ai.prompt" = "GENAI-PROMPT-CANARY-6",
                completion = "COMPLETION-CANARY-7",
            );
            call.record("gen_ai.usage.input_tokens", 5u64);
            call.record("gen_ai.usage.output_tokens", 2u64);
            call.in_scope(|| {});
        });
        info_span!("http.request", traceparent = "00-TRACEPARENT-CANARY-01").in_scope(|| {});
        info_span!("billing.admit_txn", sql = "SELECT SQL-CANARY-8").in_scope(|| {});
    });
    drop(request);
    exporter.shutdown().await;
    collector.hits()
}

#[tokio::test]
async fn span_attributes_are_an_allow_list() {
    for protocol in ["http/protobuf", "http/json"] {
        let hits = export_spans(protocol).await;
        assert!(!hits.is_empty(), "{protocol}: nothing was exported");
        for hit in &hits {
            assert_eq!(hit.path, "/v1/traces");
            assert_eq!(
                hit.headers.get("x-collector-token").unwrap(),
                CANARY_HEADER,
                "the configured header is sent"
            );
            for canary in [
                "BODY-CANARY",
                "PROMPT-CANARY",
                "KEY-CANARY",
                "AUTH-CANARY",
                "TOOL-CANARY",
                "GENAI-PROMPT-CANARY",
                "COMPLETION-CANARY",
                "TRACEPARENT-CANARY",
                "SQL-CANARY",
            ] {
                assert!(
                    !contains(&hit.body, canary),
                    "{protocol}: {canary} was exported"
                );
            }
        }
        let spans = decoded(&hits);
        let names: BTreeSet<&str> = spans.iter().map(|span| span.name.as_str()).collect();
        assert_eq!(names, BTreeSet::from(SPAN_NAMES), "{protocol}");
        for span in &spans {
            for key in span.attributes.keys() {
                assert!(
                    ALLOWED_ATTRIBUTES.contains(&key.as_str()),
                    "{protocol}: {} exports {key}",
                    span.name
                );
            }
        }
        let call = spans
            .iter()
            .find(|span| span.name == "provider.call")
            .unwrap();
        assert_eq!(call.attributes["gen_ai.operation.name"], "chat");
        assert_eq!(call.attributes["gen_ai.provider.name"], "openai");
        assert_eq!(call.attributes["gen_ai.request.model"], "chat-main");
        assert_eq!(call.attributes["gen_ai.usage.input_tokens"], "5");
        assert_eq!(call.attributes["gen_ai.usage.output_tokens"], "2");
        let root = spans.iter().find(|span| span.name == "request").unwrap();
        assert_eq!(root.attributes["litellm.request_id"], "01REQUESTID");
    }
}

#[tokio::test]
async fn exported_spans_keep_the_documented_parent_structure() {
    let hits = export_spans("http/protobuf").await;
    let spans = decoded(&hits);
    let by_name = |name: &str| spans.iter().find(|span| span.name == name).unwrap();
    let (request, admission, attempt, call) = (
        by_name("request"),
        by_name("admission"),
        by_name("router.attempt"),
        by_name("provider.call"),
    );
    assert!(
        request.parent.is_empty(),
        "http.request is not exported, so request is the root"
    );
    assert_eq!(admission.parent, request.id);
    assert_eq!(attempt.parent, request.id);
    assert_eq!(call.parent, attempt.id);
    for span in [admission, attempt, call] {
        assert_eq!(span.trace, request.trace);
    }
    assert_eq!(request.trace.len(), 16);
    assert_eq!(request.id.len(), 8);
}

struct Stub {
    base: String,
    task: JoinHandle<()>,
}

const COMPLETION: &str = r#"{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"mistral-small-latest","choices":[{"index":0,"message":{"role":"assistant","content":"RESPONSE-CANARY-3b9a"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}"#;

impl Stub {
    async fn start() -> Stub {
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async { COMPLETION.to_owned() }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Stub { base, task }
    }
}

impl Drop for Stub {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn spans_export_with_the_documented_structure_and_no_content() {
    let collector = Collector::start(Mode::Ok).await;
    let stub = Stub::start().await;
    let endpoint = collector.url();
    let gateway = Gateway::open_configured(
        "platform_otel_server",
        &stub.base,
        "mistral-small-latest",
        None,
        move |_, config| {
            set(config, "telemetry.otlp.endpoint", text(&endpoint));
            set(config, "telemetry.otlp.service_name", text("litellm-e2e"));
            set(
                config,
                "telemetry.otlp.headers.x-collector-token",
                text(CANARY_HEADER),
            );
        },
    )
    .await;
    let body = r#"{"model":"chat-main","messages":[{"role":"system","content":"SYSTEM-CANARY-1a2b"},{"role":"user","content":"PROMPT-CANARY-9f8e"}],"max_tokens":16}"#;
    let reply = send(
        gateway.port(),
        &post_request(
            CHAT,
            Some(gateway.key()),
            &[
                ("X-Session-Token", "COOKIE-CANARY-77aa"),
                ("X-Trace-Note", "XKEY-CANARY-55cc"),
            ],
            body,
        ),
    )
    .await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    let deadline = Instant::now() + Duration::from_secs(40);
    let spans = loop {
        let spans = decoded(&collector.hits());
        if SPAN_NAMES
            .iter()
            .all(|name| spans.iter().any(|span| span.name == *name))
        {
            break spans;
        }
        assert!(
            Instant::now() < deadline,
            "the four spans never arrived: {:?}",
            spans
                .iter()
                .map(|span| span.name.as_str())
                .collect::<Vec<_>>()
        );
        tokio::time::sleep(Duration::from_millis(250)).await;
    };
    let call = spans
        .iter()
        .find(|span| span.name == "provider.call")
        .unwrap();
    let trace: Vec<&Decoded> = spans
        .iter()
        .filter(|span| span.trace == call.trace)
        .collect();
    let names: BTreeSet<&str> = trace.iter().map(|span| span.name.as_str()).collect();
    assert_eq!(names, BTreeSet::from(SPAN_NAMES));
    let by_name = |name: &str| trace.iter().find(|span| span.name == name).unwrap();
    assert!(by_name("request").parent.is_empty());
    assert_eq!(by_name("admission").parent, by_name("request").id);
    assert_eq!(by_name("router.attempt").parent, by_name("request").id);
    assert_eq!(call.parent, by_name("router.attempt").id);
    assert_eq!(call.attributes["gen_ai.request.model"], "chat-main");
    assert_eq!(call.attributes["gen_ai.usage.input_tokens"], "5");
    assert_eq!(call.attributes["gen_ai.usage.output_tokens"], "2");
    for span in &spans {
        for key in span.attributes.keys() {
            assert!(
                ALLOWED_ATTRIBUTES.contains(&key.as_str()),
                "{} exports {key}",
                span.name
            );
        }
    }
    let hits = collector.hits();
    assert!(
        hits.iter()
            .all(|hit| hit.headers.get("x-collector-token").unwrap() == CANARY_HEADER)
    );
    for canary in [
        "SYSTEM-CANARY",
        "PROMPT-CANARY",
        "RESPONSE-CANARY",
        "COOKIE-CANARY",
        "XKEY-CANARY",
        gateway.key(),
        "sk-upstream-test-credential",
        CANARY_HEADER,
    ] {
        for hit in &hits {
            assert!(
                !contains(&hit.body, canary),
                "{canary} reached the collector"
            );
        }
    }
    let output = gateway.server().output_text();
    assert!(
        !output.contains(CANARY_HEADER),
        "the header value is in the log"
    );
    assert!(output.contains("platform_export_started"), "{output}");
}

#[test]
fn old_otel_variables_map_one_to_one_to_config_keys() {
    let table: [(&str, Option<&str>); 18] = [
        ("OTEL_EXPORTER_OTLP_PROTOCOL", Some("protocol")),
        ("OTEL_EXPORTER", Some("protocol")),
        ("OTEL_EXPORTER_OTLP_ENDPOINT", Some("endpoint")),
        ("OTEL_ENDPOINT", Some("endpoint")),
        ("OTEL_EXPORTER_OTLP_HEADERS", Some("headers")),
        ("OTEL_HEADERS", Some("headers")),
        ("OTEL_SERVICE_NAME", Some("service_name")),
        ("OTEL_ENVIRONMENT_NAME", Some("environment")),
        ("LITELLM_OTEL_INTEGRATION_ENABLE_METRICS", Some("metrics")),
        ("LITELLM_OTEL_INTEGRATION_ENABLE_EVENTS", Some("events")),
        ("OTEL_MODEL_ID", None),
        ("OTEL_IGNORE_CONTEXT_PROPAGATION", None),
        ("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", None),
        ("OTEL_SEMCONV_STABILITY_OPT_IN", None),
        ("OTEL_TRACER_NAME", None),
        ("OTEL_LOGS_EXPORTER", None),
        ("LITELLM_OTEL_BAGGAGE_METADATA_KEYS", None),
        ("OTEL_SOMETHING_THAT_DOES_NOT_EXIST_YET", None),
    ];
    for (variable, key) in table {
        let expected = key.map_or(LegacyOtel::Unsupported, LegacyOtel::Key);
        assert_eq!(legacy_otel(variable), Some(expected), "{variable}");
    }
    let targets: BTreeSet<&str> = table.iter().filter_map(|(_, key)| *key).collect();
    assert_eq!(
        targets,
        BTreeSet::from(OTLP_KEYS),
        "every key has a variable, no variable has a stranger"
    );
    for other in ["PATH", "OTELX", "LITELLM_MASTER_KEY", "LITELLM_PG_URL"] {
        assert_eq!(legacy_otel(other), None, "{other}");
    }
}

#[test]
fn malformed_endpoints_are_refused() {
    for endpoint in [
        "http://user:pw-CANARY@collector:4318",
        "https://:pw-CANARY@collector",
        "ftp://collector:4318",
        "grpc://collector:4317",
        "collector:4318",
        "http://",
        "http://collector/v1/traces?api_key=pw-CANARY",
        "https://collector#pw-CANARY",
        "not a url pw-CANARY",
    ] {
        let error = OtlpTarget::parse(endpoint, "http/protobuf", false, false).unwrap_err();
        assert_eq!(error, OtlpError::Endpoint, "{endpoint}");
        assert!(!format!("{error} {error:?}").contains("pw-CANARY"));
    }
    for endpoint in [
        "http://collector:4318",
        "https://collector/otlp",
        "http://127.0.0.1:4318/v1/traces",
    ] {
        OtlpTarget::parse(endpoint, "http/json", false, false).unwrap();
    }
}

#[test]
fn grpc_and_unknown_protocols_and_signals_are_refused() {
    assert_eq!(
        OtlpTarget::parse("http://collector:4317", "grpc", false, false).unwrap_err(),
        OtlpError::UnsupportedTransport
    );
    assert_eq!(
        OtlpTarget::parse("http://collector", "http/xml", false, false).unwrap_err(),
        OtlpError::Protocol
    );
    assert_eq!(
        OtlpTarget::parse("http://collector", "http/json", true, false).unwrap_err(),
        OtlpError::UnsupportedSignal("metrics")
    );
    assert_eq!(
        OtlpTarget::parse("http://collector", "http/json", false, true).unwrap_err(),
        OtlpError::UnsupportedSignal("events")
    );
}

fn check(case: &str, config: &toml::Table) -> (Option<i32>, String) {
    let path = dist_dir(case).unwrap().join("litellm.toml");
    std::fs::write(&path, toml::to_string(config).unwrap()).unwrap();
    let out = run(&["check-config", path.to_str().unwrap()], &[]).unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn grpc_protocol_is_refused_at_check_config() {
    let fx = Fixture::new("platform_otel_check_grpc");
    let case = |name: &str, tune: &dyn Fn(&mut toml::Table)| {
        let mut config = fx.config();
        tune(&mut config);
        check(&format!("platform_otel_check_{name}"), &config)
    };
    let (code, stderr) = case("grpc", &|c| {
        set(c, "telemetry.otlp.endpoint", text("http://collector:4317"));
        set(c, "telemetry.otlp.protocol", text("grpc"));
    });
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("telemetry.otlp.protocol"), "{stderr}");
    let (code, stderr) = case("grpc_off", &|c| {
        set(c, "telemetry.otlp.protocol", text("grpc"))
    });
    assert_eq!(
        code,
        Some(2),
        "an exporter that is off still refuses grpc: {stderr}"
    );
    let (code, stderr) = case("json", &|c| {
        set(c, "telemetry.otlp.endpoint", text("http://collector:4318"));
        set(c, "telemetry.otlp.protocol", text("http/json"));
        set(
            c,
            "telemetry.otlp.headers.x-token",
            text("secret://env/COLLECTOR_TOKEN"),
        );
    });
    assert_eq!(code, Some(0), "{stderr}");
    let (code, stderr) = case("metrics", &|c| {
        set(c, "telemetry.otlp.endpoint", text("http://collector:4318"));
        set(c, "telemetry.otlp.metrics", toml::Value::Boolean(true));
    });
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("telemetry.otlp.metrics"), "{stderr}");
    let (code, stderr) = case("headers_without_endpoint", &|c| {
        set(c, "telemetry.otlp.headers.x-token", text("value"));
    });
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("telemetry.otlp.endpoint"), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn grpc_protocol_is_refused_with_the_documented_reason() {
    let fx = Fixture::new("platform_otel_reason");
    let mut config = fx.config();
    set(
        &mut config,
        "telemetry.otlp.endpoint",
        text("http://collector:4317"),
    );
    set(&mut config, "telemetry.otlp.protocol", text("grpc"));
    let (code, stderr) = check("platform_otel_reason", &config);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("appendix A.3.1"), "{stderr}");
    assert!(stderr.contains("OTLP gRPC transport"), "{stderr}");
    let design = std::fs::read_to_string(
        workspace_root().join("docs/superpowers/specs/2026-10-31-rust-rewrite-design.md"),
    )
    .unwrap();
    let start = design.find("#### A.3.1 ").unwrap();
    let end = design[start..].find("#### A.3.2 ").unwrap() + start;
    assert!(
        design[start..end].contains("OTLP gRPC transport"),
        "the A.3.1 section has no row for the refusal"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn configuration_errors_never_echo_endpoints_headers_or_the_dsn() {
    let fx = Fixture::new("platform_otel_echo");
    let cases: [(&str, &str, &str); 4] = [
        (
            "userinfo",
            "telemetry.otlp.endpoint",
            "http://user:ENDPOINT-CANARY-1@collector:4318",
        ),
        (
            "scheme",
            "telemetry.otlp.endpoint",
            "ftp://ENDPOINT-CANARY-2:4318",
        ),
        ("dsn", "telemetry.sentry.dsn", "https://DSN-CANARY-3@/42"),
        (
            "dsn_project",
            "telemetry.sentry.dsn",
            "https://DSN-CANARY-4@sentry.example/not-a-number!",
        ),
    ];
    for (name, key, value) in cases {
        let mut config = fx.config();
        set(&mut config, key, text(value));
        let (code, stderr) = check(&format!("platform_otel_echo_{name}"), &config);
        assert_eq!(code, Some(2), "{name}: {stderr}");
        assert!(stderr.contains(key), "{name}: {stderr}");
        assert!(!stderr.contains("CANARY"), "{name}: {stderr}");
    }
    let mut config = fx.config();
    set(
        &mut config,
        "telemetry.otlp.endpoint",
        text("http://collector:4318"),
    );
    set(
        &mut config,
        "telemetry.otlp.headers.bad header name",
        text("VALUE-CANARY-5"),
    );
    let (code, stderr) = check("platform_otel_echo_header", &config);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("telemetry.otlp.headers"), "{stderr}");
    assert!(!stderr.contains("CANARY"), "{stderr}");
}

#[test]
fn otlp_headers_are_secrets_in_debug_and_errors() {
    let target = OtlpTarget::parse(
        "https://collector:4318/path-CANARY",
        "http/json",
        false,
        false,
    )
    .unwrap();
    let headers = OtlpHeaders::new([
        (
            "x-api-key".to_owned(),
            SecretValue::new("HEADER-VALUE-CANARY"),
        ),
        ("x-team".to_owned(), SecretValue::new("TEAM-CANARY")),
    ])
    .unwrap();
    let debug = format!(
        "{headers:?} {target:?} {:?}",
        OtlpConfig::new(target.clone(), headers.clone(), "svc", "env").unwrap()
    );
    assert!(!debug.contains("CANARY"), "{debug}");
    assert!(debug.contains("x-api-key"), "names stay visible: {debug}");
    for bad in [
        ("bad name", "VALUE-CANARY"),
        ("x-ok", "line\nbreak-CANARY"),
        ("content-type", "text/plain"),
        ("host", "evil.example"),
    ] {
        let error = OtlpHeaders::new([(bad.0.to_owned(), SecretValue::new(bad.1))]).unwrap_err();
        assert_eq!(error, OtlpError::Header, "{bad:?}");
        assert!(!format!("{error} {error:?}").contains("CANARY"));
    }
}

#[tokio::test]
async fn otlp_queue_is_bounded_and_a_stuck_collector_never_blocks_the_caller() {
    let collector = Collector::start(Mode::Hang).await;
    let (subscriber, handle) = build_subscriber(&LogConfig::default(), std::io::sink).unwrap();
    let _guard = set_thread_default(subscriber);
    let exporter = start_otlp(&collector, &handle, "http/protobuf", None);
    let spans = 20_000u64;
    for index in 0..300u64 {
        info_span!("admission", index).in_scope(|| {});
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(
        collector.hits().len(),
        1,
        "the first batch is stuck at the collector"
    );
    let started = Instant::now();
    for index in 300..spans {
        info_span!("admission", index).in_scope(|| {});
    }
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "{:?}",
        started.elapsed()
    );
    let stats = exporter.stats();
    assert!(
        stats.dropped() >= spans - 4096,
        "only {} of {spans} were dropped: the queue is not bounded",
        stats.dropped()
    );
    assert_eq!(stats.sent(), 0);
}

#[tokio::test]
async fn a_refusing_collector_counts_failures_and_loses_nothing_else() {
    let collector = Collector::start(Mode::Status(503)).await;
    let (subscriber, handle) = build_subscriber(&LogConfig::default(), std::io::sink).unwrap();
    let _guard = set_thread_default(subscriber);
    let exporter = start_otlp(&collector, &handle, "http/json", None);
    let stats = Arc::clone(exporter.stats());
    for _ in 0..3 {
        info_span!("admission").in_scope(|| {});
    }
    exporter.shutdown().await;
    assert_eq!(stats.failed(), 3);
    assert_eq!(stats.sent(), 0);
    assert_eq!(stats.dropped(), 0);
    assert_eq!(collector.hits().len(), 1, "one batch, no retry storm");
}

const PUBLIC_KEY: &str = "PUBKEY-CANARY-0123456789abcdef";

fn sentry_dsn(collector: &Collector) -> SecretValue {
    SecretValue::new(format!("http://{PUBLIC_KEY}@{}/42", collector.addr))
}

fn start_sentry(collector: &Collector, handle: &LogHandle) -> SentryClient {
    let dsn = SentryDsn::parse(&sentry_dsn(collector)).unwrap();
    SentryClient::start(
        &SentryConfig::new(dsn, "test"),
        &clients(),
        loopback(),
        handle.sentry_slot(),
    )
    .unwrap()
}

struct Envelope {
    header: serde_json::Value,
    item: serde_json::Value,
    event: serde_json::Value,
    raw: String,
}

fn envelopes(collector: &Collector) -> Vec<Envelope> {
    collector
        .hits()
        .iter()
        .map(|hit| {
            assert_eq!(hit.path, "/api/42/envelope/");
            assert_eq!(
                hit.headers.get("content-type").unwrap(),
                "application/x-sentry-envelope"
            );
            let raw = String::from_utf8(hit.body.to_vec()).unwrap();
            let mut lines = raw.lines();
            let header = serde_json::from_str(lines.next().unwrap()).unwrap();
            let item: serde_json::Value = serde_json::from_str(lines.next().unwrap()).unwrap();
            let payload = lines.next().unwrap();
            assert_eq!(item["length"].as_u64().unwrap() as usize, payload.len());
            let event = serde_json::from_str(payload).unwrap();
            Envelope {
                header,
                item,
                event,
                raw,
            }
        })
        .collect()
}

const SENTRY_CANARIES: [&str; 12] = [
    "PGPASSWORD1",
    "PGPASSWORD2",
    "db-primary.internal",
    "10.1.2.3",
    "SQL-CANARY",
    "FROM api_keys",
    "redis-master.litellm",
    "pg.internal",
    "FIELD-CANARY",
    "sk-KEYCANARY",
    "ERRORVALUE-CANARY",
    PUBLIC_KEY,
];

#[tokio::test]
async fn sentry_event_is_redacted_and_dsn_is_a_secret() {
    let collector = Collector::start(Mode::Ok).await;
    let dsn_text = sentry_dsn(&collector);
    let dsn = SentryDsn::parse(&dsn_text).unwrap();
    let debug = format!("{dsn:?} {:?}", SentryConfig::new(dsn.clone(), "test"));
    assert!(
        !debug.contains(PUBLIC_KEY) && !debug.contains("127.0.0.1"),
        "{debug}"
    );
    for bad in [
        "https://DSNCANARY@/42",
        "not a dsn DSNCANARY",
        "https://sentry.example/42",
        "ftp://DSNCANARY@host/42",
        "https://DSNCANARY@host/",
    ] {
        let error = SentryDsn::parse(&SecretValue::new(bad)).unwrap_err();
        assert_eq!(error, SentryError::Dsn, "{bad}");
        assert!(!format!("{error} {error:?}").contains("DSNCANARY"));
    }
    let (subscriber, handle) = build_subscriber(&LogConfig::default(), std::io::sink).unwrap();
    let _guard = set_thread_default(subscriber);
    let client = start_sentry(&collector, &handle);
    tracing::info!("loading postgres://litellm:PGPASSWORD1@db-primary.internal:5432/litellm");
    tracing::warn!(
        detail = "FIELD-CANARY",
        "retrying 10.1.2.3:6379 after a refused connection"
    );
    tracing::error!(
        error_kind = "db_unavailable",
        step = "postgres",
        status = 503u64,
        error = "ERRORVALUE-CANARY SELECT key_hash FROM api_keys WHERE hash = 'SQL-CANARY'",
        api_key = "sk-KEYCANARY12345678901234567890",
        "query failed: SELECT key_hash FROM api_keys WHERE id = 5 on redis-master.litellm.svc.cluster.local:6379 via postgres://u:PGPASSWORD2@pg.internal/db"
    );
    client.shutdown().await;
    let sent = envelopes(&collector);
    assert_eq!(sent.len(), 1);
    let envelope = &sent[0];
    for canary in SENTRY_CANARIES {
        assert!(
            !envelope.raw.contains(canary),
            "{canary} was sent:\n{}",
            envelope.raw
        );
    }
    assert_eq!(envelope.item["type"], "event");
    assert!(envelope.header.get("dsn").is_none());
    let event = &envelope.event;
    assert_eq!(event["level"], "error");
    assert_eq!(event["environment"], "test");
    assert!(event.get("server_name").is_none());
    let message = event["message"].as_str().unwrap();
    assert!(message.contains("<sql>"), "{message}");
    assert_eq!(event["tags"]["error_kind"], "db_unavailable");
    assert_eq!(event["tags"]["step"], "postgres");
    assert_eq!(event["tags"]["status"], "503");
    let tags = event["tags"].as_object().unwrap();
    assert_eq!(tags.len(), 3, "only the closed tags: {tags:?}");
    let crumbs = event["breadcrumbs"]["values"].as_array().unwrap();
    assert_eq!(crumbs.len(), 2, "{crumbs:?}");
    assert_eq!(crumbs[0]["level"], "info");
    assert!(crumbs[0]["message"].as_str().unwrap().contains("<url>"));
    assert!(crumbs[1]["message"].as_str().unwrap().contains("<host>"));
    assert_eq!(client_key(&collector), PUBLIC_KEY);
}

fn client_key(collector: &Collector) -> String {
    let hit = collector.hits().into_iter().next().unwrap();
    let auth = hit
        .headers
        .get("x-sentry-auth")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    auth.split("sentry_key=").nth(1).unwrap().to_owned()
}

#[test]
fn the_sanitizer_cuts_sql_urls_addresses_and_host_names() {
    let sanitizer = Sanitizer::new().unwrap();
    let cleaned = |text: &str| sanitizer.clean(text);
    for (input, gone) in [
        ("failed: SELECT a FROM b WHERE c = 'x'", "FROM b"),
        ("INSERT INTO api_keys VALUES (1)", "api_keys"),
        ("UPDATE users SET admin = true", "admin"),
        ("DELETE FROM spend_events", "spend_events"),
        (
            "connect postgres://u:pw@db.internal:5432/x failed",
            "db.internal",
        ),
        ("redis://:pw@cache:6379", "pw"),
        ("dial tcp 10.2.3.4:5432: refused", "10.2.3.4"),
        (
            "lookup db-primary.corp.example on 192.168.0.1",
            "corp.example",
        ),
        ("host=pg-internal failed", "pg-internal"),
        ("connecting to pg-internal", "pg-internal"),
        ("peer [fe80::1]:9000 reset", "fe80"),
        ("peer fe80::1ff:fe23:4567:890a reset", "fe80"),
        (
            "Authorization: Bearer abcdefghijklmnopqrstuvwxyz",
            "abcdefghij",
        ),
        ("sk-abcdefghijklmnopqrstuvwxyz1234", "abcdefghij"),
    ] {
        let out = cleaned(input);
        assert!(!out.contains(gone), "{input} -> {out}");
    }
    assert_eq!(
        cleaned("called `Option::unwrap()` on a `None` value"),
        "called `Option::unwrap()` on a `None` value"
    );
    assert_eq!(
        cleaned("see crates/app/src/lib.rs and Cargo.toml"),
        "see crates/app/src/lib.rs and Cargo.toml"
    );
    assert!(cleaned(&"x".repeat(5000)).chars().count() <= 512);
}

#[tokio::test]
#[serial(panic_hook)]
async fn panic_text_with_sql_connection_string_and_internal_host_is_not_sent() {
    let collector = Collector::start(Mode::Ok).await;
    let (subscriber, handle) = build_subscriber(&LogConfig::default(), std::io::sink).unwrap();
    let _guard = set_thread_default(subscriber);
    let client = start_sentry(&collector, &handle);
    install_panic_hook(handle.sentry_slot());
    let worker = std::thread::spawn(|| {
        panic!(
            "settlement failed: SELECT balance FROM budget_accounts WHERE id = 1 via postgres://litellm:PGPASSWORD1@db-primary.internal:5432/litellm and redis-master.litellm.svc.cluster.local:6379 at 10.1.2.3 api_key=sk-KEYCANARY12345678901234567890"
        );
    });
    assert!(worker.join().is_err());
    drop(std::panic::take_hook());
    client.shutdown().await;
    let sent = envelopes(&collector);
    let panic_event = sent
        .iter()
        .find(|envelope| envelope.event["level"] == "fatal")
        .expect("the panic was reported");
    for canary in [
        "PGPASSWORD1",
        "db-primary.internal",
        "10.1.2.3",
        "FROM budget_accounts",
        "redis-master.litellm",
        "sk-KEYCANARY",
    ] {
        assert!(
            !panic_event.raw.contains(canary),
            "{canary} was sent:\n{}",
            panic_event.raw
        );
    }
    let value = panic_event.event["exception"]["values"][0]["value"]
        .as_str()
        .unwrap();
    assert!(value.starts_with("settlement failed:"), "{value}");
    assert_eq!(
        panic_event.event["exception"]["values"][0]["mechanism"]["handled"],
        false
    );
    let location = panic_event.event["tags"]["location"].as_str().unwrap();
    assert!(location.starts_with("platform_otel.rs:"), "{location}");
}

#[tokio::test]
async fn sentry_queue_is_bounded_and_a_stuck_endpoint_never_blocks_the_caller() {
    let collector = Collector::start(Mode::Hang).await;
    let (subscriber, handle) = build_subscriber(&LogConfig::default(), std::io::sink).unwrap();
    let _guard = set_thread_default(subscriber);
    let client = start_sentry(&collector, &handle);
    tracing::error!(error_kind = "first", "first failure");
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(
        collector.hits().len(),
        1,
        "the first event is stuck at the endpoint"
    );
    let errors = 400u64;
    let started = Instant::now();
    for _ in 0..errors {
        tracing::error!(error_kind = "burst", "failure");
    }
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "{:?}",
        started.elapsed()
    );
    let stats: &Arc<ExportStats> = client.stats();
    assert!(
        stats.dropped() >= errors - 128,
        "only {} of {errors} were dropped: the queue is not bounded",
        stats.dropped()
    );
}

#[tokio::test]
async fn a_failing_sentry_endpoint_is_counted_and_does_not_report_itself() {
    let collector = Collector::start(Mode::Status(500)).await;
    let (subscriber, handle) = build_subscriber(&LogConfig::default(), std::io::sink).unwrap();
    let _guard = set_thread_default(subscriber);
    let client = start_sentry(&collector, &handle);
    let stats = Arc::clone(client.stats());
    tracing::error!(error_kind = "first", "first failure");
    tracing::error!(error_kind = "second", "second failure");
    client.shutdown().await;
    assert_eq!(stats.failed(), 2);
    assert_eq!(
        collector.hits().len(),
        2,
        "the exporter's own warning is not an event"
    );
}

async fn spawn_with_env(
    fx: &Fixture,
    case: &str,
    config: &toml::Table,
    extra: &[(&str, &str)],
) -> ServerProcess {
    let mut env = fx.env();
    env.extend(extra.iter().map(|(key, value)| (*key, (*value).to_owned())));
    let env: Vec<(&str, &str)> = env
        .iter()
        .map(|(key, value)| (*key, value.as_str()))
        .collect();
    ServerProcess::spawn(case, &toml::to_string(config).unwrap(), &[], &env).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn legacy_otel_variables_are_reported_by_name_and_never_by_value() {
    let fx = Fixture::new("platform_otel_legacy");
    let server = spawn_with_env(
        &fx,
        "platform_otel_legacy",
        &fx.config(),
        &[
            (
                "OTEL_EXPORTER_OTLP_ENDPOINT",
                "https://LEGACY-CANARY-1.invalid/v1?token=LEGACY-CANARY-2",
            ),
            ("OTEL_HEADERS", "Authorization=Bearer LEGACY-CANARY-3"),
            ("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true"),
        ],
    )
    .await;
    server
        .wait_for_log(|line| is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    let lines = server.log_lines();
    let notice = |variable: &str| {
        lines
            .iter()
            .find(|line| str_field(line, "variable") == Some(variable))
            .unwrap_or_else(|| panic!("no notice for {variable}"))
    };
    assert_eq!(
        str_field(notice("OTEL_EXPORTER_OTLP_ENDPOINT"), "replacement"),
        Some("endpoint")
    );
    assert_eq!(
        str_field(notice("OTEL_HEADERS"), "replacement"),
        Some("headers")
    );
    assert!(
        notice("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT")["message"]
            .as_str()
            .unwrap()
            .contains("unsupported")
    );
    let started = lines
        .iter()
        .find(|line| line["message"] == "platform_export_started")
        .unwrap();
    assert_eq!(started["fields"]["otlp"], false);
    assert_eq!(started["fields"]["sentry"], false);
    assert!(
        !server.output_text().contains("LEGACY-CANARY"),
        "{}",
        server.output_text()
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_resolved_sentry_dsn_that_is_unusable_exits_2_without_echoing_it() {
    let fx = Fixture::new("platform_otel_dsn_ref");
    let mut config = fx.config();
    set(
        &mut config,
        "telemetry.sentry.dsn",
        text("secret://env/LITELLM_TEST_SENTRY_DSN"),
    );
    let mut server = spawn_with_env(
        &fx,
        "platform_otel_dsn_ref",
        &config,
        &[(
            "LITELLM_TEST_SENTRY_DSN",
            "https://DSN-CANARY-9@/not-a-project",
        )],
    )
    .await;
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    assert_eq!(str_field(&failed, "error_kind"), Some("sentry_dsn_invalid"));
    assert!(
        !server.output_text().contains("DSN-CANARY"),
        "{}",
        server.output_text()
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn an_empty_dsn_starts_no_exporter() {
    let fx = Fixture::new("platform_otel_empty_dsn");
    let mut config = fx.config();
    set(&mut config, "telemetry.sentry.dsn", text(""));
    let (code, stderr) = check("platform_otel_empty_dsn_check", &config);
    assert_eq!(code, Some(0), "{stderr}");
    let server = spawn_with_env(&fx, "platform_otel_empty_dsn", &config, &[]).await;
    server
        .wait_for_log(|line| is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    let started = server
        .log_lines()
        .into_iter()
        .find(|line| line["message"] == "platform_export_started")
        .unwrap();
    assert_eq!(started["fields"]["sentry"], false);
    assert_eq!(started["fields"]["otlp"], false);
    let (status, body) = server.get_metrics("/metrics", &[]).await.unwrap();
    assert_eq!(status, 200);
    assert!(!body.contains("litellm_platform_export"), "{body}");
}

#[tokio::test]
async fn sentry_breadcrumbs_keep_only_the_latest_ones() {
    let collector = Collector::start(Mode::Ok).await;
    let (subscriber, handle) = build_subscriber(&LogConfig::default(), std::io::sink).unwrap();
    let _guard = set_thread_default(subscriber);
    let client = start_sentry(&collector, &handle);
    for index in 0..120 {
        tracing::info!("crumb {index}");
    }
    tracing::error!(error_kind = "after_crumbs", "failure");
    client.shutdown().await;
    let sent = envelopes(&collector);
    let crumbs = sent[0].event["breadcrumbs"]["values"].as_array().unwrap();
    assert_eq!(crumbs.len(), 50);
    assert_eq!(crumbs[0]["message"], "crumb 70");
    assert_eq!(crumbs[49]["message"], "crumb 119");
}
