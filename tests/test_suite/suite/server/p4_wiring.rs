//! P4 server wiring (plan Task 27): the `[responses]`, `[realtime]`, `[resources]`, `[jobs]`,
//! `[passthrough]` and `[uploads]` sections and their checks, the services and routes of the
//! families built by startup, the leader jobs and recovery hooks, the metric label sets and what
//! SIGTERM does to new background Responses and new WebSockets.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use litellm_domain::jobs::JobKind;
use litellm_domain::managed::ManagedId;
use litellm_infra_telemetry::metrics::{MetricsRegistry, closed_label};
use litellm_ports::async_jobs::{JobMetrics, PollOutcome};
use litellm_test_suite::tenant::TenantFixture;
use litellm_test_suite::workspace_root;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use serial_test::serial;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use super::config::check_config;
use super::p3_wiring::{Gateway, Live, Reply, Setup, UPSTREAM_KEY, post_request, send, test_key};
use super::{Fixture, STARTUP, set};

const SECTIONS: [&str; 6] = [
    "responses",
    "realtime",
    "resources",
    "jobs",
    "passthrough",
    "uploads",
];

fn text(value: &str) -> toml::Value {
    toml::Value::String(value.to_owned())
}

fn get_request(path: &str, key: &str) -> String {
    format!(
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nAuthorization: Bearer {key}\r\n\r\n"
    )
}

/// The status and body of the answer to a request that is bigger than the server reads: it
/// answers and closes while the client is still writing, so a failed write is not an error here.
async fn send_large(port: u16, raw: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    drop(stream.write_all(raw.as_bytes()).await);
    let mut answer = Vec::new();
    drop(tokio::time::timeout(Duration::from_secs(30), stream.read_to_end(&mut answer)).await);
    let answer = String::from_utf8_lossy(&answer).into_owned();
    let (head, body) = answer.split_once("\r\n\r\n").unwrap_or((&answer, ""));
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or_else(|| panic!("no answer: {answer}"));
    (status, body.to_owned())
}

#[test]
fn example_config_parses_with_new_sections() {
    let example = std::fs::read_to_string(workspace_root().join("config/litellm.example.toml"))
        .expect("the example configuration");
    for section in SECTIONS {
        assert!(
            example.lines().any(|line| line == format!("[{section}]")),
            "the example has no [{section}] section"
        );
    }
    let (code, stderr) = check_config("server_p4_example", &example);
    assert_eq!(code, Some(0), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn unknown_new_config_key_is_a_startup_error() {
    let fx = Fixture::new("server_p4_unknown_key");
    for section in SECTIONS {
        let mut config = fx.config();
        set(&mut config, &format!("{section}.bogus"), text("1"));
        let (code, stderr) = check_config(
            &format!("server_p4_unknown_{section}"),
            &toml::to_string(&config).unwrap(),
        );
        assert_eq!(code, Some(2), "{section}: {stderr}");
        assert!(stderr.contains("bogus"), "{section}: {stderr}");
    }
    let mut config = fx.config();
    set(&mut config, "uploads.file_bytes.bogus", text("1"));
    let (code, stderr) = check_config(
        "server_p4_unknown_file_bytes",
        &toml::to_string(&config).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("bogus"), "{stderr}");

    let mut spawned = fx.config();
    set(&mut spawned, "responses.bogus", text("1"));
    let mut server = fx.spawn("server_p4_unknown_key", &spawned, &[]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn new_config_values_out_of_range_are_refused() {
    let fx = Fixture::new("server_p4_range");
    let cases: [(&str, toml::Value); 8] = [
        ("responses.ws_session_limit_seconds", 59.into()),
        ("responses.ws_session_limit_seconds", 7201.into()),
        ("responses.max_background_executions", 0.into()),
        ("realtime.idle_minutes", 0.into()),
        ("jobs.poll_lease_minutes", 61.into()),
        ("jobs.assistants_run_input_ttl", 0.into()),
        ("jobs.assistants_run_input_ttl", 86_401.into()),
        ("resources.vector_store_gb_day_price", text("-1")),
    ];
    for (index, (key, value)) in cases.into_iter().enumerate() {
        let mut config = fx.config();
        set(&mut config, key, value);
        let (code, stderr) = check_config(
            &format!("server_p4_range_{index}"),
            &toml::to_string(&config).unwrap(),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(
            stderr.contains(key.rsplit('.').next().unwrap_or(key)),
            "{key}: {stderr}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn lease_ttl_below_bound_for_background_renewal_exits_2() {
    let fx = Fixture::new("server_p4_lease");
    let mut config = fx.config();
    set(&mut config, "responses.max_background_executions", 8.into());
    set(&mut config, "realtime.max_turns", 10.into());
    set(&mut config, "billing.lease_ttl", text("3s"));
    set(&mut config, "billing.pg_failover_rto", text("1s"));
    set(&mut config, "cache.lookup_timeout", text("200ms"));
    set(
        &mut config,
        "postgres.admission_statement_timeout",
        text("2s"),
    );
    let (code, stderr) = check_config("server_p4_lease", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(2), "{stderr}");
    assert!(
        stderr.contains("lease_ttl_below_pre_dispatch_bound"),
        "{stderr}"
    );
    set(&mut config, "billing.lease_ttl", text("42s"));
    let (code, stderr) = check_config("server_p4_lease_ok", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn p4_services_are_assembled_and_routes_respond() {
    let live = Live::open(
        "server_p4_routes",
        Setup {
            tune: |config| set(config, "server.inbound.max_body_bytes", 1_048_576.into()),
            ..Setup::default()
        },
    )
    .await;
    let port = live.server.port();
    for path in [
        "/v1/files",
        "/v1/batches",
        "/v1/fine_tuning/jobs",
        "/v1/videos",
        "/v1/vector_stores",
        "/v1/assistants",
        "/v1/containers",
        "/v1/evals",
        "/v1/skills",
    ] {
        let reply = send(port, &get_request(path, live.gateway.key())).await;
        assert!(
            ![404, 405, 500].contains(&reply.status),
            "{path}: {} {}",
            reply.status,
            reply.body
        );
    }

    let json_body = format!(
        r#"{{"model":"chat-main","messages":[{{"role":"user","content":"{}"}}]}}"#,
        "a".repeat(2 * 1_048_576)
    );
    let (json_status, json_answer) = send_large(
        port,
        &post_request(
            "/v1/chat/completions",
            Some(live.gateway.key()),
            &[],
            &json_body,
        ),
    )
    .await;
    assert_eq!(json_status, 413, "{json_answer}");
    assert!(
        json_answer.contains("length limit exceeded"),
        "the inbound limit answers a JSON call: {json_answer}"
    );

    let boundary = "p4boundary";
    let multipart = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nassistants\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.txt\"\r\nContent-Type: text/plain\r\n\r\n{}\r\n--{boundary}--\r\n",
        "a".repeat(2 * 1_048_576)
    );
    let (upload_status, upload_answer) = send_large(
        port,
        &format!(
            "POST /v1/files HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nAuthorization: Bearer {}\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\n\r\n{multipart}",
            live.gateway.key(),
            multipart.len()
        ),
    )
    .await;
    assert_ne!(upload_status, 413, "{upload_answer}");
    assert_ne!(
        upload_answer, "length limit exceeded",
        "an upload is bounded by its route, not by the inbound limit"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn jobs_registered_with_expected_schedules_and_leadership() {
    let fx = Fixture::new("server_p4_jobs");
    let server = fx.spawn("server_p4_jobs", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let pool = fx.db.pool().await.unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let jobs = loop {
        let jobs: Vec<String> = sqlx::query_scalar!("SELECT job_name FROM job_runs")
            .fetch_all(&pool)
            .await
            .unwrap();
        if ["responses_cleanup", "storage_meter"]
            .iter()
            .all(|job| jobs.iter().any(|j| j == job))
        {
            break jobs;
        }
        assert!(Instant::now() < deadline, "the P4 jobs never ran: {jobs:?}");
        tokio::time::sleep(Duration::from_millis(200)).await;
    };
    for local in ["async_job_poller", "managed_resource_reconcile"] {
        assert!(
            !jobs.iter().any(|job| job == local),
            "{local} is a loop of every instance, not a led job: {jobs:?}"
        );
    }
    pool.close().await;
}

#[test]
fn metric_labels_for_p4_are_closed_sets() {
    let metrics = MetricsRegistry::new(BTreeSet::new()).unwrap();
    for kind in JobKind::ALL {
        for outcome in [
            PollOutcome::Running,
            PollOutcome::Terminal,
            PollOutcome::NotFound,
            PollOutcome::Error,
        ] {
            metrics.poll(kind, outcome);
        }
    }
    let rendered = metrics.render();
    let series: Vec<&str> = rendered
        .lines()
        .filter(|line| line.starts_with("litellm_async_job_poll_total{"))
        .collect();
    assert_eq!(series.len(), JobKind::ALL.len() * 4, "{rendered}");
    assert!(
        series.iter().all(|line| !line.contains("other")),
        "{rendered}"
    );

    let allowed = ["responses", "files"];
    assert_eq!(closed_label("responses", &allowed), "responses");
    assert_eq!(
        closed_label("resp_01J8ZQ4W7K9X2M5N3P6R8T0V1Y", &allowed),
        "other"
    );
    assert_eq!(closed_label("", &allowed), "other");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn background_recovery_and_cancel_sweeper_are_registered_once() {
    let fx = Fixture::new("server_p4_hooks");
    let server = fx.spawn("server_p4_hooks", &fx.config(), &[]);
    server
        .wait_for_log(|line| line["message"] == "p4_services_ready", STARTUP)
        .await
        .unwrap();
    let ready: Vec<_> = server
        .log_lines()
        .into_iter()
        .filter(|line| line["message"] == "p4_services_ready")
        .collect();
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0]["fields"]["recovery_hooks"], 1, "{}", ready[0]);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn realtime_max_turns_zero_means_unlimited_and_default_is_1000() {
    let fx = Fixture::new("server_p4_turns");
    let server = fx.spawn("server_p4_turns", &fx.config(), &[]);
    let line = server
        .wait_for_log(|line| line["message"] == "p4_services_ready", STARTUP)
        .await
        .unwrap();
    assert_eq!(line["fields"]["realtime_max_turns"], "Some(1000)", "{line}");

    let mut config = fx.config();
    set(&mut config, "realtime.max_turns", 0.into());
    let unlimited = fx.spawn("server_p4_turns_zero", &config, &[]);
    let line = unlimited
        .wait_for_log(|line| line["message"] == "p4_services_ready", STARTUP)
        .await
        .unwrap();
    assert_eq!(line["fields"]["realtime_max_turns"], "None", "{line}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sigterm_rejects_new_background_and_new_websocket() {
    let mut live = Live::open(
        "server_p4_sigterm_new",
        Setup {
            delay: Duration::from_secs(2),
            tune: |config| set(config, "server.shutdown_grace", text("15s")),
            ..Setup::default()
        },
    )
    .await;
    let port = live.server.port();
    let key = live.gateway.key().to_owned();
    let chat = post_request(
        "/v1/chat/completions",
        Some(&key),
        &[],
        r#"{"model":"chat-main","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
    );
    let in_flight = tokio::spawn(async move { send(port, &chat).await });
    live.upstream.wait_for_calls(1).await;
    live.server.sigterm().unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match live.server.get("/health/ready").await {
            Ok((503, _)) | Err(_) => break,
            Ok((200, _)) => assert!(Instant::now() < deadline, "still ready after SIGTERM"),
            Ok((status, body)) => panic!("unexpected /health/ready {status}: {body}"),
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let background = post_request(
        "/v1/responses",
        Some(&key),
        &[],
        r#"{"model":"chat-main","input":"hi","background":true,"store":true}"#,
    );
    let websocket = format!(
        "GET /v1/realtime?model=chat-main HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nAuthorization: Bearer {key}\r\n\r\n"
    );
    for (what, request) in [("background", background), ("websocket", websocket)] {
        if let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)).await {
            drop(stream.write_all(request.as_bytes()).await);
            let mut raw = Vec::new();
            drop(tokio::time::timeout(Duration::from_secs(3), stream.read_to_end(&mut raw)).await);
            let text = String::from_utf8_lossy(&raw);
            assert!(
                raw.is_empty() || text.starts_with("HTTP/1.1 503"),
                "a new {what} was accepted while draining: {text}"
            );
        }
    }
    assert_eq!(in_flight.await.unwrap().status, 200);
    let status = live
        .server
        .wait_exit(Duration::from_secs(20))
        .await
        .unwrap();
    assert_eq!(status.code(), Some(0), "{}", live.server.output_text());
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn client_document_url_to_an_allowed_internal_network_is_refused() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let connections = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = std::sync::Arc::clone(&connections);
    let accepting = tokio::spawn(async move {
        while listener.accept().await.is_ok() {
            counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    });
    let live = Live::open("server_p4_ocr_ssrf", Setup::default()).await;
    let body = format!(
        r#"{{"model":"chat-main","document":{{"type":"document_url","document_url":"http://{address}/doc.png"}}}}"#
    );
    let reply = send(
        live.server.port(),
        &post_request("/v1/ocr", Some(live.gateway.key()), &[], &body),
    )
    .await;
    assert!(
        (400..500).contains(&reply.status),
        "{} {}",
        reply.status,
        reply.body
    );
    assert_eq!(
        connections.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "the gateway connected to an internal address a client named"
    );
    accepting.abort();
}

/// A local endpoint that records the headers and URI of every request it gets.
struct Capture {
    seen: std::sync::Arc<std::sync::Mutex<Vec<(http::HeaderMap, String)>>>,
    base: String,
    task: tokio::task::JoinHandle<()>,
}

impl Capture {
    async fn start() -> Capture {
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = std::sync::Arc::clone(&seen);
        let app = axum::Router::new().fallback(move |headers: http::HeaderMap, uri: http::Uri| {
            let recorded = std::sync::Arc::clone(&recorded);
            async move {
                recorded
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push((headers, uri.to_string()));
                "ok"
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Capture { seen, base, task }
    }

    fn requests(&self) -> Vec<(http::HeaderMap, String)> {
        self.seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn credential_id(live: &Live) -> uuid::Uuid {
    sqlx::query_scalar!("SELECT id FROM credentials WHERE name = 'mistral-main'")
        .fetch_one(&live.gateway.pool)
        .await
        .unwrap()
}

async fn configure_credential(live: &Live, provider: Option<&str>, origins: &[String]) {
    sqlx::query!(
        "UPDATE credentials SET allowed_provider = $1, allowed_origins = $2 \
         WHERE name = 'mistral-main'",
        provider,
        origins
    )
    .execute(&live.gateway.pool)
    .await
    .unwrap();
    let mut tx = live.gateway.pool.begin().await.unwrap();
    litellm_infra_postgres::revision::bump(&mut tx, &litellm_ports::config::ConfigScope::Global)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    tokio::time::sleep(Duration::from_secs(2)).await;
}

async fn add_endpoint(live: &Live, path: &str, org: Option<ulid::Ulid>, target: &str) {
    let credential = credential_id(live).await;
    sqlx::query!(
        "INSERT INTO passthrough_endpoints (id, org_id, path, target, inject_credential_id, cost_per_request) \
         VALUES ($1, $2, $3, $4, $5, 0)",
        litellm_infra_postgres::ids::to_uuid(ulid::Ulid::new()),
        org.map(litellm_infra_postgres::ids::to_uuid),
        path,
        target,
        credential
    )
    .execute(&live.gateway.pool)
    .await
    .unwrap();
}

/// Calls `path` with the gateway key until the route table serves it (it answers 404 before),
/// and returns the answer.
async fn call_when_served(
    live: &Live,
    path: &str,
    extra: &[(&str, &str)],
) -> super::p3_wiring::Reply {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let mut request = format!(
            "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nAuthorization: Bearer {}\r\n",
            live.gateway.key()
        );
        for (name, value) in extra {
            request.push_str(&format!("{name}: {value}\r\n"));
        }
        request.push_str("\r\n");
        let reply = send(live.server.port(), &request).await;
        if reply.status != 404 || Instant::now() > deadline {
            return reply;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

fn passthrough_live(case: &'static str) -> impl std::future::Future<Output = Live> {
    Live::open(
        case,
        Setup {
            tune: |config| {
                set(config, "passthrough.route_reload_seconds", 1.into());
                set(
                    config,
                    "log.level",
                    text("info,litellm_app::passthrough=debug"),
                );
            },
            ..Setup::default()
        },
    )
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn passthrough_injects_the_credential_in_its_providers_format_and_strips_the_callers() {
    let live = passthrough_live("server_p4_pt_format").await;
    let target = Capture::start().await;
    let decoy = Capture::start().await;
    configure_credential(&live, Some("anthropic"), &[]).await;
    add_endpoint(&live, "/pt/anthropic", None, &target.base).await;
    let reply = call_when_served(
        &live,
        &format!("/pt/anthropic?url={}", decoy.base),
        &[("x-target-url", &decoy.base)],
    )
    .await;
    let log: Vec<String> = live
        .server
        .output_text()
        .lines()
        .filter(|l| l.contains("passthrough_routes") || l.contains("WARN") || l.contains("ERROR"))
        .take(10)
        .map(str::to_owned)
        .collect();
    assert_eq!(reply.status, 200, "{} {log:?}", reply.body);
    let seen = target.requests();
    assert_eq!(seen.len(), 1);
    let headers = &seen[0].0;
    assert_eq!(
        headers.get("x-api-key").map(|v| v.to_str().unwrap()),
        Some(super::p3_wiring::UPSTREAM_KEY),
        "the provider's own header carries the credential"
    );
    assert!(headers.get("authorization").is_none(), "{headers:?}");
    assert!(
        !format!("{headers:?}").contains(live.gateway.key()),
        "the caller's key reached the upstream"
    );
    assert!(
        decoy.requests().is_empty(),
        "a URL the client named was contacted with the gateway's credential"
    );

    configure_credential(&live, None, &[]).await;
    add_endpoint(&live, "/pt/bearer", None, &target.base).await;
    let reply = call_when_served(&live, "/pt/bearer", &[]).await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    let seen = target.requests();
    assert_eq!(
        seen[1].0.get("authorization").map(|v| v.to_str().unwrap()),
        Some(format!("Bearer {}", super::p3_wiring::UPSTREAM_KEY).as_str())
    );
    assert!(seen[1].0.get("x-api-key").is_none());
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn passthrough_refuses_a_credential_outside_its_owner_or_origin() {
    let live = passthrough_live("server_p4_pt_owner").await;
    let target = Capture::start().await;

    configure_credential(&live, None, &["https://other.example".to_owned()]).await;
    add_endpoint(&live, "/pt/origin", None, &target.base).await;
    let reply = call_when_served(&live, "/pt/origin", &[]).await;
    assert!(![200, 404].contains(&reply.status), "{}", reply.body);
    assert!(
        target.requests().is_empty(),
        "the credential left for an origin it is not for"
    );
    assert_eq!(
        refusals(&live, "this origin"),
        1,
        "{}",
        live.server.output_text()
    );

    configure_credential(&live, None, &[]).await;
    add_endpoint(&live, "/pt/org", Some(live.gateway.ids.org), &target.base).await;
    let reply = call_when_served(&live, "/pt/org", &[]).await;
    assert!(![200, 404].contains(&reply.status), "{}", reply.body);
    assert!(
        target.requests().is_empty(),
        "an organization's endpoint used a gateway-wide credential"
    );
    assert_eq!(
        refusals(&live, "another owner"),
        1,
        "{}",
        live.server.output_text()
    );
}

/// How many credential refusals the server logged with `reason` in them.
fn refusals(live: &Live, reason: &str) -> usize {
    live.server
        .log_lines()
        .iter()
        .filter(|line| line["fields"]["event"] == "passthrough_credential_refused")
        .filter(|line| {
            line["fields"]["refusal"]
                .as_str()
                .is_some_and(|r| r.contains(reason))
        })
        .count()
}

const KEPT_CHUNK: &str = r#"{"id":"chatcmpl-bg","object":"chat.completion.chunk","created":1,"model":"mistral-small-latest","choices":[{"index":0,"delta":{"role":"assistant","content":"kept"},"finish_reason":null}]}"#;
const STOP_CHUNK: &str = r#"{"id":"chatcmpl-bg","object":"chat.completion.chunk","created":1,"model":"mistral-small-latest","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#;

/// An OpenAI-compatible streaming endpoint (the Responses bridge reaches the deployment through
/// it): it sends one text chunk and the stop chunk, then holds the stream open for ever, so a
/// background response is mid-run, with output, until the gateway cancels it.
pub(crate) struct StallingUpstream {
    pub(crate) base: String,
    calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}

impl StallingUpstream {
    pub(crate) async fn start() -> StallingUpstream {
        use futures_util::StreamExt;
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = std::sync::Arc::clone(&calls);
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move || {
                let counted = std::sync::Arc::clone(&counted);
                async move {
                    counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let sent = futures_util::stream::iter([KEPT_CHUNK, STOP_CHUNK].map(|chunk| {
                        Ok::<_, std::convert::Infallible>(bytes::Bytes::from(format!(
                            "data: {chunk}\n\n"
                        )))
                    }));
                    let held = sent.chain(futures_util::stream::pending());
                    (
                        [(http::header::CONTENT_TYPE, "text/event-stream")],
                        axum::body::Body::from_stream(held),
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        StallingUpstream { base, calls, task }
    }

    pub(crate) async fn wait_for_call(&self, gateway_output: impl Fn() -> String) {
        self.wait_for_calls(1, gateway_output).await;
    }

    pub(crate) async fn wait_for_calls(&self, calls: usize, gateway_output: impl Fn() -> String) {
        let deadline = Instant::now() + Duration::from_secs(15);
        while self.calls.load(std::sync::atomic::Ordering::SeqCst) < calls {
            assert!(
                Instant::now() < deadline,
                "the upstream was called {} times, expected {calls}; the gateway wrote:\n{}",
                self.calls.load(std::sync::atomic::Ordering::SeqCst),
                gateway_output()
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

fn call_request(method: &str, path: &str, key: Option<&str>, body: &str) -> String {
    let mut head = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        body.len()
    );
    if let Some(key) = key {
        head.push_str(&format!("Authorization: Bearer {key}\r\n"));
    }
    format!("{head}\r\n{body}")
}

/// The job routes over the real server (design §8.18.3 D, §8.17.2): batches, fine-tuning and
/// videos authenticate first, list what the caller owns, refuse a body that does not decode, and
/// answer an id the caller does not own with one body whatever the id. Fine-tuning is core: a
/// server without a license serves it (the legacy premium gate is not carried over).
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn job_routes_authenticate_list_refuse_bad_bodies_and_answer_unknown_ids_alike() {
    let live = Live::open("server_job_routes", Setup::default()).await;
    let port = live.server.port();
    let key = live.gateway.key().to_owned();
    let families = [
        ("/v1/batches", "batch"),
        ("/batches", "batch"),
        ("/v1/fine_tuning/jobs", "ftjob"),
        ("/fine_tuning/jobs", "ftjob"),
        ("/v1/videos", "video"),
        ("/videos", "video"),
    ];
    for (base, prefix) in families {
        let anonymous = send(port, &call_request("GET", base, None, "")).await;
        assert_eq!(anonymous.status, 401, "GET {base}");
        let listed = send(port, &call_request("GET", base, Some(&key), "")).await;
        assert_eq!(listed.status, 200, "GET {base}: {}", listed.body);
        let page: serde_json::Value = serde_json::from_str(&listed.body).unwrap();
        assert!(page["data"].is_array(), "GET {base}: {page}");

        let anonymous = send(port, &call_request("POST", base, None, "{}")).await;
        assert_eq!(anonymous.status, 401, "POST {base}");
        let malformed = send(port, &call_request("POST", base, Some(&key), "not json")).await;
        assert_eq!(malformed.status, 400, "POST {base}: {}", malformed.body);

        let mut answers = Vec::new();
        for _ in 0..2 {
            let id = litellm_domain::managed::ManagedId::generate(prefix, ulid::Ulid::new())
                .unwrap()
                .to_string();
            let anonymous = send(
                port,
                &call_request("GET", &format!("{base}/{id}"), None, ""),
            )
            .await;
            assert_eq!(anonymous.status, 401, "GET {base}/{id}");
            let unknown = send(
                port,
                &call_request("GET", &format!("{base}/{id}"), Some(&key), ""),
            )
            .await;
            assert_eq!(unknown.status, 404, "GET {base}/{id}: {}", unknown.body);
            let text = unknown.body.replace(&id, "<id>");
            answers.push(text);
        }
        assert_eq!(
            answers[0], answers[1],
            "{base}: an unknown id is told apart by its value"
        );
    }

    for base in [
        "/v1/batches",
        "/batches",
        "/v1/fine_tuning/jobs",
        "/fine_tuning/jobs",
    ] {
        let prefix = if base.contains("batches") {
            "batch"
        } else {
            "ftjob"
        };
        let id = litellm_domain::managed::ManagedId::generate(prefix, ulid::Ulid::new())
            .unwrap()
            .to_string();
        let path = format!("{base}/{id}/cancel");
        let anonymous = send(port, &call_request("POST", &path, None, "")).await;
        assert_eq!(anonymous.status, 401, "POST {path}");
        let unknown = send(port, &call_request("POST", &path, Some(&key), "")).await;
        assert_eq!(unknown.status, 404, "POST {path}: {}", unknown.body);
    }

    for base in ["/v1/videos", "/videos"] {
        let id = litellm_domain::managed::ManagedId::generate("video", ulid::Ulid::new())
            .unwrap()
            .to_string();
        for (method, tail, body) in [
            ("GET", format!("/{id}/content"), ""),
            ("DELETE", format!("/{id}"), ""),
            ("POST", format!("/{id}/remix"), r#"{"prompt":"again"}"#),
        ] {
            let path = format!("{base}{tail}");
            let anonymous = send(port, &call_request(method, &path, None, body)).await;
            assert_eq!(anonymous.status, 401, "{method} {path}");
            let unknown = send(port, &call_request(method, &path, Some(&key), body)).await;
            assert_eq!(unknown.status, 404, "{method} {path}: {}", unknown.body);
        }
        for tail in ["/edits", "/extensions"] {
            let path = format!("{base}{tail}");
            let anonymous = send(port, &call_request("POST", &path, None, "{}")).await;
            assert_eq!(anonymous.status, 401, "POST {path}");
            let malformed = send(port, &call_request("POST", &path, Some(&key), "not json")).await;
            assert_eq!(malformed.status, 400, "POST {path}: {}", malformed.body);
        }
    }
}

/// The license gate of the four fine-tuning rows (design A.2 g06 `ENT`, §8.17.2 "推理全部端点，
/// 包括 fine-tuning", §8.18.3 D): the reference gates them on a premium license
/// (`P/fine_tuning_endpoints/endpoints.py:113,265,419,540`); here fine-tuning is core, so a server
/// that holds no license (state `community`) takes every one of them past authentication to its
/// handler, and none answers `license_required`.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn fine_tuning_routes_are_core_and_an_unlicensed_server_never_answers_license_required() {
    let live = Live::open("server_fine_tuning_unlicensed", Setup::default()).await;
    let licenses = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM licenses"#)
        .fetch_one(live.pool())
        .await
        .unwrap();
    assert_eq!(licenses, 0, "the server holds no license");
    let state = sqlx::query_scalar!("SELECT state FROM license_state")
        .fetch_one(live.pool())
        .await
        .unwrap();
    assert_eq!(state, "community");

    let port = live.server.port();
    let key = live.gateway.key().to_owned();
    let unlicensed = |reply: &Reply, what: &str| {
        assert_ne!(reply.status, 403, "{what}: {}", reply.body);
        assert!(
            !reply.body.contains("license"),
            "{what} answered a license refusal: {}",
            reply.body
        );
    };
    let managed = |prefix: &str| {
        ManagedId::generate(prefix, ulid::Ulid::new())
            .unwrap()
            .to_string()
    };
    for base in ["/v1/fine_tuning/jobs", "/fine_tuning/jobs"] {
        let listed = send(port, &call_request("GET", base, Some(&key), "")).await;
        unlicensed(&listed, &format!("GET {base}"));
        assert_eq!(listed.status, 200, "GET {base}: {}", listed.body);
        assert!(listed.json()["data"].is_array(), "GET {base}");

        let body = json!({"model": RESOURCE_GROUP, "training_file": managed("file")});
        let created = send(
            port,
            &call_request("POST", base, Some(&key), &body.to_string()),
        )
        .await;
        unlicensed(&created, &format!("POST {base}"));
        assert!(
            [400, 404].contains(&created.status),
            "POST {base}: the handler judged the body: {} {}",
            created.status,
            created.body
        );

        let job = managed("ftjob");
        for (method, path) in [
            ("GET", format!("{base}/{job}")),
            ("POST", format!("{base}/{job}/cancel")),
        ] {
            let reply = send(port, &call_request(method, &path, Some(&key), "")).await;
            unlicensed(&reply, &format!("{method} {path}"));
            assert_eq!(reply.status, 404, "{method} {path}: {}", reply.body);
        }
    }
}

/// The `/{provider}/v1/batches` aliases over the real server (design §8.18.6.4, after the
/// reference's managed batches): a batch the gateway manages is named by its input file or its
/// id, so create, get and cancel answer exactly what the unprefixed route answers, and a list
/// filtered by provider is refused with a 400.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_provider_prefixed_batch_list_is_refused_and_create_get_and_cancel_answer_as_unprefixed()
{
    let live = Live::open("server_batch_alias", Setup::default()).await;
    let port = live.server.port();
    let key = live.gateway.key().to_owned();

    let anonymous = send(port, &call_request("GET", "/openai/v1/batches", None, "")).await;
    assert_eq!(anonymous.status, 401, "the alias authenticates first");
    let listed = send(
        port,
        &call_request("GET", "/openai/v1/batches", Some(&key), ""),
    )
    .await;
    assert_eq!(listed.status, 400, "{}", listed.body);
    assert!(listed.body.contains("provider"), "{}", listed.body);

    let id = litellm_domain::managed::ManagedId::generate("batch", ulid::Ulid::new())
        .unwrap()
        .to_string();
    for (method, tail, body) in [
        ("POST", String::new(), "not json"),
        (
            "POST",
            String::new(),
            r#"{"input_file_id":"file-unknown","endpoint":"/v1/chat/completions","completion_window":"24h"}"#,
        ),
        ("GET", format!("/{id}"), ""),
        ("POST", format!("/{id}/cancel"), ""),
    ] {
        let bare = send(
            port,
            &call_request(method, &format!("/v1/batches{tail}"), Some(&key), body),
        )
        .await;
        let aliased = send(
            port,
            &call_request(
                method,
                &format!("/openai/v1/batches{tail}"),
                Some(&key),
                body,
            ),
        )
        .await;
        assert_eq!(
            (aliased.status, aliased.body.clone()),
            (bare.status, bare.body.clone()),
            "{method} /openai/v1/batches{tail}"
        );
        assert!(
            [400, 404].contains(&bare.status),
            "{method} {tail}: {}",
            bare.body
        );
    }
}

impl Drop for StallingUpstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sigterm_cancels_background_after_grace_and_settles_partial() {
    let upstream = StallingUpstream::start().await;
    let mut gateway = super::p3_wiring::Gateway::open(
        "server_p4_sigterm_background",
        &upstream.base,
        None,
        |config| {
            set(config, "server.shutdown_grace", text("2s"));
        },
    )
    .await;
    let port = gateway.server.port();
    let key = gateway.key().to_owned();
    let created = send(
        port,
        &post_request(
            "/v1/responses",
            Some(&key),
            &[],
            r#"{"model":"chat-main","input":"hi","background":true,"store":true}"#,
        ),
    )
    .await;
    assert_eq!(created.status, 200, "{}", created.body);
    let id = serde_json::from_str::<serde_json::Value>(&created.body).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();
    upstream
        .wait_for_call(|| gateway.server.output_text())
        .await;
    // The run is mid-stream with its first output when the gateway is told to stop; the events
    // are flushed to the store within 250 ms.
    tokio::time::sleep(Duration::from_secs(1)).await;
    let started = Instant::now();
    gateway.server.sigterm().unwrap();
    let status = gateway
        .server
        .wait_exit(Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(status.code(), Some(0), "{}", gateway.server.output_text());
    assert!(
        started.elapsed() >= Duration::from_secs(2),
        "the run was cancelled before the grace ended: {:?}",
        started.elapsed()
    );

    let row = sqlx::query!("SELECT status, background FROM responses WHERE id = $1", id)
        .fetch_one(&gateway.pool)
        .await
        .unwrap();
    assert!(row.background);
    assert_eq!(
        row.status, "failed",
        "a run that outlasts the grace ends failed, not lost"
    );
    let bases = sqlx::query_scalar!(
        r#"SELECT settlement_basis AS "basis!" FROM billing_operations
            WHERE settlement_basis IS NOT NULL ORDER BY created_at"#
    )
    .fetch_all(&gateway.pool)
    .await
    .unwrap();
    assert_eq!(
        bases,
        vec!["partial_evidence".to_owned()],
        "the operation settles on the partial evidence of what streamed"
    );
}

/// The interactions and assistants-run routes over the real server: they authenticate first,
/// refuse a body that does not decode, and answer an id the caller does not own with a 404.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn interaction_and_run_routes_authenticate_refuse_bad_bodies_and_hide_unknown_ids() {
    let live = Live::open("server_run_routes", Setup::default()).await;
    let port = live.server.port();
    let key = live.gateway.key().to_owned();
    let managed = |prefix: &str| {
        litellm_domain::managed::ManagedId::generate(prefix, ulid::Ulid::new())
            .unwrap()
            .to_string()
    };

    for path in [
        "/v1beta/interactions",
        "/v1/threads/thread_x/runs",
        "/threads/thread_x/runs",
    ] {
        let anonymous = send(port, &call_request("POST", path, None, "{}")).await;
        assert_eq!(anonymous.status, 401, "POST {path}");
        let malformed = send(port, &call_request("POST", path, Some(&key), "not json")).await;
        assert_eq!(malformed.status, 400, "POST {path}: {}", malformed.body);
    }

    let interaction = managed("interaction");
    for (method, tail) in [
        ("GET", String::new()),
        ("DELETE", String::new()),
        ("POST", "/cancel".to_owned()),
    ] {
        let path = format!("/v1beta/interactions/{interaction}{tail}");
        let anonymous = send(port, &call_request(method, &path, None, "")).await;
        assert_eq!(anonymous.status, 401, "{method} {path}");
        let unknown = send(port, &call_request(method, &path, Some(&key), "")).await;
        assert_eq!(unknown.status, 404, "{method} {path}: {}", unknown.body);
    }

    let (thread, run) = (managed("thread"), managed("run"));
    for prefix in ["/v1", ""] {
        for (method, tail) in [
            ("GET", format!("/threads/{thread}/runs/{run}")),
            ("POST", format!("/threads/{thread}/runs/{run}/cancel")),
        ] {
            let path = format!("{prefix}{tail}");
            let anonymous = send(port, &call_request(method, &path, None, "")).await;
            assert_eq!(anonymous.status, 401, "{method} {path}");
            let unknown = send(port, &call_request(method, &path, Some(&key), "")).await;
            assert_eq!(unknown.status, 404, "{method} {path}: {}", unknown.body);
        }
    }
}

/// The Gemini managed-agent routes over the real server: they authenticate first, refuse a body
/// that does not decode, list only the caller's agents and answer an id the caller does not own
/// with a 404 in Google's error dialect.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn gemini_agent_routes_authenticate_refuse_bad_bodies_and_hide_unknown_ids() {
    let live = Live::open("server_gemini_agent_routes", Setup::default()).await;
    let port = live.server.port();
    let key = live.gateway.key().to_owned();

    let anonymous = send(port, &call_request("POST", "/v1beta/agents", None, "{}")).await;
    assert_eq!(anonymous.status, 401);
    let malformed = send(
        port,
        &call_request("POST", "/v1beta/agents", Some(&key), "not json"),
    )
    .await;
    assert_eq!(malformed.status, 400, "{}", malformed.body);

    let listed = send(port, &call_request("GET", "/v1beta/agents", Some(&key), "")).await;
    assert_eq!(listed.status, 200, "{}", listed.body);
    let listed: serde_json::Value = serde_json::from_str(&listed.body).unwrap();
    assert_eq!(listed["agents"], serde_json::json!([]));

    let agent = litellm_domain::managed::ManagedId::generate("agent", ulid::Ulid::new())
        .unwrap()
        .to_string();
    for (method, tail) in [("GET", ""), ("DELETE", ""), ("GET", "/versions")] {
        let path = format!("/v1beta/agents/{agent}{tail}");
        let anonymous = send(port, &call_request(method, &path, None, "")).await;
        assert_eq!(anonymous.status, 401, "{method} {path}");
        let unknown = send(port, &call_request(method, &path, Some(&key), "")).await;
        assert_eq!(unknown.status, 404, "{method} {path}: {}", unknown.body);
        let body: serde_json::Value = serde_json::from_str(&unknown.body).unwrap();
        assert_eq!(body["error"]["code"], 404, "{method} {path}: {body}");
    }
}

/// The local skills over the real server (design §8.23.4): `/v1/skills` with the `litellm_proxy`
/// selector authenticates and lists, and the public discovery routes answer without a key, both
/// paths with the same index and a cacheable answer.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn local_skill_routes_and_public_discovery_are_served() {
    let live = Live::open("server_skill_routes", Setup::default()).await;
    let port = live.server.port();
    let key = live.gateway.key().to_owned();

    let local = "/v1/skills?custom_llm_provider=litellm_proxy";
    let anonymous = send(port, &call_request("GET", local, None, "")).await;
    assert_eq!(anonymous.status, 401, "{}", anonymous.body);
    let listed = send(port, &call_request("GET", local, Some(&key), "")).await;
    assert_eq!(listed.status, 200, "{}", listed.body);
    assert!(listed.json()["data"].as_array().is_some_and(Vec::is_empty));

    for path in [
        "/.well-known/skills/index.json",
        "/.well-known/agent-skills/index.json",
    ] {
        let index = send(port, &call_request("GET", path, None, "")).await;
        assert_eq!(index.status, 200, "{path}: {}", index.body);
        assert_eq!(
            index.header("cache-control"),
            Some("max-age=3600"),
            "{path}"
        );
        assert!(
            index.json()["skills"].as_array().is_some_and(Vec::is_empty),
            "{path}"
        );
    }
    let archive = send(
        port,
        &call_request(
            "GET",
            "/.well-known/skills/litellm_skill_unknown.zip",
            None,
            "",
        ),
    )
    .await;
    assert_eq!(archive.status, 404, "{}", archive.body);
}

/// The three prefixes of the OpenAI-shaped data plane routes.
const PREFIXES: [&str; 3] = ["/v1", "", "/openai/v1"];
/// The group of the seed of [`resource_gateway`].
const RESOURCE_GROUP: &str = "chat-main";
/// A real catalog row with batch prices, a context window and an output cap; the
/// `openai/container` row prices the container session.
const RESOURCE_MODEL: &str = "gpt-4o-mini";
const PEER_CREATED_AT: u64 = 1_700_000_000;

/// One request the peer was sent; a body that is not JSON (a multipart upload) is `null`.
#[derive(Clone, Debug)]
struct PeerRequest {
    method: String,
    path: String,
    body: Value,
}

#[derive(Default)]
struct PeerLog {
    requests: Mutex<Vec<PeerRequest>>,
    created: AtomicUsize,
}

/// The OpenAI routes the adapter calls for files, batches, assistants, threads and their runs,
/// containers and evals and their runs: a local protocol peer (D2 narrow exception, as the peer of
/// `e2e::p4_exit`) whose answers are the documented object shapes
/// (https://platform.openai.com/docs/api-reference, doc examples, not recorded). It keeps every
/// request, and every id it hands out contains `peer`, so a case can prove that none reaches a
/// client and that the gateway sent the provider its own ids. The real provider bytes stay live
/// debt (`e2e::p4_batches_live`, `e2e::p4_openai_live`).
struct OpenAiResourcePeer {
    base: String,
    log: Arc<PeerLog>,
    task: tokio::task::JoinHandle<()>,
}

fn peer_batch(id: &str, status: &str, input_file_id: Option<&Value>) -> Value {
    let mut batch = json!({
        "id": id, "object": "batch", "endpoint": "/v1/chat/completions",
        "completion_window": "24h", "status": status, "output_file_id": null,
        "error_file_id": null, "created_at": PEER_CREATED_AT,
        "request_counts": {"total": 1, "completed": 0, "failed": 0}
    });
    if let (Some(map), Some(file)) = (batch.as_object_mut(), input_file_id) {
        map.insert("input_file_id".to_owned(), file.clone());
    }
    batch
}

fn peer_run(thread: &str, run: &str, status: &str) -> Value {
    json!({
        "id": run, "object": "thread.run", "created_at": PEER_CREATED_AT, "thread_id": thread,
        "assistant_id": "asst_peer_assistant", "status": status, "required_action": null,
        "last_error": null, "model": RESOURCE_MODEL, "instructions": null, "tools": [],
        "metadata": {}, "usage": null
    })
}

fn peer_eval(id: &str, name: &Value) -> Value {
    json!({
        "id": id, "object": "eval", "name": name, "created_at": PEER_CREATED_AT,
        "data_source_config": {"type": "custom", "schema": {"type": "object"}},
        "testing_criteria": [], "metadata": {}
    })
}

fn peer_eval_run(eval: &str, run: &str, status: &str) -> Value {
    json!({
        "id": run, "object": "eval.run", "eval_id": eval, "status": status,
        "model": RESOURCE_MODEL, "name": "run", "created_at": PEER_CREATED_AT,
        "per_model_usage": null, "report_url": "https://platform.openai.com/evaluations"
    })
}

/// The documented answer to `method path`, `None` for a route the peer does not serve. `n`
/// numbers the objects it creates.
fn peer_answer(method: &str, path: &str, body: &Value, n: usize) -> Option<Value> {
    let segments: Vec<&str> = path.strip_prefix("/v1/")?.split('/').collect();
    let at = PEER_CREATED_AT;
    let answer = match (method, segments.as_slice()) {
        ("POST", ["files"]) => json!({
            "id": format!("file-peer{n}"), "object": "file", "bytes": 1, "created_at": at,
            "filename": "input.jsonl", "purpose": "batch", "status": "processed"
        }),
        ("POST", ["batches"]) => peer_batch(
            &format!("batch_peer{n}"),
            "validating",
            body.get("input_file_id"),
        ),
        ("GET", ["batches", id]) => peer_batch(id, "in_progress", None),
        ("POST", ["batches", id, "cancel"]) => peer_batch(id, "cancelling", None),
        ("POST", ["assistants"]) => json!({
            "id": format!("asst_peer{n}"), "object": "assistant", "created_at": at,
            "name": body["name"], "model": body["model"], "instructions": null, "tools": [],
            "metadata": {}
        }),
        ("GET", ["assistants", id]) => json!({
            "id": id, "object": "assistant", "created_at": at, "model": RESOURCE_MODEL,
            "tools": [], "metadata": {}
        }),
        ("POST", ["threads"]) => json!({
            "id": format!("thread_peer{n}"), "object": "thread", "created_at": at, "metadata": {}
        }),
        ("GET", ["threads", id]) => json!({
            "id": id, "object": "thread", "created_at": at, "metadata": {}
        }),
        ("POST", ["threads", thread, "runs"]) => {
            peer_run(thread, &format!("run_peer{n}"), "queued")
        }
        ("GET", ["threads", thread, "runs", run]) => peer_run(thread, run, "in_progress"),
        ("POST", ["threads", thread, "runs", run, "cancel"]) => peer_run(thread, run, "cancelling"),
        ("POST", ["containers"]) => json!({
            "id": format!("cntr_peer{n}"), "object": "container", "created_at": at,
            "status": "running", "name": body["name"]
        }),
        ("GET", ["containers", id]) => json!({
            "id": id, "object": "container", "created_at": at, "status": "running"
        }),
        ("POST", ["evals"]) => peer_eval(&format!("eval_peer{n}"), &body["name"]),
        ("GET", ["evals", id]) | ("POST", ["evals", id, "cancel"]) => peer_eval(id, &Value::Null),
        ("POST", ["evals", eval, "runs"]) => {
            peer_eval_run(eval, &format!("evalrun_peer{n}"), "queued")
        }
        ("GET", ["evals", eval, "runs", run]) => peer_eval_run(eval, run, "in_progress"),
        ("POST", ["evals", eval, "runs", run]) => peer_eval_run(eval, run, "canceled"),
        _ => return None,
    };
    Some(answer)
}

async fn peer_route(
    axum::extract::State(log): axum::extract::State<Arc<PeerLog>>,
    method: http::Method,
    uri: http::Uri,
    body: bytes::Bytes,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let path = uri.path().to_owned();
    let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    log.requests
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(PeerRequest {
            method: method.to_string(),
            path: path.clone(),
            body: body.clone(),
        });
    let n = log.created.fetch_add(1, Ordering::SeqCst) + 1;
    let (status, answer) = match peer_answer(method.as_str(), &path, &body, n) {
        Some(answer) => (http::StatusCode::OK, answer),
        None => (
            http::StatusCode::NOT_FOUND,
            json!({"error": {"message": "No such route.", "type": "invalid_request_error",
                             "param": null, "code": null}}),
        ),
    };
    (
        status,
        [(http::header::CONTENT_TYPE, "application/json")],
        answer.to_string(),
    )
        .into_response()
}

impl OpenAiResourcePeer {
    async fn start() -> OpenAiResourcePeer {
        let log = Arc::new(PeerLog::default());
        let app = axum::Router::new()
            .fallback(peer_route)
            .with_state(Arc::clone(&log));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        OpenAiResourcePeer { base, log, task }
    }

    fn requests(&self) -> Vec<PeerRequest> {
        self.log
            .requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The requests of `method` whose path `matches`.
    fn sent(&self, method: &str, matches: impl Fn(&[&str]) -> bool) -> Vec<PeerRequest> {
        self.requests()
            .into_iter()
            .filter(|request| request.method == method)
            .filter(|request| {
                let segments: Vec<&str> = request.path.split('/').collect();
                matches(segments.as_slice())
            })
            .collect()
    }

    /// Waits until the peer was sent a `method` request whose path `matches`.
    async fn wait_for(
        &self,
        method: &str,
        matches: impl Fn(&[&str]) -> bool,
        gateway_output: impl Fn() -> String,
    ) -> PeerRequest {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            if let Some(request) = self.sent(method, &matches).into_iter().next() {
                return request;
            }
            assert!(
                Instant::now() < deadline,
                "the peer was not sent the {method} request; it got {:?}; the gateway wrote:\n{}",
                self.requests(),
                gateway_output()
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
}

impl Drop for OpenAiResourcePeer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// A gateway whose group [`RESOURCE_GROUP`] is served by one OpenAI deployment at `peer`, and the
/// key of a second organization that the restarted server knows.
async fn resource_gateway(case: &str, peer: &OpenAiResourcePeer) -> (Gateway, String) {
    let seed = format!(
        r#"
[[credentials]]
name = "openai-main"
kind = "api_key"
payload = {{ api_key = "{UPSTREAM_KEY}" }}

[[model_groups]]
name = "{RESOURCE_GROUP}"

[[deployments]]
model_group = "{RESOURCE_GROUP}"
provider = "openai"
endpoint = {{ kind = "url", base_url = "{}" }}
upstream_model = "{RESOURCE_MODEL}"
credential = "openai-main"
"#,
        peer.base
    );
    let mut gateway = Gateway::open_seeded_configured(case, &seed, None, |_, _| {}).await;
    let other = test_key();
    TenantFixture::insert_org_team_key_with_secret(gateway.pool(), &other)
        .await
        .unwrap();
    gateway.restart(&format!("{case}_restart"), |_| {}).await;
    (gateway, other)
}

/// `POST path` with `body` as `key`, which must answer 200 with a gateway id and no provider id.
async fn created_id(gateway: &Gateway, key: &str, path: &str, body: &Value) -> String {
    let created = send(
        gateway.port(),
        &call_request("POST", path, Some(key), &body.to_string()),
    )
    .await;
    assert_eq!(
        created.status,
        200,
        "POST {path}: {}\n{}",
        created.body,
        gateway.server.output_text()
    );
    assert!(
        !created.body.contains("peer"),
        "POST {path}: a provider id reached the client: {}",
        created.body
    );
    let id = created.json()["id"].as_str().unwrap().to_owned();
    assert!(ManagedId::parse(&id).is_ok(), "POST {path}: {id}");
    id
}

fn eval_body() -> Value {
    json!({
        "model": RESOURCE_GROUP,
        "name": "exact-match",
        "data_source_config": {
            "type": "custom",
            "item_schema": {"type": "object", "properties": {"a": {"type": "string"},
                                                            "b": {"type": "string"}}},
            "include_sample_schema": false
        },
        "testing_criteria": [{
            "type": "string_check", "name": "match", "input": "{{item.a}}",
            "reference": "{{item.b}}", "operation": "eq"
        }]
    })
}

/// The `/{provider}/v1/batches` aliases with a managed batch over the real server (design
/// §8.18.6.4 ①, after the reference's managed branch): create through the alias makes the batch
/// on the deployment of its input file; get and cancel under any provider prefix answer the
/// caller's batch exactly as the unprefixed route does, the prefix selecting no deployment and
/// widening no visibility, so another organization gets a 404 and its cancel never reaches the
/// provider.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_provider_prefixed_batch_route_serves_the_callers_managed_batch_and_hides_it_from_another_organization()
 {
    let peer = OpenAiResourcePeer::start().await;
    let (gateway, other) = resource_gateway("server_batch_alias_managed", &peer).await;
    let (port, key) = (gateway.port(), gateway.key().to_owned());

    let line = json!({"custom_id": "request-1", "method": "POST", "url": "/v1/chat/completions",
                      "body": {"model": RESOURCE_GROUP, "max_tokens": 16,
                               "messages": [{"role": "user", "content": "hi"}]}});
    let boundary = "aliasboundary";
    let multipart = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n\
         --{boundary}\r\nContent-Disposition: form-data; name=\"target_model_names\"\r\n\r\n{RESOURCE_GROUP}\r\n\
         --{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"input.jsonl\"\r\n\
         Content-Type: application/jsonl\r\n\r\n{line}\r\n--{boundary}--\r\n"
    );
    let file = send(
        port,
        &format!(
            "POST /v1/files HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\
             Authorization: Bearer {key}\r\nContent-Type: multipart/form-data; boundary={boundary}\r\n\
             Content-Length: {}\r\n\r\n{multipart}",
            multipart.len()
        ),
    )
    .await;
    assert_eq!(file.status, 200, "{}", file.body);
    let file_id = file.json()["id"].as_str().unwrap().to_owned();

    let batch = created_id(
        &gateway,
        &key,
        "/openai/v1/batches",
        &json!({"input_file_id": file_id, "endpoint": "/v1/chat/completions",
                "completion_window": "24h"}),
    )
    .await;
    let submitted = peer.sent("POST", |path| path == ["", "v1", "batches"]);
    assert_eq!(submitted.len(), 1, "{:?}", peer.requests());
    assert!(
        submitted[0].body["input_file_id"]
            .as_str()
            .is_some_and(|id| id.starts_with("file-peer")),
        "the provider gets its own file id, never the gateway's: {:?}",
        submitted[0].body
    );

    for prefix in ["/v1", "/openai/v1", "/azure/v1"] {
        let path = format!("{prefix}/batches/{batch}");
        let read = send(port, &call_request("GET", &path, Some(&key), "")).await;
        assert_eq!(read.status, 200, "GET {path}: {}", read.body);
        assert_eq!(read.json()["id"], batch.as_str(), "GET {path}");
        assert!(!read.body.contains("peer"), "GET {path}: {}", read.body);
        let foreign = send(port, &call_request("GET", &path, Some(&other), "")).await;
        assert_eq!(
            foreign.status, 404,
            "GET {path} elsewhere: {}",
            foreign.body
        );
        let cancel = format!("{path}/cancel");
        let foreign = send(port, &call_request("POST", &cancel, Some(&other), "")).await;
        assert_eq!(
            foreign.status, 404,
            "POST {cancel} elsewhere: {}",
            foreign.body
        );
    }
    let cancelled_upstream =
        |path: &[&str]| path.len() == 5 && path[2] == "batches" && path[4] == "cancel";
    assert!(
        peer.sent("POST", cancelled_upstream).is_empty(),
        "another organization's cancel reached the provider"
    );

    let cancel = send(
        port,
        &call_request(
            "POST",
            &format!("/openai/v1/batches/{batch}/cancel"),
            Some(&key),
            "",
        ),
    )
    .await;
    assert_eq!(cancel.status, 200, "{}", cancel.body);
    assert!(!cancel.body.contains("peer"), "{}", cancel.body);
    peer.wait_for("POST", cancelled_upstream, || gateway.server.output_text())
        .await;
}

/// The create routes of assistants, threads, containers and evals over the real server (design
/// §8.18.3 C, §8.18.7): under every prefix a well-formed create is made on the deployment of the
/// placing group, answers the gateway id only, reads back for its owner, lists for its owner
/// alone and is one 404 for another organization. The provider gets the deployment's model and
/// never the placing `model` of a resource that has none of its own.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn resource_creates_on_every_prefix_belong_to_the_caller_and_never_show_a_provider_id() {
    let peer = OpenAiResourcePeer::start().await;
    let (gateway, other) = resource_gateway("server_resource_creates", &peer).await;
    let (port, key) = (gateway.port(), gateway.key().to_owned());
    let creates = [
        (
            "/assistants",
            json!({"model": RESOURCE_GROUP, "name": "helper"}),
            true,
        ),
        ("/threads", json!({"model": RESOURCE_GROUP}), false),
        (
            "/containers",
            json!({"model": RESOURCE_GROUP, "name": "sandbox"}),
            true,
        ),
        ("/evals", eval_body(), true),
    ];
    for prefix in PREFIXES {
        for (tail, body, listed) in &creates {
            let path = format!("{prefix}{tail}");
            let id = created_id(&gateway, &key, &path, body).await;
            let one = format!("{path}/{id}");
            let read = send(port, &call_request("GET", &one, Some(&key), "")).await;
            assert_eq!(read.status, 200, "GET {one}: {}", read.body);
            assert_eq!(read.json()["id"], id.as_str(), "GET {one}");
            assert!(!read.body.contains("peer"), "GET {one}: {}", read.body);
            let foreign = send(port, &call_request("GET", &one, Some(&other), "")).await;
            assert_eq!(foreign.status, 404, "GET {one} elsewhere: {}", foreign.body);
            if *listed {
                let page = send(port, &call_request("GET", &path, Some(&key), "")).await;
                assert_eq!(page.status, 200, "GET {path}: {}", page.body);
                assert!(
                    page.body.contains(&id),
                    "GET {path} lists {id}: {}",
                    page.body
                );
                let elsewhere = send(port, &call_request("GET", &path, Some(&other), "")).await;
                assert_eq!(
                    elsewhere.status, 200,
                    "GET {path} elsewhere: {}",
                    elsewhere.body
                );
                assert!(
                    !elsewhere.body.contains(&id),
                    "GET {path} elsewhere: {}",
                    elsewhere.body
                );
            }
        }
    }

    let assistants = peer.sent("POST", |path| path == ["", "v1", "assistants"]);
    assert_eq!(assistants.len(), 3, "{:?}", peer.requests());
    assert!(
        assistants
            .iter()
            .all(|sent| sent.body["model"] == RESOURCE_MODEL),
        "the provider gets the deployment's model, not the group name: {assistants:?}"
    );
    for family in ["threads", "containers", "evals"] {
        let made = peer.sent("POST", |path| path == ["", "v1", family]);
        assert_eq!(made.len(), 3, "{family}: {:?}", peer.requests());
        assert!(
            made.iter().all(|sent| sent.body.get("model").is_none()),
            "{family}: the placing model is not part of the resource: {made:?}"
        );
    }
}

/// Eval runs, eval cancel and assistants runs over the real server (design §8.18.3 D): a run of
/// the caller's eval or thread is started on the deployment that holds them, with the provider's
/// own ids in the request and only gateway ids in the answer; `POST /v1/evals/{id}/runs/{run}`
/// and `POST /v1/evals/{id}/cancel` reach the provider for the owner and are one 404 for another
/// organization, whose requests never reach it.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn eval_and_thread_runs_start_with_provider_ids_and_cancel_only_for_their_owner() {
    let peer = OpenAiResourcePeer::start().await;
    let (gateway, other) = resource_gateway("server_resource_runs", &peer).await;
    let (port, key) = (gateway.port(), gateway.key().to_owned());
    let output = || gateway.server.output_text();

    let eval = created_id(&gateway, &key, "/v1/evals", &eval_body()).await;
    let run_body = json!({
        "name": "nightly",
        "data_source": {"type": "jsonl", "source": {"type": "file_content",
                                                     "content": [{"item": {"a": "x", "b": "x"}}]}}
    });
    for prefix in PREFIXES {
        let path = format!("{prefix}/evals/{eval}/runs");
        let foreign = send(
            port,
            &call_request("POST", &path, Some(&other), &run_body.to_string()),
        )
        .await;
        assert_eq!(
            foreign.status, 404,
            "POST {path} elsewhere: {}",
            foreign.body
        );
    }
    let run = created_id(&gateway, &key, &format!("/v1/evals/{eval}/runs"), &run_body).await;
    let started = peer.sent("POST", |path| {
        path.len() == 5 && path[2] == "evals" && path[4] == "runs"
    });
    assert_eq!(started.len(), 1, "{:?}", peer.requests());
    assert!(
        started[0].path.starts_with("/v1/evals/eval_peer"),
        "the run is started under the provider's eval id: {}",
        started[0].path
    );
    assert_eq!(started[0].body["data_source"], run_body["data_source"]);

    let run_cancelled = |path: &[&str]| path.len() == 6 && path[2] == "evals" && path[4] == "runs";
    for prefix in PREFIXES {
        let path = format!("{prefix}/evals/{eval}/runs/{run}");
        let foreign = send(port, &call_request("POST", &path, Some(&other), "")).await;
        assert_eq!(
            foreign.status, 404,
            "POST {path} elsewhere: {}",
            foreign.body
        );
    }
    assert!(
        peer.sent("POST", run_cancelled).is_empty(),
        "a foreign run cancel reached the provider"
    );
    let cancelled = send(
        port,
        &call_request(
            "POST",
            &format!("/openai/v1/evals/{eval}/runs/{run}"),
            Some(&key),
            "",
        ),
    )
    .await;
    assert_eq!(cancelled.status, 200, "{}", cancelled.body);
    assert_eq!(cancelled.json()["id"], run.as_str());
    assert!(!cancelled.body.contains("peer"), "{}", cancelled.body);
    peer.wait_for("POST", run_cancelled, output).await;

    let eval_cancelled =
        |path: &[&str]| path.len() == 5 && path[2] == "evals" && path[4] == "cancel";
    for prefix in PREFIXES {
        let path = format!("{prefix}/evals/{eval}/cancel");
        let foreign = send(port, &call_request("POST", &path, Some(&other), "")).await;
        assert_eq!(
            foreign.status, 404,
            "POST {path} elsewhere: {}",
            foreign.body
        );
    }
    assert!(
        peer.sent("POST", eval_cancelled).is_empty(),
        "a foreign eval cancel reached the provider"
    );
    let cancelled = send(
        port,
        &call_request("POST", &format!("/evals/{eval}/cancel"), Some(&key), ""),
    )
    .await;
    assert_eq!(cancelled.status, 200, "{}", cancelled.body);
    assert_eq!(cancelled.json()["id"], eval.as_str());
    assert!(!cancelled.body.contains("peer"), "{}", cancelled.body);
    peer.wait_for("POST", eval_cancelled, output).await;

    let assistant = created_id(
        &gateway,
        &key,
        "/v1/assistants",
        &json!({"model": RESOURCE_GROUP, "name": "runner"}),
    )
    .await;
    let thread = created_id(
        &gateway,
        &key,
        "/v1/threads",
        &json!({"model": RESOURCE_GROUP}),
    )
    .await;
    let body = json!({"assistant_id": assistant, "max_completion_tokens": 64});
    for prefix in ["/v1", ""] {
        let path = format!("{prefix}/threads/{thread}/runs");
        let foreign = send(
            port,
            &call_request("POST", &path, Some(&other), &body.to_string()),
        )
        .await;
        assert_eq!(
            foreign.status, 404,
            "POST {path} elsewhere: {}",
            foreign.body
        );
        created_id(&gateway, &key, &path, &body).await;
    }
    let runs = peer.sent("POST", |path| {
        path.len() == 5 && path[2] == "threads" && path[4] == "runs"
    });
    assert_eq!(runs.len(), 2, "{:?}", peer.requests());
    for sent in &runs {
        assert!(
            sent.path.starts_with("/v1/threads/thread_peer"),
            "{}",
            sent.path
        );
        assert!(
            sent.body["assistant_id"]
                .as_str()
                .is_some_and(|id| id.starts_with("asst_peer")),
            "the provider gets its own assistant id, never the gateway's: {:?}",
            sent.body
        );
        assert!(sent.body.get("model").is_none(), "{:?}", sent.body);
    }
}

// ---- Stored background interactions and video characters over the real server ----

/// One request a [`JobPeer`] was sent, with the credential header it carried (`x-goog-api-key`
/// or `authorization`) and the body as text (a multipart body included).
#[derive(Clone, Debug)]
struct JobPeerRequest {
    method: String,
    path: String,
    body: String,
    credential: Option<String>,
}

/// The documented answer of a [`JobPeer`] to `method path`, `None` for a route it does not serve.
type JobPeerAnswer = fn(&JobPeerState, &str, &str) -> Option<Value>;

struct JobPeerState {
    requests: Mutex<Vec<JobPeerRequest>>,
    /// Set once the peer was asked to cancel; its interaction then reads as cancelled.
    cancelled: AtomicBool,
    answer: JobPeerAnswer,
}

/// A local protocol peer of one provider's job routes (D2 narrow exception, as
/// [`OpenAiResourcePeer`]): its answers are documented object shapes, not recordings, and every
/// id it hands out contains `peer`, so a case can prove that no provider id reaches a client and
/// that another organization's request never reaches the provider. The real provider bytes stay
/// live debt (`e2e::p4_native_live`, `e2e::p4_jobs_live`).
struct JobPeer {
    base: String,
    state: Arc<JobPeerState>,
    task: tokio::task::JoinHandle<()>,
}

async fn job_peer_route(
    axum::extract::State(state): axum::extract::State<Arc<JobPeerState>>,
    method: http::Method,
    headers: http::HeaderMap,
    uri: http::Uri,
    body: bytes::Bytes,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let path = uri.path().to_owned();
    let credential = ["x-goog-api-key", "authorization"]
        .iter()
        .find_map(|name| headers.get(*name))
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    state
        .requests
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(JobPeerRequest {
            method: method.to_string(),
            path: path.clone(),
            body: String::from_utf8_lossy(&body).into_owned(),
            credential,
        });
    let (status, answer) = match (state.answer)(&state, method.as_str(), &path) {
        Some(answer) => (http::StatusCode::OK, answer),
        None => (
            http::StatusCode::NOT_FOUND,
            json!({"error": {"code": 404, "message": "No such route.", "status": "NOT_FOUND"}}),
        ),
    };
    (
        status,
        [(http::header::CONTENT_TYPE, "application/json")],
        answer.to_string(),
    )
        .into_response()
}

impl JobPeer {
    async fn start(answer: JobPeerAnswer) -> JobPeer {
        let state = Arc::new(JobPeerState {
            requests: Mutex::new(Vec::new()),
            cancelled: AtomicBool::new(false),
            answer,
        });
        let app = axum::Router::new()
            .fallback(job_peer_route)
            .with_state(Arc::clone(&state));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        JobPeer { base, state, task }
    }

    /// The requests of `method` to exactly `path`.
    fn sent(&self, method: &str, path: &str) -> Vec<JobPeerRequest> {
        self.state
            .requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|request| request.method == method && request.path == path)
            .cloned()
            .collect()
    }

    fn all(&self) -> Vec<JobPeerRequest> {
        self.state
            .requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Waits until the peer was sent `method path`.
    async fn wait_for(&self, method: &str, path: &str, gateway_output: impl Fn() -> String) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while self.sent(method, path).is_empty() {
            assert!(
                Instant::now() < deadline,
                "the peer was not sent {method} {path}; it got {:?}; the gateway wrote:\n{}",
                self.all(),
                gateway_output()
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
}

impl Drop for JobPeer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// A gateway over `seed` (which defines [`RESOURCE_GROUP`]), with the price override version
/// `prices` when given, and the key of a second organization that the restarted server knows.
async fn second_org_gateway(case: &str, seed: &str, prices: Option<Value>) -> (Gateway, String) {
    let mut gateway = match prices {
        Some(prices) => Gateway::open_seeded_priced(case, seed, prices).await,
        None => Gateway::open_seeded_configured(case, seed, None, |_, _| {}).await,
    };
    let other = test_key();
    TenantFixture::insert_org_team_key_with_secret(gateway.pool(), &other)
        .await
        .unwrap();
    gateway.restart(&format!("{case}_restart"), |_| {}).await;
    (gateway, other)
}

/// One billing operation as the ledger holds it.
struct LedgerOp {
    state: String,
    basis: Option<String>,
    upper_bound: Decimal,
    settled: Option<Decimal>,
}

async fn ledger_ops(pool: &sqlx::PgPool) -> Vec<LedgerOp> {
    sqlx::query!(
        "SELECT state, settlement_basis, upper_bound, settled_amount FROM billing_operations ORDER BY created_at"
    )
    .fetch_all(pool)
    .await
    .unwrap()
    .into_iter()
    .map(|row| LedgerOp {
        state: row.state,
        basis: row.settlement_basis,
        upper_bound: row.upper_bound,
        settled: row.settled_amount,
    })
    .collect()
}

/// Waits until the ledger holds exactly one operation and it is settled.
async fn one_settled_op(gateway: &Gateway) -> LedgerOp {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let mut ops = ledger_ops(gateway.pool()).await;
        assert!(ops.len() <= 1, "more than one operation was opened");
        if ops.first().is_some_and(|op| op.state == "settled") {
            return ops.remove(0);
        }
        assert!(
            Instant::now() < deadline,
            "the operation did not settle: {:?}\n{}",
            ops.iter().map(|op| op.state.as_str()).collect::<Vec<_>>(),
            gateway.server.output_text()
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// The interaction id the Gemini peer hands out.
const PEER_INTERACTION: &str = "int_peer_1";
/// A real catalog row of the gemini provider with token prices and an output cap.
const INTERACTION_MODEL: &str = "gemini-2.5-flash";

/// A Gemini interaction in `status`; a cancelled one reports the tokens it used, within what the
/// case's create reserves (its input at one byte per token, an output cap of 64). Shape of the
/// Interactions OpenAPI (https://ai.google.dev/static/api/interactions.openapi.json, Api-Revision
/// 2026-05-20), doc example, not recorded.
fn peer_interaction(status: &str) -> Value {
    let mut interaction = json!({
        "id": PEER_INTERACTION, "object": "interaction", "model": INTERACTION_MODEL,
        "status": status
    });
    if status == "cancelled" {
        interaction["usage"] = json!({
            "total_input_tokens": 5, "total_output_tokens": 4, "total_tokens": 9
        });
    }
    interaction
}

/// The Gemini Interactions routes the adapter calls for a background interaction: create,
/// get, cancel and delete under `/v1beta/interactions`.
fn gemini_interactions_answer(state: &JobPeerState, method: &str, path: &str) -> Option<Value> {
    let item = format!("/v1beta/interactions/{PEER_INTERACTION}");
    let cancel = format!("{item}/cancel");
    let cancelled = state.cancelled.load(Ordering::SeqCst);
    match method {
        "POST" if path == "/v1beta/interactions" => Some(peer_interaction("in_progress")),
        "GET" if path == item => Some(peer_interaction(if cancelled {
            "cancelled"
        } else {
            "in_progress"
        })),
        "POST" if path == cancel => {
            state.cancelled.store(true, Ordering::SeqCst);
            Some(peer_interaction("cancelled"))
        }
        "DELETE" if path == item => Some(json!({})),
        _ => None,
    }
}

/// A stored (background) Gemini interaction over the real server (design §8.18.3 A and D tables,
/// appendix A.2 g04 `GET`/`DELETE /interactions/{id}` and `POST /interactions/{id}/cancel`): the
/// owner reads it under the gateway id while the provider runs it, a delete while it runs is
/// refused and reaches no provider, the cancel reaches the provider through the poller and the
/// interaction settles once, on the tokens the provider reported; the owner then reads it as
/// cancelled and deletes it at the provider and here, after which it is a 404. Another
/// organization gets one 404 for every read, cancel and delete, none of which reaches the
/// provider, and no read, cancel or delete opens a billing operation of its own.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_stored_interaction_is_read_cancelled_and_deleted_by_its_owner_only_and_billed_once() {
    let peer = JobPeer::start(gemini_interactions_answer).await;
    let seed = format!(
        r#"
[[credentials]]
name = "gemini-main"
kind = "api_key"
payload = {{ api_key = "{UPSTREAM_KEY}" }}

[[model_groups]]
name = "{RESOURCE_GROUP}"

[[deployments]]
model_group = "{RESOURCE_GROUP}"
provider = "gemini"
endpoint = {{ kind = "url", base_url = "{}" }}
upstream_model = "{INTERACTION_MODEL}"
credential = "gemini-main"
"#,
        peer.base
    );
    let (gateway, other) = second_org_gateway("server_stored_interaction", &seed, None).await;
    let (port, key) = (gateway.port(), gateway.key().to_owned());
    let output = || gateway.server.output_text();
    let item_upstream = format!("/v1beta/interactions/{PEER_INTERACTION}");
    let cancel_upstream = format!("{item_upstream}/cancel");

    let body = json!({
        "model": RESOURCE_GROUP, "input": "Hello", "background": true, "store": true,
        "generation_config": {"max_output_tokens": 64}
    });
    let id = created_id(&gateway, &key, "/v1beta/interactions", &body).await;
    let submitted = peer.sent("POST", "/v1beta/interactions");
    assert_eq!(submitted.len(), 1, "{:?}", peer.all());
    let sent: Value = serde_json::from_str(&submitted[0].body).unwrap();
    assert_eq!(
        sent["model"], INTERACTION_MODEL,
        "the provider gets the deployment's model, not the group name"
    );
    assert_eq!(sent["background"], json!(true));
    assert_eq!(submitted[0].credential.as_deref(), Some(UPSTREAM_KEY));
    let item = format!("/v1beta/interactions/{id}");
    let cancel = format!("{item}/cancel");

    let running = send(port, &call_request("GET", &item, Some(&key), "")).await;
    assert_eq!(running.status, 200, "{}\n{}", running.body, output());
    assert_eq!(running.json()["id"], id.as_str());
    assert_eq!(running.json()["status"], "in_progress");
    assert!(!running.body.contains("peer"), "{}", running.body);

    let early = send(port, &call_request("DELETE", &item, Some(&key), "")).await;
    assert_eq!(
        early.status, 409,
        "a running interaction is cancelled before it is deleted: {}",
        early.body
    );
    for (method, path) in [("POST", &cancel), ("DELETE", &item)] {
        let foreign = send(port, &call_request(method, path, Some(&other), "")).await;
        assert_eq!(
            foreign.status, 404,
            "{method} {path} elsewhere: {}",
            foreign.body
        );
    }
    assert!(
        peer.sent("POST", &cancel_upstream).is_empty()
            && peer.sent("DELETE", &item_upstream).is_empty(),
        "an early delete or another organization's request reached the provider: {:?}",
        peer.all()
    );

    let cancelled = send(port, &call_request("POST", &cancel, Some(&key), "")).await;
    assert_eq!(cancelled.status, 200, "{}\n{}", cancelled.body, output());
    assert_eq!(cancelled.json()["id"], id.as_str());
    assert!(!cancelled.body.contains("peer"), "{}", cancelled.body);
    peer.wait_for("POST", &cancel_upstream, output).await;
    let op = one_settled_op(&gateway).await;
    assert_eq!(
        op.basis.as_deref(),
        Some("authoritative"),
        "a cancelled interaction settles on the tokens the provider reported"
    );
    assert!(
        op.settled
            .is_some_and(|amount| amount > Decimal::ZERO && amount <= op.upper_bound),
        "the settled amount is the reported usage within the reservation"
    );

    let shown = send(port, &call_request("GET", &item, Some(&key), "")).await;
    assert_eq!(shown.status, 200, "{}", shown.body);
    assert_eq!(shown.json()["id"], id.as_str());
    assert_eq!(shown.json()["status"], "cancelled");
    assert!(!shown.body.contains("peer"), "{}", shown.body);

    let polled = peer.sent("GET", &item_upstream).len();
    for (method, path) in [("GET", &item), ("POST", &cancel), ("DELETE", &item)] {
        let foreign = send(port, &call_request(method, path, Some(&other), "")).await;
        assert_eq!(
            foreign.status, 404,
            "{method} {path} elsewhere: {}",
            foreign.body
        );
    }
    assert_eq!(
        peer.sent("GET", &item_upstream).len(),
        polled,
        "another organization's read reached the provider"
    );
    assert_eq!(peer.sent("POST", &cancel_upstream).len(), 1);
    assert!(peer.sent("DELETE", &item_upstream).is_empty());

    let deleted = send(port, &call_request("DELETE", &item, Some(&key), "")).await;
    assert_eq!(deleted.status, 200, "{}\n{}", deleted.body, output());
    assert_eq!(deleted.json()["id"], id.as_str());
    assert_eq!(deleted.json()["deleted"], json!(true));
    let removed = peer.sent("DELETE", &item_upstream);
    assert_eq!(removed.len(), 1, "the provider's copy is deleted too");
    assert_eq!(removed[0].credential.as_deref(), Some(UPSTREAM_KEY));
    let gone = send(port, &call_request("GET", &item, Some(&key), "")).await;
    assert_eq!(gone.status, 404, "{}", gone.body);

    let ops = ledger_ops(gateway.pool()).await;
    assert_eq!(
        ops.len(),
        1,
        "reads, cancel and delete open no billing operation of their own"
    );
    assert_eq!(
        ops[0].settled, op.settled,
        "nothing is billed after the settlement"
    );
}

/// The character id the OpenAI peer hands out.
const PEER_CHARACTER: &str = "char_peer_1";
/// A real catalog row of the openai provider for video; the case prices its input seconds.
const VIDEO_MODEL: &str = "sora-2";

fn peer_character() -> Value {
    json!({"id": PEER_CHARACTER, "object": "character", "created_at": PEER_CREATED_AT,
           "name": "hero"})
}

/// The OpenAI video character routes (https://platform.openai.com/docs/api-reference/videos,
/// doc example, not recorded): `POST /v1/videos/characters` and `GET
/// /v1/videos/characters/{id}`.
fn openai_characters_answer(_: &JobPeerState, method: &str, path: &str) -> Option<Value> {
    let item = format!("/v1/videos/characters/{PEER_CHARACTER}");
    match method {
        "POST" if path == "/v1/videos/characters" => Some(peer_character()),
        "GET" if path == item => Some(peer_character()),
        _ => None,
    }
}

/// An ISO base media file whose `mvhd` header declares `seconds` at a time scale of 1. Every
/// byte is below 0x80, so the multipart body travels as text.
fn ascii_mp4(seconds: u8) -> String {
    fn boxed(kind: &str, payload: &str) -> String {
        let size = u8::try_from(payload.len() + 8).unwrap();
        format!("\0\0\0{}{kind}{payload}", char::from(size))
    }
    let mut mvhd = vec!['\0'; 100];
    mvhd[15] = char::from(1u8);
    mvhd[19] = char::from(seconds);
    let mvhd: String = mvhd.into_iter().collect();
    let moov = boxed("moov", &boxed("mvhd", &mvhd));
    format!("{}{moov}", boxed("ftyp", "isom\0\0\0\0isom"))
}

fn character_request(path: &str, key: Option<&str>, clip: &str) -> String {
    let boundary = "characterboundary";
    let body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{RESOURCE_GROUP}\r\n\
         --{boundary}\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\nhero\r\n\
         --{boundary}\r\nContent-Disposition: form-data; name=\"video\"; filename=\"hero.mp4\"\r\n\
         Content-Type: video/mp4\r\n\r\n{clip}\r\n--{boundary}--\r\n"
    );
    let mut head = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\
         Content-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\n",
        body.len()
    );
    if let Some(key) = key {
        head.push_str(&format!("Authorization: Bearer {key}\r\n"));
    }
    format!("{head}\r\n{body}")
}

/// `POST [/v1]/videos/characters` and `GET [/v1]/videos/characters/{id}` over the real server
/// (design §8.18.3 D, appendix A.2 videos rows): they authenticate first; a character is made on
/// the deployment of the named group from a multipart clip, reserved and settled at the seconds
/// its header declares times the input price (3 s at 0.05 is 0.15), and answered under a gateway
/// id only; its owner reads it back under both prefixes from the provider that made it, and
/// another organization gets the 404 of an unknown id without the provider being asked; read as a
/// video, a character is a 404.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_video_character_is_made_from_a_clip_billed_by_its_seconds_and_read_back_by_its_owner_only()
 {
    let peer = JobPeer::start(openai_characters_answer).await;
    let seed = format!(
        r#"
[[credentials]]
name = "openai-main"
kind = "api_key"
payload = {{ api_key = "{UPSTREAM_KEY}" }}

[[model_groups]]
name = "{RESOURCE_GROUP}"

[[deployments]]
model_group = "{RESOURCE_GROUP}"
provider = "openai"
endpoint = {{ kind = "url", base_url = "{}/v1" }}
upstream_model = "{VIDEO_MODEL}"
credential = "openai-main"
"#,
        peer.base
    );
    let prices = json!({ "model_price_overrides": {
        VIDEO_MODEL: { "input_cost_per_video_per_second": 0.05 }
    }});
    let (gateway, other) = second_org_gateway("server_video_characters", &seed, Some(prices)).await;
    let (port, key) = (gateway.port(), gateway.key().to_owned());
    let output = || gateway.server.output_text();
    let clip = ascii_mp4(3);
    let item_upstream = format!("/v1/videos/characters/{PEER_CHARACTER}");

    for prefix in ["/v1/videos", "/videos"] {
        let path = format!("{prefix}/characters");
        let anonymous = send(port, &character_request(&path, None, &clip)).await;
        assert_eq!(anonymous.status, 401, "POST {path}");
        let unknown = ManagedId::generate("video", ulid::Ulid::new()).unwrap();
        let read = format!("{path}/{unknown}");
        let anonymous = send(port, &call_request("GET", &read, None, "")).await;
        assert_eq!(anonymous.status, 401, "GET {read}");
        let missing = send(port, &call_request("GET", &read, Some(&key), "")).await;
        assert_eq!(missing.status, 404, "GET {read}: {}", missing.body);
    }
    assert!(
        peer.all().is_empty(),
        "nothing reached the provider: {:?}",
        peer.all()
    );

    let made = send(
        port,
        &character_request("/v1/videos/characters", Some(&key), &clip),
    )
    .await;
    assert_eq!(made.status, 200, "{}\n{}", made.body, output());
    assert!(
        !made.body.contains("peer"),
        "a provider id reached the client: {}",
        made.body
    );
    let character = made.json();
    let id = character["id"].as_str().unwrap().to_owned();
    assert!(ManagedId::parse(&id).is_ok(), "{id}");
    assert_eq!(character["object"], "character");
    assert_eq!(character["name"], "hero");

    let uploaded = peer.sent("POST", "/v1/videos/characters");
    assert_eq!(uploaded.len(), 1, "{:?}", peer.all());
    assert!(
        uploaded[0].body.contains("name=\"name\"\r\n\r\nhero\r\n"),
        "the name reaches the provider: {}",
        uploaded[0].body
    );
    assert!(
        uploaded[0].body.contains("isom"),
        "the clip reaches the provider"
    );
    assert_eq!(
        uploaded[0].credential.as_deref(),
        Some(format!("Bearer {UPSTREAM_KEY}").as_str())
    );

    let op = one_settled_op(&gateway).await;
    let charge = Decimal::new(15, 2);
    assert_eq!(op.upper_bound, charge, "3 seconds at 0.05 are reserved");
    assert_eq!(op.settled, Some(charge), "and settled");

    let polled = peer.sent("GET", &item_upstream).len();
    for prefix in ["/v1/videos", "/videos"] {
        let read = format!("{prefix}/characters/{id}");
        let foreign = send(port, &call_request("GET", &read, Some(&other), "")).await;
        assert_eq!(
            foreign.status, 404,
            "GET {read} elsewhere: {}",
            foreign.body
        );
    }
    assert_eq!(
        peer.sent("GET", &item_upstream).len(),
        polled,
        "another organization's read reached the provider"
    );
    for prefix in ["/v1/videos", "/videos"] {
        let read = format!("{prefix}/characters/{id}");
        let shown = send(port, &call_request("GET", &read, Some(&key), "")).await;
        assert_eq!(
            shown.status,
            200,
            "GET {read}: {}\n{}",
            shown.body,
            output()
        );
        assert_eq!(shown.json()["id"], id.as_str(), "GET {read}");
        assert_eq!(shown.json()["name"], "hero", "GET {read}");
        assert!(!shown.body.contains("peer"), "GET {read}: {}", shown.body);
    }
    assert_eq!(
        peer.sent("GET", &item_upstream).len(),
        polled + 2,
        "the owner's reads are answered by the provider that made the character"
    );
    for prefix in ["/v1/videos", "/videos"] {
        let as_video = format!("{prefix}/{id}");
        let hidden = send(port, &call_request("GET", &as_video, Some(&key), "")).await;
        assert_eq!(
            hidden.status, 404,
            "a character is not a video: GET {as_video}: {}",
            hidden.body
        );
    }
    let ops = ledger_ops(gateway.pool()).await;
    assert_eq!(ops.len(), 1, "a read opens no billing operation");
    assert_eq!(ops[0].settled, Some(charge));
}
