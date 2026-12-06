//! P4 server wiring (plan Task 27): the `[responses]`, `[realtime]`, `[resources]`, `[jobs]`,
//! `[passthrough]` and `[uploads]` sections and their checks, the services and routes of the
//! families built by startup, the leader jobs and recovery hooks, the metric label sets and what
//! SIGTERM does to new background Responses and new WebSockets.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use litellm_domain::jobs::JobKind;
use litellm_infra_telemetry::metrics::{MetricsRegistry, closed_label};
use litellm_ports::async_jobs::{JobMetrics, PollOutcome};
use litellm_test_suite::workspace_root;
use serial_test::serial;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use super::config::check_config;
use super::p3_wiring::{Live, Setup, post_request, send};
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
        "INSERT INTO passthrough_endpoints (id, org_id, path, target, inject_credential_id) \
         VALUES ($1, $2, $3, $4, $5)",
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
    let unlicensed = |reply: &super::p3_wiring::Reply, what: &str| {
        assert_ne!(reply.status, 403, "{what}: {}", reply.body);
        assert!(
            !reply.body.contains("license"),
            "{what} answered a license refusal: {}",
            reply.body
        );
    };
    let managed = |prefix: &str| {
        litellm_domain::managed::ManagedId::generate(prefix, ulid::Ulid::new())
            .unwrap()
            .to_string()
    };
    for base in ["/v1/fine_tuning/jobs", "/fine_tuning/jobs"] {
        let listed = send(port, &call_request("GET", base, Some(&key), "")).await;
        unlicensed(&listed, &format!("GET {base}"));
        assert_eq!(listed.status, 200, "GET {base}: {}", listed.body);
        assert!(listed.json()["data"].is_array(), "GET {base}");

        let body = serde_json::json!({"model": "chat-main", "training_file": managed("file")});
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
