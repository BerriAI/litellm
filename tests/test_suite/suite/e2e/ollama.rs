//! The first end-to-end paths (plan Task 32; design §4.2, §8.3, §8.7.1; D3, D39): the real
//! `litellm-server` process in front of an Ollama, with the ledger read back from the database
//! the server wrote.
//!
//! The `*_live` cases run against a real Ollama (`LITELLM_TEST_OLLAMA_URL`,
//! `LITELLM_TEST_OLLAMA_MODEL`) and skip, recorded in `skipped.tsv`, without one (E-LIVE-1).
//! Each has an equivalent that runs everywhere against `FakeOllama`, a local server whose slow,
//! cut or complete streams the tests write (narrow D2 exception: they drive this repository's
//! hedging, settlement, drain and error endings through a real socket and a real process, and
//! claim nothing about the bytes a real Ollama sends). The real-stream behavior the pipeline
//! cases only show with typed stubs (E-T26-3: `finish_calls` cannot see shutdown on a
//! non-streaming call) is shown here on real streams.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::policy::{DeploymentParams, Endpoint, Hedge, RoutingPolicy};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_tokenizer::{Encoding, TiktokenTokenizer};
use litellm_ports::tokenizer::Tokenizer;
use litellm_test_suite::fake_ollama::{Behavior, FakeOllama, Step};
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_test_suite::live;
use litellm_test_suite::server::ServerProcess;
use litellm_test_suite::tenant::{FixtureIds, GroupPolicy, ModelFixture, TenantFixture};
use serde_json::{Value, json};
use serial_test::serial;
use sqlx::PgPool;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use ulid::Ulid;
use url::Url;

use crate::server::p3_wiring::{Reply, post_request, send, test_key};
use crate::server::{Fixture, STARTUP, is_step, set};

const CHAT: &str = "/v1/chat/completions";
const COUNT_TOKENS: &str = "/v1/messages/count_tokens";
const MODEL: &str = "llama3";
const CREATED_AT: &str = "2026-11-05T10:00:00Z";
const SETTLE_WITHIN: Duration = Duration::from_secs(30);

fn text(value: &str) -> toml::Value {
    toml::Value::String(value.to_owned())
}

// ---- Fake upstream scripts ----

pub(crate) fn frame(content: &str) -> Step {
    Step::Line(
        json!({ "model": MODEL, "created_at": CREATED_AT,
                "message": { "role": "assistant", "content": content }, "done": false })
        .to_string(),
    )
}

pub(crate) fn last(input: u64, output: u64) -> Step {
    Step::Line(
        json!({ "model": MODEL, "created_at": CREATED_AT,
                "message": { "role": "assistant", "content": "" }, "done": true,
                "done_reason": "stop", "prompt_eval_count": input, "eval_count": output })
        .to_string(),
    )
}

fn answer(content: &str, input: u64, output: u64) -> Behavior {
    Behavior::Json(json!({
        "model": MODEL, "created_at": CREATED_AT,
        "message": { "role": "assistant", "content": content }, "done": true,
        "done_reason": "stop", "prompt_eval_count": input, "eval_count": output
    }))
}

/// A stream that completes at once.
pub(crate) fn quick_stream() -> Behavior {
    Behavior::Stream(vec![
        frame("hel"),
        frame("lo wor"),
        frame("ld"),
        last(11, 3),
    ])
}

// ---- The gateway process ----

/// One model group served by ollama deployments.
pub(crate) struct Group {
    name: &'static str,
    routing: RoutingPolicy,
    upstreams: Vec<String>,
    model: String,
}

impl Group {
    pub(crate) fn new(name: &'static str, upstreams: &[&str]) -> Group {
        Group {
            name,
            routing: RoutingPolicy::default(),
            upstreams: upstreams.iter().map(|url| (*url).to_owned()).collect(),
            model: MODEL.to_owned(),
        }
    }
}

pub(crate) struct Gateway {
    _fx: Fixture,
    pub(crate) key: String,
    pub(crate) server: ServerProcess,
    pool: PgPool,
}

impl Gateway {
    /// A server over a fresh database holding an organization, a team and a key of the test and
    /// `groups`, gateway-wide and granted to the organization. `tune` edits the configuration.
    pub(crate) async fn open(
        case: &str,
        groups: &[Group],
        tune: impl FnOnce(&mut toml::Table),
    ) -> Gateway {
        let fx = Fixture::new(case);
        let pool = fx.db.pool().await.unwrap();
        let key = test_key();
        let ids = TenantFixture::insert_org_team_key_with_secret(&pool, &key)
            .await
            .unwrap();
        let mut cidrs = vec![text("127.0.0.0/8")];
        for group in groups {
            let id = ModelFixture::group(
                &pool,
                None,
                group.name,
                ModelGroupKind::Exact,
                &GroupPolicy {
                    routing: group.routing.clone(),
                    ..GroupPolicy::default()
                },
            )
            .await
            .unwrap();
            for upstream in &group.upstreams {
                let url = Url::parse(upstream).unwrap();
                if let Some(Ok(host)) = url.host_str().map(str::parse::<std::net::IpAddr>) {
                    cidrs.push(text(&format!("{host}/32")));
                }
                ModelFixture::deployment(
                    &pool,
                    id,
                    "ollama",
                    &Endpoint::Url { base_url: url },
                    &group.model,
                    &DeploymentParams::default(),
                )
                .await
                .unwrap();
            }
            grant(&pool, id, &ids).await;
        }
        let mut config = fx.config();
        set(
            &mut config,
            "http.egress.allow_private_cidrs",
            toml::Value::Array(cidrs),
        );
        tune(&mut config);
        let server = fx.spawn(case, &config, &[]);
        server
            .wait_for_log(|line| is_step(line, "ready"), STARTUP)
            .await
            .unwrap();
        let gateway = Gateway {
            _fx: fx,
            key,
            server,
            pool,
        };
        gateway.wait_until_served(groups).await;
        gateway
    }

    pub(crate) fn port(&self) -> u16 {
        self.server.port()
    }

    /// The database the gateway process writes.
    pub(crate) fn pool(&self) -> &PgPool {
        &self.pool
    }

    /// Waits until the gateway's `/v1/models` lists every group.
    async fn wait_until_served(&self, groups: &[Group]) {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let reply = send(
                self.port(),
                &format!(
                    "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nAuthorization: Bearer {}\r\n\r\n",
                    self.key
                ),
            )
            .await;
            if reply.status == 200 && groups.iter().all(|group| reply.body.contains(group.name)) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "the groups are not served: {}",
                reply.body
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    async fn chat(&self, group: &str, stream: bool, max_tokens: u64) -> Reply {
        send(self.port(), &self.chat_request(group, stream, max_tokens)).await
    }

    fn chat_request(&self, group: &str, stream: bool, max_tokens: u64) -> String {
        let body = json!({ "model": group, "stream": stream, "max_tokens": max_tokens,
                           "messages": [{ "role": "user", "content": "hi" }] })
        .to_string();
        post_request(CHAT, Some(&self.key), &[], &body)
    }

    /// A streaming request whose connection the test keeps and reads itself.
    async fn open_stream(&self, group: &str, max_tokens: u64) -> TcpStream {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port()))
            .await
            .unwrap();
        stream
            .write_all(self.chat_request(group, true, max_tokens).as_bytes())
            .await
            .unwrap();
        stream
    }

    pub(crate) async fn ops(&self) -> Vec<Op> {
        sqlx::query!(
            "SELECT state, settlement_basis, evidence FROM billing_operations ORDER BY created_at"
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|row| Op {
            state: row.state,
            basis: row.settlement_basis,
            evidence: row.evidence,
        })
        .collect()
    }

    pub(crate) async fn events(&self) -> Vec<Event> {
        sqlx::query!(
            "SELECT origin, settlement_basis, status, detail FROM spend_events ORDER BY event_at"
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|row| Event {
            origin: row.origin,
            basis: row.settlement_basis,
            status: row.status,
            detail: row.detail,
        })
        .collect()
    }

    async fn held(&self) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM budget_reservations WHERE state = 'held'"#
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    /// Waits until `expected` operations exist and none is open, no reservation is held: nothing
    /// waits for lease recovery (`lease_ttl` is ten minutes).
    pub(crate) async fn wait_settled(&self, expected: usize) -> Vec<Op> {
        let deadline = Instant::now() + SETTLE_WITHIN;
        loop {
            let ops = self.ops().await;
            let open = ops
                .iter()
                .filter(|op| {
                    ["reserved", "dispatched", "async_pending"].contains(&op.state.as_str())
                })
                .count();
            if ops.len() == expected && open == 0 && self.held().await == 0 {
                return ops;
            }
            assert!(
                Instant::now() < deadline,
                "{} operations ({open} open) after {SETTLE_WITHIN:?}, expected {expected}: {}",
                ops.len(),
                self.server.output_text()
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
}

pub(crate) struct Op {
    pub(crate) state: String,
    pub(crate) basis: Option<String>,
    pub(crate) evidence: Option<Value>,
}

pub(crate) struct Event {
    pub(crate) origin: String,
    pub(crate) basis: Option<String>,
    pub(crate) status: String,
    pub(crate) detail: Value,
}

async fn grant(pool: &PgPool, group: ModelGroupId, ids: &FixtureIds) {
    sqlx::query!(
        "INSERT INTO grants (id, model_group_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
        to_uuid(Ulid::new()),
        to_uuid(group.ulid()),
        to_uuid(ids.org),
        to_uuid(ids.user)
    )
    .execute(pool)
    .await
    .unwrap();
}

/// What a client reads from a streaming connection, up to now.
async fn read_until(
    stream: &mut TcpStream,
    seen: &mut String,
    wanted: &str,
    within: Duration,
) -> bool {
    let deadline = Instant::now() + within;
    let mut buf = vec![0u8; 8192];
    while !seen.contains(wanted) {
        let left = deadline.saturating_duration_since(Instant::now());
        match tokio::time::timeout(left, stream.read(&mut buf)).await {
            Ok(Ok(n)) if n > 0 => {
                seen.push_str(&String::from_utf8_lossy(buf.get(..n).unwrap_or_default()))
            }
            _ => return false,
        }
    }
    true
}

async fn read_to_end(stream: &mut TcpStream, seen: &mut String, within: Duration) {
    let mut rest = Vec::new();
    tokio::time::timeout(within, stream.read_to_end(&mut rest))
        .await
        .expect("the connection closed in time")
        .unwrap();
    seen.push_str(&String::from_utf8_lossy(&rest));
}

pub(crate) fn usage_of(event: &Event) -> (Option<u64>, Option<u64>) {
    (
        event
            .detail
            .pointer("/llm/usage/input_uncached")
            .and_then(Value::as_u64),
        event
            .detail
            .pointer("/llm/usage/output_text")
            .and_then(Value::as_u64),
    )
}

pub(crate) fn reason_of(op: &Op) -> Option<&str> {
    op.evidence.as_ref()?.get("reason")?.as_str()
}

// ---- Through the gateway, against a fake upstream ----

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn fake_chat_through_gateway_settles_authoritative() {
    let upstream = FakeOllama::start(answer("hello", 11, 3)).await.unwrap();
    let gateway = Gateway::open(
        "e2e_ollama_chat",
        &[Group::new("local", &[&upstream.base_url()])],
        |_| {},
    )
    .await;
    let reply = gateway.chat("local", false, 16).await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    let body = reply.json();
    assert_eq!(body["choices"][0]["message"]["content"], "hello");
    assert_eq!(body["usage"]["prompt_tokens"], 11);
    assert_eq!(body["usage"]["completion_tokens"], 3);
    gateway.wait_settled(1).await;
    let events = gateway.events().await;
    assert_eq!(events.len(), 1);
    assert_eq!(
        (events[0].basis.as_deref(), events[0].status.as_str()),
        (Some("authoritative"), "settled")
    );
    assert_eq!(events[0].origin, "user");
    assert_eq!(
        usage_of(&events[0]),
        (Some(11), Some(3)),
        "the usage is the upstream's own counts"
    );
    let sent = upstream.requests_to("/api/chat")[0].json();
    assert_eq!(
        sent["options"]["num_predict"],
        json!(16),
        "the output cap reaches the upstream"
    );
    assert_eq!(sent["stream"], json!(false));

    upstream.queue(quick_stream());
    let reply = gateway.chat("local", true, 16).await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert!(reply.body.contains("hel"), "{}", reply.body);
    assert!(reply.body.contains("[DONE]"));
    gateway.wait_settled(2).await;
    let events = gateway.events().await;
    assert_eq!(events.len(), 2);
    assert_eq!(events[1].basis.as_deref(), Some("authoritative"));
    assert_eq!(
        usage_of(&events[1]),
        (Some(11), Some(3)),
        "a stream settles on its final frame's counts"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn count_tokens_estimated_header() {
    let upstream = FakeOllama::start(answer("unused", 1, 1)).await.unwrap();
    let gateway = Gateway::open(
        "e2e_ollama_count",
        &[Group::new("local", &[&upstream.base_url()])],
        |_| {},
    )
    .await;
    let body = json!({ "model": "local", "messages": [{ "role": "user", "content": "hello there, how are you today" }] });
    let reply = send(
        gateway.port(),
        &post_request(COUNT_TOKENS, Some(&gateway.key), &[], &body.to_string()),
    )
    .await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(
        reply.header("x-litellm-token-count"),
        Some("estimated"),
        "ollama has no token counting of its own, so the gateway's count is marked as an estimate"
    );
    let parsed: litellm_protocol::messages::CountTokensRequest =
        serde_json::from_value(body).unwrap();
    let expected = TiktokenTokenizer::new(Encoding::Cl100kBase)
        .unwrap()
        .count(&serde_json::to_string(&parsed.messages).unwrap())
        .unwrap();
    assert_eq!(
        reply.json()["input_tokens"],
        json!(expected),
        "counted with the tokenizer the adapter names (cl100k_base)"
    );
    assert!(
        upstream.requests().is_empty(),
        "nothing is asked of the upstream"
    );
    assert!(gateway.ops().await.is_empty(), "a count is never billed");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn hedge_loser_cancelled_and_settled_partial() {
    let stalled = FakeOllama::start(Behavior::Stream(vec![frame(""), Step::Hang]))
        .await
        .unwrap();
    let fast = FakeOllama::start(Behavior::After(
        Duration::from_millis(300),
        Box::new(quick_stream()),
    ))
    .await
    .unwrap();
    let mut group = Group::new("hedged", &[&stalled.base_url(), &fast.base_url()]);
    group.routing.fastest_response = Some(Hedge {
        max_parallel: 2,
        hedge_delay_ms: 200,
    });
    let gateway = Gateway::open("e2e_ollama_hedge", &[group], |_| {}).await;

    let reply = gateway.chat("hedged", true, 16).await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert!(
        reply.body.contains("hel") && reply.body.contains("[DONE]"),
        "{}",
        reply.body
    );
    let ops = gateway.wait_settled(2).await;
    let bases: Vec<Option<&str>> = ops.iter().map(|op| op.basis.as_deref()).collect();
    assert!(bases.contains(&Some("authoritative")), "{bases:?}");
    let loser = ops
        .iter()
        .find(|op| op.basis.as_deref() == Some("partial_evidence"))
        .expect("the loser");
    assert_eq!(reason_of(loser), Some("hedge_lost"));
    assert_eq!(loser.state, "settled");
    let deadline = Instant::now() + Duration::from_secs(10);
    while stalled.streams_dropped() == 0 {
        assert!(
            Instant::now() < deadline,
            "the loser's upstream connection stayed open"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(
        stalled.streams_open(),
        0,
        "the loser's upstream was cancelled, not left running"
    );
    let events = gateway.events().await;
    assert_eq!(events.len(), 2);
    assert!(
        events
            .iter()
            .any(|e| e.basis.as_deref() == Some("authoritative")
                && usage_of(e) == (Some(11), Some(3)))
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn fault_proxy_cut_after_commit() {
    let upstream = FakeOllama::start(Behavior::Stream(vec![
        frame("one "),
        frame("two "),
        frame("three "),
        frame("four "),
        frame("five"),
        last(11, 5),
    ]))
    .await
    .unwrap();
    let proxy = FaultProxy::start(upstream.addr(), Fault::CutAfterFrames(3))
        .await
        .unwrap();
    let gateway = Gateway::open(
        "e2e_ollama_cut",
        &[Group::new("local", &[&format!("http://{}", proxy.addr())])],
        |_| {},
    )
    .await;

    let reply = gateway.chat("local", true, 32).await;
    assert_eq!(
        reply.status, 200,
        "the stream had begun, so its status was already sent"
    );
    assert!(reply.body.contains("one"), "{}", reply.body);
    assert!(
        reply.body.contains("\"error\""),
        "the stream ends with the protocol's error: {}",
        reply.body
    );
    assert!(
        !reply.body.contains("[DONE]"),
        "a stream that did not finish is not closed as one that did"
    );
    let ops = gateway.wait_settled(1).await;
    assert_eq!(ops[0].basis.as_deref(), Some("partial_evidence"));
    assert_eq!(reason_of(&ops[0]), Some("stream_interrupted"));
    let events = gateway.events().await;
    assert_eq!(events[0].basis.as_deref(), Some("partial_evidence"));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn client_disconnect_mid_stream_settles_partial_evidence() {
    let upstream = FakeOllama::start(Behavior::Stream(vec![
        frame("first "),
        Step::Pause(Duration::from_millis(100)),
        frame("second "),
        Step::Hang,
    ]))
    .await
    .unwrap();
    let gateway = Gateway::open(
        "e2e_ollama_disconnect",
        &[Group::new("local", &[&upstream.base_url()])],
        |_| {},
    )
    .await;
    let mut stream = gateway.open_stream("local", 64).await;
    let mut seen = String::new();
    assert!(
        read_until(&mut stream, &mut seen, "second", Duration::from_secs(20)).await,
        "{seen}"
    );
    drop(stream);
    let ops = gateway.wait_settled(1).await;
    assert_eq!(ops[0].basis.as_deref(), Some("partial_evidence"));
    assert_eq!(reason_of(&ops[0]), Some("client_cancelled"));
    let deadline = Instant::now() + Duration::from_secs(10);
    while upstream.streams_dropped() == 0 {
        assert!(
            Instant::now() < deadline,
            "the upstream stream stayed open after the client left"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sigterm_drains_inflight_stream() {
    let upstream = FakeOllama::start(Behavior::Stream(vec![
        frame("a "),
        Step::Pause(Duration::from_millis(800)),
        frame("b "),
        Step::Pause(Duration::from_millis(800)),
        frame("c"),
        last(11, 3),
    ]))
    .await
    .unwrap();
    let mut gateway = Gateway::open(
        "e2e_ollama_drain",
        &[Group::new("local", &[&upstream.base_url()])],
        |config| {
            set(config, "server.shutdown_grace", text("20s"));
        },
    )
    .await;
    let mut stream = gateway.open_stream("local", 64).await;
    let mut seen = String::new();
    assert!(
        read_until(&mut stream, &mut seen, "a ", Duration::from_secs(20)).await,
        "{seen}"
    );
    gateway.server.sigterm().unwrap();
    read_to_end(&mut stream, &mut seen, Duration::from_secs(30)).await;
    assert!(
        seen.contains("c"),
        "the stream ran to its end during the grace period: {seen}"
    );
    assert!(
        seen.contains("[DONE]"),
        "and finished as a stream that completed: {seen}"
    );
    let status = gateway
        .server
        .wait_exit(Duration::from_secs(40))
        .await
        .unwrap();
    assert_eq!(status.code(), Some(0), "{}", gateway.server.output_text());
    assert!(
        gateway.server.log_lines().iter().any(|line| line["message"]
            .as_str()
            .is_some_and(|m| m.starts_with("calls_drained"))),
        "{}",
        gateway.server.output_text()
    );
    let ops = gateway.ops().await;
    assert_eq!(ops.len(), 1);
    assert_eq!(
        (ops[0].state.as_str(), ops[0].basis.as_deref()),
        ("settled", Some("authoritative"))
    );
    let events = gateway.events().await;
    assert_eq!(usage_of(&events[0]), (Some(11), Some(3)));
    assert_eq!(gateway.held().await, 0);
}

/// The `llm_exceptions` alert rows the gateway wrote to its outbox.
async fn llm_exception_alerts(pool: &PgPool) -> Vec<Value> {
    sqlx::query_scalar!(
        "SELECT metadata FROM event_outbox
          WHERE kind = 'alert' AND metadata->>'alert_type' = 'llm_exceptions'
          ORDER BY created_seq"
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

/// Design A.3.8 `llm_exceptions` and §8.22.2: a call whose upstream fails with a server error
/// writes one `llm_exceptions` alert per deployment, class and window, naming the request and
/// never its content, and the gateway's own alert router delivers it to a routed webhook
/// channel. An upstream client error (400) raises nothing.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn an_upstream_server_error_raises_one_llm_exceptions_alert_that_reaches_its_routed_webhook()
{
    let upstream = FakeOllama::start(Behavior::Status(
        500,
        json!({ "error": "model runner crashed" }).to_string(),
        Vec::new(),
    ))
    .await
    .unwrap();
    let hook = FakeOllama::start(Behavior::Json(json!({}))).await.unwrap();
    let gateway = Gateway::open(
        "e2e_ollama_llm_exceptions",
        &[Group::new("local", &[&upstream.base_url()])],
        |_| {},
    )
    .await;
    let channel = Ulid::new();
    sqlx::query!(
        "INSERT INTO alert_channels (id, kind, config) VALUES ($1, 'webhook', $2)",
        to_uuid(channel),
        json!({ "endpoint": format!("{}/alerts", hook.base_url()) })
    )
    .execute(&gateway.pool)
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO alert_routes (id, alert_type, scope_type, min_level, channel_id)
         VALUES ($1, 'llm_exceptions', 'global', 'low', $2)",
        to_uuid(Ulid::new()),
        to_uuid(channel)
    )
    .execute(&gateway.pool)
    .await
    .unwrap();

    let first = gateway.chat("local", false, 16).await;
    assert!(first.status >= 500, "{}: {}", first.status, first.body);
    let request_id = first.header("x-request-id").unwrap().to_owned();
    let second = gateway.chat("local", false, 16).await;
    assert!(second.status >= 500, "{}", second.body);
    let deadline = Instant::now() + SETTLE_WITHIN;
    let alerts = loop {
        let alerts = llm_exception_alerts(&gateway.pool).await;
        if !alerts.is_empty() || Instant::now() >= deadline {
            break alerts;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    };
    assert_eq!(
        alerts.len(),
        1,
        "two failures of one deployment and class inside one window raise one alert: {alerts:?}"
    );
    let alert = &alerts[0];
    assert_eq!(alert["error_class"], "server");
    assert_eq!(alert["provider"], "ollama");
    assert_eq!(alert["request_id"], json!(request_id));
    assert!(
        !alert.to_string().contains("model runner crashed"),
        "the alert names the request, never its content: {alert}"
    );

    let deadline = Instant::now() + Duration::from_secs(60);
    let delivered = loop {
        let delivered = hook.requests_to("/alerts");
        if !delivered.is_empty() || Instant::now() >= deadline {
            break delivered;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    };
    assert_eq!(delivered.len(), 1, "{}", gateway.server.output_text());
    let body = delivered[0].json();
    assert_eq!(body["event"], "llm_exceptions");
    assert!(body.to_string().contains(&request_id), "{body}");

    upstream.queue(Behavior::Status(
        400,
        json!({ "error": "bad option" }).to_string(),
        Vec::new(),
    ));
    let refused = gateway.chat("local", false, 16).await;
    assert!(
        (400..500).contains(&refused.status),
        "{}",
        refused.body
    );
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        llm_exception_alerts(&gateway.pool).await.len(),
        1,
        "an upstream client error raises no llm_exceptions alert"
    );
}

// ---- Through the gateway, against a real Ollama ----

fn live_vars(test: &str) -> Option<BTreeMap<String, String>> {
    live::require(
        test,
        &["LITELLM_TEST_OLLAMA_URL", "LITELLM_TEST_OLLAMA_MODEL"],
    )
    .unwrap()
}

fn live_group(vars: &BTreeMap<String, String>, name: &'static str, upstreams: &[&str]) -> Group {
    let mut group = Group::new(name, upstreams);
    group.model = vars["LITELLM_TEST_OLLAMA_MODEL"].clone();
    group
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn chat_through_gateway_settles_authoritative() {
    let Some(vars) = live_vars("e2e::ollama::chat_through_gateway_settles_authoritative") else {
        return;
    };
    let url = vars["LITELLM_TEST_OLLAMA_URL"]
        .trim_end_matches('/')
        .to_owned();
    let gateway = Gateway::open(
        "e2e_ollama_live_chat",
        &[live_group(&vars, "live", &[&url])],
        |_| {},
    )
    .await;
    let reply = gateway.chat("live", false, 16).await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    let body = reply.json();
    gateway.wait_settled(1).await;
    let events = gateway.events().await;
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].basis.as_deref(), Some("authoritative"));
    assert_eq!(
        usage_of(&events[0]),
        (
            body["usage"]["prompt_tokens"].as_u64(),
            body["usage"]["completion_tokens"].as_u64()
        ),
        "the settled usage is what Ollama reported to the client"
    );
    assert!(usage_of(&events[0]).0.is_some_and(|input| input > 0));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn stream_disconnect_partial_evidence_live() {
    let Some(vars) = live_vars("e2e::ollama::stream_disconnect_partial_evidence_live") else {
        return;
    };
    let url = vars["LITELLM_TEST_OLLAMA_URL"]
        .trim_end_matches('/')
        .to_owned();
    let gateway = Gateway::open(
        "e2e_ollama_live_disconnect",
        &[live_group(&vars, "live", &[&url])],
        |_| {},
    )
    .await;
    let mut stream = gateway.open_stream("live", 512).await;
    let mut seen = String::new();
    assert!(
        read_until(
            &mut stream,
            &mut seen,
            "\"content\":\"",
            Duration::from_secs(120)
        )
        .await,
        "{seen}"
    );
    drop(stream);
    let ops = gateway.wait_settled(1).await;
    assert_eq!(ops[0].basis.as_deref(), Some("partial_evidence"));
    assert_eq!(reason_of(&ops[0]), Some("client_cancelled"));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn hedge_loser_cancelled_and_settled_partial_live() {
    let Some(vars) = live_vars("e2e::ollama::hedge_loser_cancelled_and_settled_partial_live")
    else {
        return;
    };
    let url = vars["LITELLM_TEST_OLLAMA_URL"]
        .trim_end_matches('/')
        .to_owned();
    let mut group = live_group(&vars, "hedged", &[&url, &url]);
    group.routing.fastest_response = Some(Hedge {
        max_parallel: 2,
        hedge_delay_ms: 0,
    });
    let gateway = Gateway::open("e2e_ollama_live_hedge", &[group], |_| {}).await;
    let reply = gateway.chat("hedged", true, 64).await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    let ops = gateway.wait_settled(2).await;
    let bases: Vec<Option<&str>> = ops.iter().map(|op| op.basis.as_deref()).collect();
    assert_eq!(
        bases
            .iter()
            .filter(|basis| **basis == Some("authoritative"))
            .count(),
        1,
        "{bases:?}"
    );
    let loser = ops
        .iter()
        .find(|op| op.basis.as_deref() != Some("authoritative"))
        .unwrap();
    assert_eq!(
        loser.basis.as_deref(),
        Some("partial_evidence"),
        "{bases:?}"
    );
    assert_eq!(reason_of(loser), Some("hedge_lost"));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sigterm_drains_inflight_stream_live() {
    let Some(vars) = live_vars("e2e::ollama::sigterm_drains_inflight_stream_live") else {
        return;
    };
    let url = vars["LITELLM_TEST_OLLAMA_URL"]
        .trim_end_matches('/')
        .to_owned();
    let mut gateway = Gateway::open(
        "e2e_ollama_live_drain",
        &[live_group(&vars, "live", &[&url])],
        |config| {
            set(config, "server.shutdown_grace", text("120s"));
        },
    )
    .await;
    let mut stream = gateway.open_stream("live", 64).await;
    let mut seen = String::new();
    assert!(
        read_until(
            &mut stream,
            &mut seen,
            "\"content\":\"",
            Duration::from_secs(120)
        )
        .await,
        "{seen}"
    );
    gateway.server.sigterm().unwrap();
    read_to_end(&mut stream, &mut seen, Duration::from_secs(150)).await;
    assert!(
        seen.contains("[DONE]"),
        "the stream finished within the grace period: {seen}"
    );
    assert!(
        gateway
            .server
            .wait_exit(Duration::from_secs(150))
            .await
            .unwrap()
            .success()
    );
    let ops = gateway.ops().await;
    assert_eq!(
        (ops[0].state.as_str(), ops[0].basis.as_deref()),
        ("settled", Some("authoritative"))
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn fault_proxy_cut_after_commit_live() {
    let Some(vars) = live_vars("e2e::ollama::fault_proxy_cut_after_commit_live") else {
        return;
    };
    let url = Url::parse(vars["LITELLM_TEST_OLLAMA_URL"].trim_end_matches('/')).unwrap();
    let target = tokio::net::lookup_host((url.host_str().unwrap(), url.port().unwrap_or(11434)))
        .await
        .unwrap()
        .next()
        .unwrap();
    let proxy = FaultProxy::start(target, Fault::CutAfterFrames(3))
        .await
        .unwrap();
    let proxied = format!("http://{}", proxy.addr());
    let gateway = Gateway::open(
        "e2e_ollama_live_cut",
        &[live_group(&vars, "live", &[&proxied])],
        |_| {},
    )
    .await;
    let reply = gateway.chat("live", true, 512).await;
    assert_eq!(reply.status, 200);
    assert!(reply.body.contains("\"error\""), "{}", reply.body);
    let ops = gateway.wait_settled(1).await;
    assert_eq!(ops[0].basis.as_deref(), Some("partial_evidence"));
    assert_eq!(reason_of(&ops[0]), Some("stream_interrupted"));
}

// ---- The inference routes of appendix A.2 end to end over a real provider ----
//
// The A.2 Chat and Anthropic rows ("经真实 provider 的端到端随 Part B 验收") are accepted by these
// cases: every route and alias path reaches a real Ollama through the gateway process and the
// ledger settles on the counts Ollama reported to the client (live debts, group G15).

fn live_embed_vars(test: &str) -> Option<BTreeMap<String, String>> {
    live::require(
        test,
        &[
            "LITELLM_TEST_OLLAMA_URL",
            "LITELLM_TEST_OLLAMA_MODEL",
            "LITELLM_TEST_OLLAMA_EMBED_MODEL",
        ],
    )
    .unwrap()
}

impl Gateway {
    async fn post(&self, path: &str, body: &Value) -> Reply {
        send(
            self.port(),
            &post_request(path, Some(&self.key), &[], &body.to_string()),
        )
        .await
    }

    /// Waits until `expected` calls settled and answers every settled event's (input, output).
    async fn settled_usages(&self, expected: usize) -> Vec<(Option<u64>, Option<u64>)> {
        self.wait_settled(expected).await;
        let events = self.events().await;
        assert_eq!(events.len(), expected);
        for event in &events {
            assert_eq!(
                (event.basis.as_deref(), event.status.as_str()),
                (Some("authoritative"), "settled"),
                "{:?}",
                event.detail
            );
            assert_eq!(event.origin, "user");
        }
        let mut usages: Vec<_> = events.iter().map(usage_of).collect();
        usages.sort();
        usages
    }
}

async fn live_gateway(case: &str, vars: &BTreeMap<String, String>) -> Gateway {
    let url = vars["LITELLM_TEST_OLLAMA_URL"]
        .trim_end_matches('/')
        .to_owned();
    Gateway::open(case, &[live_group(vars, "live", &[&url])], |_| {}).await
}

fn sorted(mut usages: Vec<(Option<u64>, Option<u64>)>) -> Vec<(Option<u64>, Option<u64>)> {
    usages.sort();
    usages
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn completions_on_every_path_settle_the_real_providers_counts_live() {
    let Some(vars) = live_vars(&litellm_test_suite::test_id!()) else {
        return;
    };
    let gateway = live_gateway("e2e_ollama_live_completions", &vars).await;
    let mut reported = Vec::new();
    for path in [
        "/v1/completions",
        "/engines/live/completions",
        "/openai/deployments/live/completions",
    ] {
        let reply = gateway
            .post(
                path,
                &json!({ "model": "live", "prompt": "Say hi", "max_tokens": 8 }),
            )
            .await;
        assert_eq!(reply.status, 200, "{path}: {}", reply.body);
        let body = reply.json();
        assert!(body["choices"][0]["text"].is_string(), "{path}: {body}");
        reported.push((
            body["usage"]["prompt_tokens"].as_u64(),
            body["usage"]["completion_tokens"].as_u64(),
        ));
    }
    assert!(reported.iter().all(|(input, _)| input.is_some_and(|n| n > 0)));
    assert_eq!(
        gateway.settled_usages(3).await,
        sorted(reported),
        "each call settles on the counts Ollama reported to the client"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn chat_on_the_alias_paths_settles_the_real_providers_counts_live() {
    let Some(vars) = live_vars(&litellm_test_suite::test_id!()) else {
        return;
    };
    let gateway = live_gateway("e2e_ollama_live_chat_alias", &vars).await;
    let mut reported = Vec::new();
    for path in [
        "/engines/live/chat/completions",
        "/openai/deployments/live/chat/completions",
    ] {
        let reply = gateway
            .post(
                path,
                &json!({ "max_tokens": 8, "messages": [{ "role": "user", "content": "hi" }] }),
            )
            .await;
        assert_eq!(reply.status, 200, "{path}: {}", reply.body);
        let body = reply.json();
        assert!(
            body["choices"][0]["message"]["content"].is_string(),
            "{path}: {body}"
        );
        reported.push((
            body["usage"]["prompt_tokens"].as_u64(),
            body["usage"]["completion_tokens"].as_u64(),
        ));
    }
    assert_eq!(gateway.settled_usages(2).await, sorted(reported));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn embeddings_on_every_path_settle_the_real_providers_counts_live() {
    let Some(vars) = live_embed_vars(&litellm_test_suite::test_id!()) else {
        return;
    };
    let url = vars["LITELLM_TEST_OLLAMA_URL"]
        .trim_end_matches('/')
        .to_owned();
    let mut group = Group::new("embed", &[&url]);
    group.model = vars["LITELLM_TEST_OLLAMA_EMBED_MODEL"].clone();
    let gateway = Gateway::open("e2e_ollama_live_embeddings", &[group], |_| {}).await;
    let mut reported = Vec::new();
    for path in [
        "/v1/embeddings",
        "/engines/embed/embeddings",
        "/openai/deployments/embed/embeddings",
    ] {
        let reply = gateway
            .post(path, &json!({ "model": "embed", "input": ["hello there"] }))
            .await;
        assert_eq!(reply.status, 200, "{path}: {}", reply.body);
        let body = reply.json();
        assert_eq!(body["object"], "list", "{path}");
        assert!(
            body["data"][0]["embedding"]
                .as_array()
                .is_some_and(|vector| !vector.is_empty()),
            "{path}: one non-empty vector"
        );
        reported.push(body["usage"]["prompt_tokens"].as_u64());
    }
    assert!(reported.iter().all(|input| input.is_some_and(|n| n > 0)));
    let settled: Vec<Option<u64>> = gateway
        .settled_usages(3)
        .await
        .into_iter()
        .map(|(input, _)| input)
        .collect();
    reported.sort();
    assert_eq!(
        settled, reported,
        "each embedding settles on the input count Ollama reported"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn messages_route_answers_in_the_anthropic_shape_and_settles_the_real_providers_counts_live()
{
    let Some(vars) = live_vars(&litellm_test_suite::test_id!()) else {
        return;
    };
    let gateway = live_gateway("e2e_ollama_live_messages", &vars).await;
    let reply = gateway
        .post(
            "/v1/messages",
            &json!({ "model": "live", "max_tokens": 8,
                     "messages": [{ "role": "user", "content": "hi" }] }),
        )
        .await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    let message = reply.json();
    assert_eq!(message["type"], "message");
    assert_eq!(message["role"], "assistant");
    assert!(message["content"].is_array(), "{message}");
    let reported = (
        message["usage"]["input_tokens"].as_u64(),
        message["usage"]["output_tokens"].as_u64(),
    );
    assert!(reported.0.is_some_and(|n| n > 0));
    assert_eq!(
        gateway.settled_usages(1).await,
        vec![reported],
        "the bridged call settles on the counts Ollama reported"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn count_tokens_over_a_real_deployment_is_estimated_and_never_billed_live() {
    let Some(vars) = live_vars(&litellm_test_suite::test_id!()) else {
        return;
    };
    let gateway = live_gateway("e2e_ollama_live_count_tokens", &vars).await;
    let reply = gateway
        .post(
            COUNT_TOKENS,
            &json!({ "model": "live",
                     "messages": [{ "role": "user", "content": "hello there, how are you today" }] }),
        )
        .await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(reply.header("x-litellm-token-count"), Some("estimated"));
    assert!(
        reply.json()["input_tokens"]
            .as_u64()
            .is_some_and(|n| n > 0)
    );
    assert!(gateway.ops().await.is_empty(), "a count is never billed");
}
