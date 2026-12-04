//! adr_008 follow-up tests 2 and 3 across real processes (plan P7 Task 42, D4): two or three
//! `litellm-server` children share one database and one Redis key space, an authenticated client
//! holds a session and its standalone stream on one of them, and the process is killed (SIGKILL)
//! or drained (SIGTERM). The in-process halves (S1 to S8 on one process, concurrent restore) are
//! in `infra_mcp::sessions` and `http_mcp::sessions`.
//!
//! One case registers a real upstream (`HoldingMcpUpstream`, tool `slow`) with a price, so that a
//! priced tool call is in flight when its owner dies and its settlement can be read from the
//! ledger (`billing_operations`).

use std::collections::BTreeSet;
use std::os::unix::process::ExitStatusExt;
use std::time::{Duration, Instant};

use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::live::require;
use litellm_test_suite::mcp_client::{
    McpSession, McpStream, McpTestClient, Opened, PROTOCOL_VERSION_HEADER, SESSION_HEADER,
    SseEvent, Transport, rpc_body,
};
use litellm_test_suite::mcp_fixture::HoldingMcpUpstream;
use litellm_test_suite::redis::{TestRedis, unlink_case_keys};
use litellm_test_suite::server::ServerGroup;
use litellm_test_suite::tenant::TenantFixture;
use serde_json::json;
use serial_test::serial;
use sqlx::PgPool;
use ulid::Ulid;

use crate::server::p3_wiring::test_key;
use crate::server::{Fixture, STARTUP, set};

pub(crate) const VERSION: &str = "2025-11-25";
/// The owner lease of a stream is 60 s (`LEASE_TTL` of the gateway assembly); a killed owner
/// never releases it, so a resume elsewhere waits at most this long plus one poll.
const LEASE_WAIT: Duration = Duration::from_secs(90);
/// How long the ledger recovery may take to settle the operation of a killed owner.
const SETTLEMENT_WAIT: Duration = Duration::from_secs(240);
const CASE_PREFIX: &str = "mcp_fault";
/// The id of the priming event rmcp writes before a standalone stream.
const PRIMING_EVENT_ID: &str = "0";
/// The unit price of the tool `slow` of the registered upstream.
const TOOL_PRICE: &str = "0.25";

/// The gateways of one case: members first, so they are killed before the database is dropped.
struct Gateways {
    group: ServerGroup,
    key: String,
    key_id: Ulid,
    second_key: String,
    redis: TestRedis,
    pool: PgPool,
    _fx: Fixture,
}

/// Registers `upstream` as a platform server named `held_tools` visible to every key, with a
/// catalog row and a unit price for its tool `slow`.
async fn register_upstream(pool: &PgPool, upstream: &HoldingMcpUpstream) {
    let (server, tool) = (Ulid::new(), Ulid::new());
    sqlx::query!(
        "INSERT INTO mcp_servers (id, name, transport, url, auth, visibility)
         VALUES ($1, $2, 'http', $3, '{\"kind\":\"none\"}'::jsonb, 'all_keys')",
        to_uuid(server),
        "held_tools",
        upstream.url()
    )
    .execute(pool)
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO mcp_tools (id, server_id, tool_name) VALUES ($1, $2, $3)",
        to_uuid(tool),
        to_uuid(server),
        "slow"
    )
    .execute(pool)
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO mcp_tool_prices (server_id, tool_name, unit_price)
         VALUES ($1, $2, $3::text::numeric)",
        to_uuid(server),
        "slow",
        TOOL_PRICE
    )
    .execute(pool)
    .await
    .unwrap();
}

impl Gateways {
    async fn start(case: &str, members: usize, cluster: Option<Vec<String>>) -> Gateways {
        Gateways::start_with(case, members, cluster, None).await
    }

    async fn start_with(
        case: &str,
        members: usize,
        cluster: Option<Vec<String>>,
        upstream: Option<&HoldingMcpUpstream>,
    ) -> Gateways {
        let fx = Fixture::new(case);
        let pool = fx.db.pool().await.unwrap();
        let (key, second_key) = (test_key(), test_key());
        let key_id = TenantFixture::insert_org_team_key_with_secret(&pool, &key)
            .await
            .unwrap()
            .key;
        let second_key_id = TenantFixture::insert_org_team_key_with_secret(&pool, &second_key)
            .await
            .unwrap()
            .key;
        // Both principals may use MCP: a refusal of the second one must come from session
        // ownership (404, the same body as an unknown session), not from a missing scope (403).
        for id in [key_id, second_key_id] {
            sqlx::query!(
                "UPDATE api_keys SET scopes = ARRAY['inference', 'mcp']::text[] WHERE id = $1",
                to_uuid(id)
            )
            .execute(&pool)
            .await
            .unwrap();
        }
        if let Some(upstream) = upstream {
            register_upstream(&pool, upstream).await;
        }
        let redis = TestRedis::new(case).unwrap();
        let mut config = fx.config();
        set(&mut config, "mcp.allowed_hosts", vec!["127.0.0.1"].into());
        set(&mut config, "redis.key_prefix", redis.prefix().into());
        if upstream.is_some() {
            set(
                &mut config,
                "http.egress.allow_private_cidrs",
                vec!["127.0.0.0/8"].into(),
            );
            // The default lease is 600 s (`billing.lease_ttl`), longer than `SETTLEMENT_WAIT`:
            // recovery takes a dispatched operation over only once its lease has expired.
            set(&mut config, "billing.lease_ttl", "60s".into());
            set(&mut config, "billing.pg_failover_rto", "5s".into());
            set(&mut config, "billing.recovery_interval", "5s".into());
        }
        if let Some(urls) = cluster {
            let section = config
                .get_mut("redis")
                .and_then(toml::Value::as_table_mut)
                .unwrap();
            section.remove("url");
            section.insert("mode".to_owned(), "cluster".into());
            section.insert(
                "urls".to_owned(),
                toml::Value::Array(urls.into_iter().map(toml::Value::from).collect()),
            );
        }
        let env = fx.env();
        let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let group =
            ServerGroup::start(case, members, &toml::to_string(&config).unwrap(), &[], &env)
                .unwrap();
        group.wait_all_ready(STARTUP).await.unwrap();
        Gateways {
            group,
            key,
            key_id,
            second_key,
            redis,
            pool,
            _fx: fx,
        }
    }

    /// Kills member `index` with SIGKILL and reaps it.
    fn kill(&mut self, index: usize) -> std::process::ExitStatus {
        self.group.member_mut(index).unwrap().sigkill().unwrap()
    }

    fn client_with(&self, index: usize, token: &str) -> McpTestClient {
        McpTestClient::new(&self.group.member(index).unwrap().base_url())
            .unwrap()
            .with_token(token)
    }

    fn client(&self, index: usize) -> McpTestClient {
        self.client_with(index, &self.key)
    }

    async fn open_session(&self, index: usize) -> McpSession {
        match McpSession::open(
            self.client(index),
            Transport::StatefulStreamable,
            VERSION,
            "/mcp",
            json!({}),
        )
        .await
        .unwrap()
        {
            Opened::Ready(session) => *session,
            Opened::Refused(reply) => panic!(
                "instance {index} refused the session: {} {}",
                reply.status, reply.body
            ),
        }
    }

    /// No member wrote a credential or a whole session id to its output.
    fn assert_outputs_are_quiet(&self, session_ids: &[&str]) {
        for index in 0..self.group.len() {
            let output = self.group.member(index).unwrap().output_text();
            for secret in [self.key.as_str(), self.second_key.as_str()] {
                assert!(
                    !output.contains(secret),
                    "instance {index} logged an API key"
                );
            }
            for sid in session_ids {
                assert!(
                    !output.contains(sid),
                    "instance {index} logged a whole session id"
                );
            }
        }
    }
}

fn session_headers(sid: &str) -> [(&str, &str); 2] {
    [(SESSION_HEADER, sid), (PROTOCOL_VERSION_HEADER, VERSION)]
}

/// Opens the standalone stream of `sid` on `client` and reads its first event, the priming event
/// that carries the first event id and the `retry` the gateway configures.
pub(crate) async fn open_standalone(client: &McpTestClient, sid: &str) -> (McpStream, SseEvent) {
    let mut stream = client
        .open_stream("GET", "/mcp", &session_headers(sid), None)
        .await
        .unwrap();
    assert_eq!(stream.status(), 200, "the standalone stream was refused");
    let first = stream
        .next_event(Duration::from_secs(10))
        .await
        .unwrap()
        .expect("the stream ended before its first event");
    assert!(first.id.is_some(), "the first event has no id: {first:?}");
    (stream, first)
}

/// Polls a resume (`Last-Event-ID`) on `client` until it is served with 200 or `wait` is over.
pub(crate) async fn resume_until_served(
    client: &McpTestClient,
    sid: &str,
    last_id: &str,
    wait: Duration,
) -> (McpStream, Vec<u16>) {
    let deadline = Instant::now() + wait;
    let mut statuses = Vec::new();
    loop {
        let headers = [
            (SESSION_HEADER, sid),
            (PROTOCOL_VERSION_HEADER, VERSION),
            ("last-event-id", last_id),
        ];
        let stream = client
            .open_stream("GET", "/mcp", &headers, None)
            .await
            .unwrap();
        statuses.push(stream.status());
        if stream.status() == 200 {
            return (stream, statuses);
        }
        assert!(
            Instant::now() < deadline,
            "no instance served the resume within {wait:?}: statuses {statuses:?}"
        );
        drop(stream);
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

/// The ids of the events a stream delivers until it is quiet for `quiet`.
pub(crate) async fn ids_until_quiet(stream: &mut McpStream, quiet: Duration) -> Vec<String> {
    let mut ids = Vec::new();
    while let Ok(Some(event)) = stream.next_event(quiet).await {
        if let Some(id) = event.id {
            ids.push(id);
        }
    }
    ids
}

/// A resume delivers each event after `last_id` once: no id repeats and `last_id` itself is not
/// sent again. The priming id `0` is the exception the design names (E-P7T16-2): the gateway takes
/// it as "no event received yet" and serves a plain standalone stream, whose own first event is a
/// new priming event with that same id and no payload.
pub(crate) fn assert_replay_has_no_duplicates(ids: &[String], last_id: &str, what: &str) {
    let unique: BTreeSet<&String> = ids.iter().collect();
    assert_eq!(
        unique.len(),
        ids.len(),
        "{what}: an event id repeats: {ids:?}"
    );
    assert!(
        last_id == PRIMING_EVENT_ID || !ids.iter().any(|id| id == last_id),
        "{what}: the event {last_id} was delivered again: {ids:?}"
    );
}

pub(crate) async fn list_tools_on(client: &McpTestClient, sid: &str, what: &str) {
    let reply = client
        .send(
            "POST",
            "/mcp",
            &session_headers(sid),
            Some(&rpc_body(70, "tools/list", json!({}))),
        )
        .await
        .unwrap();
    assert_eq!(reply.status, 200, "{what}: {}", reply.body);
    assert!(
        reply
            .response(70)
            .is_some_and(|m| m["result"]["tools"].is_array()),
        "{what}: {:?}",
        reply.messages
    );
}

/// The owner of the session's stream is killed without any shutdown step. The client's stream
/// ends, the same client resumes on another instance with its last event id, the instance waits
/// out the dead owner's lease, replays only what follows that id, and serves the session, restored
/// from Redis, afterwards.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sigkill_owner_then_resume_elsewhere() {
    let mut g = Gateways::start(&format!("{CASE_PREFIX}_sigkill"), 2, None).await;
    let session = g.open_session(0).await;
    let sid = session.session_id().unwrap().to_owned();
    let (mut owned, first) = open_standalone(&g.client(0), &sid).await;
    assert!(
        first.retry.is_some(),
        "the gateway writes no retry: {first:?}"
    );
    let last_id = first.id.clone().unwrap();

    let status = g.group.member_mut(0).unwrap().sigkill().unwrap();
    assert_eq!(
        status.signal(),
        Some(9),
        "the owner did not die of SIGKILL: {status:?}"
    );
    assert!(
        matches!(owned.next_event(Duration::from_secs(10)).await, Ok(None)),
        "the stream of the killed owner did not end"
    );

    let (mut resumed, statuses) =
        resume_until_served(&g.client(1), &sid, &last_id, LEASE_WAIT).await;
    assert_eq!(statuses.last(), Some(&200));
    let ids = ids_until_quiet(&mut resumed, Duration::from_secs(3)).await;
    assert_replay_has_no_duplicates(&ids, &last_id, "resume after SIGKILL");

    list_tools_on(
        &g.client(1),
        &sid,
        "the restored session on the second instance",
    )
    .await;

    // The key space of the case holds no leftover of the killed instance that blocks a new session.
    let fresh = g.open_session(1).await;
    assert_ne!(fresh.session_id(), Some(sid.as_str()));
    g.assert_outputs_are_quiet(&[sid.as_str()]);
}

/// The owner is told to stop. It writes `retry` and ends the stream, exits within the grace, and a
/// reconnect on another instance replays without delay and without duplicates.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sigterm_drain_writes_retry_and_replays() {
    let mut g = Gateways::start(&format!("{CASE_PREFIX}_sigterm"), 2, None).await;
    let session = g.open_session(0).await;
    let sid = session.session_id().unwrap().to_owned();
    let (mut owned, first) = open_standalone(&g.client(0), &sid).await;
    let last_id = first.id.clone().unwrap();

    g.group.member(0).unwrap().sigterm().unwrap();
    let rest = owned.drain(Duration::from_secs(30)).await;
    assert!(
        first.retry.is_some() || rest.iter().any(|event| event.retry.is_some()),
        "the draining owner never wrote a retry: {first:?} {rest:?}"
    );
    let status = g
        .group
        .member_mut(0)
        .unwrap()
        .wait_exit(Duration::from_secs(20))
        .await
        .unwrap();
    assert!(status.success(), "{status:?}");
    g.group
        .member(0)
        .unwrap()
        .wait_for_log(
            |line| line["message"] == "mcp_drain_started",
            Duration::from_secs(1),
        )
        .await
        .unwrap();

    let (mut resumed, statuses) =
        resume_until_served(&g.client(1), &sid, &last_id, Duration::from_secs(15)).await;
    assert_eq!(statuses.last(), Some(&200));
    let ids = ids_until_quiet(&mut resumed, Duration::from_secs(3)).await;
    assert_replay_has_no_duplicates(&ids, &last_id, "resume after the drain");
    list_tools_on(&g.client(1), &sid, "the session after the drain").await;
    g.assert_outputs_are_quiet(&[sid.as_str()]);
}

/// Three instances are replaced one at a time, each stopped with SIGTERM and replaced by a new
/// process, with one session open the whole time: the session is served by whichever instance
/// lives, and after the last replacement none of the original three is left.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn three_instances_rolling_restart_keeps_sessions() {
    let mut g = Gateways::start(&format!("{CASE_PREFIX}_rolling"), 3, None).await;
    let session = g.open_session(0).await;
    let sid = session.session_id().unwrap().to_owned();
    for original in 0..3 {
        g.group.member(original).unwrap().sigterm().unwrap();
        let status = g
            .group
            .member_mut(original)
            .unwrap()
            .wait_exit(Duration::from_secs(20))
            .await
            .unwrap();
        assert!(status.success(), "instance {original}: {status:?}");
        let replacement = g.group.add_member().unwrap();
        g.group.wait_ready(replacement, STARTUP).await.unwrap();
        list_tools_on(
            &g.client(replacement),
            &sid,
            &format!("the session on replacement {replacement} after instance {original} left"),
        )
        .await;
    }
    for survivor in [3, 4, 5] {
        list_tools_on(
            &g.client(survivor),
            &sid,
            &format!("the session on instance {survivor}"),
        )
        .await;
    }
    g.assert_outputs_are_quiet(&[sid.as_str()]);
}

/// Redis loses the case's state in the middle of a stream (a failover that dropped writes): every
/// later use of the session or of its event ids is refused with an error status and a body,
/// never answered 200 with nothing; a new session works at once.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn redis_failover_midstream_fails_loudly_never_silently() {
    let g = Gateways::start(&format!("{CASE_PREFIX}_failover"), 2, None).await;
    let session = g.open_session(0).await;
    let sid = session.session_id().unwrap().to_owned();
    let (_owned, first) = open_standalone(&g.client(0), &sid).await;
    let last_id = first.id.unwrap();

    let removed = unlink_case_keys(&g.redis).await.unwrap();
    assert!(
        removed > 0,
        "the gateways wrote no state under the case prefix"
    );

    let list = g
        .client(1)
        .send(
            "POST",
            "/mcp",
            &session_headers(&sid),
            Some(&rpc_body(71, "tools/list", json!({}))),
        )
        .await
        .unwrap();
    assert_eq!(
        list.status, 404,
        "a session whose record is gone: {}",
        list.body
    );
    assert!(!list.body.is_empty(), "the refusal has no body");

    let headers = [
        (SESSION_HEADER, sid.as_str()),
        (PROTOCOL_VERSION_HEADER, VERSION),
        ("last-event-id", last_id.as_str()),
    ];
    let replay = g
        .client(1)
        .send("GET", "/mcp", &headers, None)
        .await
        .unwrap();
    assert!(
        replay.status == 404 || replay.status == 503,
        "a resume over lost state answered {}: {}",
        replay.status,
        replay.body
    );
    assert!(!replay.body.is_empty(), "the refusal has no body");
    assert!(!replay.body.contains("data:"), "{}", replay.body);

    let fresh = g.open_session(1).await;
    assert_ne!(fresh.session_id(), Some(sid.as_str()));
    g.assert_outputs_are_quiet(&[sid.as_str()]);
}

/// The steps of adr_008 S1 to S8 across two processes: a held stream, an unknown session, the
/// session served and its events replayed by another instance, another principal refused with no
/// events, and the second stream of the session ending the first (one owner).
async fn adr_008_flow(g: &Gateways) {
    let session = g.open_session(0).await;
    let sid = session.session_id().unwrap().to_owned();
    let (mut first_stream, first) = open_standalone(&g.client(0), &sid).await; // S1
    let last_id = first.id.clone().unwrap();

    let unknown = g
        .client(1)
        .send(
            "POST",
            "/mcp",
            &[
                (SESSION_HEADER, "no-such-session"),
                (PROTOCOL_VERSION_HEADER, VERSION),
            ],
            Some(&rpc_body(72, "tools/list", json!({}))),
        )
        .await
        .unwrap();
    assert_eq!(unknown.status, 404, "S6: {}", unknown.body); // S6

    list_tools_on(
        &g.client(1),
        &sid,
        "S3: another instance serves the session",
    )
    .await; // S3

    let other = g.client_with(1, &g.second_key.clone());
    let foreign = other
        .send(
            "POST",
            "/mcp",
            &session_headers(&sid),
            Some(&rpc_body(73, "tools/list", json!({}))),
        )
        .await
        .unwrap();
    assert_eq!(foreign.status, 404, "S7: {}", foreign.body); // S7
    assert_eq!(
        foreign.body, unknown.body,
        "S7: a foreign session differs from an unknown one"
    );
    let foreign_replay = other
        .send(
            "GET",
            "/mcp",
            &[
                (SESSION_HEADER, sid.as_str()),
                (PROTOCOL_VERSION_HEADER, VERSION),
                ("last-event-id", last_id.as_str()),
            ],
            None,
        )
        .await
        .unwrap();
    assert_eq!(foreign_replay.status, 404, "S7: {}", foreign_replay.body);
    assert!(!foreign_replay.body.contains("data:"));

    // S4 and S8: the owner's own client resumes on the second instance; the first stream ends
    // because ownership moved (exactly one owner), and the replay has no duplicates.
    let (mut second_stream, _) =
        resume_until_served(&g.client(1), &sid, &last_id, Duration::from_secs(30)).await;
    let ids = ids_until_quiet(&mut second_stream, Duration::from_secs(3)).await;
    assert_replay_has_no_duplicates(&ids, &last_id, "S4");
    assert!(
        matches!(
            first_stream.next_event(Duration::from_secs(30)).await,
            Ok(None)
        ),
        "S8: the first stream is still held after the second took ownership"
    );
    g.assert_outputs_are_quiet(&[sid.as_str()]);
}

/// S1 to S8 over processes on a single Redis node.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn adr_008_s1_to_s8_across_processes_on_single_redis() {
    let g = Gateways::start(&format!("{CASE_PREFIX}_s1_s8"), 2, None).await;
    adr_008_flow(&g).await;
}

/// S1 to S8 over processes on a Redis Cluster with hash-tagged keys. LIVE: needs
/// `LITELLM_TEST_REDIS_CLUSTER_URLS` (register G7); in `local` mode it is skipped and recorded in
/// `skipped.tsv`, in `release` and `record` mode it fails when the variable is missing. The
/// cluster keys written by the processes expire with their TTLs (the single-node prefix cleanup
/// does not reach a cluster).
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn adr008_s1_to_s8_on_redis_cluster() {
    let Some(vars) = require(
        "infra_mcp::fault_injection::adr008_s1_to_s8_on_redis_cluster",
        &["LITELLM_TEST_REDIS_CLUSTER_URLS"],
    )
    .unwrap() else {
        return;
    };
    let urls: Vec<String> = vars["LITELLM_TEST_REDIS_CLUSTER_URLS"]
        .split(',')
        .map(|url| url.trim().to_owned())
        .filter(|url| !url.is_empty())
        .collect();
    let g = Gateways::start(&format!("{CASE_PREFIX}_cluster"), 2, Some(urls)).await;
    adr_008_flow(&g).await;
}

/// One ledger row of a tool call.
#[derive(Debug)]
struct LedgerRow {
    state: String,
    basis: Option<String>,
    settled: Option<String>,
}

async fn tool_operations(pool: &PgPool, key: Ulid) -> Vec<LedgerRow> {
    sqlx::query!(
        "SELECT state, settlement_basis, settled_amount::text AS settled
           FROM billing_operations
          WHERE key_id = $1 AND resource_kind = 'mcp_tool'
          ORDER BY created_at",
        to_uuid(key)
    )
    .fetch_all(pool)
    .await
    .unwrap()
    .into_iter()
    .map(|row| LedgerRow {
        state: row.state,
        basis: row.settlement_basis,
        settled: row.settled,
    })
    .collect()
}

/// A priced tool call is in flight on the owner when the owner is killed. Its operation is not
/// lost (exactly one row), not charged twice, and the recovery on the surviving instance ends it
/// either settled on the authoritative contract price or, when the fate of the upstream call
/// cannot be known, `uncertain` with nothing charged: never open, never settled at another
/// amount.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sigkill_with_a_priced_call_in_flight_settles_once() {
    let upstream = HoldingMcpUpstream::start().await.unwrap();
    let mut g =
        Gateways::start_with(&format!("{CASE_PREFIX}_inflight"), 2, None, Some(&upstream)).await;
    let mut session = g.open_session(0).await;
    let sid = session.session_id().unwrap().to_owned();
    let listed = session.rpc("tools/list", json!({})).await.unwrap();
    let tool = listed["result"]["tools"]
        .as_array()
        .and_then(|tools| {
            tools
                .iter()
                .filter_map(|t| t["name"].as_str())
                .find(|name| name.ends_with("slow"))
        })
        .unwrap_or_else(|| panic!("the registered tool is not listed: {listed}"))
        .to_owned();

    let call = {
        let client = g.client(0);
        let headers_sid = sid.clone();
        let body = rpc_body(90, "tools/call", json!({"name": tool, "arguments": {}}));
        tokio::spawn(async move {
            client
                .send("POST", "/mcp", &session_headers(&headers_sid), Some(&body))
                .await
        })
    };
    let deadline = Instant::now() + Duration::from_secs(30);
    while upstream.started() == 0 {
        assert!(
            Instant::now() < deadline,
            "the call never reached the upstream"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let status = g.kill(0);
    assert_eq!(status.signal(), Some(9), "{status:?}");
    let outcome = call.await.unwrap();
    let answered = matches!(
        &outcome,
        Ok(reply) if reply.response(90).is_some_and(|m| m.get("result").is_some())
    );
    assert!(!answered, "the killed owner answered the call: {outcome:?}");
    upstream.release();

    let deadline = Instant::now() + SETTLEMENT_WAIT;
    let rows = loop {
        let rows = tool_operations(&g.pool, g.key_id).await;
        if rows.len() == 1 && matches!(rows[0].state.as_str(), "settled" | "uncertain") {
            break rows;
        }
        assert!(
            Instant::now() < deadline,
            "the operation of the killed owner was never settled: {rows:?}"
        );
        tokio::time::sleep(Duration::from_millis(500)).await;
    };
    assert_eq!(
        rows.len(),
        1,
        "the call left {} operations: {rows:?}",
        rows.len()
    );
    let row = &rows[0];
    match row.state.as_str() {
        "settled" => {
            assert_eq!(row.basis.as_deref(), Some("authoritative"), "{row:?}");
            let charged: f64 = row
                .settled
                .as_deref()
                .and_then(|amount| amount.parse().ok())
                .unwrap_or(-1.0);
            assert!(
                (charged - TOOL_PRICE.parse::<f64>().unwrap()).abs() < 1e-9,
                "charged {charged}, not one unit of {TOOL_PRICE}: {row:?}"
            );
        }
        _ => assert!(
            row.settled.is_none(),
            "an uncertain operation was charged: {row:?}"
        ),
    }

    // The surviving instance serves the session, and a repeat of the ledger read shows the
    // operation is final: no second row, no second charge.
    list_tools_on(&g.client(1), &sid, "the session after the kill").await;
    tokio::time::sleep(Duration::from_secs(5)).await;
    let again = tool_operations(&g.pool, g.key_id).await;
    assert_eq!(again.len(), 1, "{again:?}");
    assert_eq!(
        again[0].settled, row.settled,
        "the charge changed: {again:?}"
    );
    g.assert_outputs_are_quiet(&[sid.as_str()]);
}
