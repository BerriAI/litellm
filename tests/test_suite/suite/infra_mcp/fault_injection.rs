//! adr_008 follow-up tests 2 and 3 across real processes (plan P7 Task 42, D4): two or three
//! `litellm-server` children share one database and one Redis key space, an authenticated client
//! holds a session and its standalone stream on one of them, and the process is killed (SIGKILL)
//! or drained (SIGTERM). The in-process halves (S1 to S8 on one process, concurrent restore) are
//! in `infra_mcp::sessions` and `http_mcp::sessions`.
//!
//! What the processes expose is what the data plane exposes: with no MCP server registered the
//! gateway has no tool that runs long, so the in-flight POST stream and the priced-call
//! settlement of the plan text are not driven here (debt in the P7 ledger); the held stream, its
//! event ids, the ownership hand-over, the restore and the loud failures are.

use std::collections::BTreeSet;
use std::os::unix::process::ExitStatusExt;
use std::time::{Duration, Instant};

use litellm_test_suite::live::require;
use litellm_test_suite::mcp_client::{
    McpSession, McpStream, McpTestClient, Opened, PROTOCOL_VERSION_HEADER, SESSION_HEADER,
    SseEvent, Transport, rpc_body,
};
use litellm_test_suite::redis::{TestRedis, unlink_case_keys};
use litellm_test_suite::server::ServerGroup;
use litellm_test_suite::tenant::TenantFixture;
use serde_json::json;
use serial_test::serial;

use crate::server::p3_wiring::test_key;
use crate::server::{Fixture, STARTUP, set};

const VERSION: &str = "2025-11-25";
/// The owner lease of a stream is 60 s (`LEASE_TTL` of the gateway assembly); a killed owner
/// never releases it, so a resume elsewhere waits at most this long plus one poll.
const LEASE_WAIT: Duration = Duration::from_secs(90);
const CASE_PREFIX: &str = "mcp_fault";

/// The gateways of one case: members first, so they are killed before the database is dropped.
struct Gateways {
    group: ServerGroup,
    key: String,
    second_key: String,
    redis: TestRedis,
    _fx: Fixture,
}

impl Gateways {
    async fn start(case: &str, members: usize, cluster: Option<Vec<String>>) -> Gateways {
        let fx = Fixture::new(case);
        let pool = fx.db.pool().await.unwrap();
        let (key, second_key) = (test_key(), test_key());
        for secret in [&key, &second_key] {
            TenantFixture::insert_org_team_key_with_secret(&pool, secret)
                .await
                .unwrap();
        }
        let redis = TestRedis::new(case).unwrap();
        let mut config = fx.config();
        set(&mut config, "mcp.allowed_hosts", vec!["127.0.0.1"].into());
        set(&mut config, "redis.key_prefix", redis.prefix().into());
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
            second_key,
            redis,
            _fx: fx,
        }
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
async fn open_standalone(client: &McpTestClient, sid: &str) -> (McpStream, SseEvent) {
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
async fn resume_until_served(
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
async fn ids_until_quiet(stream: &mut McpStream, quiet: Duration) -> Vec<String> {
    let mut ids = Vec::new();
    while let Ok(Some(event)) = stream.next_event(quiet).await {
        if let Some(id) = event.id {
            ids.push(id);
        }
    }
    ids
}

/// A resume delivers each event after `last_id` once: no id repeats and `last_id` itself is not
/// sent again.
fn assert_replay_has_no_duplicates(ids: &[String], last_id: &str, what: &str) {
    let unique: BTreeSet<&String> = ids.iter().collect();
    assert_eq!(
        unique.len(),
        ids.len(),
        "{what}: an event id repeats: {ids:?}"
    );
    assert!(
        !ids.iter().any(|id| id == last_id),
        "{what}: the event {last_id} was delivered again: {ids:?}"
    );
}

async fn list_tools_on(client: &McpTestClient, sid: &str, what: &str) {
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
