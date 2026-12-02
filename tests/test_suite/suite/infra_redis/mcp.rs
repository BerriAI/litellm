//! MCP session records, event streams and instance handoff on the shared Redis under the case
//! prefix (plan P7 Task 9).

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::StreamExt;
use futures_util::future::join_all;
use jiff::Timestamp;
use litellm_domain::ids::{InstanceId, McpServerId, OrgId, TeamId, UserId};
use litellm_domain::mcp::ServerEvent;
use litellm_domain::mcp::event_id::{EventId, decode, encode};
use litellm_domain::mcp::server::ProtocolVersion;
use litellm_domain::mcp::session::{
    DownstreamTransport, McpSessionRecord, OwnerFp, RouteScope, SessionCaps, SessionId,
    SessionMeta, UpstreamRef, owner_fingerprint,
};
use litellm_domain::state::mcp_session::McpSessionState;
use litellm_infra_redis::{
    KeySpace, McpRedisConfig, RedisClient, RedisConfig, RedisMcpEvents, RedisMcpSessions,
    RedisMode, RedisStatus,
};
use litellm_ports::mcp::{
    CapOutcome, InstanceMsg, McpEventBus, McpSessionStore, McpStoreError, ReplayError,
};
use litellm_test_suite::live::require;
use litellm_test_suite::redis::{TestRedis, kill_client};
use litellm_test_suite::spans::set_thread_default;
use litellm_util::secret::SecretValue;
use serde_json::json;
use tracing_subscriber::fmt::MakeWriter;
use ulid::Ulid;

use super::limiter::connect;

pub(crate) const TAG_KEY: [u8; 32] = [7u8; 32];

pub(crate) fn cfg() -> McpRedisConfig {
    McpRedisConfig {
        idle_ttl: Duration::from_secs(60),
        replay_window: Duration::from_secs(60),
        max_stream_len: 100,
        tail_block: Duration::from_millis(100),
    }
}

struct Rig {
    t: TestRedis,
    client: RedisClient,
    sessions: RedisMcpSessions,
    events: RedisMcpEvents,
}

async fn rig(case: &str, config: McpRedisConfig) -> Rig {
    let t = TestRedis::new(case).unwrap();
    let client = connect(&t).await;
    let keys = KeySpace::new(t.prefix());
    Rig {
        sessions: RedisMcpSessions::new(client.clone(), keys.clone(), config),
        events: RedisMcpEvents::new(client.clone(), keys, config, TAG_KEY),
        client,
        t,
    }
}

pub(crate) fn sid() -> SessionId {
    SessionId::new(format!("S{}", Ulid::new())).unwrap()
}

fn instance() -> InstanceId {
    InstanceId::new(Ulid::new())
}

fn org() -> OrgId {
    OrgId::new(Ulid::new())
}

fn ms(ms: i64) -> Timestamp {
    Timestamp::from_millisecond(ms).unwrap()
}

pub(crate) fn now_ms() -> i64 {
    Timestamp::now().as_millisecond()
}

fn fp(principal: &str) -> OwnerFp {
    owner_fingerprint(Some(principal), None, &RouteScope::Aggregate, None).unwrap()
}

pub(crate) fn record(principal: &str, org: Option<OrgId>, last_seen: i64) -> McpSessionRecord {
    McpSessionRecord {
        owner_fp: fp(principal),
        principal_ref: principal.to_owned(),
        config_generation: 3,
        scope: RouteScope::Server("alpha".into()),
        protocol_version: ProtocolVersion::V2025_11_25,
        client_caps: json!({"sampling": {}}),
        client_info: json!({"name": "inspector", "version": "1.2"}),
        upstream: Default::default(),
        stream_owner: None,
        stream_epoch: 0,
        created_at: ms(1_793_491_200_000),
        last_seen: ms(last_seen),
        state: McpSessionState::Active,
        transport: DownstreamTransport::StreamableHttp,
        meta: SessionMeta {
            org,
            user: Some(UserId::new(Ulid::new())),
            team: Some(TeamId::new(Ulid::new())),
            key_alias: Some("ci-key".into()),
            client_ip: "2001:db8::9".parse().unwrap(),
        },
    }
}

fn event(method: &str) -> ServerEvent {
    ServerEvent {
        method: method.to_owned(),
        params: json!({"n": method}),
    }
}

fn rec_key(t: &TestRedis, sid: &SessionId) -> String {
    format!("{}mcp:{{s:{}}}:rec", t.prefix(), sid.as_str())
}

fn slot_key(t: &TestRedis, sid: &SessionId, part: &str) -> String {
    format!("{}mcp:{{s:{}}}:{part}", t.prefix(), sid.as_str())
}

fn owner_idx(t: &TestRedis, fp: &OwnerFp) -> String {
    format!("{}mcp:{{o:{}}}:idx", t.prefix(), fp.as_str())
}

fn org_idx(t: &TestRedis, org: OrgId) -> String {
    format!("{}mcp:{{g:{org}}}:idx", t.prefix())
}

async fn exists(t: &TestRedis, key: &str) -> bool {
    let mut conn = t.connection().await.unwrap();
    redis::cmd("EXISTS")
        .arg(key)
        .query_async::<i64>(&mut conn)
        .await
        .unwrap()
        == 1
}

async fn pttl(t: &TestRedis, key: &str) -> i64 {
    let mut conn = t.connection().await.unwrap();
    redis::cmd("PTTL")
        .arg(key)
        .query_async(&mut conn)
        .await
        .unwrap()
}

async fn zscore(t: &TestRedis, key: &str, sid: &SessionId) -> Option<f64> {
    let mut conn = t.connection().await.unwrap();
    redis::cmd("ZSCORE")
        .arg(key)
        .arg(sid.as_str())
        .query_async(&mut conn)
        .await
        .unwrap()
}

async fn zcard(t: &TestRedis, key: &str) -> i64 {
    let mut conn = t.connection().await.unwrap();
    redis::cmd("ZCARD")
        .arg(key)
        .query_async(&mut conn)
        .await
        .unwrap()
}

async fn raw_cmd(t: &TestRedis, args: &[&str]) {
    let mut conn = t.connection().await.unwrap();
    let mut cmd = redis::cmd(args[0]);
    for arg in &args[1..] {
        cmd.arg(*arg);
    }
    cmd.query_async::<redis::Value>(&mut conn).await.unwrap();
}

async fn create(r: &Rig, sid: &SessionId, rec: &McpSessionRecord) {
    r.sessions.create(sid, rec, b"{\"init\":1}").await.unwrap();
}

#[derive(Clone, Default)]
pub(crate) struct LogBuf(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for LogBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for LogBuf {
    type Writer = LogBuf;

    fn make_writer(&'a self) -> LogBuf {
        self.clone()
    }
}

impl LogBuf {
    pub(crate) fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap_or_else(PoisonError::into_inner)).into_owned()
    }
}

fn capture_logs() -> (LogBuf, tracing::subscriber::DefaultGuard) {
    let logs = LogBuf::default();
    let guard = set_thread_default(
        tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .finish(),
    );
    (logs, guard)
}

#[tokio::test]
async fn record_roundtrips_with_meta_upstream_and_original_initialize() {
    let r = rig("mcp_roundtrip", cfg()).await;
    let org = org();
    let s = sid();
    let mut rec = record("key_1", Some(org), now_ms());
    rec.stream_owner = Some(instance());
    rec.stream_epoch = 4;
    let server = McpServerId::new(Ulid::new());
    rec.upstream.insert(
        server,
        UpstreamRef {
            upstream_session_id: "up-1".into(),
            credential_fp: [9u8; 32],
            config_version: 12,
        },
    );
    create(&r, &s, &rec).await;
    assert_eq!(r.sessions.load(&s).await.unwrap(), Some(rec.clone()));

    let mut conn = r.t.connection().await.unwrap();
    let init: Vec<u8> = redis::cmd("HGET")
        .arg(rec_key(&r.t, &s))
        .arg("init")
        .query_async(&mut conn)
        .await
        .unwrap();
    assert_eq!(init, b"{\"init\":1}");
    assert_eq!(r.sessions.load(&sid()).await.unwrap(), None);
}

#[tokio::test]
async fn create_refuses_an_existing_session_id_and_missing_sessions_are_fenced() {
    let r = rig("mcp_fenced", cfg()).await;
    let s = sid();
    let rec = record("key_1", None, now_ms());
    create(&r, &s, &rec).await;
    assert_eq!(
        r.sessions.create(&s, &rec, b"x").await,
        Err(McpStoreError::Fenced)
    );
    let gone = sid();
    assert_eq!(
        r.sessions.claim_stream(&gone, &instance()).await,
        Err(McpStoreError::Fenced)
    );
    assert_eq!(
        r.sessions
            .lease_in_flight(&gone, &instance(), Duration::from_secs(5))
            .await,
        Err(McpStoreError::Fenced)
    );
    assert_eq!(
        r.sessions
            .record_upstream(
                &gone,
                McpServerId::new(Ulid::new()),
                &UpstreamRef {
                    upstream_session_id: "u".into(),
                    credential_fp: [1; 32],
                    config_version: 1,
                }
            )
            .await,
        Err(McpStoreError::Fenced)
    );
    assert_eq!(
        r.sessions
            .register_pending(&gone, "1", &instance(), Duration::from_secs(5))
            .await,
        Err(McpStoreError::Fenced)
    );
    assert_eq!(
        r.events.bind_stream("st", &gone).await,
        Err(McpStoreError::Fenced)
    );
    assert_eq!(
        r.events.append(&gone, "st", &event("m")).await,
        Err(McpStoreError::Fenced)
    );
    assert_eq!(r.sessions.stream_epoch(&gone).await, Ok(None));
}

#[tokio::test]
async fn record_upstream_is_stored_in_the_session_record() {
    let r = rig("mcp_upstream", cfg()).await;
    let s = sid();
    create(&r, &s, &record("key_1", None, now_ms())).await;
    let server = McpServerId::new(Ulid::new());
    let upstream = UpstreamRef {
        upstream_session_id: "up-7".into(),
        credential_fp: [5u8; 32],
        config_version: 3,
    };
    r.sessions
        .record_upstream(&s, server, &upstream)
        .await
        .unwrap();
    let loaded = r.sessions.load(&s).await.unwrap().unwrap();
    assert_eq!(loaded.upstream.get(&server), Some(&upstream));
}

#[tokio::test]
async fn touch_renews_the_idle_lifetime_and_never_recreates_a_session() {
    let r = rig("mcp_touch", cfg()).await;
    let s = sid();
    create(&r, &s, &record("key_1", None, now_ms())).await;
    let before = pttl(&r.t, &rec_key(&r.t, &s)).await;
    assert!(before > 0 && before <= 60_000);
    assert!(
        r.sessions
            .touch(&s, Duration::from_secs(600))
            .await
            .unwrap()
    );
    assert!(pttl(&r.t, &rec_key(&r.t, &s)).await > 60_000);
    let loaded = r.sessions.load(&s).await.unwrap().unwrap();
    assert!(loaded.last_seen.as_millisecond() >= now_ms() - 5_000);

    let gone = sid();
    assert!(
        !r.sessions
            .touch(&gone, Duration::from_secs(60))
            .await
            .unwrap()
    );
    assert!(!exists(&r.t, &rec_key(&r.t, &gone)).await);
}

#[tokio::test]
async fn claim_stream_cas_leaves_exactly_one_owner_under_concurrency() {
    let r = rig("mcp_claim_cas", cfg()).await;
    let s = sid();
    create(&r, &s, &record("key_1", None, now_ms())).await;
    let instances: Vec<InstanceId> = (0..32).map(|_| instance()).collect();
    let claims = join_all(instances.iter().map(|i| r.sessions.claim_stream(&s, i))).await;
    let mut by_epoch = std::collections::BTreeMap::new();
    for (i, claim) in instances.iter().zip(claims) {
        let claim = claim.unwrap();
        assert!(
            by_epoch
                .insert(claim.epoch, (*i, claim.previous_owner))
                .is_none()
        );
    }
    assert_eq!(
        by_epoch.keys().copied().collect::<Vec<_>>(),
        (1..=32).collect::<Vec<_>>()
    );
    for epoch in 1..=32u64 {
        let (_, previous) = by_epoch[&epoch];
        let expected = epoch
            .checked_sub(1)
            .and_then(|p| by_epoch.get(&p))
            .map(|(i, _)| *i);
        assert_eq!(previous, expected, "epoch {epoch}");
    }
    let loaded = r.sessions.load(&s).await.unwrap().unwrap();
    assert_eq!(loaded.stream_epoch, 32);
    assert_eq!(loaded.stream_owner, Some(by_epoch[&32].0));
}

#[tokio::test]
async fn claim_returns_previous_owner_and_publishes_nothing() {
    let r = rig("mcp_claim_silent", cfg()).await;
    let s = sid();
    create(&r, &s, &record("key_1", None, now_ms())).await;
    let (a, b) = (instance(), instance());
    let mut heard_a = r.events.subscribe_instance(&a).await.unwrap();
    let mut heard_b = r.events.subscribe_instance(&b).await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;

    let first = r.sessions.claim_stream(&s, &a).await.unwrap();
    let second = r.sessions.claim_stream(&s, &b).await.unwrap();
    assert_eq!(first.previous_owner, None);
    assert_eq!(second.previous_owner, Some(a));
    assert!(
        tokio::time::timeout(Duration::from_millis(300), heard_a.next())
            .await
            .is_err()
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(100), heard_b.next())
            .await
            .is_err()
    );
}

#[test]
fn no_mcp_lua_script_publishes() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates/infra-redis/src/lua");
    let scripts: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("mcp_") && name.ends_with(".lua"))
        })
        .collect();
    assert!(scripts.len() >= 14, "found {} scripts", scripts.len());
    for script in scripts {
        let source = std::fs::read_to_string(&script)
            .unwrap()
            .to_ascii_uppercase();
        assert!(
            !source.contains("PUBLISH"),
            "{} publishes",
            script.display()
        );
    }
}

#[tokio::test]
async fn every_operation_runs_its_scripts_on_one_hash_tag() {
    let r = rig("mcp_one_tag", cfg()).await;
    let org = org();
    let s = sid();
    let rec = record("key_1", Some(org), now_ms());
    let home = instance();
    create(&r, &s, &rec).await;
    r.sessions.touch(&s, Duration::from_secs(60)).await.unwrap();
    r.sessions.replace_init(&s, b"{}").await.unwrap();
    r.sessions.load_init(&s).await.unwrap();
    let lease = r
        .sessions
        .lease_in_flight(&s, &home, Duration::from_secs(5))
        .await
        .unwrap();
    r.sessions.release_in_flight(&lease).await.unwrap();
    r.sessions.claim_stream(&s, &home).await.unwrap();
    r.sessions.stream_epoch(&s).await.unwrap();
    r.sessions
        .register_pending(&s, "7", &home, Duration::from_secs(5))
        .await
        .unwrap();
    r.sessions.pending_owner(&s, "7").await.unwrap();
    r.events.bind_stream("st", &s).await.unwrap();
    let id = r.events.append(&s, "st", &event("a")).await.unwrap();
    drop(r.events.replay_after(&s, &encode(&id)).await.unwrap());
    r.sessions.owner_sessions(&rec.owner_fp, 10).await.unwrap();
    r.sessions
        .enforce_cap(&rec.owner_fp, SessionCaps::default())
        .await
        .unwrap();
    r.sessions.list_by_org(org, None, 10).await.unwrap();
    r.sessions.terminate(&s).await.unwrap();
}

#[tokio::test]
async fn revoke_published_after_claim_reaches_old_owner_instance() {
    let r = rig("mcp_revoke", cfg()).await;
    let s = sid();
    create(&r, &s, &record("key_1", None, now_ms())).await;
    let (old, new) = (instance(), instance());
    r.sessions.claim_stream(&s, &old).await.unwrap();
    let mut heard = r.events.subscribe_instance(&old).await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;

    let claim = r.sessions.claim_stream(&s, &new).await.unwrap();
    let previous = claim.previous_owner.unwrap();
    r.events
        .publish_instance(
            &previous,
            &InstanceMsg::Revoke {
                sid: s.clone(),
                epoch: claim.epoch,
            },
        )
        .await
        .unwrap();
    let msg = tokio::time::timeout(Duration::from_secs(3), heard.next())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        msg,
        InstanceMsg::Revoke {
            sid: s,
            epoch: claim.epoch
        }
    );
}

#[tokio::test]
async fn instance_messages_roundtrip_all_variants_and_stay_on_their_channel() {
    let r = rig("mcp_msgs", cfg()).await;
    let (a, b) = (instance(), instance());
    let s = sid();
    let mut heard_a = r.events.subscribe_instance(&a).await.unwrap();
    let mut heard_b = r.events.subscribe_instance(&b).await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    let messages = [
        InstanceMsg::NewEvents(s.clone()),
        InstanceMsg::ClientResponse {
            sid: s.clone(),
            rpc_id: "r-1".into(),
            body: json!({"result": {"action": "accept"}}),
        },
    ];
    for msg in &messages {
        r.events.publish_instance(&a, msg).await.unwrap();
    }
    for msg in &messages {
        let got = tokio::time::timeout(Duration::from_secs(3), heard_a.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(&got, msg);
    }
    assert!(
        tokio::time::timeout(Duration::from_millis(200), heard_b.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn lost_revoke_is_repaired_by_epoch_check_on_keepalive() {
    let r = rig("mcp_lost_revoke", cfg()).await;
    let s = sid();
    create(&r, &s, &record("key_1", None, now_ms())).await;
    let (old, new) = (instance(), instance());
    let held = r.sessions.claim_stream(&s, &old).await.unwrap().epoch;
    assert_eq!(r.sessions.stream_epoch(&s).await.unwrap(), Some(held));
    r.sessions.claim_stream(&s, &new).await.unwrap();
    let current = r.sessions.stream_epoch(&s).await.unwrap().unwrap();
    assert!(
        current > held,
        "the superseded writer can see it lost the stream"
    );
}

#[tokio::test]
async fn lease_expires_without_decrement_after_instance_death() {
    let r = rig("mcp_lease", cfg()).await;
    let s = sid();
    let rec = record("key_1", None, now_ms());
    create(&r, &s, &rec).await;
    let dead = instance();
    let live = instance();
    r.sessions
        .lease_in_flight(&s, &dead, Duration::from_millis(300))
        .await
        .unwrap();
    let held = r
        .sessions
        .lease_in_flight(&s, &live, Duration::from_secs(30))
        .await
        .unwrap();
    assert!(held.expires_at.as_millisecond() > now_ms());
    let in_flight = |owned: Vec<litellm_domain::mcp::session::OwnedSession>| owned[0].in_flight;
    assert_eq!(
        in_flight(r.sessions.owner_sessions(&rec.owner_fp, 5).await.unwrap()),
        2
    );
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(
        in_flight(r.sessions.owner_sessions(&rec.owner_fp, 5).await.unwrap()),
        1
    );
    r.sessions.release_in_flight(&held).await.unwrap();
    assert_eq!(
        in_flight(r.sessions.owner_sessions(&rec.owner_fp, 5).await.unwrap()),
        0
    );
}

#[tokio::test]
async fn enforce_cap_backfills_missing_owner_index_entries_and_counts_repairs() {
    let r = rig("mcp_backfill", cfg()).await;
    let s = sid();
    let rec = record("key_1", None, now_ms());
    let key = owner_idx(&r.t, &rec.owner_fp);
    raw_cmd(&r.t, &["SET", &key, "not-a-zset"]).await;
    create(&r, &s, &rec).await;
    assert!(r.sessions.load(&s).await.unwrap().is_some());
    raw_cmd(&r.t, &["DEL", &key]).await;
    assert_eq!(r.sessions.owner_index_repairs(), 0);

    let outcome = r
        .sessions
        .enforce_cap(&rec.owner_fp, SessionCaps { per_owner: 1 })
        .await
        .unwrap();
    assert_eq!(outcome, CapOutcome::Evicted(vec![s.clone()]));
    assert_eq!(r.sessions.owner_index_repairs(), 1);
    assert_eq!(r.sessions.load(&s).await.unwrap(), None);
}

#[tokio::test]
async fn owner_zset_is_advisory_loss_does_not_lose_sessions() {
    let r = rig("mcp_advisory", cfg()).await;
    let s = sid();
    let rec = record("key_1", None, now_ms());
    create(&r, &s, &rec).await;
    raw_cmd(&r.t, &["DEL", &owner_idx(&r.t, &rec.owner_fp)]).await;
    assert!(r.sessions.load(&s).await.unwrap().is_some());
    assert!(
        r.sessions
            .owner_sessions(&rec.owner_fp, 5)
            .await
            .unwrap()
            .is_empty()
    );
    assert!(r.sessions.touch(&s, Duration::from_secs(60)).await.unwrap());
    let owned = r.sessions.owner_sessions(&rec.owner_fp, 5).await.unwrap();
    assert_eq!(owned.len(), 1);
    assert_eq!(owned[0].id, s);
}

#[tokio::test]
async fn enforce_cap_evicts_oldest_idle_and_rejects_when_all_in_flight() {
    let r = rig("mcp_cap", cfg()).await;
    let owner = fp("key_1");
    let caps = SessionCaps { per_owner: 3 };
    assert_eq!(
        r.sessions.enforce_cap(&owner, caps).await.unwrap(),
        CapOutcome::WithinCap
    );
    let (a, b, c) = (sid(), sid(), sid());
    for (s, seen) in [(&b, 2_000), (&a, 1_000), (&c, 3_000)] {
        create(&r, s, &record("key_1", None, seen)).await;
    }
    let outcome = r.sessions.enforce_cap(&owner, caps).await.unwrap();
    assert_eq!(outcome, CapOutcome::Evicted(vec![a.clone()]));
    assert_eq!(r.sessions.load(&a).await.unwrap(), None);
    assert_eq!(zscore(&r.t, &owner_idx(&r.t, &owner), &a).await, None);
    assert!(r.sessions.load(&b).await.unwrap().is_some());

    let d = sid();
    create(&r, &d, &record("key_1", None, 4_000)).await;
    let home = instance();
    for s in [&b, &c, &d] {
        r.sessions
            .lease_in_flight(s, &home, Duration::from_secs(30))
            .await
            .unwrap();
    }
    assert_eq!(
        r.sessions.enforce_cap(&owner, caps).await.unwrap(),
        CapOutcome::RejectTooMany
    );
    for s in [&b, &c, &d] {
        assert!(r.sessions.load(s).await.unwrap().is_some());
    }
}

#[tokio::test]
async fn concurrent_initialize_overshoot_is_bounded_by_concurrency_window() {
    let r = rig("mcp_overshoot", cfg()).await;
    let owner = fp("key_1");
    let caps = SessionCaps { per_owner: 3 };
    let burst = 10usize;
    let results = join_all((0..burst).map(|i| {
        let r = &r;
        async move {
            r.sessions.enforce_cap(&fp("key_1"), caps).await.unwrap();
            let s = sid();
            let seen = 1_000 + i64::try_from(i).unwrap();
            r.sessions
                .create(&s, &record("key_1", None, seen), b"i")
                .await
                .unwrap();
        }
    }))
    .await;
    assert_eq!(results.len(), burst);
    let held = r.sessions.owner_sessions(&owner, 100).await.unwrap().len();
    assert!(held <= 3 + burst, "held {held}");

    let outcome = r.sessions.enforce_cap(&owner, caps).await.unwrap();
    assert!(matches!(outcome, CapOutcome::Evicted(_)), "{outcome:?}");
    assert_eq!(
        r.sessions.owner_sessions(&owner, 100).await.unwrap().len(),
        2
    );
}

#[tokio::test]
async fn create_succeeds_when_index_zadd_fails_and_logs_warn() {
    let r = rig("mcp_zadd_fail", cfg()).await;
    let s = sid();
    let org = org();
    let rec = record("key_1", Some(org), now_ms());
    raw_cmd(&r.t, &["SET", &owner_idx(&r.t, &rec.owner_fp), "x"]).await;
    raw_cmd(&r.t, &["SET", &org_idx(&r.t, org), "x"]).await;
    let (logs, _guard) = capture_logs();
    r.sessions.create(&s, &rec, b"i").await.unwrap();
    assert!(r.sessions.load(&s).await.unwrap().is_some());
    let text = logs.text();
    assert!(text.contains("WARN"), "{text}");
    assert!(
        text.contains("owner index entry could not be written"),
        "{text}"
    );
    assert!(
        text.contains("organization index entry could not be written"),
        "{text}"
    );
}

#[tokio::test]
async fn session_id_in_logs_is_truncated_to_8_chars() {
    let r = rig("mcp_log_sid", cfg()).await;
    let s = sid();
    let rec = record("key_1", None, now_ms());
    create(&r, &s, &rec).await;
    raw_cmd(&r.t, &["DEL", &owner_idx(&r.t, &rec.owner_fp)]).await;
    raw_cmd(&r.t, &["SET", &owner_idx(&r.t, &rec.owner_fp), "x"]).await;
    let (logs, _guard) = capture_logs();
    r.sessions.terminate(&s).await.unwrap();
    let text = logs.text();
    let prefix: String = s.as_str().chars().take(8).collect();
    assert!(text.contains(&format!("sid={prefix}")), "{text}");
    assert!(
        !text.contains(s.as_str()),
        "the full session id leaked: {text}"
    );
}

#[tokio::test]
async fn global_index_pages_by_cursor_and_filters_dead_sessions() {
    let r = rig("mcp_pages", cfg()).await;
    let (mine, other) = (org(), org());
    let ids: Vec<SessionId> = (0..5).map(|_| sid()).collect();
    for s in &ids {
        create(&r, s, &record("key_1", Some(mine), now_ms())).await;
    }
    let foreign = sid();
    create(&r, &foreign, &record("key_2", Some(other), now_ms())).await;
    raw_cmd(&r.t, &["DEL", &rec_key(&r.t, &ids[1])]).await;

    let mut seen = Vec::new();
    let mut cursor: Option<String> = None;
    let mut pages = 0;
    loop {
        let page = r
            .sessions
            .list_by_org(mine, cursor.as_deref(), 2)
            .await
            .unwrap();
        assert!(page.items.len() <= 2);
        seen.extend(page.items.iter().map(|item| item.sid_prefix.clone()));
        pages += 1;
        assert!(pages < 10);
        match page.next {
            Some(next) => cursor = Some(next),
            None => break,
        }
    }
    let mut expected: Vec<String> = [0, 2, 3, 4]
        .iter()
        .map(|i| ids[*i].as_str().chars().take(8).collect())
        .collect();
    expected.sort();
    seen.sort();
    assert_eq!(seen, expected);
    assert_eq!(zscore(&r.t, &org_idx(&r.t, mine), &ids[1]).await, None);
    assert!(
        zscore(&r.t, &org_idx(&r.t, other), &foreign)
            .await
            .is_some()
    );
    assert_eq!(
        r.sessions.list_by_org(mine, Some("garbage"), 2).await,
        Err(McpStoreError::Corrupt)
    );
    assert_eq!(
        r.sessions.list_by_org(mine, Some("12:bad sid"), 2).await,
        Err(McpStoreError::Corrupt)
    );
}

#[tokio::test]
async fn org_listing_summarizes_each_session_from_its_record_lease_and_owner() {
    let r = rig("mcp_summary", cfg()).await;
    let org = org();
    let s = sid();
    let mut rec = record("key_1", Some(org), 1_793_491_300_000);
    let owner_instance = instance();
    rec.stream_owner = Some(owner_instance);
    create(&r, &s, &rec).await;
    let leaser = instance();
    r.sessions
        .lease_in_flight(&s, &leaser, Duration::from_secs(30))
        .await
        .unwrap();

    let page = r.sessions.list_by_org(org, None, 10).await.unwrap();
    assert_eq!(page.next, None);
    let [item] = page.items.as_slice() else {
        panic!("one session expected");
    };
    assert_eq!(
        item.sid_prefix,
        s.as_str().chars().take(8).collect::<String>()
    );
    assert_eq!(item.client_name.as_deref(), Some("inspector"));
    assert_eq!(item.client_version.as_deref(), Some("1.2"));
    assert_eq!(item.user, rec.meta.user);
    assert_eq!(item.team, rec.meta.team);
    assert_eq!(item.key_alias.as_deref(), Some("ci-key"));
    assert_eq!(item.client_ip, rec.meta.client_ip);
    assert_eq!(item.last_seen, rec.last_seen);
    assert_eq!(item.in_flight, 1);
    let mut expected = vec![owner_instance, leaser];
    expected.sort();
    assert_eq!(item.instance_ids, expected);
}

#[tokio::test]
async fn terminate_removes_record_events_leases_and_both_index_entries() {
    let r = rig("mcp_terminate", cfg()).await;
    let org = org();
    let s = sid();
    let rec = record("key_1", Some(org), now_ms());
    create(&r, &s, &rec).await;
    r.events.bind_stream("st", &s).await.unwrap();
    r.events.append(&s, "st", &event("a")).await.unwrap();
    r.sessions
        .lease_in_flight(&s, &instance(), Duration::from_secs(30))
        .await
        .unwrap();
    r.sessions
        .register_pending(&s, "9", &instance(), Duration::from_secs(30))
        .await
        .unwrap();
    assert!(
        zscore(&r.t, &owner_idx(&r.t, &rec.owner_fp), &s)
            .await
            .is_some()
    );
    assert!(zscore(&r.t, &org_idx(&r.t, org), &s).await.is_some());

    r.sessions.terminate(&s).await.unwrap();
    for part in ["rec", "ev", "lease", "pending", "bind"] {
        assert!(
            !exists(&r.t, &slot_key(&r.t, &s, part)).await,
            "{part} survived"
        );
    }
    assert_eq!(
        zscore(&r.t, &owner_idx(&r.t, &rec.owner_fp), &s).await,
        None
    );
    assert_eq!(zscore(&r.t, &org_idx(&r.t, org), &s).await, None);
    assert_eq!(r.sessions.load(&s).await.unwrap(), None);
    r.sessions.terminate(&s).await.unwrap();
}

#[tokio::test]
async fn ttl_expiry_removes_the_record_and_the_next_read_prunes_the_index() {
    let config = McpRedisConfig {
        idle_ttl: Duration::from_millis(400),
        ..cfg()
    };
    let r = rig("mcp_ttl_index", config).await;
    let org = org();
    let s = sid();
    let rec = record("key_1", Some(org), now_ms());
    create(&r, &s, &rec).await;
    assert!(pttl(&r.t, &org_idx(&r.t, org)).await <= 400);
    assert!(zscore(&r.t, &org_idx(&r.t, org), &s).await.is_some());

    tokio::time::sleep(Duration::from_millis(700)).await;
    assert!(!exists(&r.t, &rec_key(&r.t, &s)).await);
    assert_eq!(r.sessions.load(&s).await.unwrap(), None);
    assert_eq!(
        r.sessions.list_by_org(org, None, 10).await.unwrap().items,
        vec![]
    );
    assert_eq!(zcard(&r.t, &org_idx(&r.t, org)).await, 0);
    assert!(
        r.sessions
            .owner_sessions(&rec.owner_fp, 10)
            .await
            .unwrap()
            .is_empty()
    );
    assert_eq!(zcard(&r.t, &owner_idx(&r.t, &rec.owner_fp)).await, 0);
}

#[tokio::test]
async fn tombstone_makes_load_return_none_until_ttl() {
    let config = McpRedisConfig {
        replay_window: Duration::from_millis(500),
        ..cfg()
    };
    let r = rig("mcp_tomb", config).await;
    let s = sid();
    let rec = record("key_1", None, now_ms());
    create(&r, &s, &rec).await;
    r.sessions.terminate(&s).await.unwrap();
    assert_eq!(r.sessions.load(&s).await.unwrap(), None);
    let tomb = slot_key(&r.t, &s, "tomb");
    assert!(pttl(&r.t, &tomb).await > 0);
    assert_eq!(
        r.sessions.create(&s, &rec, b"i").await,
        Err(McpStoreError::Fenced)
    );
    tokio::time::sleep(Duration::from_millis(800)).await;
    assert!(!exists(&r.t, &tomb).await);
    assert_eq!(r.sessions.load(&s).await.unwrap(), None);
}

#[tokio::test]
async fn pending_server_requests_expire_and_name_their_instance() {
    let r = rig("mcp_pending", cfg()).await;
    let s = sid();
    create(&r, &s, &record("key_1", None, now_ms())).await;
    let home = instance();
    r.sessions
        .register_pending(&s, "elicit-1", &home, Duration::from_millis(300))
        .await
        .unwrap();
    assert_eq!(
        r.sessions.pending_owner(&s, "elicit-1").await.unwrap(),
        Some(home)
    );
    let durable = instance();
    r.sessions
        .register_pending(&s, "durable", &durable, Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(r.sessions.pending_owner(&s, "other").await.unwrap(), None);
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(
        r.sessions.pending_owner(&s, "elicit-1").await.unwrap(),
        None
    );
    assert_eq!(
        r.sessions.pending_owner(&s, "durable").await.unwrap(),
        Some(durable)
    );
}

#[tokio::test]
async fn create_returns_error_when_redis_write_fails() {
    let r = rig("mcp_create_down", cfg()).await;
    let id = r.client.connection_id().await.unwrap();
    kill_client(&r.t, id).await.unwrap();
    let s = sid();
    assert_eq!(
        r.sessions
            .create(&s, &record("key_1", None, now_ms()), b"i")
            .await,
        Err(McpStoreError::Unavailable)
    );
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while r.client.status() != RedisStatus::Up {
        assert!(std::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(r.sessions.load(&s).await.unwrap(), None);
}

async fn bound(r: &Rig, s: &SessionId, stream: &str, method: &str) -> EventId {
    r.events.bind_stream(stream, s).await.unwrap();
    r.events.append(s, stream, &event(method)).await.unwrap()
}

async fn next(stream: &mut litellm_ports::mcp::ReplayStream) -> Option<(EventId, ServerEvent)> {
    tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .unwrap()
        .map(Result::unwrap)
}

#[tokio::test]
async fn append_returns_ids_bound_to_the_session_and_replay_resumes_after_them() {
    let r = rig("mcp_replay", cfg()).await;
    let s = sid();
    create(&r, &s, &record("key_1", None, now_ms())).await;
    let e1 = bound(&r, &s, "st-a", "one").await;
    let e2 = bound(&r, &s, "st-a", "two").await;
    let other = bound(&r, &s, "st-b", "elsewhere").await;
    let e3 = bound(&r, &s, "st-a", "three").await;
    assert_eq!(e1.epoch, 0);
    assert!(decode(&encode(&e1)).is_ok());

    let mut replay = r.events.replay_after(&s, &encode(&e1)).await.unwrap();
    let (id, got) = next(&mut replay).await.unwrap();
    assert_eq!((id, got.method.as_str()), (e2, "two"));
    let (id, got) = next(&mut replay).await.unwrap();
    assert_eq!((id, got.method.as_str()), (e3, "three"));
    assert_ne!(other, e1);
}

#[tokio::test]
async fn replay_rejects_foreign_event_id_before_returning_any_event() {
    let r = rig("mcp_foreign", cfg()).await;
    let (a, b) = (sid(), sid());
    create(&r, &a, &record("key_1", None, now_ms())).await;
    create(&r, &b, &record("key_2", None, now_ms())).await;
    let ida = bound(&r, &a, "st", "a1").await;
    bound(&r, &b, "st", "b1").await;
    let refused = |result: Result<litellm_ports::mcp::ReplayStream, ReplayError>| {
        assert_eq!(result.err(), Some(ReplayError::ForeignOrUnbound));
    };
    refused(r.events.replay_after(&b, &encode(&ida)).await);
    refused(r.events.replay_after(&a, "garbage").await);
    refused(r.events.replay_after(&a, "1-2.0000000000000000").await);

    let unbound = r
        .events
        .append(&a, "never-bound", &event("x"))
        .await
        .unwrap();
    refused(r.events.replay_after(&a, &encode(&unbound)).await);

    r.sessions.terminate(&a).await.unwrap();
    refused(r.events.replay_after(&a, &encode(&ida)).await);
}

#[tokio::test]
async fn replay_outside_window_returns_whole_window_after_one_warning() {
    let r = rig("mcp_window", cfg()).await;
    let s = sid();
    create(&r, &s, &record("key_1", None, now_ms())).await;
    let e1 = bound(&r, &s, "st", "one").await;
    bound(&r, &s, "st", "two").await;
    let stale = EventId {
        stream_seq: "1-0".into(),
        ..e1
    };

    let mut replay = r.events.replay_after(&s, &encode(&stale)).await.unwrap();
    let (id, warning) = next(&mut replay).await.unwrap();
    assert_eq!(id, stale);
    assert_eq!(warning.method, "notifications/message");
    assert_eq!(warning.params["level"], "warning");
    let (_, first) = next(&mut replay).await.unwrap();
    let (_, second) = next(&mut replay).await.unwrap();
    assert_eq!(
        (first.method.as_str(), second.method.as_str()),
        ("one", "two")
    );
}

#[tokio::test]
async fn replay_tails_live_events_until_the_session_ends() {
    let r = rig("mcp_tail", cfg()).await;
    let s = sid();
    create(&r, &s, &record("key_1", None, now_ms())).await;
    let e1 = bound(&r, &s, "st-a", "one").await;
    r.events.bind_stream("st-b", &s).await.unwrap();

    let mut replay = r.events.replay_after(&s, &encode(&e1)).await.unwrap();
    let events = r.events.clone();
    let writer_sid = s.clone();
    let writer = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(300)).await;
        events
            .append(&writer_sid, "st-b", &event("foreign-stream"))
            .await
            .unwrap();
        events
            .append(&writer_sid, "st-a", &event("live"))
            .await
            .unwrap()
    });
    let (id, got) = next(&mut replay).await.unwrap();
    assert_eq!(got.method, "live");
    assert_eq!(id, writer.await.unwrap());

    r.sessions.terminate(&s).await.unwrap();
    assert!(next(&mut replay).await.is_none());
}

#[tokio::test]
async fn append_trims_with_maxlen_and_sets_ttl_to_replay_window() {
    let config = McpRedisConfig {
        max_stream_len: 10,
        replay_window: Duration::from_secs(45),
        ..cfg()
    };
    let r = rig("mcp_trim", config).await;
    let s = sid();
    create(&r, &s, &record("key_1", None, now_ms())).await;
    for i in 0..350 {
        r.events
            .append(&s, "st", &event(&format!("e{i}")))
            .await
            .unwrap();
    }
    let mut conn = r.t.connection().await.unwrap();
    let len: i64 = redis::cmd("XLEN")
        .arg(slot_key(&r.t, &s, "ev"))
        .query_async(&mut conn)
        .await
        .unwrap();
    assert!((10..350).contains(&len), "len {len}");
    let ttl = pttl(&r.t, &slot_key(&r.t, &s, "ev")).await;
    assert!(ttl > 40_000 && ttl <= 45_000, "ttl {ttl}");
}

#[tokio::test]
async fn debug_never_prints_event_or_session_payloads() {
    let r = rig("mcp_debug", cfg()).await;
    let marker = "PAYLOAD-MARKER";
    let ev = ServerEvent {
        method: "notifications/x".into(),
        params: json!({"secret": marker}),
    };
    let msg = InstanceMsg::ClientResponse {
        sid: sid(),
        rpc_id: "1".into(),
        body: json!({"secret": marker}),
    };
    for shown in [
        format!("{ev:?}"),
        format!("{msg:?}"),
        format!("{:?}", r.sessions),
        format!("{:?}", r.events),
    ] {
        assert!(!shown.contains(marker), "{shown}");
    }
}

fn cluster_client(urls: Vec<String>, t: &TestRedis) -> RedisClient {
    let mut config = RedisConfig::new(RedisMode::Cluster {
        urls: urls.into_iter().map(SecretValue::new).collect(),
    });
    config.key_prefix = t.prefix().to_owned();
    RedisClient::connect_lazy(config)
}

async fn cluster_rig(case: &str, urls: Vec<String>) -> Rig {
    let t = TestRedis::new(case).unwrap();
    let client = cluster_client(urls, &t);
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while client.status() != RedisStatus::Up {
        assert!(
            std::time::Instant::now() < deadline,
            "cluster client never came up"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let keys = KeySpace::new(t.prefix());
    Rig {
        sessions: RedisMcpSessions::new(client.clone(), keys.clone(), cfg()),
        events: RedisMcpEvents::new(client.clone(), keys, cfg(), TAG_KEY),
        client,
        t,
    }
}

fn cluster_urls(case: &str) -> Option<Vec<String>> {
    let vars = require(case, &["LITELLM_TEST_REDIS_CLUSTER_URLS"]).unwrap()?;
    Some(
        vars["LITELLM_TEST_REDIS_CLUSTER_URLS"]
            .split(',')
            .map(|url| url.trim().to_owned())
            .collect(),
    )
}

#[tokio::test]
async fn cluster_claim_publish_and_index_steps_do_not_crossslot() {
    let Some(urls) =
        cluster_urls("infra_redis::mcp::cluster_claim_publish_and_index_steps_do_not_crossslot")
    else {
        return;
    };
    let r = cluster_rig("mcp_cluster_claim", urls).await;
    let org = org();
    let s = sid();
    let rec = record("key_1", Some(org), now_ms());
    create(&r, &s, &rec).await;
    let (old, new) = (instance(), instance());
    r.sessions.claim_stream(&s, &old).await.unwrap();
    let mut heard = r.events.subscribe_instance(&old).await.unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    let claim = r.sessions.claim_stream(&s, &new).await.unwrap();
    r.events
        .publish_instance(
            &claim.previous_owner.unwrap(),
            &InstanceMsg::Revoke {
                sid: s.clone(),
                epoch: claim.epoch,
            },
        )
        .await
        .unwrap();
    let msg = tokio::time::timeout(Duration::from_secs(5), heard.next())
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(msg, InstanceMsg::Revoke { .. }));
    assert_eq!(
        r.sessions
            .list_by_org(org, None, 5)
            .await
            .unwrap()
            .items
            .len(),
        1
    );
}

#[tokio::test]
async fn cluster_create_append_and_enforce_cap_run_on_three_slots() {
    let Some(urls) =
        cluster_urls("infra_redis::mcp::cluster_create_append_and_enforce_cap_run_on_three_slots")
    else {
        return;
    };
    let r = cluster_rig("mcp_cluster_three", urls).await;
    let org = org();
    let s = sid();
    let rec = record("key_1", Some(org), now_ms());
    create(&r, &s, &rec).await;
    r.events.bind_stream("st", &s).await.unwrap();
    let id = r.events.append(&s, "st", &event("a")).await.unwrap();
    assert_eq!(
        r.sessions
            .enforce_cap(&rec.owner_fp, SessionCaps { per_owner: 1 })
            .await
            .unwrap(),
        CapOutcome::Evicted(vec![s.clone()])
    );
    assert_eq!(id.epoch, 0);
}

#[tokio::test]
async fn org_listing_never_shows_a_session_of_another_org() {
    let r = rig("mcp_cross_org", cfg()).await;
    let (mine, other) = (org(), org());
    let intruder = sid();
    create(&r, &intruder, &record("key_2", Some(other), now_ms())).await;
    let own = sid();
    create(&r, &own, &record("key_1", Some(mine), now_ms())).await;
    raw_cmd(
        &r.t,
        &["ZADD", &org_idx(&r.t, mine), "1", intruder.as_str()],
    )
    .await;

    let page = r.sessions.list_by_org(mine, None, 10).await.unwrap();
    let prefixes: Vec<_> = page
        .items
        .iter()
        .map(|item| item.sid_prefix.clone())
        .collect();
    assert_eq!(
        prefixes,
        vec![own.as_str().chars().take(8).collect::<String>()]
    );
    assert_eq!(zscore(&r.t, &org_idx(&r.t, mine), &intruder).await, None);
    assert!(
        zscore(&r.t, &org_idx(&r.t, other), &intruder)
            .await
            .is_some()
    );
}

#[tokio::test]
async fn embedding_index_upserts_by_key_and_returns_top_k_best_first_within_scope() {
    use litellm_infra_redis::RedisEmbeddingIndex;
    use litellm_ports::mcp::{EmbeddingIndex, EmbeddingIndexError};

    let r = rig("emb_index", cfg()).await;
    let index = RedisEmbeddingIndex::new(
        r.client.clone(),
        KeySpace::new(r.t.prefix()),
        Duration::from_secs(60),
    );
    index.upsert("m1/a", &[1.0, 0.0]).await.unwrap();
    index.upsert("m1/b", &[0.9, 0.1]).await.unwrap();
    index.upsert("m1/c", &[0.0, 1.0]).await.unwrap();
    index.upsert("m2/z", &[1.0, 0.0]).await.unwrap();

    let top = index.top_k(&[1.0, 0.0], 2, "m1").await.unwrap();
    let keys: Vec<&str> = top.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(keys, ["m1/a", "m1/b"]);
    assert!(top[0].1 > top[1].1);

    index.upsert("m1/a", &[0.0, 1.0]).await.unwrap();
    let top = index.top_k(&[1.0, 0.0], 1, "m1").await.unwrap();
    assert_eq!(top[0].0, "m1/b", "an upsert replaces the vector of its key");

    assert!(
        index
            .top_k(&[1.0, 0.0], 5, "empty")
            .await
            .unwrap()
            .is_empty()
    );
    assert!(
        index
            .top_k(&[1.0, 0.0, 0.0], 5, "m1")
            .await
            .unwrap()
            .is_empty(),
        "vectors of another length are not comparable"
    );
    assert_eq!(
        index.upsert("no-scope", &[1.0]).await,
        Err(EmbeddingIndexError::InvalidKey)
    );
    assert_eq!(
        index.upsert("m1/x", &[f32::NAN]).await,
        Err(EmbeddingIndexError::InvalidVector)
    );
}

#[tokio::test]
async fn subscription_set_is_kept_with_the_session_and_is_gone_with_it() {
    use litellm_ports::mcp::McpSubscriptions;
    let r = rig("mcp_subscriptions", cfg()).await;
    let s = sid();
    let other = sid();
    create(&r, &s, &record("key_1", None, now_ms())).await;
    create(&r, &other, &record("key_2", None, now_ms())).await;
    let (a, b) = (McpServerId::new(Ulid::new()), McpServerId::new(Ulid::new()));
    r.sessions.add(&s, a, "file:///one").await.unwrap();
    r.sessions.add(&s, a, "file:///one").await.unwrap();
    r.sessions
        .add(&s, b, "file:///two|with|bars")
        .await
        .unwrap();
    let mut held = r.sessions.list(&s).await.unwrap();
    held.sort();
    let mut expected = vec![
        (a, "file:///one".to_owned()),
        (b, "file:///two|with|bars".to_owned()),
    ];
    expected.sort();
    assert_eq!(held, expected);
    // Another session never sees them.
    assert!(r.sessions.list(&other).await.unwrap().is_empty());
    r.sessions.remove(&s, a, "file:///one").await.unwrap();
    assert_eq!(
        r.sessions.list(&s).await.unwrap(),
        vec![(b, "file:///two|with|bars".to_owned())]
    );
    // The set outlives nothing: a terminated session lists none and takes none.
    r.sessions.terminate(&s).await.unwrap();
    assert!(r.sessions.list(&s).await.unwrap().is_empty());
    assert_eq!(
        r.sessions.add(&s, a, "file:///three").await,
        Err(McpStoreError::Fenced)
    );
}
