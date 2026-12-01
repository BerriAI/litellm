//! The request log writer over real PostgreSQL (plan P10 Task 28; design §8.26.3).

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::Mutex;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::request_log::RequestLogQueue;
use litellm_domain::alerting::AlertType;
use litellm_domain::ids::TeamId;
use litellm_domain::request_log::{Outcome, RequestLogRecord, RollupAccumulator};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::request_log::{RequestLogWriter, WriterConfig};
use litellm_ports::alerting::{AlertWriteError, OpsAlert, OpsAlertWriter};
use litellm_ports::blob::{ChunkSealer, SealFailure};
use litellm_ports::request_log::{BodyPayload, DropReason, RequestLogMetrics, RequestLogSink};
use litellm_test_suite::pg::TestDb;
use sqlx::PgPool;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

#[derive(Default)]
struct Metrics {
    written: std::sync::atomic::AtomicU64,
    failed: std::sync::atomic::AtomicU64,
    full: std::sync::atomic::AtomicU64,
    shutdown: std::sync::atomic::AtomicU64,
}

impl RequestLogMetrics for Metrics {
    fn dropped(&self, reason: DropReason, n: u64) {
        let c = match reason {
            DropReason::QueueFull => &self.full,
            DropReason::WriteFailed => &self.failed,
            DropReason::Shutdown => &self.shutdown,
        };
        c.fetch_add(n, Ordering::SeqCst);
    }

    fn written(&self, rows: u64) {
        self.written.fetch_add(rows, Ordering::SeqCst);
    }

    fn queue_depth(&self, _: usize) {}
}

#[derive(Default)]
struct Alerts(Mutex<Vec<OpsAlert>>);

impl OpsAlertWriter for Alerts {
    fn emit<'a>(&'a self, a: &'a OpsAlert) -> BoxFuture<'a, Result<(), AlertWriteError>> {
        self.0.lock().expect("alerts").push(a.clone());
        Box::pin(std::future::ready(Ok(())))
    }
}

/// A reversible byte mask: the writer must hand it the plaintext and store what it returns.
struct Mask;

impl ChunkSealer for Mask {
    fn seal<'a>(&'a self, _: TeamId, aad: &'a [u8], plain: &'a [u8]) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        let mut out = aad.len().to_be_bytes().to_vec();
        out.extend(plain.iter().map(|b| b ^ 0x5a));
        Box::pin(std::future::ready(Ok(out)))
    }

    fn open<'a>(&'a self, _: TeamId, _: &'a [u8], sealed: &'a [u8]) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        let plain = sealed[8..].iter().map(|b| b ^ 0x5a).collect();
        Box::pin(std::future::ready(Ok(plain)))
    }
}

fn fast() -> WriterConfig {
    WriterConfig {
        batch_interval: Duration::from_millis(50),
        batch_rows: 3,
        rollup_interval: Duration::from_millis(100),
        statement_timeout: Duration::from_millis(300),
        retries: 2,
        backoff_base: Duration::from_millis(20),
        alert_after: Duration::from_millis(150),
        shutdown_grace: Duration::from_secs(5),
    }
}

struct Rig {
    _db: TestDb,
    pool: PgPool,
    metrics: Arc<Metrics>,
    alerts: Arc<Alerts>,
    sink: litellm_app::request_log::QueueSink,
    stop: CancellationToken,
    task: tokio::task::JoinHandle<()>,
}

async fn rig(case: &str, capacity: usize, cfg: WriterConfig) -> Rig {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let metrics = Arc::new(Metrics::default());
    let alerts = Arc::new(Alerts::default());
    let rollups = Arc::new(RollupAccumulator::new());
    let (sink, rx) = RequestLogQueue::new(capacity, metrics.clone(), rollups.clone());
    let writer = RequestLogWriter::new(
        pool.clone(),
        Arc::new(Mask),
        metrics.clone(),
        rollups.clone(),
        alerts.clone(),
    );
    let stop = CancellationToken::new();
    let task = tokio::spawn(writer.run(rx, cfg, stop.clone()));
    Rig { _db: db, pool, metrics, alerts, sink, stop, task }
}

fn record(outcome: Outcome, status: u16) -> RequestLogRecord {
    let now = jiff::Timestamp::now();
    RequestLogRecord {
        request_id: litellm_domain::ids::RequestId::from_ulid(Ulid::new()),
        started_at: now,
        ended_at: now.checked_add(jiff::SignedDuration::from_millis(12)).unwrap(),
        ttft_ms: Some(3),
        instance_id: Some(uuid::Uuid::from_u128(7)),
        surface: litellm_domain::request_log::Surface::Inference,
        route_family: litellm_domain::request_log::RouteFamily::new("chat").unwrap(),
        http_status: status,
        outcome,
        error_code: (status >= 400).then(|| "upstream_failed".to_owned()),
        error_message: (status >= 400).then(|| "boom".to_owned()),
        upstream_status: (status >= 500).then_some(502),
        key_id: None,
        key_prefix: None,
        org_id: None,
        team_id: None,
        project_id: None,
        user_id: None,
        service_account_id: None,
        end_user_id: None,
        agent_id: None,
        client_ip: Some("10.2.3.4".parse().unwrap()),
        user_agent: Some("claude-code/2".to_owned()),
        session_id: Some("s-1".to_owned()),
        tags: vec!["a".to_owned(), "b".to_owned()],
        requested_model: Some("gpt".to_owned()),
        requested_group_id: None,
        served_group_id: None,
        deployment_id: None,
        provider: Some("openai".to_owned()),
        attempts: 2,
        fallback_used: true,
        cache_hit: false,
        stream: true,
        usage_summary: None,
        cost_display: Some(litellm_domain::money::Money::new(rust_decimal::Decimal::new(125, 2))),
        trace_id: Some("0af7651916cd43dd8448eb211c80319c".to_owned()),
        mcp_server_id: None,
        tool_name: None,
        guardrails: vec![],
        body_stored: false,
        sample_weight: 1,
    }
}

async fn wait_for<F: std::future::Future<Output = bool>>(mut check: impl FnMut() -> F) {
    for _ in 0..200 {
        if check().await {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("the condition did not come true in time");
}

async fn rows(pool: &PgPool) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM request_logs"#).fetch_one(pool).await.unwrap()
}

#[tokio::test]
async fn batches_by_interval_or_rows_and_inserts_every_column() {
    let r = rig("rl_writer_columns", 100, fast()).await;
    let sent = record(Outcome::UpstreamError, 502);
    r.sink.try_record(sent.clone(), None);
    for _ in 0..4 {
        r.sink.try_record(record(Outcome::Success, 200), None);
    }
    wait_for(|| async { rows(&r.pool).await == 5 }).await;
    let row = sqlx::query!(
        r#"SELECT surface, route_family, http_status, outcome, error_code, error_message, upstream_status,
                  host(client_ip) AS "ip", user_agent, session_id, tags, requested_model, provider, attempts,
                  fallback_used, cache_hit, stream, cost_display, trace_id, duration_ms, ttft_ms,
                  sample_weight, body_stored, instance_id
             FROM request_logs WHERE request_id = $1"#,
        sent.request_id.to_string()
    )
    .fetch_one(&r.pool)
    .await
    .unwrap();
    assert_eq!(
        (row.surface.as_str(), row.route_family.as_str(), row.http_status, row.outcome.as_str()),
        ("inference", "chat", Some(502), "upstream_error")
    );
    assert_eq!(row.error_code.as_deref(), Some("upstream_failed"));
    assert_eq!(row.upstream_status, Some(502));
    assert_eq!(row.ip.as_deref(), Some("10.2.3.4"));
    assert_eq!(row.tags, Some(vec!["a".to_owned(), "b".to_owned()]));
    assert_eq!((row.attempts, row.fallback_used, row.stream), (Some(2), Some(true), Some(true)));
    assert_eq!(row.cost_display, Some(rust_decimal::Decimal::new(125, 2)));
    assert_eq!((row.duration_ms, row.ttft_ms, row.sample_weight, row.body_stored), (Some(12), Some(3), 1, false));
    assert_eq!(row.instance_id, Some(uuid::Uuid::from_u128(7)));
    assert_eq!(r.metrics.written.load(Ordering::SeqCst), 5);
    r.stop.cancel();
    r.task.await.unwrap();
}

#[tokio::test]
async fn bodies_are_sealed_before_they_are_stored() {
    let r = rig("rl_writer_bodies", 10, fast()).await;
    let team = TeamId::new(Ulid::new());
    let mut rec = record(Outcome::Success, 200);
    rec.body_stored = true;
    let id = rec.request_id.to_string();
    r.sink.try_record(
        rec,
        Some(BodyPayload {
            team_id: team,
            request: b"the question".to_vec(),
            response: b"the answer".to_vec(),
            upstream_request: None,
            truncated: true,
            redactions: serde_json::json!({"hits": 1}),
        }),
    );
    wait_for(|| async { rows(&r.pool).await == 1 }).await;
    let body = sqlx::query!(
        "SELECT team_id, dek_id, request_body, response_body, upstream_request, truncated FROM request_log_bodies WHERE request_id = $1",
        id
    )
    .fetch_one(&r.pool)
    .await
    .unwrap();
    assert_eq!(body.team_id, to_uuid(team.ulid()));
    assert_ne!(body.request_body.as_deref(), Some(b"the question".as_slice()));
    let plain = Mask
        .open(team, b"", body.request_body.as_deref().unwrap())
        .await
        .unwrap();
    assert_eq!(plain, b"the question");
    assert!(body.upstream_request.is_none() && body.truncated);
    assert_eq!(body.dek_id, "team");
    r.stop.cancel();
    r.task.await.unwrap();
}

#[tokio::test]
async fn rollups_flush_on_a_timer_and_stay_exact_when_details_are_dropped() {
    // A queue of one: most details are dropped, the counts are not.
    let r = rig("rl_writer_rollups", 1, fast()).await;
    for _ in 0..20 {
        r.sink.try_record(record(Outcome::Success, 200), None);
    }
    wait_for(|| async {
        sqlx::query_scalar!(r#"SELECT COALESCE(sum(requests), 0)::bigint AS "n!" FROM request_rollups"#)
            .fetch_one(&r.pool)
            .await
            .unwrap()
            == 20
    })
    .await;
    assert!(rows(&r.pool).await < 20);
    assert!(r.metrics.full.load(Ordering::SeqCst) > 0);
    r.stop.cancel();
    r.task.await.unwrap();
}

#[tokio::test]
async fn rollup_upsert_adds_to_an_existing_row_from_two_writers() {
    let a = rig("rl_writer_two", 10, fast()).await;
    let timeout = Duration::from_secs(5);
    let one = RollupAccumulator::new();
    for _ in 0..3 {
        one.add(&record(Outcome::Success, 200));
    }
    let two = RollupAccumulator::new();
    for _ in 0..4 {
        two.add(&record(Outcome::Success, 200));
    }
    litellm_infra_postgres::request_log::writer::flush_now(&a.pool, &one.drain(), timeout)
        .await
        .unwrap();
    litellm_infra_postgres::request_log::writer::flush_now(&a.pool, &two.drain(), timeout)
        .await
        .unwrap();
    let n = sqlx::query_scalar!(r#"SELECT sum(requests)::bigint AS "n!" FROM request_rollups"#)
        .fetch_one(&a.pool)
        .await
        .unwrap();
    assert_eq!(n, 7);
    let keys = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM request_rollups"#)
        .fetch_one(&a.pool)
        .await
        .unwrap();
    assert_eq!(keys, 1, "the same dimensions are one row");
    a.stop.cancel();
    a.task.await.unwrap();
}

#[tokio::test]
async fn a_locked_table_retries_then_drops_counts_and_alerts_once_per_window() {
    let r = rig("rl_writer_locked", 10, fast()).await;
    let mut blocker = r.pool.begin().await.unwrap();
    sqlx::query("LOCK TABLE request_logs IN ACCESS EXCLUSIVE MODE")
        .execute(&mut *blocker)
        .await
        .unwrap();
    r.sink.try_record(record(Outcome::Success, 200), None);
    wait_for(|| async { r.metrics.failed.load(Ordering::SeqCst) == 1 }).await;
    assert_eq!(r.metrics.written.load(Ordering::SeqCst), 0);
    // Keep failing past the window: one alert per window, not one per batch.
    for _ in 0..3 {
        r.sink.try_record(record(Outcome::Success, 200), None);
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let alerts = r.alerts.0.lock().unwrap().clone();
    assert!(!alerts.is_empty());
    assert!(alerts.iter().all(|a| a.alert_type == AlertType::RequestLogWriteFailing));
    assert!(alerts.len() <= 3, "at most one per 150 ms window over about 700 ms");
    blocker.rollback().await.unwrap();
    r.stop.cancel();
    r.task.await.unwrap();
}

#[tokio::test]
async fn shutdown_flushes_rollups_then_details() {
    let mut cfg = fast();
    cfg.batch_interval = Duration::from_secs(30);
    cfg.batch_rows = 10_000;
    cfg.rollup_interval = Duration::from_secs(3_600);
    let r = rig("rl_writer_shutdown", 100, cfg).await;
    for _ in 0..4 {
        r.sink.try_record(record(Outcome::Success, 200), None);
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    r.stop.cancel();
    r.task.await.unwrap();
    assert_eq!(rows(&r.pool).await, 4);
    let n = sqlx::query_scalar!(r#"SELECT COALESCE(sum(requests), 0)::bigint AS "n!" FROM request_rollups"#)
        .fetch_one(&r.pool)
        .await
        .unwrap();
    assert_eq!(n, 4);
    assert_eq!(r.metrics.shutdown.load(Ordering::SeqCst), 0);
}
