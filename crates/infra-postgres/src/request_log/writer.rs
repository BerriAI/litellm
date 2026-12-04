//! The single writer of the request log (design §8.26.3): one task per instance takes records off
//! the bounded queue and writes them in batches, sealed bodies beside them, and flushes the rollup
//! tally on a timer. Every write is `synchronous_commit = off` on its own pool, retried with
//! backoff, and dropped (counted) when it keeps failing; nothing here can reach the request path.

use std::sync::Arc;
use std::time::Duration;

use litellm_domain::alerting::{AlertType, Level};
use litellm_domain::request_log::{Drained, RequestLogRecord, RollupAccumulator};
use litellm_ports::alerting::{OpsAlert, OpsAlertWriter};
use litellm_ports::blob::ChunkSealer;
use litellm_ports::request_log::{DropReason, Queued, RecordSource, RequestLogMetrics};
use sqlx::{PgConnection, PgPool};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use super::rollup::flush_rollups;

/// The label stored in `request_log_bodies.dek_id`: bodies are sealed under the team's data key,
/// whichever KEK wraps it.
const BODY_DEK_LABEL: &str = "team";

#[derive(Debug, Clone)]
pub struct WriterConfig {
    /// A batch is written this long after its first record arrived.
    pub batch_interval: Duration,
    /// A batch is written as soon as it holds this many records.
    pub batch_rows: usize,
    pub rollup_interval: Duration,
    pub statement_timeout: Duration,
    /// How many times a failed batch is retried before it is dropped.
    pub retries: u32,
    pub backoff_base: Duration,
    /// Writes failing for this long raise `request_log_write_failing`, once per window.
    pub alert_after: Duration,
    /// How long after shutdown the writer may keep flushing.
    pub shutdown_grace: Duration,
}

impl Default for WriterConfig {
    fn default() -> WriterConfig {
        WriterConfig {
            batch_interval: Duration::from_millis(500),
            batch_rows: 2_000,
            rollup_interval: Duration::from_secs(10),
            statement_timeout: Duration::from_secs(5),
            retries: 3,
            backoff_base: Duration::from_millis(200),
            alert_after: Duration::from_secs(60),
            shutdown_grace: Duration::from_secs(10),
        }
    }
}

pub struct RequestLogWriter {
    pool: PgPool,
    sealer: Arc<dyn ChunkSealer>,
    metrics: Arc<dyn RequestLogMetrics>,
    rollups: Arc<RollupAccumulator>,
    alerts: Arc<dyn OpsAlertWriter>,
}

/// Failure bookkeeping of the alert: when writes started failing and when the last alert went out.
#[derive(Default)]
struct Health {
    failing_since: Option<Instant>,
    alerted_at: Option<Instant>,
}

impl RequestLogWriter {
    pub fn new(
        pool: PgPool,
        sealer: Arc<dyn ChunkSealer>,
        metrics: Arc<dyn RequestLogMetrics>,
        rollups: Arc<RollupAccumulator>,
        alerts: Arc<dyn OpsAlertWriter>,
    ) -> RequestLogWriter {
        RequestLogWriter {
            pool,
            sealer,
            metrics,
            rollups,
            alerts,
        }
    }

    /// Runs until `shutdown`, then flushes the rollups and the queue within `shutdown_grace`.
    pub async fn run(
        self,
        mut rx: impl RecordSource,
        cfg: WriterConfig,
        shutdown: CancellationToken,
    ) {
        let mut health = Health::default();
        let mut rollup_tick = tokio::time::interval(cfg.rollup_interval);
        rollup_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut batch: Vec<Queued> = Vec::new();
        loop {
            tokio::select! {
                () = shutdown.cancelled() => break,
                _ = rollup_tick.tick() => self.flush_rollups_once(&cfg, &mut health).await,
                first = rx.recv() => {
                    let Some(first) = first else { break };
                    batch.push(first);
                    self.fill(&mut batch, &mut rx, &cfg, &shutdown).await;
                    self.write_batch(std::mem::take(&mut batch), &cfg, &mut health).await;
                }
            }
        }
        self.drain_on_shutdown(&mut rx, batch, &cfg, &mut health)
            .await;
    }

    /// Collects more records until the batch is full, its interval has passed or the shutdown
    /// begins; the caller writes what was collected, so a batch in flight is never held back.
    async fn fill(
        &self,
        batch: &mut Vec<Queued>,
        rx: &mut impl RecordSource,
        cfg: &WriterConfig,
        shutdown: &CancellationToken,
    ) {
        let deadline = Instant::now() + cfg.batch_interval;
        while batch.len() < cfg.batch_rows {
            tokio::select! {
                () = shutdown.cancelled() => break,
                next = tokio::time::timeout_at(deadline, rx.recv()) => match next {
                    Ok(Some(next)) => batch.push(next),
                    Ok(None) | Err(_) => break,
                },
            }
        }
    }

    async fn drain_on_shutdown(
        &self,
        rx: &mut impl RecordSource,
        mut batch: Vec<Queued>,
        cfg: &WriterConfig,
        health: &mut Health,
    ) {
        let deadline = Instant::now() + cfg.shutdown_grace;
        // The rollups come first: they are the exact part of the log.
        if tokio::time::timeout_at(deadline, self.flush_rollups_once(cfg, health))
            .await
            .is_err()
        {
            tracing::warn!(event = "request_log_rollup_flush_timed_out_on_shutdown");
        }
        while let Some(next) = rx.try_recv() {
            batch.push(next);
        }
        let mut dropped = 0u64;
        while !batch.is_empty() {
            let rest = batch.split_off(batch.len().min(cfg.batch_rows));
            let chunk = std::mem::replace(&mut batch, rest);
            let rows = chunk.len() as u64;
            if tokio::time::timeout_at(deadline, self.write_batch(chunk, cfg, health))
                .await
                .is_err()
            {
                dropped += rows;
            }
        }
        let left = rx.len() as u64;
        dropped += left;
        if dropped > 0 {
            self.metrics.dropped(DropReason::Shutdown, dropped);
        }
    }

    async fn flush_rollups_once(&self, cfg: &WriterConfig, health: &mut Health) {
        let drained = self.rollups.drain();
        if drained.is_empty() {
            return;
        }
        match flush_rollups(&self.pool, &drained, cfg.statement_timeout).await {
            Ok(()) => health.failing_since = None,
            Err(error) => {
                tracing::warn!(event = "request_log_rollup_flush_failed", %error);
                self.rollups.restore(drained);
                self.note_failure(cfg, health).await;
            }
        }
    }

    /// Writes `batch` with retries; a batch that keeps failing is dropped and counted.
    async fn write_batch(&self, batch: Vec<Queued>, cfg: &WriterConfig, health: &mut Health) {
        if batch.is_empty() {
            return;
        }
        let sealed = self.seal_bodies(batch).await;
        let rows = sealed.len() as u64;
        let mut attempt = 0u32;
        loop {
            match self.insert(&sealed, cfg).await {
                Ok(()) => {
                    health.failing_since = None;
                    self.metrics.written(rows);
                    return;
                }
                Err(error) => {
                    tracing::warn!(event = "request_log_write_failed", attempt, %error);
                    self.note_failure(cfg, health).await;
                    if attempt >= cfg.retries {
                        self.metrics.dropped(DropReason::WriteFailed, rows);
                        return;
                    }
                    tokio::time::sleep(cfg.backoff_base * 2u32.saturating_pow(attempt)).await;
                    attempt += 1;
                }
            }
        }
    }

    /// Starts the failure clock and raises the alert once writes have failed for `alert_after`,
    /// at most once per such window.
    async fn note_failure(&self, cfg: &WriterConfig, health: &mut Health) {
        let now = Instant::now();
        let since = *health.failing_since.get_or_insert(now);
        let due = now.duration_since(since) >= cfg.alert_after
            && health
                .alerted_at
                .is_none_or(|at| now.duration_since(at) >= cfg.alert_after);
        if !due {
            return;
        }
        health.alerted_at = Some(now);
        let alert = OpsAlert {
            alert_type: AlertType::RequestLogWriteFailing,
            level: Level::High,
            org: None,
            summary: "the request log writer has been failing".to_owned(),
            detail: serde_json::json!({ "failing_for_s": now.duration_since(since).as_secs() }),
        };
        if let Err(error) = self.alerts.emit(&alert).await {
            tracing::error!(event = "request_log_alert_failed", %error);
        }
    }

    /// Seals every body under its team's key; a body that cannot be sealed is not kept and its
    /// row says so.
    async fn seal_bodies(&self, batch: Vec<Queued>) -> Vec<Sealed> {
        let mut out = Vec::with_capacity(batch.len());
        for Queued { mut record, body } in batch {
            let mut sealed = None;
            if let Some(body) = body {
                let id = record.request_id.to_string();
                let seal = |part: &'static str, plain: Vec<u8>| {
                    let aad = format!("request_log:{id}:{part}");
                    let sealer = Arc::clone(&self.sealer);
                    let team = body.team_id;
                    async move { sealer.seal(team, aad.as_bytes(), &plain).await }
                };
                let request = seal("request", body.request.clone()).await;
                let response = seal("response", body.response.clone()).await;
                let upstream = match body.upstream_request.clone() {
                    Some(plain) => seal("upstream", plain).await.map(Some),
                    None => Ok(None),
                };
                match (request, response, upstream) {
                    (Ok(request), Ok(response), Ok(upstream)) => {
                        sealed = Some(SealedRow {
                            team: body.team_id.to_string(),
                            request,
                            response,
                            upstream,
                            truncated: body.truncated,
                            redactions: body.redactions.to_string(),
                        });
                    }
                    _ => {
                        tracing::warn!(event = "request_log_body_not_sealed", request_id = %id);
                        record.body_stored = false;
                    }
                }
            } else {
                record.body_stored = false;
            }
            out.push(Sealed {
                record,
                body: sealed,
            });
        }
        out
    }

    async fn insert(&self, rows: &[Sealed], cfg: &WriterConfig) -> Result<(), sqlx::Error> {
        let mut tx = self.pool.begin().await?;
        sqlx::query!("SET LOCAL synchronous_commit = off")
            .execute(&mut *tx)
            .await?;
        sqlx::query_scalar!(
            "SELECT set_config('statement_timeout', $1, true)",
            format!("{}ms", cfg.statement_timeout.as_millis().max(1))
        )
        .fetch_one(&mut *tx)
        .await?;
        insert_details(&mut tx, rows).await?;
        insert_bodies(&mut tx, rows).await?;
        tx.commit().await
    }
}

struct SealedRow {
    team: String,
    request: Vec<u8>,
    response: Vec<u8>,
    upstream: Option<Vec<u8>>,
    truncated: bool,
    redactions: String,
}

struct Sealed {
    record: RequestLogRecord,
    body: Option<SealedRow>,
}

fn opt<T: ToString>(v: Option<T>) -> String {
    v.map(|v| v.to_string()).unwrap_or_default()
}

fn micros(ts: jiff::Timestamp) -> i64 {
    ts.as_microsecond()
}

fn uuid_text<I>(id: Option<I>) -> String
where
    I: Into<ulid::Ulid>,
{
    id.map(|i| crate::ids::to_uuid(i.into()).to_string())
        .unwrap_or_default()
}

macro_rules! uuid_of {
    ($rows:expr, $field:ident) => {
        $rows
            .iter()
            .map(|s| uuid_text(s.record.$field.map(|i| i.ulid())))
            .collect::<Vec<String>>()
    };
}

/// One statement for the whole batch: the columns travel as parallel arrays and a missing value
/// as its empty form (`NULLIF`), so the statement is static and the macro checks it.
async fn insert_details(conn: &mut PgConnection, rows: &[Sealed]) -> Result<(), sqlx::Error> {
    let col = |f: &dyn Fn(&RequestLogRecord) -> String| -> Vec<String> {
        rows.iter().map(|s| f(&s.record)).collect()
    };
    let num = |f: &dyn Fn(&RequestLogRecord) -> i32| -> Vec<i32> {
        rows.iter().map(|s| f(&s.record)).collect()
    };
    let flag = |f: &dyn Fn(&RequestLogRecord) -> bool| -> Vec<bool> {
        rows.iter().map(|s| f(&s.record)).collect()
    };
    let request_id = col(&|r| r.request_id.to_string());
    let started = rows
        .iter()
        .map(|s| micros(s.record.started_at))
        .collect::<Vec<i64>>();
    let ended = rows
        .iter()
        .map(|s| micros(s.record.ended_at))
        .collect::<Vec<i64>>();
    let duration = num(&|r| i32::try_from(r.duration_ms()).unwrap_or(i32::MAX));
    let ttft = num(&|r| {
        r.ttft_ms
            .map_or(-1, |t| i32::try_from(t).unwrap_or(i32::MAX))
    });
    let instance = col(&|r| opt(r.instance_id));
    let surface = col(&|r| r.surface.name().to_owned());
    let family = col(&|r| r.route_family.as_str().to_owned());
    let status = num(&|r| i32::from(r.http_status));
    let outcome = col(&|r| r.outcome.name().to_owned());
    let error_code = col(&|r| r.error_code.clone().unwrap_or_default());
    let error_message = col(&|r| r.error_message.clone().unwrap_or_default());
    let upstream_status = num(&|r| r.upstream_status.map_or(-1, i32::from));
    let key_id = uuid_of!(rows, key_id);
    let key_prefix = col(&|r| r.key_prefix.clone().unwrap_or_default());
    let org_id = uuid_of!(rows, org_id);
    let team_id = uuid_of!(rows, team_id);
    let project_id = uuid_of!(rows, project_id);
    let user_id = uuid_of!(rows, user_id);
    let service_account_id = uuid_of!(rows, service_account_id);
    let end_user_id = uuid_of!(rows, end_user_id);
    let agent_id = uuid_of!(rows, agent_id);
    let client_ip = col(&|r| opt(r.client_ip));
    let user_agent = col(&|r| r.user_agent.clone().unwrap_or_default());
    let session_id = col(&|r| r.session_id.clone().unwrap_or_default());
    let tags = col(&|r| serde_json::json!(r.tags).to_string());
    let requested_model = col(&|r| r.requested_model.clone().unwrap_or_default());
    let requested_group = uuid_of!(rows, requested_group_id);
    let served_group = uuid_of!(rows, served_group_id);
    let deployment = uuid_of!(rows, deployment_id);
    let provider = col(&|r| r.provider.clone().unwrap_or_default());
    let attempts = num(&|r| i32::from(r.attempts));
    let fallback = flag(&|r| r.fallback_used);
    let cache_hit = flag(&|r| r.cache_hit);
    let stream = flag(&|r| r.stream);
    let usage = col(&|r| {
        r.usage_summary
            .as_ref()
            .and_then(|u| serde_json::to_string(u).ok())
            .unwrap_or_default()
    });
    let cost = col(&|r| {
        r.cost_display
            .map(|c| c.amount().to_string())
            .unwrap_or_default()
    });
    let trace_id = col(&|r| r.trace_id.clone().unwrap_or_default());
    let mcp_server = uuid_of!(rows, mcp_server_id);
    let tool_name = col(&|r| r.tool_name.clone().unwrap_or_default());
    let guardrail_ids = col(&|r| {
        serde_json::json!(
            r.guardrails
                .iter()
                .map(|g| crate::ids::to_uuid(g.guardrail_id.ulid()).to_string())
                .collect::<Vec<_>>()
        )
        .to_string()
    });
    let guardrail_summary = col(&|r| {
        if r.guardrails.is_empty() {
            String::new()
        } else {
            serde_json::to_string(&r.guardrails).unwrap_or_default()
        }
    });
    let body_stored = flag(&|r| r.body_stored);
    let weight = num(&|r| i32::try_from(r.sample_weight.max(1)).unwrap_or(i32::MAX));
    sqlx::query!(
        r#"INSERT INTO request_logs (
             request_id, started_at, ended_at, duration_ms, ttft_ms, instance_id, surface, route_family,
             http_status, outcome, error_code, error_message, upstream_status, key_id, key_prefix, org_id,
             team_id, project_id, user_id, service_account_id, end_user_id, agent_id, client_ip, user_agent,
             session_id, tags, requested_model, requested_group_id, served_group_id, deployment_id, provider,
             attempts, fallback_used, cache_hit, stream, usage_summary, cost_display, trace_id,
             mcp_server_id, tool_name, guardrail_ids, guardrail_summary, body_stored, sample_weight)
           SELECT t.request_id, timestamptz 'epoch' + t.started * interval '1 microsecond',
                  timestamptz 'epoch' + t.ended * interval '1 microsecond', t.duration, NULLIF(t.ttft, -1),
                  NULLIF(t.instance, '')::uuid, t.surface, t.family, t.status::smallint, t.outcome,
                  NULLIF(t.error_code, ''), NULLIF(t.error_message, ''), NULLIF(t.upstream_status, -1)::smallint,
                  NULLIF(t.key_id, '')::uuid, NULLIF(t.key_prefix, ''), NULLIF(t.org_id, '')::uuid,
                  NULLIF(t.team_id, '')::uuid, NULLIF(t.project_id, '')::uuid, NULLIF(t.user_id, '')::uuid,
                  NULLIF(t.service_account_id, '')::uuid, NULLIF(t.end_user_id, '')::uuid,
                  NULLIF(t.agent_id, '')::uuid, NULLIF(t.client_ip, '')::inet, NULLIF(t.user_agent, ''),
                  NULLIF(t.session_id, ''), ARRAY(SELECT jsonb_array_elements_text(t.tags::jsonb)),
                  NULLIF(t.requested_model, ''), NULLIF(t.requested_group, '')::uuid,
                  NULLIF(t.served_group, '')::uuid, NULLIF(t.deployment, '')::uuid, NULLIF(t.provider, ''),
                  t.attempts::smallint, t.fallback, t.cache_hit, t.stream, NULLIF(t.usage, '')::jsonb,
                  NULLIF(t.cost, '')::numeric, NULLIF(t.trace_id, ''), NULLIF(t.mcp_server, '')::uuid,
                  NULLIF(t.tool_name, ''),
                  ARRAY(SELECT jsonb_array_elements_text(t.guardrail_ids::jsonb))::uuid[],
                  NULLIF(t.guardrail_summary, '')::jsonb, t.body_stored, t.weight
             FROM UNNEST($1::text[], $2::bigint[], $3::bigint[], $4::int[], $5::int[], $6::text[], $7::text[],
                         $8::text[], $9::int[], $10::text[], $11::text[], $12::text[], $13::int[], $14::text[],
                         $15::text[], $16::text[], $17::text[], $18::text[], $19::text[], $20::text[],
                         $21::text[], $22::text[], $23::text[], $24::text[], $25::text[], $26::text[],
                         $27::text[], $28::text[], $29::text[], $30::text[], $31::text[], $32::int[],
                         $33::bool[], $34::bool[], $35::bool[], $36::text[], $37::text[], $38::text[],
                         $39::text[], $40::text[], $41::text[], $42::text[], $43::bool[], $44::int[])
                  AS t(request_id, started, ended, duration, ttft, instance, surface, family, status, outcome,
                       error_code, error_message, upstream_status, key_id, key_prefix, org_id, team_id,
                       project_id, user_id, service_account_id, end_user_id, agent_id, client_ip, user_agent,
                       session_id, tags, requested_model, requested_group, served_group, deployment, provider,
                       attempts, fallback, cache_hit, stream, usage, cost, trace_id, mcp_server, tool_name,
                       guardrail_ids, guardrail_summary, body_stored, weight)
           ON CONFLICT (started_at, request_id) DO NOTHING"#,
        &request_id,
        &started,
        &ended,
        &duration,
        &ttft,
        &instance,
        &surface,
        &family,
        &status,
        &outcome,
        &error_code,
        &error_message,
        &upstream_status,
        &key_id,
        &key_prefix,
        &org_id,
        &team_id,
        &project_id,
        &user_id,
        &service_account_id,
        &end_user_id,
        &agent_id,
        &client_ip,
        &user_agent,
        &session_id,
        &tags,
        &requested_model,
        &requested_group,
        &served_group,
        &deployment,
        &provider,
        &attempts,
        &fallback,
        &cache_hit,
        &stream,
        &usage,
        &cost,
        &trace_id,
        &mcp_server,
        &tool_name,
        &guardrail_ids,
        &guardrail_summary,
        &body_stored,
        &weight,
    )
    .execute(conn)
    .await?;
    Ok(())
}

async fn insert_bodies(conn: &mut PgConnection, rows: &[Sealed]) -> Result<(), sqlx::Error> {
    let with_body: Vec<(&Sealed, &SealedRow)> = rows
        .iter()
        .filter_map(|s| s.body.as_ref().map(|b| (s, b)))
        .collect();
    if with_body.is_empty() {
        return Ok(());
    }
    let started = with_body
        .iter()
        .map(|(s, _)| micros(s.record.started_at))
        .collect::<Vec<i64>>();
    let request_id = with_body
        .iter()
        .map(|(s, _)| s.record.request_id.to_string())
        .collect::<Vec<String>>();
    let team = with_body
        .iter()
        .map(|(_, b)| b.team.clone())
        .collect::<Vec<String>>();
    let request = with_body
        .iter()
        .map(|(_, b)| b.request.clone())
        .collect::<Vec<Vec<u8>>>();
    let response = with_body
        .iter()
        .map(|(_, b)| b.response.clone())
        .collect::<Vec<Vec<u8>>>();
    let upstream = with_body
        .iter()
        .map(|(_, b)| b.upstream.clone().unwrap_or_default())
        .collect::<Vec<Vec<u8>>>();
    let truncated = with_body
        .iter()
        .map(|(_, b)| b.truncated)
        .collect::<Vec<bool>>();
    let redactions = with_body
        .iter()
        .map(|(_, b)| b.redactions.clone())
        .collect::<Vec<String>>();
    // The team ids travel as ULID text and become UUIDs here, as the rest of the schema does.
    let team_uuid = team
        .iter()
        .map(|t| {
            t.parse::<litellm_domain::ids::TeamId>()
                .map(|id| crate::ids::to_uuid(id.ulid()).to_string())
                .unwrap_or_default()
        })
        .collect::<Vec<String>>();
    sqlx::query!(
        r#"INSERT INTO request_log_bodies (started_at, request_id, team_id, dek_id, request_body,
                                           response_body, upstream_request, truncated, redactions)
           SELECT timestamptz 'epoch' + t.started * interval '1 microsecond', t.request_id, t.team::uuid,
                  $9::text, t.request, t.response, NULLIF(t.upstream, ''::bytea), t.truncated, t.redactions::jsonb
             FROM UNNEST($1::bigint[], $2::text[], $3::text[], $4::bytea[], $5::bytea[], $6::bytea[],
                         $7::bool[], $8::text[])
                  AS t(started, request_id, team, request, response, upstream, truncated, redactions)
           ON CONFLICT (started_at, request_id) DO NOTHING"#,
        &started,
        &request_id,
        &team_uuid,
        &request,
        &response,
        &upstream,
        &truncated,
        &redactions,
        BODY_DEK_LABEL,
    )
    .execute(conn)
    .await?;
    Ok(())
}

/// For tests and the server: the rollups drained by hand.
pub async fn flush_now(
    pool: &PgPool,
    drained: &Drained,
    timeout: Duration,
) -> Result<(), sqlx::Error> {
    flush_rollups(pool, drained, timeout).await
}
