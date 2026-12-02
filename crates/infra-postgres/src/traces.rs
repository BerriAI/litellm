//! Agent traces read out of the request log (design §8.23.13, §8.26; plan P9 Task 53b, P10
//! Task 30). A trace is the rows of `request_logs` that share a `trace_id`, a span is one row.
//! Every statement applies the caller's scope as a predicate, is bounded by a window so the daily
//! partitions are pruned, runs under a statement timeout on the analytics pool, and selects
//! metadata columns only: no body table is ever touched.

use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::platform::traces::{
    AgentTraceSummary, SpanSummary, TraceCursor, TraceScope, TraceSummary, Window,
};
use litellm_ports::platform::{TraceReadError, TraceReadRepo};
use sqlx::PgPool;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::request_log::query::scope_params;

#[derive(Debug, Clone)]
pub struct PgTraceRepo {
    read: PgPool,
    statement_timeout: Duration,
}

/// A scope as the parameters of its predicate.
struct Scope {
    platform: bool,
    orgs: Vec<Uuid>,
    teams: Vec<Uuid>,
    projects: Vec<Uuid>,
    own_user: Option<Uuid>,
    own_teams: Vec<Uuid>,
    user: Option<Uuid>,
    key: Option<Uuid>,
}

fn scope_of(scope: &TraceScope) -> Scope {
    match scope {
        TraceScope::All => Scope {
            platform: true,
            orgs: vec![],
            teams: vec![],
            projects: vec![],
            own_user: None,
            own_teams: vec![],
            user: None,
            key: None,
        },
        TraceScope::Owned { visible, user, key } => {
            let base = scope_params(visible);
            Scope {
                platform: false,
                orgs: base.as_ref().map(|b| b.orgs.clone()).unwrap_or_default(),
                teams: base.as_ref().map(|b| b.teams.clone()).unwrap_or_default(),
                projects: base
                    .as_ref()
                    .map(|b| b.projects.clone())
                    .unwrap_or_default(),
                own_user: base.as_ref().and_then(|b| b.own_user),
                own_teams: base
                    .as_ref()
                    .map(|b| b.own_teams.clone())
                    .unwrap_or_default(),
                user: user.map(|u| to_uuid(u.ulid())),
                key: key.map(|k| to_uuid(k.ulid())),
            }
        }
    }
}

fn storage(e: impl std::fmt::Display) -> TraceReadError {
    TraceReadError::Db(e.to_string())
}

fn query_error(e: sqlx::Error) -> TraceReadError {
    match e.as_database_error().and_then(|d| d.code()).as_deref() {
        Some("57014") => TraceReadError::Timeout,
        _ => storage(e),
    }
}

fn micros(ts: Timestamp) -> i64 {
    ts.as_microsecond()
}

fn ulid_of(id: Option<Uuid>) -> Option<ulid::Ulid> {
    id.map(from_uuid)
}

fn timestamp(us: i64) -> Result<Timestamp, TraceReadError> {
    ts_from_micros(us).map_err(storage)
}

/// One request log row as a span; the two selects that feed it name the same columns.
macro_rules! span_of {
    ($r:expr) => {{
        let r = $r;
        Ok::<SpanSummary, TraceReadError>(SpanSummary {
            span_id: r.request_id,
            trace_id: r.trace_id,
            started_at: timestamp(r.started_us)?,
            duration_ms: r.duration_ms,
            ttft_ms: r.ttft_ms,
            surface: r.surface,
            route_family: r.route_family,
            http_status: r.http_status,
            outcome: r.outcome,
            error_code: r.error_code,
            error_message: r.error_message,
            upstream_status: r.upstream_status,
            org_id: ulid_of(r.org_id),
            team_id: ulid_of(r.team_id),
            user_id: ulid_of(r.user_id),
            key_id: ulid_of(r.key_id),
            agent_id: ulid_of(r.agent_id),
            session_id: r.session_id,
            served_group_id: ulid_of(r.served_group_id),
            deployment_id: ulid_of(r.deployment_id),
            provider: r.provider,
            attempts: r.attempts,
            mcp_server_id: ulid_of(r.mcp_server_id),
            tool_name: r.tool_name,
        })
    }};
}

impl PgTraceRepo {
    pub fn new(pools: &PgPools, statement_timeout: Duration) -> PgTraceRepo {
        PgTraceRepo {
            read: pools.analytics().clone(),
            statement_timeout,
        }
    }

    async fn begin(&self) -> Result<sqlx::Transaction<'_, sqlx::Postgres>, TraceReadError> {
        let mut tx = self.read.begin().await.map_err(storage)?;
        sqlx::query_scalar!(
            "SELECT set_config('statement_timeout', $1, true)",
            format!("{}ms", self.statement_timeout.as_millis().max(1))
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(storage)?;
        Ok(tx)
    }

    async fn select_traces(
        &self,
        scope: &TraceScope,
        window: Window,
        after: Option<&TraceCursor>,
        limit: u32,
    ) -> Result<Vec<TraceSummary>, TraceReadError> {
        let s = scope_of(scope);
        let (cursor_us, cursor_id) = match after {
            Some(c) => (Some(micros(c.started_at)), Some(c.trace_id.clone())),
            None => (None, None),
        };
        let mut tx = self.begin().await?;
        let rows = sqlx::query!(
            r#"SELECT trace_id AS "trace_id!",
                      (extract(epoch FROM min(started_at)) * 1000000)::bigint AS "first_us!",
                      (extract(epoch FROM max(started_at)) * 1000000)::bigint AS "last_us!",
                      count(*) AS "spans!",
                      count(*) FILTER (WHERE outcome <> 'success') AS "errors!",
                      COALESCE(sum(duration_ms), 0)::bigint AS "duration_ms!"
                 FROM request_logs
                WHERE started_at >= timestamptz 'epoch' + $1::bigint * interval '1 microsecond'
                  AND started_at < timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
                  AND trace_id IS NOT NULL
                  AND ($3 OR org_id = ANY($4) OR team_id = ANY($5) OR project_id = ANY($6)
                       OR ((user_id = $7 OR key_id IN (SELECT id FROM api_keys WHERE owner_user_id = $7))
                           AND team_id = ANY($8))
                       OR user_id = $9 OR key_id = $10)
                GROUP BY trace_id
               HAVING ($11::bigint IS NULL
                       OR (min(started_at), trace_id)
                          < (timestamptz 'epoch' + $11::bigint * interval '1 microsecond', $12::text))
                ORDER BY min(started_at) DESC, trace_id DESC
                LIMIT $13"#,
            micros(window.from),
            micros(window.to),
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams,
            s.user,
            s.key,
            cursor_us,
            cursor_id,
            i64::from(limit)
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        rows.into_iter()
            .map(|r| {
                Ok(TraceSummary {
                    trace_id: r.trace_id,
                    started_at: timestamp(r.first_us)?,
                    last_started_at: timestamp(r.last_us)?,
                    spans: r.spans,
                    errors: r.errors,
                    duration_ms: r.duration_ms,
                })
            })
            .collect()
    }

    async fn select_agents(
        &self,
        scope: &TraceScope,
        window: Window,
    ) -> Result<Vec<AgentTraceSummary>, TraceReadError> {
        let s = scope_of(scope);
        let mut tx = self.begin().await?;
        let rows = sqlx::query!(
            r#"SELECT agent_id AS "agent_id!",
                      count(*) AS "spans!",
                      count(*) FILTER (WHERE outcome <> 'success') AS "errors!",
                      count(DISTINCT trace_id) AS "traces!",
                      (extract(epoch FROM min(started_at)) * 1000000)::bigint AS "first_us!",
                      (extract(epoch FROM max(started_at)) * 1000000)::bigint AS "last_us!"
                 FROM request_logs
                WHERE started_at >= timestamptz 'epoch' + $1::bigint * interval '1 microsecond'
                  AND started_at < timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
                  AND agent_id IS NOT NULL
                  AND ($3 OR org_id = ANY($4) OR team_id = ANY($5) OR project_id = ANY($6)
                       OR ((user_id = $7 OR key_id IN (SELECT id FROM api_keys WHERE owner_user_id = $7))
                           AND team_id = ANY($8))
                       OR user_id = $9 OR key_id = $10)
                GROUP BY agent_id
                ORDER BY max(started_at) DESC, agent_id"#,
            micros(window.from),
            micros(window.to),
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams,
            s.user,
            s.key
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        rows.into_iter()
            .map(|r| {
                Ok(AgentTraceSummary {
                    agent_id: from_uuid(r.agent_id),
                    spans: r.spans,
                    errors: r.errors,
                    traces: r.traces,
                    first_at: timestamp(r.first_us)?,
                    last_at: timestamp(r.last_us)?,
                })
            })
            .collect()
    }

    async fn select_spans(
        &self,
        scope: &TraceScope,
        window: Window,
        trace_id: &str,
        limit: u32,
    ) -> Result<Vec<SpanSummary>, TraceReadError> {
        let s = scope_of(scope);
        let mut tx = self.begin().await?;
        let rows = sqlx::query!(
            r#"SELECT request_id, trace_id AS "trace_id!",
                      (extract(epoch FROM started_at) * 1000000)::bigint AS "started_us!",
                      duration_ms, ttft_ms, surface, route_family, http_status, outcome, error_code,
                      error_message, upstream_status, org_id, team_id, user_id, key_id, agent_id,
                      session_id, served_group_id, deployment_id, provider, attempts,
                      mcp_server_id, tool_name
                 FROM request_logs
                WHERE started_at >= timestamptz 'epoch' + $1::bigint * interval '1 microsecond'
                  AND started_at < timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
                  AND trace_id = $3
                  AND ($4 OR org_id = ANY($5) OR team_id = ANY($6) OR project_id = ANY($7)
                       OR ((user_id = $8 OR key_id IN (SELECT id FROM api_keys WHERE owner_user_id = $8))
                           AND team_id = ANY($9))
                       OR user_id = $10 OR key_id = $11)
                ORDER BY started_at, request_id
                LIMIT $12"#,
            micros(window.from),
            micros(window.to),
            trace_id,
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams,
            s.user,
            s.key,
            i64::from(limit)
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        rows.into_iter().map(|r| span_of!(r)).collect()
    }

    async fn select_span(
        &self,
        scope: &TraceScope,
        window: Window,
        trace_id: &str,
        span_id: &str,
    ) -> Result<Option<SpanSummary>, TraceReadError> {
        let s = scope_of(scope);
        let mut tx = self.begin().await?;
        let row = sqlx::query!(
            r#"SELECT request_id, trace_id AS "trace_id!",
                      (extract(epoch FROM started_at) * 1000000)::bigint AS "started_us!",
                      duration_ms, ttft_ms, surface, route_family, http_status, outcome, error_code,
                      error_message, upstream_status, org_id, team_id, user_id, key_id, agent_id,
                      session_id, served_group_id, deployment_id, provider, attempts,
                      mcp_server_id, tool_name
                 FROM request_logs
                WHERE started_at >= timestamptz 'epoch' + $1::bigint * interval '1 microsecond'
                  AND started_at < timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
                  AND trace_id = $3 AND request_id = $4
                  AND ($5 OR org_id = ANY($6) OR team_id = ANY($7) OR project_id = ANY($8)
                       OR ((user_id = $9 OR key_id IN (SELECT id FROM api_keys WHERE owner_user_id = $9))
                           AND team_id = ANY($10))
                       OR user_id = $11 OR key_id = $12)"#,
            micros(window.from),
            micros(window.to),
            trace_id,
            span_id,
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams,
            s.user,
            s.key
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(query_error)?;
        row.map(|r| span_of!(r)).transpose()
    }
}

impl TraceReadRepo for PgTraceRepo {
    fn traces<'a>(
        &'a self,
        scope: &'a TraceScope,
        window: Window,
        after: Option<&'a TraceCursor>,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<TraceSummary>, TraceReadError>> {
        Box::pin(self.select_traces(scope, window, after, limit))
    }

    fn agents<'a>(
        &'a self,
        scope: &'a TraceScope,
        window: Window,
    ) -> BoxFuture<'a, Result<Vec<AgentTraceSummary>, TraceReadError>> {
        Box::pin(self.select_agents(scope, window))
    }

    fn spans<'a>(
        &'a self,
        scope: &'a TraceScope,
        window: Window,
        trace_id: &'a str,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<SpanSummary>, TraceReadError>> {
        Box::pin(self.select_spans(scope, window, trace_id, limit))
    }

    fn span<'a>(
        &'a self,
        scope: &'a TraceScope,
        window: Window,
        trace_id: &'a str,
        span_id: &'a str,
    ) -> BoxFuture<'a, Result<Option<SpanSummary>, TraceReadError>> {
        Box::pin(self.select_span(scope, window, trace_id, span_id))
    }
}
