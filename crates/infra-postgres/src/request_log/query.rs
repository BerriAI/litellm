//! Reads of the request log for the management API (design §8.26.5). Every statement carries the
//! caller's visible scope as a predicate and runs under a statement timeout, on the read replica
//! when one is configured.

use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::admin::VisibleScope;
use litellm_domain::ids::{OrgId, RequestId, TeamId};
use litellm_ports::request_log::{
    ErasureSubject, LedgerLine, LogCursor, LogFilter, LogRow, RequestLogError, RequestLogQuery,
    SealedBody,
};
use sqlx::PgPool;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};

fn uid(id: Option<ulid::Ulid>) -> Option<Uuid> {
    id.map(to_uuid)
}

fn ulid_of(id: Option<Uuid>) -> Option<ulid::Ulid> {
    id.map(from_uuid)
}
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};
use litellm_ports::tenancy::AuditEntry;

/// Reads through the analytics pool (the replica when configured) and writes erasure requests
/// through the admin pool.
#[derive(Debug, Clone)]
pub struct PgRequestLogQuery {
    read: PgPool,
    admin: PgPool,
    statement_timeout: Duration,
}

/// The scope of a list as the parameters of its predicate; `None` sees nothing.
pub(crate) struct ScopeParams {
    pub platform: bool,
    pub orgs: Vec<Uuid>,
    pub teams: Vec<Uuid>,
    pub projects: Vec<Uuid>,
    pub own_user: Option<Uuid>,
    pub own_teams: Vec<Uuid>,
}

fn ids<T: Into<ulid::Ulid>>(items: impl Iterator<Item = T>) -> Vec<Uuid> {
    items.map(|i| to_uuid(i.into())).collect()
}

pub(crate) fn scope_params(scope: &VisibleScope) -> Option<ScopeParams> {
    let empty = || ScopeParams {
        platform: false,
        orgs: vec![],
        teams: vec![],
        projects: vec![],
        own_user: None,
        own_teams: vec![],
    };
    Some(match scope {
        VisibleScope::Platform => ScopeParams {
            platform: true,
            ..empty()
        },
        VisibleScope::Orgs(orgs) => ScopeParams {
            orgs: ids(orgs.iter().map(|o| o.ulid())),
            ..empty()
        },
        VisibleScope::Teams(teams) => ScopeParams {
            teams: ids(teams.iter().map(|t| t.ulid())),
            ..empty()
        },
        VisibleScope::Projects(projects) => ScopeParams {
            projects: ids(projects.iter().map(|p| p.ulid())),
            ..empty()
        },
        VisibleScope::Own { user, teams } => ScopeParams {
            own_user: Some(to_uuid(user.ulid())),
            own_teams: ids(teams.iter().map(|t| t.ulid())),
            ..empty()
        },
        VisibleScope::Scoped {
            orgs,
            teams,
            projects,
            own,
        } => ScopeParams {
            orgs: ids(orgs.iter().map(|o| o.ulid())),
            teams: ids(teams.iter().map(|t| t.ulid())),
            projects: ids(projects.iter().map(|p| p.ulid())),
            own_user: own.as_ref().map(|(user, _)| to_uuid(user.ulid())),
            own_teams: own
                .as_ref()
                .map(|(_, teams)| ids(teams.iter().map(|t| t.ulid())))
                .unwrap_or_default(),
            ..empty()
        },
        VisibleScope::Nothing => return None,
    })
}

fn storage(e: impl std::fmt::Display) -> RequestLogError {
    RequestLogError::Storage(e.to_string())
}

/// A statement that ran past its timeout (`57014`) is the caller's `Timeout`.
pub(crate) fn query_error(e: sqlx::Error) -> RequestLogError {
    match e.as_database_error().and_then(|d| d.code()).as_deref() {
        Some("57014") => RequestLogError::Timeout,
        _ => storage(e),
    }
}

fn like_prefix(prefix: &str) -> String {
    let escaped = prefix
        .replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_");
    format!("{escaped}%")
}

pub(crate) fn micros_of(ts: Timestamp) -> i64 {
    ts.as_microsecond()
}

impl PgRequestLogQuery {
    pub fn new(pools: &PgPools, statement_timeout: Duration) -> PgRequestLogQuery {
        PgRequestLogQuery {
            read: pools.analytics().clone(),
            admin: pools.admin().clone(),
            statement_timeout,
        }
    }

    fn timeout_text(&self) -> String {
        format!("{}ms", self.statement_timeout.as_millis().max(1))
    }

    #[allow(clippy::too_many_arguments)] // the scope, the window, the filter, an exact id, the page
    async fn select(
        &self,
        scope: &VisibleScope,
        from: Timestamp,
        to: Timestamp,
        f: &LogFilter,
        exact: Option<&str>,
        cursor: Option<&LogCursor>,
        limit: u32,
    ) -> Result<Vec<LogRow>, RequestLogError> {
        let Some(s) = scope_params(scope) else {
            return Ok(Vec::new());
        };
        let prefix = f.request_id_prefix.as_deref().map(like_prefix);
        let (cursor_us, cursor_id) = match cursor {
            Some(c) => (Some(micros_of(c.started_at)), Some(c.request_id.clone())),
            None => (None, None),
        };
        let mut tx = self.read.begin().await.map_err(storage)?;
        sqlx::query_scalar!(
            "SELECT set_config('statement_timeout', $1, true)",
            self.timeout_text()
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(storage)?;
        let rows = sqlx::query!(
            r#"SELECT request_id, (extract(epoch FROM started_at) * 1000000)::bigint AS "started_us!",
                      duration_ms, ttft_ms, surface, route_family, http_status, outcome, error_code,
                      error_message, upstream_status, key_id, key_prefix, org_id, team_id, project_id, user_id,
                      end_user_id, agent_id, session_id, tags, requested_model, served_group_id, deployment_id,
                      provider, attempts, fallback_used, cache_hit, stream, usage_summary, cost_display,
                      trace_id, mcp_server_id, tool_name, guardrail_summary, body_stored, sample_weight
                 FROM request_logs
                WHERE started_at >= timestamptz 'epoch' + $1::bigint * interval '1 microsecond'
                  AND started_at < timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
                  AND ($3 OR org_id = ANY($4) OR team_id = ANY($5) OR project_id = ANY($6)
                       OR ((user_id = $7 OR key_id IN (SELECT id FROM api_keys WHERE owner_user_id = $7))
                           AND team_id = ANY($8)))
                  AND ($9::uuid IS NULL OR org_id = $9)
                  AND ($10::uuid IS NULL OR team_id = $10)
                  AND ($11::uuid IS NULL OR project_id = $11)
                  AND ($12::uuid IS NULL OR key_id = $12)
                  AND ($13::uuid IS NULL OR user_id = $13)
                  AND ($14::uuid IS NULL OR end_user_id = $14)
                  AND ($15::uuid IS NULL OR agent_id = $15)
                  AND ($16::uuid IS NULL OR served_group_id = $16)
                  AND ($17::uuid IS NULL OR deployment_id = $17)
                  AND ($18::text IS NULL OR provider = $18)
                  AND ($19::text IS NULL OR route_family = $19)
                  AND ($20::text IS NULL OR outcome = $20)
                  AND ($21::int IS NULL OR http_status = $21)
                  AND ($22::text IS NULL OR session_id = $22)
                  AND ($23::text IS NULL OR tags @> ARRAY[$23]::text[])
                  AND ($24::uuid IS NULL OR guardrail_ids @> ARRAY[$24]::uuid[])
                  AND ($25::uuid IS NULL OR mcp_server_id = $25)
                  AND ($26::text IS NULL OR tool_name = $26)
                  AND ($27::int IS NULL OR duration_ms >= $27)
                  AND ($28::text IS NULL OR request_id LIKE $28)
                  AND ($29::text IS NULL OR trace_id = $29)
                  AND ($30::text IS NULL OR request_id = $30)
                  AND ($31::bigint IS NULL
                       OR (started_at, request_id) < (timestamptz 'epoch' + $31::bigint * interval '1 microsecond', $32::text))
                ORDER BY started_at DESC, request_id DESC
                LIMIT $33"#,
            micros_of(from),
            micros_of(to),
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams,
            uid(f.org_id),
            uid(f.team_id),
            uid(f.project_id),
            uid(f.key_id),
            uid(f.user_id),
            uid(f.end_user_id),
            uid(f.agent_id),
            uid(f.model_group_id),
            uid(f.deployment_id),
            f.provider,
            f.route_family,
            f.outcome,
            f.http_status.map(i32::from),
            f.session_id,
            f.tag,
            uid(f.guardrail_id),
            uid(f.mcp_server_id),
            f.tool,
            f.min_duration_ms,
            prefix,
            f.trace_id,
            exact,
            cursor_us,
            cursor_id,
            i64::from(limit)
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        rows.into_iter()
            .map(|r| {
                Ok(LogRow {
                    request_id: r.request_id,
                    started_at: ts_from_micros(r.started_us).map_err(storage)?,
                    duration_ms: r.duration_ms,
                    ttft_ms: r.ttft_ms,
                    surface: r.surface,
                    route_family: r.route_family,
                    http_status: r.http_status,
                    outcome: r.outcome,
                    error_code: r.error_code,
                    error_message: r.error_message,
                    upstream_status: r.upstream_status,
                    key_id: ulid_of(r.key_id),
                    key_prefix: r.key_prefix,
                    org_id: ulid_of(r.org_id),
                    team_id: ulid_of(r.team_id),
                    project_id: ulid_of(r.project_id),
                    user_id: ulid_of(r.user_id),
                    end_user_id: ulid_of(r.end_user_id),
                    agent_id: ulid_of(r.agent_id),
                    session_id: r.session_id,
                    tags: r.tags.unwrap_or_default(),
                    requested_model: r.requested_model,
                    served_group_id: ulid_of(r.served_group_id),
                    deployment_id: ulid_of(r.deployment_id),
                    provider: r.provider,
                    attempts: r.attempts,
                    fallback_used: r.fallback_used,
                    cache_hit: r.cache_hit,
                    stream: r.stream,
                    usage_summary: r.usage_summary,
                    cost_display: r.cost_display,
                    trace_id: r.trace_id,
                    mcp_server_id: ulid_of(r.mcp_server_id),
                    tool_name: r.tool_name,
                    guardrail_summary: r.guardrail_summary,
                    body_stored: r.body_stored,
                    sample_weight: r.sample_weight,
                })
            })
            .collect()
    }
}

const DAY: i64 = 86_400_000_000;

/// The window of a single request: one day each way around the time its ULID names.
fn around_window(around: Timestamp) -> (Timestamp, Timestamp) {
    let us = micros_of(around);
    let lo = Timestamp::from_microsecond(us.saturating_sub(DAY)).unwrap_or(around);
    let hi = Timestamp::from_microsecond(us.saturating_add(DAY)).unwrap_or(around);
    (lo, hi)
}

impl RequestLogQuery for PgRequestLogQuery {
    async fn list(
        &self,
        scope: &VisibleScope,
        from: Timestamp,
        to: Timestamp,
        filter: &LogFilter,
        cursor: Option<&LogCursor>,
        limit: u32,
    ) -> Result<Vec<LogRow>, RequestLogError> {
        self.select(scope, from, to, filter, None, cursor, limit)
            .await
    }

    async fn get(
        &self,
        scope: &VisibleScope,
        request_id: &str,
        around: Timestamp,
    ) -> Result<Option<(LogRow, Vec<LedgerLine>)>, RequestLogError> {
        let (from, to) = around_window(around);
        let rows = self
            .select(
                scope,
                from,
                to,
                &LogFilter::default(),
                Some(request_id),
                None,
                1,
            )
            .await?;
        let Some(row) = rows.into_iter().next() else {
            return Ok(None);
        };
        let Ok(id) = request_id.parse::<RequestId>() else {
            return Ok(None);
        };
        let raw = to_uuid(id.ulid());
        let operations = sqlx::query!(
            r#"SELECT id, state FROM billing_operations WHERE request_id = $1 ORDER BY attempt_index, slot"#,
            raw
        )
        .fetch_all(&self.read)
        .await
        .map_err(query_error)?;
        let events = sqlx::query!(
            r#"SELECT event_id, cost FROM spend_events
                WHERE request_id = $1
                  AND event_at >= timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
                  AND event_at < timestamptz 'epoch' + $3::bigint * interval '1 microsecond'
                ORDER BY event_at"#,
            raw,
            micros_of(from),
            micros_of(to)
        )
        .fetch_all(&self.read)
        .await
        .map_err(query_error)?;
        let mut lines: Vec<LedgerLine> = operations
            .into_iter()
            .map(|o| LedgerLine {
                kind: "operation",
                id: from_uuid(o.id),
                state: o.state,
                cost: None,
            })
            .collect();
        lines.extend(events.into_iter().map(|e| LedgerLine {
            kind: "spend_event",
            id: from_uuid(e.event_id),
            state: "settled".to_owned(),
            cost: Some(e.cost),
        }));
        Ok(Some((row, lines)))
    }

    async fn body(
        &self,
        scope: &VisibleScope,
        request_id: &str,
        around: Timestamp,
    ) -> Result<Option<SealedBody>, RequestLogError> {
        let (from, to) = around_window(around);
        // The row is read under the scope first: a body is only ever reached through a log row
        // its reader may see.
        let rows = self
            .select(
                scope,
                from,
                to,
                &LogFilter::default(),
                Some(request_id),
                None,
                1,
            )
            .await?;
        let Some(row) = rows.into_iter().next().filter(|r| r.body_stored) else {
            return Ok(None);
        };
        let body = sqlx::query!(
            r#"SELECT team_id, request_body, response_body, upstream_request, truncated
                 FROM request_log_bodies
                WHERE request_id = $1
                  AND started_at = timestamptz 'epoch' + $2::bigint * interval '1 microsecond'"#,
            request_id,
            micros_of(row.started_at)
        )
        .fetch_optional(&self.read)
        .await
        .map_err(query_error)?;
        Ok(body.map(|b| SealedBody {
            team_id: TeamId::new(from_uuid(b.team_id)),
            started_at: row.started_at,
            request: b.request_body,
            response: b.response_body,
            upstream_request: b.upstream_request,
            truncated: b.truncated,
        }))
    }

    async fn create_erasure(
        &self,
        audit: &AuditEntry,
        id: ulid::Ulid,
        org: Option<OrgId>,
        subject: ErasureSubject,
    ) -> Result<bool, RequestLogError> {
        let id = to_uuid(id);
        let (user, end_user, kind) = match subject {
            ErasureSubject::User(u) => (Some(to_uuid(u)), None, "user"),
            ErasureSubject::EndUser(e) => (None, Some(to_uuid(e)), "end_user"),
        };
        let mut tx = self.admin.begin().await.map_err(storage)?;
        let inserted = sqlx::query!(
            r#"INSERT INTO request_log_erasures (id, requested_by, org_id, user_id, end_user_id, state)
               VALUES ($1, $2, $3, $4, $5, 'pending') ON CONFLICT (id) DO NOTHING"#,
            id,
            audit.actor_id,
            org.map(|o| to_uuid(o.ulid())),
            user,
            end_user
        )
        .execute(&mut *tx)
        .await
        .map_err(storage)?;
        if inserted.rows_affected() == 0 {
            let same = sqlx::query_scalar!(
                r#"SELECT (org_id IS NOT DISTINCT FROM $2 AND user_id IS NOT DISTINCT FROM $3
                           AND end_user_id IS NOT DISTINCT FROM $4) AS "same!" FROM request_log_erasures WHERE id = $1"#,
                id,
                org.map(|o| to_uuid(o.ulid())),
                user,
                end_user
            )
            .fetch_one(&mut *tx)
            .await
            .map_err(storage)?;
            return if same {
                Ok(false)
            } else {
                Err(RequestLogError::IdempotencyMismatch)
            };
        }
        write_audit_details(
            &mut tx,
            audit,
            Audited {
                action: "request_logs.erase",
                target_kind: "request_log_erasure",
                target_id: id.to_string(),
                org,
                team: None,
            },
            &serde_json::json!({ "subject_kind": kind, "subject_id": user.or(end_user).map(|id| id.to_string()) }),
        )
        .await
        .map_err(storage)?;
        tx.commit().await.map_err(storage)?;
        Ok(true)
    }

    async fn audit_body_read(
        &self,
        audit: &AuditEntry,
        request_id: &str,
        org: Option<OrgId>,
        team: Option<TeamId>,
    ) -> Result<(), RequestLogError> {
        let mut conn = self.admin.acquire().await.map_err(storage)?;
        write_audit_details(
            &mut conn,
            audit,
            Audited {
                action: "request_logs.read_body",
                target_kind: "request_log",
                target_id: request_id.to_owned(),
                org,
                team,
            },
            &serde_json::json!({}),
        )
        .await
        .map_err(storage)
    }

    async fn subject_in_org(
        &self,
        org: OrgId,
        subject: ErasureSubject,
    ) -> Result<bool, RequestLogError> {
        let org = to_uuid(org.ulid());
        let found = match subject {
            ErasureSubject::User(user) => {
                sqlx::query_scalar!(
                    r#"SELECT EXISTS (SELECT 1 FROM memberships WHERE user_id = $1 AND org_id = $2) AS "found!""#,
                    to_uuid(user),
                    org
                )
                .fetch_one(&self.admin)
                .await
            }
            ErasureSubject::EndUser(end_user) => {
                sqlx::query_scalar!(
                    r#"SELECT EXISTS (SELECT 1 FROM end_users WHERE id = $1 AND org_id = $2) AS "found!""#,
                    to_uuid(end_user),
                    org
                )
                .fetch_one(&self.admin)
                .await
            }
        };
        found.map_err(storage)
    }
}

impl litellm_ports::request_log::RequestRoutes for PgRequestLogQuery {
    fn route_family<'a>(
        &'a self,
        request: RequestId,
    ) -> futures_util::future::BoxFuture<'a, Result<Option<String>, RequestLogError>> {
        Box::pin(async move {
            sqlx::query_scalar!(
                "SELECT route_family FROM request_logs WHERE request_id = $1
                  ORDER BY started_at DESC LIMIT 1",
                request.to_string()
            )
            .fetch_optional(&self.read)
            .await
            .map_err(|e| RequestLogError::Storage(e.to_string()))
        })
    }
}
