//! The analytics reads (design §8.26.5): counts come from `request_rollups`, `tool_call_rollups`
//! and `guardrail_rollups`, money and token totals from `spend_rollups`, and the prompt-cache leak
//! report from `request_logs.usage_summary`. Nothing here sums `request_logs.cost_display`.

use std::time::Duration;

use litellm_domain::admin::VisibleScope;
use litellm_ports::request_log::{
    AnalyticsQuery, CacheRate, ClientActivity, ClientUser, DailyCacheTokens, DailyCount, DayWindow,
    ErrorReport, GuardrailStat, Insight, LeakyKey, RequestGrouping, RequestLogError, StatusCount,
    TagActivity, ToolStat, TopEntry,
};
use sqlx::PgPool;

use super::query::{ScopeParams, query_error, scope_params};
use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;

#[derive(Debug, Clone)]
pub struct PgAnalytics {
    read: PgPool,
    statement_timeout: Duration,
}

impl PgAnalytics {
    pub fn new(pools: &PgPools, statement_timeout: Duration) -> PgAnalytics {
        PgAnalytics {
            read: pools.analytics().clone(),
            statement_timeout,
        }
    }

    /// A transaction on the read pool under the statement timeout.
    async fn begin(&self) -> Result<sqlx::Transaction<'_, sqlx::Postgres>, RequestLogError> {
        let mut tx = self.read.begin().await.map_err(query_error)?;
        sqlx::query_scalar!(
            "SELECT set_config('statement_timeout', $1, true)",
            format!("{}ms", self.statement_timeout.as_millis().max(1))
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(query_error)?;
        Ok(tx)
    }
}

fn day(d: jiff::civil::Date) -> String {
    d.to_string()
}

/// The org and team scopes a `spend_rollups` read uses: platform and organization callers read
/// the `org` rows, team callers the `team` rows; a caller that sees neither reads nothing.
struct SpendScope {
    kind: &'static str,
    ids: Vec<String>,
    all: bool,
}

fn spend_scope(s: &ScopeParams) -> SpendScope {
    if s.platform {
        SpendScope {
            kind: "org",
            ids: vec![],
            all: true,
        }
    } else if !s.orgs.is_empty() {
        SpendScope {
            kind: "org",
            ids: s.orgs.iter().map(ToString::to_string).collect(),
            all: false,
        }
    } else {
        SpendScope {
            kind: "team",
            ids: s.teams.iter().map(ToString::to_string).collect(),
            all: false,
        }
    }
}

impl AnalyticsQuery for PgAnalytics {
    async fn requests(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
        grouping: RequestGrouping,
    ) -> Result<Vec<DailyCount>, RequestLogError> {
        let Some(s) = scope_params(scope) else {
            return Ok(Vec::new());
        };
        let mut tx = self.begin().await?;
        let rows = sqlx::query!(
            r#"SELECT day::text AS "day!",
                      CASE $9::text WHEN 'route_family' THEN COALESCE(route_family, '')
                                    WHEN 'status' THEN COALESCE(http_status::text, '') ELSE '' END AS "grp!",
                      sum(requests)::bigint AS "requests!", sum(errors)::bigint AS "errors!"
                 FROM request_rollups
                WHERE day >= $1::text::date AND day < $2::text::date
                  AND ($3 OR org_id = ANY($4) OR team_id = ANY($5) OR project_id = ANY($6)
                       OR (user_id = $7 AND team_id = ANY($8)))
                GROUP BY 1, 2 ORDER BY 1, 2"#,
            day(w.from),
            day(w.to),
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams,
            grouping.column()
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        Ok(rows
            .into_iter()
            .map(|r| DailyCount {
                day: r.day,
                group: r.grp,
                requests: r.requests,
                errors: r.errors,
            })
            .collect())
    }

    async fn errors(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
    ) -> Result<ErrorReport, RequestLogError> {
        let daily = self.requests(scope, w, RequestGrouping::None).await?;
        let Some(s) = scope_params(scope) else {
            return Ok(ErrorReport {
                daily,
                by_status: vec![],
                top_keys: vec![],
                top_teams: vec![],
                top_users: vec![],
                top_groups: vec![],
                top_deployments: vec![],
            });
        };
        let mut tx = self.begin().await?;
        let by_status = sqlx::query!(
            r#"SELECT http_status, sum(requests)::bigint AS "requests!"
                 FROM request_rollups
                WHERE day >= $1::text::date AND day < $2::text::date AND errors > 0
                  AND ($3 OR org_id = ANY($4) OR team_id = ANY($5) OR project_id = ANY($6)
                       OR (user_id = $7 AND team_id = ANY($8)))
                GROUP BY http_status ORDER BY 2 DESC, 1"#,
            day(w.from),
            day(w.to),
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?
        .into_iter()
        .map(|r| StatusCount {
            http_status: r.http_status,
            requests: r.requests,
        })
        .collect();
        // The rankings take connections of their own: this one is given back first, so the report never
        // holds a connection while it waits for another from the same pool.
        drop(tx);
        let top = |dimension: &'static str| {
            let s = &s;
            let from = day(w.from);
            let to = day(w.to);
            let pool = self.read.clone();
            let timeout = format!("{}ms", self.statement_timeout.as_millis().max(1));
            async move {
                let mut tx = pool.begin().await.map_err(query_error)?;
                sqlx::query_scalar!("SELECT set_config('statement_timeout', $1, true)", timeout)
                    .fetch_one(&mut *tx)
                    .await
                    .map_err(query_error)?;
                let rows = sqlx::query!(
                    r#"SELECT CASE $9::text WHEN 'key' THEN key_id WHEN 'team' THEN team_id
                                            WHEN 'user' THEN user_id
                                            WHEN 'deployment' THEN deployment_id ELSE served_group_id END AS id,
                              sum(requests)::bigint AS "requests!", sum(errors)::bigint AS "errors!"
                         FROM request_rollups
                        WHERE day >= $1::text::date AND day < $2::text::date
                          AND ($3 OR org_id = ANY($4) OR team_id = ANY($5) OR project_id = ANY($6)
                               OR (user_id = $7 AND team_id = ANY($8)))
                        GROUP BY 1 HAVING sum(errors) > 0
                        ORDER BY 3 DESC, 1 LIMIT 25"#,
                    from,
                    to,
                    s.platform,
                    &s.orgs,
                    &s.teams,
                    &s.projects,
                    s.own_user,
                    &s.own_teams,
                    dimension
                )
                .fetch_all(&mut *tx)
                .await
                .map_err(query_error)?;
                Ok::<_, RequestLogError>(
                    rows.into_iter()
                        .map(|r| TopEntry {
                            id: r.id.map(from_uuid),
                            requests: r.requests,
                            errors: r.errors,
                        })
                        .collect::<Vec<_>>(),
                )
            }
        };
        let top_keys = top("key").await?;
        let top_teams = top("team").await?;
        let top_users = top("user").await?;
        let top_groups = top("group").await?;
        let top_deployments = top("deployment").await?;
        Ok(ErrorReport {
            daily,
            by_status,
            top_keys,
            top_teams,
            top_users,
            top_groups,
            top_deployments,
        })
    }

    async fn cache(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
    ) -> Result<Vec<CacheRate>, RequestLogError> {
        let Some(s) = scope_params(scope) else {
            return Ok(Vec::new());
        };
        let mut tx = self.begin().await?;
        let rows = sqlx::query!(
            r#"SELECT served_group_id, sum(requests)::bigint AS "requests!",
                      COALESCE(sum(requests) FILTER (WHERE cache_hit), 0)::bigint AS "hits!"
                 FROM request_rollups
                WHERE day >= $1::text::date AND day < $2::text::date
                  AND ($3 OR org_id = ANY($4) OR team_id = ANY($5) OR project_id = ANY($6)
                       OR (user_id = $7 AND team_id = ANY($8)))
                GROUP BY served_group_id ORDER BY 2 DESC, 1"#,
            day(w.from),
            day(w.to),
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        Ok(rows
            .into_iter()
            .map(|r| CacheRate {
                model_group_id: r.served_group_id.map(from_uuid),
                requests: r.requests,
                cache_hits: r.hits,
            })
            .collect())
    }

    async fn model_insights(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
        weekly: bool,
    ) -> Result<Vec<Insight>, RequestLogError> {
        let Some(s) = scope_params(scope) else {
            return Ok(Vec::new());
        };
        let spend = spend_scope(&s);
        let unit = if weekly { "week" } else { "day" };
        let mut tx = self.begin().await?;
        let counts = sqlx::query!(
            r#"SELECT date_trunc($9::text, day::timestamp)::date::text AS "period!", served_group_id, provider,
                      sum(requests)::bigint AS "requests!",
                      sum(requests) FILTER (WHERE errors = 0)::bigint AS "ok",
                      sum(errors)::bigint AS "failed!"
                 FROM request_rollups
                WHERE day >= $1::text::date AND day < $2::text::date
                  AND ($3 OR org_id = ANY($4) OR team_id = ANY($5) OR project_id = ANY($6)
                       OR (user_id = $7 AND team_id = ANY($8)))
                GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"#,
            day(w.from),
            day(w.to),
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams,
            unit
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        let money = sqlx::query!(
            r#"SELECT date_trunc($6::text, period_start::timestamp)::date::text AS "period!",
                      resource_id, provider,
                      COALESCE(sum(cost), 0) AS "cost!",
                      COALESCE(sum(input_tokens), 0)::bigint AS "input!",
                      COALESCE(sum(output_tokens), 0)::bigint AS "output!"
                 FROM spend_rollups
                WHERE scope_type = $1 AND ($2 OR scope_id = ANY($3))
                  AND period_type = 'day' AND resource_kind = 'model_group'
                  AND period_start >= $4::text::date AND period_start < $5::text::date
                GROUP BY 1, 2, 3"#,
            spend.kind,
            spend.all,
            &spend.ids,
            day(w.from),
            day(w.to),
            unit
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        Ok(counts
            .into_iter()
            .map(|c| {
                let m = money.iter().find(|m| {
                    m.period == c.period
                        && Some(m.resource_id) == c.served_group_id
                        && Some(&m.provider) == c.provider.as_ref()
                });
                Insight {
                    period: c.period,
                    model_group_id: c.served_group_id.map(from_uuid),
                    provider: c.provider,
                    requests: c.requests,
                    successful_requests: c.ok.unwrap_or(0),
                    failed_requests: c.failed,
                    spend: m.map(|m| m.cost).unwrap_or_default(),
                    prompt_tokens: m.map_or(0, |m| m.input),
                    completion_tokens: m.map_or(0, |m| m.output),
                }
            })
            .collect())
    }

    async fn user_agents(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
    ) -> Result<(Vec<ClientActivity>, Vec<ClientUser>), RequestLogError> {
        let Some(s) = scope_params(scope) else {
            return Ok((Vec::new(), Vec::new()));
        };
        let mut tx = self.begin().await?;
        let activity = sqlx::query!(
            r#"SELECT COALESCE(client_kind, 'other') AS "kind!",
                      count(DISTINCT user_id) FILTER (WHERE day >= $2::text::date - 1)::bigint AS "dau!",
                      count(DISTINCT user_id) FILTER (WHERE day >= $2::text::date - 7)::bigint AS "wau!",
                      count(DISTINCT user_id) FILTER (WHERE day >= $2::text::date - 30)::bigint AS "mau!"
                 FROM request_rollups
                WHERE day >= $1::text::date AND day < $2::text::date AND user_id IS NOT NULL
                  AND ($3 OR org_id = ANY($4) OR team_id = ANY($5) OR project_id = ANY($6)
                       OR (user_id = $7 AND team_id = ANY($8)))
                GROUP BY 1 ORDER BY 1"#,
            day(w.from),
            day(w.to),
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        let users = sqlx::query!(
            r#"SELECT COALESCE(client_kind, 'other') AS "kind!", user_id AS "user_id!",
                      sum(requests)::bigint AS "requests!"
                 FROM request_rollups
                WHERE day >= $1::text::date AND day < $2::text::date AND user_id IS NOT NULL
                  AND ($3 OR org_id = ANY($4) OR team_id = ANY($5) OR project_id = ANY($6)
                       OR (user_id = $7 AND team_id = ANY($8)))
                GROUP BY 1, 2 ORDER BY 3 DESC, 1, 2 LIMIT 1000"#,
            day(w.from),
            day(w.to),
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        Ok((
            activity
                .into_iter()
                .map(|r| ClientActivity {
                    client_kind: r.kind,
                    dau: r.dau,
                    wau: r.wau,
                    mau: r.mau,
                })
                .collect(),
            users
                .into_iter()
                .map(|r| ClientUser {
                    client_kind: r.kind,
                    user_id: from_uuid(r.user_id),
                    requests: r.requests,
                })
                .collect(),
        ))
    }

    async fn tools(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
    ) -> Result<Vec<ToolStat>, RequestLogError> {
        let Some(s) = scope_params(scope) else {
            return Ok(Vec::new());
        };
        let mut tx = self.begin().await?;
        let rows = sqlx::query!(
            r#"SELECT mcp_server_id, tool_name, sum(calls)::bigint AS "calls!", sum(errors)::bigint AS "errors!",
                      sum(duration_ms_sum)::bigint AS "duration!"
                 FROM tool_call_rollups
                WHERE day >= $1::text::date AND day < $2::text::date
                  AND ($3 OR org_id = ANY($4) OR team_id = ANY($5))
                GROUP BY 1, 2 ORDER BY 3 DESC, 1, 2"#,
            day(w.from),
            day(w.to),
            s.platform,
            &s.orgs,
            &s.teams
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        Ok(rows
            .into_iter()
            .map(|r| ToolStat {
                mcp_server_id: r.mcp_server_id.map(from_uuid),
                tool_name: r.tool_name,
                calls: r.calls,
                errors: r.errors,
                duration_ms_sum: r.duration,
            })
            .collect())
    }

    async fn guardrails(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
        guardrail: Option<ulid::Ulid>,
    ) -> Result<Vec<GuardrailStat>, RequestLogError> {
        let Some(s) = scope_params(scope) else {
            return Ok(Vec::new());
        };
        let mut tx = self.begin().await?;
        let rows = sqlx::query!(
            r#"SELECT subject_id, decision, sum(count)::bigint AS "count!", sum(duration_ms_sum)::bigint AS "duration!"
                 FROM guardrail_rollups
                WHERE subject_kind = 'guardrail' AND day >= $1::text::date AND day < $2::text::date
                  AND ($3 OR org_id = ANY($4) OR team_id = ANY($5))
                  AND ($6::uuid IS NULL OR subject_id = $6)
                GROUP BY 1, 2 ORDER BY 3 DESC, 1, 2"#,
            day(w.from),
            day(w.to),
            s.platform,
            &s.orgs,
            &s.teams,
            guardrail.map(to_uuid)
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        Ok(rows
            .into_iter()
            .map(|r| GuardrailStat {
                guardrail_id: from_uuid(r.subject_id),
                decision: r.decision,
                count: r.count,
                duration_ms_sum: r.duration,
            })
            .collect())
    }

    async fn leaky_keys(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
    ) -> Result<Vec<LeakyKey>, RequestLogError> {
        let Some(s) = scope_params(scope) else {
            return Ok(Vec::new());
        };
        let mut tx = self.begin().await?;
        let rows = sqlx::query!(
            r#"SELECT key_id AS "key_id!", sum(sample_weight)::bigint AS "requests!",
                      sum(sample_weight * (COALESCE((usage_summary->>'cache_write_5m')::bigint, 0)
                          + COALESCE((usage_summary->>'cache_write_1h')::bigint, 0)
                          + COALESCE((usage_summary->>'cache_write_12h')::bigint, 0)))::bigint AS "writes!"
                 FROM request_logs
                WHERE started_at >= ($1::text || ' 00:00:00+00')::timestamptz
                  AND started_at < ($2::text || ' 00:00:00+00')::timestamptz
                  AND key_id IS NOT NULL AND usage_summary IS NOT NULL AND sample_weight > 0
                  AND ($3 OR org_id = ANY($4) OR team_id = ANY($5) OR project_id = ANY($6)
                       OR (user_id = $7 AND team_id = ANY($8)))
                GROUP BY key_id
               HAVING sum(sample_weight * (COALESCE((usage_summary->>'cache_write_5m')::bigint, 0)
                          + COALESCE((usage_summary->>'cache_write_1h')::bigint, 0)
                          + COALESCE((usage_summary->>'cache_write_12h')::bigint, 0))) > 0
                  AND sum(sample_weight * COALESCE((usage_summary->>'cache_read')::bigint, 0)) = 0
                ORDER BY 3 DESC, 1 LIMIT 200"#,
            day(w.from),
            day(w.to),
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        Ok(rows
            .into_iter()
            .map(|r| LeakyKey {
                key_id: from_uuid(r.key_id),
                cache_write_tokens: r.writes,
                requests: r.requests,
            })
            .collect())
    }

    async fn tag_activity(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
    ) -> Result<Vec<TagActivity>, RequestLogError> {
        let Some(s) = scope_params(scope) else {
            return Ok(Vec::new());
        };
        if !s.platform && s.orgs.is_empty() {
            return Ok(Vec::new());
        }
        let mut tx = self.begin().await?;
        let tags = sqlx::query!(
            r#"SELECT id, name FROM tags WHERE deleted_at IS NULL AND ($1 OR org_id = ANY($2))"#,
            s.platform,
            &s.orgs
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        let ids: Vec<String> = tags.iter().map(|t| from_uuid(t.id).to_string()).collect();
        let rows = sqlx::query!(
            r#"SELECT period_start::text AS "day!", scope_id,
                      COALESCE(sum(cost), 0) AS "cost!",
                      COALESCE(sum(input_tokens), 0)::bigint AS "input!",
                      COALESCE(sum(output_tokens), 0)::bigint AS "output!",
                      COALESCE(sum(cache_read_tokens), 0)::bigint AS "reads!",
                      COALESCE(sum(cache_write_tokens), 0)::bigint AS "writes!",
                      COALESCE(sum(requests), 0)::bigint AS "requests!"
                 FROM spend_rollups
                WHERE scope_type = 'tag' AND scope_id = ANY($1) AND period_type = 'day'
                  AND period_start >= $2::text::date AND period_start < $3::text::date
                GROUP BY 1, 2 ORDER BY 1, 2"#,
            &ids,
            day(w.from),
            day(w.to)
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        Ok(rows
            .into_iter()
            .filter_map(|r| {
                let tag = tags
                    .iter()
                    .find(|t| from_uuid(t.id).to_string() == r.scope_id)?;
                Some(TagActivity {
                    day: r.day,
                    tag_id: from_uuid(tag.id),
                    tag_name: tag.name.clone(),
                    requests: r.requests,
                    prompt_tokens: r.input,
                    completion_tokens: r.output,
                    cache_read_tokens: r.reads,
                    cache_write_tokens: r.writes,
                    spend: r.cost,
                })
            })
            .collect())
    }

    async fn prompt_caching(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
    ) -> Result<Vec<DailyCacheTokens>, RequestLogError> {
        let Some(s) = scope_params(scope) else {
            return Ok(Vec::new());
        };
        let mut tx = self.begin().await?;
        let rows = sqlx::query!(
            r#"SELECT (started_at AT TIME ZONE 'UTC')::date::text AS "day!",
                      sum(sample_weight)::bigint AS "requests!",
                      sum(sample_weight * COALESCE((usage_summary->>'input_uncached')::bigint, 0))::bigint AS "uncached!",
                      sum(sample_weight * COALESCE((usage_summary->>'cache_read')::bigint, 0))::bigint AS "reads!",
                      sum(sample_weight * (COALESCE((usage_summary->>'cache_write_5m')::bigint, 0)
                          + COALESCE((usage_summary->>'cache_write_1h')::bigint, 0)
                          + COALESCE((usage_summary->>'cache_write_12h')::bigint, 0)))::bigint AS "writes!"
                 FROM request_logs
                WHERE started_at >= ($1::text || ' 00:00:00+00')::timestamptz
                  AND started_at < ($2::text || ' 00:00:00+00')::timestamptz
                  AND usage_summary IS NOT NULL AND sample_weight > 0
                  AND ($3 OR org_id = ANY($4) OR team_id = ANY($5) OR project_id = ANY($6)
                       OR (user_id = $7 AND team_id = ANY($8)))
                GROUP BY 1 ORDER BY 1"#,
            day(w.from),
            day(w.to),
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        Ok(rows
            .into_iter()
            .map(|r| DailyCacheTokens {
                day: r.day,
                requests: r.requests,
                input_uncached_tokens: r.uncached,
                cache_read_tokens: r.reads,
                cache_write_tokens: r.writes,
            })
            .collect())
    }
}
