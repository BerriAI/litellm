//! The analytics reads (design §8.26.5): counts come from `request_rollups`, `tool_call_rollups`
//! and `guardrail_rollups`, money and token totals from `spend_rollups`, and the prompt-cache leak
//! report from `request_logs.usage_summary`. Nothing here sums `request_logs.cost_display`.

use std::time::Duration;

use litellm_domain::admin::VisibleScope;
use litellm_ports::request_log::{
    AnalyticsQuery, CacheRate, ClientActivity, ClientUser, DailyCacheTokens, DailyCount, DayWindow,
    DeploymentDay, DeploymentErrors, DeploymentQuery, DeploymentReport, ErrorReport, GuardrailStat,
    Insight, KeyBreakdown, KeyOwner, KeySpend, LeakyKey, Paging, Ranked, RequestGrouping,
    RequestLogError, Requester, RequesterKind, SlowCount, StatusCount, TagActivity, ToolStat,
    TopEntry, UserOwner, UserSpend,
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

    async fn key_spend(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
        q: &KeyBreakdown,
    ) -> Result<Ranked<KeySpend>, RequestLogError> {
        let Some(s) = scope_params(scope) else {
            return Ok(empty_ranking());
        };
        let (org, team, user) = match q.owner {
            KeyOwner::Any | KeyOwner::EndUser(_) | KeyOwner::Agent(_) => (None, None, None),
            KeyOwner::Org(id) => (Some(to_uuid(id)), None, None),
            KeyOwner::Team(id) => (None, Some(to_uuid(id)), None),
            KeyOwner::User(id) => (None, None, Some(to_uuid(id))),
        };
        let pattern = q.search.as_deref().map(like_contains);
        let mut tx = self.begin().await?;
        let keys = sqlx::query!(
            r#"SELECT id, name, key_prefix, team_id, owner_user_id
                 FROM api_keys
                WHERE ($1 OR org_id = ANY($2) OR team_id = ANY($3) OR project_id = ANY($4)
                       OR (owner_user_id = $5 AND team_id = ANY($6)))
                  AND ($7::uuid IS NULL OR org_id = $7)
                  AND ($8::uuid IS NULL OR team_id = $8)
                  AND ($9::uuid IS NULL OR owner_user_id = $9)
                  AND ($10::text IS NULL OR name ILIKE $10 ESCAPE '\' OR key_prefix ILIKE $10 ESCAPE '\')"#,
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams,
            org,
            team,
            user,
            pattern
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        if keys.is_empty() {
            return Ok(empty_ranking());
        }
        let (total, totals) = match q.owner {
            KeyOwner::EndUser(end_user) => {
                let ids: Vec<uuid::Uuid> = keys.iter().map(|k| k.id).collect();
                end_user_key_totals(&mut tx, &s, w, q, to_uuid(end_user), &ids).await?
            }
            KeyOwner::Agent(agent) => {
                let ids: Vec<uuid::Uuid> = keys.iter().map(|k| k.id).collect();
                agent_key_totals(&mut tx, &s, w, q, to_uuid(agent), &ids).await?
            }
            _ => {
                let ids: Vec<String> = keys.iter().map(|k| from_uuid(k.id).to_string()).collect();
                key_rollup_totals(&mut tx, w, q, &ids).await?
            }
        };
        let items = totals
            .into_iter()
            .filter_map(|t| {
                let key = keys.iter().find(|k| k.id == t.key)?;
                Some(KeySpend {
                    key_id: from_uuid(key.id),
                    name: key.name.clone(),
                    key_prefix: key.key_prefix.clone(),
                    team_id: from_uuid(key.team_id),
                    owner_user_id: key.owner_user_id.map(from_uuid),
                    requests: t.requests,
                    prompt_tokens: t.input,
                    completion_tokens: t.output,
                    cache_read_tokens: t.reads,
                    cache_write_tokens: t.writes,
                    spend: t.cost,
                })
            })
            .collect();
        Ok(Ranked { items, total })
    }

    async fn user_spend(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
        owner: UserOwner,
        page: Paging,
    ) -> Result<Ranked<UserSpend>, RequestLogError> {
        let Some(s) = scope_params(scope) else {
            return Ok(empty_ranking());
        };
        let (org, team) = match owner {
            UserOwner::Any => (None, None),
            UserOwner::Org(id) => (Some(to_uuid(id)), None),
            UserOwner::Team(id) => (None, Some(to_uuid(id))),
        };
        let mut tx = self.begin().await?;
        let memberships = sqlx::query!(
            r#"SELECT id, user_id
                 FROM memberships
                WHERE ($1 OR org_id = ANY($2) OR team_id = ANY($3) OR project_id = ANY($4)
                       OR (user_id = $5 AND team_id = ANY($6)))
                  AND ($7::uuid IS NULL OR org_id = $7)
                  AND ($8::uuid IS NULL OR team_id = $8)"#,
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams,
            org,
            team
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        if memberships.is_empty() {
            return Ok(empty_ranking());
        }
        let scope_ids: Vec<String> = memberships
            .iter()
            .map(|m| from_uuid(m.id).to_string())
            .collect();
        let users: Vec<uuid::Uuid> = memberships.iter().map(|m| m.user_id).collect();
        let rows = sqlx::query!(
            r#"WITH g AS (
                 SELECT m.user_id, sum(r.requests)::bigint AS requests,
                        sum(r.input_tokens)::bigint AS input, sum(r.output_tokens)::bigint AS output,
                        sum(r.cache_read_tokens)::bigint AS reads, sum(r.cache_write_tokens)::bigint AS writes,
                        COALESCE(sum(r.cost), 0) AS cost
                   FROM spend_rollups r
                   JOIN unnest($1::text[], $2::uuid[]) AS m(scope_id, user_id) ON m.scope_id = r.scope_id
                  WHERE r.scope_type = 'membership' AND r.period_type = 'day'
                    AND r.period_start >= $3::text::date AND r.period_start < $4::text::date
                  GROUP BY m.user_id),
               page AS (SELECT user_id, requests, input, output, reads, writes, cost FROM g ORDER BY cost DESC, user_id LIMIT $5 OFFSET $6)
               SELECT (SELECT count(*) FROM g)::bigint AS "total!",
                      page.user_id AS "user_id?", page.requests AS "requests?",
                      page.input AS "input?", page.output AS "output?", page.reads AS "reads?",
                      page.writes AS "writes?", page.cost AS "cost?"
                 FROM (SELECT 1) AS one LEFT JOIN page ON true
                ORDER BY page.cost DESC, page.user_id"#,
            &scope_ids,
            &users,
            day(w.from),
            day(w.to),
            i64::from(page.limit),
            i64::from(page.offset)
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        let total = rows.first().map_or(0, |r| r.total);
        let items = rows
            .into_iter()
            .filter_map(|r| {
                Some(UserSpend {
                    user_id: from_uuid(r.user_id?),
                    requests: r.requests.unwrap_or(0),
                    prompt_tokens: r.input.unwrap_or(0),
                    completion_tokens: r.output.unwrap_or(0),
                    cache_read_tokens: r.reads.unwrap_or(0),
                    cache_write_tokens: r.writes.unwrap_or(0),
                    spend: r.cost.unwrap_or_default(),
                })
            })
            .collect();
        Ok(Ranked { items, total })
    }

    async fn requesters(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
        kind: RequesterKind,
        search: Option<&str>,
        page: Paging,
    ) -> Result<Ranked<Requester>, RequestLogError> {
        let Some(s) = scope_params(scope) else {
            return Ok(empty_ranking());
        };
        let pattern = search.map(like_contains);
        let mut tx = self.begin().await?;
        let rows: Vec<RankedRow> = match kind {
            RequesterKind::User => sqlx::query!(
                r#"WITH g AS (
                     SELECT r.user_id AS id, u.email AS label, sum(r.requests)::bigint AS requests
                       FROM request_rollups r LEFT JOIN users u ON u.id = r.user_id
                      WHERE r.day >= $1::text::date AND r.day < $2::text::date AND r.user_id IS NOT NULL
                        AND ($3 OR r.org_id = ANY($4) OR r.team_id = ANY($5) OR r.project_id = ANY($6)
                             OR (r.user_id = $7 AND r.team_id = ANY($8)))
                        AND ($9::text IS NULL OR u.email ILIKE $9 ESCAPE '\')
                      GROUP BY r.user_id, u.email),
                   page AS (SELECT id, label, requests FROM g ORDER BY requests DESC, id LIMIT $10 OFFSET $11)
                   SELECT (SELECT count(*) FROM g)::bigint AS "total!", page.id AS "id?",
                          page.label AS "label?", page.requests AS "requests?"
                     FROM (SELECT 1) AS one LEFT JOIN page ON true
                    ORDER BY page.requests DESC, page.id"#,
                day(w.from),
                day(w.to),
                s.platform,
                &s.orgs,
                &s.teams,
                &s.projects,
                s.own_user,
                &s.own_teams,
                pattern,
                i64::from(page.limit),
                i64::from(page.offset)
            )
            .fetch_all(&mut *tx)
            .await
            .map_err(query_error)?
            .into_iter()
            .map(|r| (r.total, r.id, r.label, r.requests))
            .collect(),
            RequesterKind::EndUser => sqlx::query!(
                r#"WITH g AS (
                     SELECT r.end_user_id AS id, e.external_id AS label, sum(r.requests)::bigint AS requests
                       FROM request_rollups r LEFT JOIN end_users e ON e.id = r.end_user_id
                      WHERE r.day >= $1::text::date AND r.day < $2::text::date AND r.end_user_id IS NOT NULL
                        AND ($3 OR r.org_id = ANY($4) OR r.team_id = ANY($5) OR r.project_id = ANY($6)
                             OR (r.user_id = $7 AND r.team_id = ANY($8)))
                        AND ($9::text IS NULL OR e.external_id ILIKE $9 ESCAPE '\')
                      GROUP BY r.end_user_id, e.external_id),
                   page AS (SELECT id, label, requests FROM g ORDER BY requests DESC, id LIMIT $10 OFFSET $11)
                   SELECT (SELECT count(*) FROM g)::bigint AS "total!", page.id AS "id?",
                          page.label AS "label?", page.requests AS "requests?"
                     FROM (SELECT 1) AS one LEFT JOIN page ON true
                    ORDER BY page.requests DESC, page.id"#,
                day(w.from),
                day(w.to),
                s.platform,
                &s.orgs,
                &s.teams,
                &s.projects,
                s.own_user,
                &s.own_teams,
                pattern,
                i64::from(page.limit),
                i64::from(page.offset)
            )
            .fetch_all(&mut *tx)
            .await
            .map_err(query_error)?
            .into_iter()
            .map(|r| (r.total, r.id, r.label, r.requests))
            .collect(),
        };
        let total = rows.first().map_or(0, |r| r.0);
        let items = rows
            .into_iter()
            .filter_map(|(_, id, label, requests)| {
                Some(Requester {
                    id: from_uuid(id?),
                    label,
                    requests: requests.unwrap_or(0),
                })
            })
            .collect();
        Ok(Ranked { items, total })
    }

    async fn deployments(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
        q: DeploymentQuery,
    ) -> Result<DeploymentReport, RequestLogError> {
        let Some(s) = scope_params(scope) else {
            return Ok(DeploymentReport {
                daily: Vec::new(),
                errors_by_status: Vec::new(),
                slow: Vec::new(),
            });
        };
        let group = to_uuid(q.model_group);
        let key = q.key.map(to_uuid);
        let end_user = q.end_user.map(to_uuid);
        let mut tx = self.begin().await?;
        let daily = sqlx::query!(
            r#"SELECT day::text AS "day!", deployment_id, provider,
                      sum(requests)::bigint AS "requests!", sum(errors)::bigint AS "errors!",
                      sum(duration_ms_sum)::bigint AS "duration!", sum(ttft_ms_sum)::bigint AS "ttft!",
                      sum(ttft_count)::bigint AS "ttft_count!", sum(output_tokens)::bigint AS "output!"
                 FROM request_rollups
                WHERE day >= $1::text::date AND day < $2::text::date
                  AND served_group_id = $9 AND cache_hit IS NOT TRUE
                  AND ($10::uuid IS NULL OR key_id = $10)
                  AND ($11::uuid IS NULL OR end_user_id = $11)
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
            group,
            key,
            end_user
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        let errors = sqlx::query!(
            r#"SELECT deployment_id, http_status, sum(errors)::bigint AS "errors!"
                 FROM request_rollups
                WHERE day >= $1::text::date AND day < $2::text::date
                  AND served_group_id = $9 AND errors > 0
                  AND ($10::uuid IS NULL OR key_id = $10)
                  AND ($11::uuid IS NULL OR end_user_id = $11)
                  AND ($3 OR org_id = ANY($4) OR team_id = ANY($5) OR project_id = ANY($6)
                       OR (user_id = $7 AND team_id = ANY($8)))
                GROUP BY 1, 2 ORDER BY 3 DESC, 1, 2"#,
            day(w.from),
            day(w.to),
            s.platform,
            &s.orgs,
            &s.teams,
            &s.projects,
            s.own_user,
            &s.own_teams,
            group,
            key,
            end_user
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(query_error)?;
        let slow = match q.slow_ms {
            None => Vec::new(),
            Some(ms) => {
                let threshold = i32::try_from(ms).map_err(|_| {
                    RequestLogError::Storage("the slow threshold is out of range".to_owned())
                })?;
                sqlx::query!(
                    r#"SELECT deployment_id, sum(sample_weight)::bigint AS "requests!",
                              COALESCE(sum(sample_weight) FILTER (WHERE duration_ms >= $12), 0)::bigint AS "slow!"
                         FROM request_logs
                        WHERE started_at >= ($1::text || ' 00:00:00+00')::timestamptz
                          AND started_at < ($2::text || ' 00:00:00+00')::timestamptz
                          AND served_group_id = $9 AND cache_hit IS NOT TRUE
                          AND ($10::uuid IS NULL OR key_id = $10)
                          AND ($11::uuid IS NULL OR end_user_id = $11)
                          AND ($3 OR org_id = ANY($4) OR team_id = ANY($5) OR project_id = ANY($6)
                               OR (user_id = $7 AND team_id = ANY($8)))
                        GROUP BY deployment_id ORDER BY 3 DESC, 1"#,
                    day(w.from),
                    day(w.to),
                    s.platform,
                    &s.orgs,
                    &s.teams,
                    &s.projects,
                    s.own_user,
                    &s.own_teams,
                    group,
                    key,
                    end_user,
                    threshold
                )
                .fetch_all(&mut *tx)
                .await
                .map_err(query_error)?
                .into_iter()
                .map(|r| SlowCount {
                    deployment_id: r.deployment_id.map(from_uuid),
                    requests: r.requests,
                    slow: r.slow,
                })
                .collect()
            }
        };
        Ok(DeploymentReport {
            daily: daily
                .into_iter()
                .map(|r| DeploymentDay {
                    day: r.day,
                    deployment_id: r.deployment_id.map(from_uuid),
                    provider: r.provider,
                    requests: r.requests,
                    errors: r.errors,
                    duration_ms_sum: r.duration,
                    ttft_ms_sum: r.ttft,
                    ttft_count: r.ttft_count,
                    output_tokens: r.output,
                })
                .collect(),
            errors_by_status: errors
                .into_iter()
                .map(|r| DeploymentErrors {
                    deployment_id: r.deployment_id.map(from_uuid),
                    http_status: r.http_status,
                    errors: r.errors,
                })
                .collect(),
            slow,
        })
    }
}

/// One row of a requester ranking: the total count, then the requester id, label and requests.
type RankedRow = (i64, Option<uuid::Uuid>, Option<String>, Option<i64>);

fn empty_ranking<T>() -> Ranked<T> {
    Ranked {
        items: Vec::new(),
        total: 0,
    }
}

/// One key's sums over a window, before the key's name and owner are attached.
struct KeyTotal {
    key: uuid::Uuid,
    requests: i64,
    input: i64,
    output: i64,
    reads: i64,
    writes: i64,
    cost: rust_decimal::Decimal,
}

/// The page of `ids` (key ids as ULID text) ranked by the spend of their `key` rollups in the
/// window, and how many of them have a rollup row.
async fn key_rollup_totals(
    tx: &mut sqlx::PgConnection,
    w: DayWindow,
    q: &KeyBreakdown,
    ids: &[String],
) -> Result<(i64, Vec<KeyTotal>), RequestLogError> {
    let rows = sqlx::query!(
        r#"WITH g AS (
                 SELECT scope_id, sum(requests)::bigint AS requests,
                        sum(input_tokens)::bigint AS input, sum(output_tokens)::bigint AS output,
                        sum(cache_read_tokens)::bigint AS reads, sum(cache_write_tokens)::bigint AS writes,
                        COALESCE(sum(cost), 0) AS cost
                   FROM spend_rollups
                  WHERE scope_type = 'key' AND scope_id = ANY($1) AND period_type = 'day'
                    AND period_start >= $2::text::date AND period_start < $3::text::date
                    AND ($4::uuid IS NULL OR (resource_kind = 'model_group' AND resource_id = $4))
                  GROUP BY scope_id),
               page AS (SELECT scope_id, requests, input, output, reads, writes, cost FROM g ORDER BY cost DESC, scope_id LIMIT $5 OFFSET $6)
               SELECT (SELECT count(*) FROM g)::bigint AS "total!",
                      page.scope_id AS "scope_id?", page.requests AS "requests?",
                      page.input AS "input?", page.output AS "output?", page.reads AS "reads?",
                      page.writes AS "writes?", page.cost AS "cost?"
                 FROM (SELECT 1) AS one LEFT JOIN page ON true
                ORDER BY page.cost DESC, page.scope_id"#,
        ids,
        day(w.from),
        day(w.to),
        q.model_group.map(to_uuid),
        i64::from(q.page.limit),
        i64::from(q.page.offset)
    )
    .fetch_all(&mut *tx)
    .await
    .map_err(query_error)?;
    let total = rows.first().map_or(0, |r| r.total);
    let totals = rows
        .into_iter()
        .filter_map(|r| {
            let key = r.scope_id?.parse::<ulid::Ulid>().ok()?;
            Some(KeyTotal {
                key: to_uuid(key),
                requests: r.requests.unwrap_or(0),
                input: r.input.unwrap_or(0),
                output: r.output.unwrap_or(0),
                reads: r.reads.unwrap_or(0),
                writes: r.writes.unwrap_or(0),
                cost: r.cost.unwrap_or_default(),
            })
        })
        .collect();
    Ok((total, totals))
}

/// The page of `ids` ranked by what they spent serving `end_user` in the window, and how many of
/// them served it. The rollups carry no key x end user cut, so the sums come from the ledger's
/// `spend_events` and follow the settlement's rollup rules (`billing::settle::add_rollups`): the
/// cost is billable money only (usage and price-backfill adjustments), a request is a
/// user-originated usage event, and the token columns are those of `token_columns` read from the
/// usage event's detail. The events pass the visible-scope predicate of every other report.
async fn end_user_key_totals(
    tx: &mut sqlx::PgConnection,
    s: &ScopeParams,
    w: DayWindow,
    q: &KeyBreakdown,
    end_user: uuid::Uuid,
    ids: &[uuid::Uuid],
) -> Result<(i64, Vec<KeyTotal>), RequestLogError> {
    let rows = sqlx::query!(
        r#"WITH e AS (
             SELECT key_id,
                    CASE WHEN charge_policy = 'billable' THEN cost ELSE 0 END AS cost,
                    CASE WHEN kind = 'usage' AND origin = 'user' THEN 1 ELSE 0 END AS requests,
                    CASE WHEN kind = 'usage'
                         THEN COALESCE(detail->'llm'->'usage', detail->'service'->'usage',
                                       detail->'storage'->'usage') END AS u
               FROM spend_events
              WHERE end_user_id = $1 AND key_id = ANY($2)
                AND event_at >= ($3::text || ' 00:00:00+00')::timestamptz
                AND event_at < ($4::text || ' 00:00:00+00')::timestamptz
                AND ($5::uuid IS NULL OR (resource_kind = 'model_group' AND resource_id = $5))
                AND ($6 OR org_id = ANY($7) OR team_id = ANY($8) OR project_id = ANY($9)
                     OR (user_id = $10 AND team_id = ANY($11)))),
           g AS (
             SELECT key_id, sum(requests)::bigint AS requests,
                    sum(COALESCE((u->>'input_uncached')::bigint, 0) + COALESCE((u->>'audio_in')::bigint, 0)
                        + COALESCE((u->>'image_in')::bigint, 0) + COALESCE((u->>'video_in')::bigint, 0))::bigint AS input,
                    sum(COALESCE((u->>'output_text')::bigint, 0) + COALESCE((u->>'output_reasoning')::bigint, 0)
                        + COALESCE((u->>'audio_out')::bigint, 0) + COALESCE((u->>'image_out')::bigint, 0))::bigint AS output,
                    sum(COALESCE((u->>'cache_read')::bigint, 0) + COALESCE((u->>'cache_read_audio')::bigint, 0)
                        + COALESCE((u->>'cache_read_image')::bigint, 0))::bigint AS reads,
                    sum(COALESCE((u->>'cache_write_5m')::bigint, 0) + COALESCE((u->>'cache_write_1h')::bigint, 0)
                        + COALESCE((u->>'cache_write_12h')::bigint, 0))::bigint AS writes,
                    COALESCE(sum(cost), 0) AS cost
               FROM e GROUP BY key_id),
           page AS (SELECT key_id, requests, input, output, reads, writes, cost FROM g ORDER BY cost DESC, key_id LIMIT $12 OFFSET $13)
           SELECT (SELECT count(*) FROM g)::bigint AS "total!",
                  page.key_id AS "key_id?", page.requests AS "requests?",
                  page.input AS "input?", page.output AS "output?", page.reads AS "reads?",
                  page.writes AS "writes?", page.cost AS "cost?"
             FROM (SELECT 1) AS one LEFT JOIN page ON true
            ORDER BY page.cost DESC, page.key_id"#,
        end_user,
        ids,
        day(w.from),
        day(w.to),
        q.model_group.map(to_uuid),
        s.platform,
        &s.orgs,
        &s.teams,
        &s.projects,
        s.own_user,
        &s.own_teams,
        i64::from(q.page.limit),
        i64::from(q.page.offset)
    )
    .fetch_all(&mut *tx)
    .await
    .map_err(query_error)?;
    let total = rows.first().map_or(0, |r| r.total);
    let totals = rows
        .into_iter()
        .filter_map(|r| {
            Some(KeyTotal {
                key: r.key_id?,
                requests: r.requests.unwrap_or(0),
                input: r.input.unwrap_or(0),
                output: r.output.unwrap_or(0),
                reads: r.reads.unwrap_or(0),
                writes: r.writes.unwrap_or(0),
                cost: r.cost.unwrap_or_default(),
            })
        })
        .collect();
    Ok((total, totals))
}

/// The page of `ids` ranked by what of their spend was billed to `agent` in the window
/// (`agent_billing_id`, §8.23.7), and how many of them have such spend. The rollups carry no key x
/// agent cut, so the sums come from the ledger's
/// `spend_events` and follow the settlement's rollup rules (`billing::settle::add_rollups`): the
/// cost is billable money only (usage and price-backfill adjustments), a request is a
/// user-originated usage event, and the token columns are those of `token_columns` read from the
/// usage event's detail. The events pass the visible-scope predicate of every other report.
async fn agent_key_totals(
    tx: &mut sqlx::PgConnection,
    s: &ScopeParams,
    w: DayWindow,
    q: &KeyBreakdown,
    agent: uuid::Uuid,
    ids: &[uuid::Uuid],
) -> Result<(i64, Vec<KeyTotal>), RequestLogError> {
    let rows = sqlx::query!(
        r#"WITH e AS (
             SELECT key_id,
                    CASE WHEN charge_policy = 'billable' THEN cost ELSE 0 END AS cost,
                    CASE WHEN kind = 'usage' AND origin = 'user' THEN 1 ELSE 0 END AS requests,
                    CASE WHEN kind = 'usage'
                         THEN COALESCE(detail->'llm'->'usage', detail->'service'->'usage',
                                       detail->'storage'->'usage') END AS u
               FROM spend_events
              WHERE agent_billing_id = $1 AND key_id = ANY($2)
                AND event_at >= ($3::text || ' 00:00:00+00')::timestamptz
                AND event_at < ($4::text || ' 00:00:00+00')::timestamptz
                AND ($5::uuid IS NULL OR (resource_kind = 'model_group' AND resource_id = $5))
                AND ($6 OR org_id = ANY($7) OR team_id = ANY($8) OR project_id = ANY($9)
                     OR (user_id = $10 AND team_id = ANY($11)))),
           g AS (
             SELECT key_id, sum(requests)::bigint AS requests,
                    sum(COALESCE((u->>'input_uncached')::bigint, 0) + COALESCE((u->>'audio_in')::bigint, 0)
                        + COALESCE((u->>'image_in')::bigint, 0) + COALESCE((u->>'video_in')::bigint, 0))::bigint AS input,
                    sum(COALESCE((u->>'output_text')::bigint, 0) + COALESCE((u->>'output_reasoning')::bigint, 0)
                        + COALESCE((u->>'audio_out')::bigint, 0) + COALESCE((u->>'image_out')::bigint, 0))::bigint AS output,
                    sum(COALESCE((u->>'cache_read')::bigint, 0) + COALESCE((u->>'cache_read_audio')::bigint, 0)
                        + COALESCE((u->>'cache_read_image')::bigint, 0))::bigint AS reads,
                    sum(COALESCE((u->>'cache_write_5m')::bigint, 0) + COALESCE((u->>'cache_write_1h')::bigint, 0)
                        + COALESCE((u->>'cache_write_12h')::bigint, 0))::bigint AS writes,
                    COALESCE(sum(cost), 0) AS cost
               FROM e GROUP BY key_id),
           page AS (SELECT key_id, requests, input, output, reads, writes, cost FROM g ORDER BY cost DESC, key_id LIMIT $12 OFFSET $13)
           SELECT (SELECT count(*) FROM g)::bigint AS "total!",
                  page.key_id AS "key_id?", page.requests AS "requests?",
                  page.input AS "input?", page.output AS "output?", page.reads AS "reads?",
                  page.writes AS "writes?", page.cost AS "cost?"
             FROM (SELECT 1) AS one LEFT JOIN page ON true
            ORDER BY page.cost DESC, page.key_id"#,
        agent,
        ids,
        day(w.from),
        day(w.to),
        q.model_group.map(to_uuid),
        s.platform,
        &s.orgs,
        &s.teams,
        &s.projects,
        s.own_user,
        &s.own_teams,
        i64::from(q.page.limit),
        i64::from(q.page.offset)
    )
    .fetch_all(&mut *tx)
    .await
    .map_err(query_error)?;
    let total = rows.first().map_or(0, |r| r.total);
    let totals = rows
        .into_iter()
        .filter_map(|r| {
            Some(KeyTotal {
                key: r.key_id?,
                requests: r.requests.unwrap_or(0),
                input: r.input.unwrap_or(0),
                output: r.output.unwrap_or(0),
                reads: r.reads.unwrap_or(0),
                writes: r.writes.unwrap_or(0),
                cost: r.cost.unwrap_or_default(),
            })
        })
        .collect();
    Ok((total, totals))
}

/// A case-insensitive "contains" pattern for `ILIKE … ESCAPE '\'`: the text's own wildcards match
/// themselves.
fn like_contains(text: &str) -> String {
    let mut pattern = String::with_capacity(text.len() + 2);
    pattern.push('%');
    for ch in text.chars() {
        if matches!(ch, '\\' | '%' | '_') {
            pattern.push('\\');
        }
        pattern.push(ch);
    }
    pattern.push('%');
    pattern
}
