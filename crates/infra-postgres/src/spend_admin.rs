//! Spend reads of the management API (design §8.11 `spend`, `spend/events`; plan P10 Task 24):
//! rollups and events through the analytics pool, which is the read replica when one is
//! configured (D20). Rollup scope ids are ULID text, so the owners are resolved by the caller
//! first and matched here by that text.

use litellm_domain::ids::{
    AgentId, ApiKeyId, MembershipId, OrgId, ProjectId, RequestId, TeamId, UserId,
};
use litellm_domain::money::Money;
use litellm_ports::spend::{
    AgentSpendQuery, MembershipRef, RollupGroup, SpendEventRow, SpendKey, SpendQuery,
    SpendReadRepo, SpendRow,
};
use litellm_ports::tenancy::TenancyError;
use sqlx::PgPool;

use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;
use crate::tenancy::persistence;

/// Spend reads through the analytics pool.
#[derive(Debug, Clone)]
pub struct PgSpendReadRepo {
    pool: PgPool,
}

impl PgSpendReadRepo {
    pub fn new(pools: &PgPools) -> PgSpendReadRepo {
        PgSpendReadRepo {
            pool: pools.analytics().clone(),
        }
    }

    async fn by_resource(&self, q: &SpendQuery) -> Result<Vec<SpendRow>, TenancyError> {
        let after: Option<&SpendKey> = q.after.as_ref();
        let rows = sqlx::query!(
            r#"SELECT scope_id AS "scope_id!", period_start::text AS "period_start!",
                      resource_kind AS "resource_kind!", resource_id::text AS "resource_id!",
                      sum(cost) AS "cost!", sum(metered_only_cost) AS "metered_only_cost!",
                      sum(input_tokens)::int8 AS "input_tokens!",
                      sum(output_tokens)::int8 AS "output_tokens!",
                      sum(cache_read_tokens)::int8 AS "cache_read_tokens!",
                      sum(cache_write_tokens)::int8 AS "cache_write_tokens!",
                      sum(requests)::int8 AS "requests!"
                 FROM spend_rollups
                WHERE scope_type = $1 AND scope_id = ANY($2) AND period_type = $3
                  AND period_start >= $4::text::date AND period_start < $5::text::date
                  AND ($6::text IS NULL
                       OR (scope_id, period_start, resource_kind, resource_id)
                          > ($6, $7::text::date, $8::text, $9::text::uuid))
                GROUP BY scope_id, period_start, resource_kind, resource_id
                ORDER BY scope_id, period_start, resource_kind, resource_id
                LIMIT $10"#,
            q.scope_type,
            &q.scope_ids,
            q.granularity.as_str(),
            q.from,
            q.to,
            after.map(|k| k.scope_id.as_str()),
            after.map(|k| k.period_start.as_str()),
            after.map(|k| k.a.as_str()),
            after.map(|k| k.b.as_str()),
            i64::from(q.limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| SpendRow {
                scope_id: r.scope_id,
                period_start: r.period_start,
                resource_kind: Some(r.resource_kind),
                resource_id: Some(r.resource_id),
                provider: None,
                cost: Money::new(r.cost),
                metered_only_cost: Money::new(r.metered_only_cost),
                input_tokens: r.input_tokens,
                output_tokens: r.output_tokens,
                cache_read_tokens: r.cache_read_tokens,
                cache_write_tokens: r.cache_write_tokens,
                requests: r.requests,
            })
            .collect())
    }

    async fn by_provider(&self, q: &SpendQuery) -> Result<Vec<SpendRow>, TenancyError> {
        let after: Option<&SpendKey> = q.after.as_ref();
        let rows = sqlx::query!(
            r#"SELECT scope_id AS "scope_id!", period_start::text AS "period_start!",
                      provider AS "provider!",
                      sum(cost) AS "cost!", sum(metered_only_cost) AS "metered_only_cost!",
                      sum(input_tokens)::int8 AS "input_tokens!",
                      sum(output_tokens)::int8 AS "output_tokens!",
                      sum(cache_read_tokens)::int8 AS "cache_read_tokens!",
                      sum(cache_write_tokens)::int8 AS "cache_write_tokens!",
                      sum(requests)::int8 AS "requests!"
                 FROM spend_rollups
                WHERE scope_type = $1 AND scope_id = ANY($2) AND period_type = $3
                  AND period_start >= $4::text::date AND period_start < $5::text::date
                  AND ($6::text IS NULL
                       OR (scope_id, period_start, provider) > ($6, $7::text::date, $8::text))
                GROUP BY scope_id, period_start, provider
                ORDER BY scope_id, period_start, provider
                LIMIT $9"#,
            q.scope_type,
            &q.scope_ids,
            q.granularity.as_str(),
            q.from,
            q.to,
            after.map(|k| k.scope_id.as_str()),
            after.map(|k| k.period_start.as_str()),
            after.map(|k| k.a.as_str()),
            i64::from(q.limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| SpendRow {
                scope_id: r.scope_id,
                period_start: r.period_start,
                resource_kind: None,
                resource_id: None,
                provider: Some(r.provider),
                cost: Money::new(r.cost),
                metered_only_cost: Money::new(r.metered_only_cost),
                input_tokens: r.input_tokens,
                output_tokens: r.output_tokens,
                cache_read_tokens: r.cache_read_tokens,
                cache_write_tokens: r.cache_write_tokens,
                requests: r.requests,
            })
            .collect())
    }
}

impl SpendReadRepo for PgSpendReadRepo {
    async fn rollups(&self, query: &SpendQuery) -> Result<Vec<SpendRow>, TenancyError> {
        match query.group {
            RollupGroup::Resource => self.by_resource(query).await,
            RollupGroup::Provider => self.by_provider(query).await,
        }
    }

    async fn agent_owner(&self, agent: AgentId) -> Result<Option<Option<OrgId>>, TenancyError> {
        let row = sqlx::query!(
            "SELECT owner_org FROM agents WHERE id = $1",
            to_uuid(agent.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(row.map(|r| r.owner_org.map(|o| OrgId::new(from_uuid(o)))))
    }

    async fn agent_rollups(&self, q: &AgentSpendQuery) -> Result<Vec<SpendRow>, TenancyError> {
        let after: Option<&SpendKey> = q.after.as_ref();
        let rows = sqlx::query!(
            r#"SELECT period_start::text AS "period_start!",
                      resource_kind AS "resource_kind!", resource_id::text AS "resource_id!",
                      sum(cost) AS "cost!", sum(metered_only_cost) AS "metered_only_cost!",
                      sum(input_tokens)::int8 AS "input_tokens!",
                      sum(output_tokens)::int8 AS "output_tokens!",
                      sum(cache_read_tokens)::int8 AS "cache_read_tokens!",
                      sum(cache_write_tokens)::int8 AS "cache_write_tokens!",
                      sum(requests)::int8 AS "requests!"
                 FROM spend_rollups
                WHERE scope_type = 'org_team' AND resource_kind = 'agent'
                  AND resource_id = $1 AND period_type = $2
                  AND period_start >= $3::text::date AND period_start < $4::text::date
                  AND ($5::text IS NULL OR period_start > $5::text::date)
                GROUP BY period_start, resource_kind, resource_id
                ORDER BY period_start
                LIMIT $6"#,
            to_uuid(q.agent.ulid()),
            q.granularity.as_str(),
            q.from,
            q.to,
            after.map(|k| k.period_start.as_str()),
            i64::from(q.limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| SpendRow {
                scope_id: q.agent.to_string(),
                period_start: r.period_start,
                resource_kind: Some(r.resource_kind),
                resource_id: Some(r.resource_id),
                provider: None,
                cost: Money::new(r.cost),
                metered_only_cost: Money::new(r.metered_only_cost),
                input_tokens: r.input_tokens,
                output_tokens: r.output_tokens,
                cache_read_tokens: r.cache_read_tokens,
                cache_write_tokens: r.cache_write_tokens,
                requests: r.requests,
            })
            .collect())
    }

    async fn events_by_request(
        &self,
        request: RequestId,
    ) -> Result<Vec<SpendEventRow>, TenancyError> {
        let rows = sqlx::query!(
            r#"SELECT event_id, to_char(event_at AT TIME ZONE 'UTC',
                                        'YYYY-MM-DD"T"HH24:MI:SS.US"Z"') AS "event_at!",
                      operation_id, request_id, attempt_index, role, origin, kind, status,
                      org_id, team_id, project_id, key_id, user_id, resource_kind, resource_id,
                      provider, cost, price_missing, tags
                 FROM spend_events
                WHERE request_id = $1
                ORDER BY event_at, event_id"#,
            to_uuid(request.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| SpendEventRow {
                event_id: from_uuid(r.event_id).to_string(),
                event_at: r.event_at,
                operation_id: from_uuid(r.operation_id).to_string(),
                request_id: RequestId::from_ulid(from_uuid(r.request_id)).to_string(),
                attempt_index: r.attempt_index,
                role: r.role,
                origin: r.origin,
                kind: r.kind,
                status: r.status,
                org: OrgId::new(from_uuid(r.org_id)),
                team: TeamId::new(from_uuid(r.team_id)),
                project: r.project_id.map(|id| ProjectId::new(from_uuid(id))),
                key: r.key_id.map(|id| ApiKeyId::new(from_uuid(id))),
                user: r.user_id.map(|id| UserId::new(from_uuid(id))),
                resource_kind: r.resource_kind,
                resource_id: from_uuid(r.resource_id).to_string(),
                provider: r.provider,
                cost: Money::new(r.cost),
                price_missing: r.price_missing,
                tags: r.tags,
            })
            .collect())
    }

    async fn memberships_of_user(&self, user: UserId) -> Result<Vec<MembershipRef>, TenancyError> {
        let rows = sqlx::query!(
            "SELECT id, org_id, team_id, project_id FROM memberships WHERE user_id = $1 ORDER BY id",
            to_uuid(user.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| MembershipRef {
                id: MembershipId::new(from_uuid(r.id)),
                org: OrgId::new(from_uuid(r.org_id)),
                team: r.team_id.map(|id| TeamId::new(from_uuid(id))),
                project: r.project_id.map(|id| ProjectId::new(from_uuid(id))),
            })
            .collect())
    }

    async fn team_memberships(
        &self,
        team: TeamId,
    ) -> Result<Vec<(MembershipId, UserId)>, TenancyError> {
        let rows = sqlx::query!(
            "SELECT id, user_id FROM memberships WHERE team_id = $1 ORDER BY id",
            to_uuid(team.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| {
                (
                    MembershipId::new(from_uuid(r.id)),
                    UserId::new(from_uuid(r.user_id)),
                )
            })
            .collect())
    }
}
