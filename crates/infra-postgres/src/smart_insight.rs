//! Reads of the smart router's session rollups (design §8.24.7).

use litellm_domain::ids::RouterProfileId;
use litellm_ports::smart_insight::{
    BenchmarkWindow, GroupBenchmark, InsightStoreError, RollupPrincipal, SessionRollup,
    SmartBenchmarkRepo, SmartInsightRepo,
};
use serde_json::Value;
use sqlx::PgPool;

use crate::ids::to_uuid;
use crate::pools::PgPools;

/// The rollups through the admin pool.
#[derive(Debug, Clone)]
pub struct PgSmartInsightRepo {
    pool: PgPool,
}

impl PgSmartInsightRepo {
    pub fn new(pools: &PgPools) -> PgSmartInsightRepo {
        PgSmartInsightRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> InsightStoreError {
    InsightStoreError::Db(error.to_string())
}

fn count(value: i32, column: &'static str) -> Result<u64, InsightStoreError> {
    u64::try_from(value).map_err(|_| InsightStoreError::Corrupt(format!("column {column}")))
}

impl SmartInsightRepo for PgSmartInsightRepo {
    async fn session(
        &self,
        principal: RollupPrincipal,
        session_hash: &str,
    ) -> Result<Option<SessionRollup>, InsightStoreError> {
        let (kind, id) = match principal {
            RollupPrincipal::Key(key) => ("api_key", to_uuid(key.ulid())),
            RollupPrincipal::User(user) => ("user", to_uuid(user.ulid())),
        };
        let row = sqlx::query!(
            r#"SELECT mg.name AS router, r.router_type, r.turns, r.last_group,
                      r.cost, r.saved_cost, r.estimated_turns, r.estimated_actual_cost,
                      r.estimated_saved_cost, r.baseline_models
               FROM smart_router_session_rollups r
               JOIN model_groups mg ON mg.id = r.router_group_id
               WHERE r.principal_kind = $1 AND r.principal_id = $2 AND r.session_hash = $3
               ORDER BY r.last_turn_at DESC
               LIMIT 1"#,
            kind,
            id,
            session_hash,
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(|row| {
            Ok(SessionRollup {
                router: row.router,
                router_type: row.router_type,
                turns: count(row.turns, "turns")?,
                last_model: row.last_group,
                cost: row.cost,
                saved_cost: row.saved_cost,
                estimated_turns: count(row.estimated_turns, "estimated_turns")?,
                estimated_actual_cost: row.estimated_actual_cost,
                estimated_saved_cost: row.estimated_saved_cost,
                baseline_models: row.baseline_models,
            })
        })
        .transpose()
    }
}

fn big(value: i64, column: &'static str) -> Result<u64, InsightStoreError> {
    u64::try_from(value).map_err(|_| InsightStoreError::Corrupt(format!("column {column}")))
}

/// A UTC day passed as text and cast in SQL: sqlx has no jiff support (see `ids.rs`).
fn day(date: jiff::civil::Date) -> String {
    date.to_string()
}

impl SmartBenchmarkRepo for PgSmartInsightRepo {
    async fn benchmarks(
        &self,
        profile: RouterProfileId,
        window: &BenchmarkWindow,
    ) -> Result<Vec<GroupBenchmark>, InsightStoreError> {
        let start = day(window.start);
        let end = day(window.end);
        let key = window.key.map(|key| to_uuid(key.ulid()));
        let user = window.user.map(|user| to_uuid(user.ulid()));
        let profile = to_uuid(profile.ulid());
        let rows = sqlx::query!(
            r#"SELECT mg.id AS "group_id!", mg.name AS router, rp.kind AS router_type,
                      d.turns AS "turns!", d.tokens AS "tokens!", d.token_turns AS "token_turns!",
                      d.cost AS "cost!", d.saved AS "saved!", d.est_turns AS "est_turns!",
                      d.est_actual AS "est_actual!", d.est_saved AS "est_saved!",
                      d.classifier AS "classifier!", d.classifier_turns AS "classifier_turns!",
                      s.sessions AS "sessions!", s.session_turns AS "session_turns!",
                      s.seconds AS "seconds!", s.session_tokens AS "session_tokens!",
                      s.unordered AS "unordered!", s.covered AS "covered!", s.hits AS "hits!",
                      s.same_turns AS "same_turns!", s.same_hits AS "same_hits!",
                      s.first_turns AS "first_turns!", s.first_hits AS "first_hits!",
                      s.return_turns AS "return_turns!", s.return_hits AS "return_hits!",
                      s.expired AS "expired!", s.within_ttl AS "within_ttl!",
                      s.ttl_5m AS "ttl_5m!", s.ttl_1h AS "ttl_1h!"
               FROM model_groups mg
               JOIN router_profiles rp ON rp.id = mg.router_profile_id
               CROSS JOIN LATERAL (
                 SELECT COALESCE(sum(r.turns), 0)::bigint AS turns,
                        COALESCE(sum(r.total_tokens), 0)::bigint AS tokens,
                        COALESCE(sum(r.token_recorded_turns), 0)::bigint AS token_turns,
                        COALESCE(sum(r.cost), 0) AS cost, COALESCE(sum(r.saved_cost), 0) AS saved,
                        COALESCE(sum(r.estimated_turns), 0)::bigint AS est_turns,
                        COALESCE(sum(r.estimated_actual_cost), 0) AS est_actual,
                        COALESCE(sum(r.estimated_saved_cost), 0) AS est_saved,
                        COALESCE(sum(r.classifier_cost), 0) AS classifier,
                        COALESCE(sum(r.classifier_cost_recorded_turns), 0)::bigint AS classifier_turns
                 FROM smart_router_daily_rollups r
                 WHERE r.router_group_id = mg.id
                   AND r.day BETWEEN $2::text::date AND $3::text::date
                   AND ($4::uuid IS NULL OR r.principal_id = $4)
                   AND ($5::uuid IS NULL OR r.user_id = $5)) d
               CROSS JOIN LATERAL (
                 SELECT count(*)::bigint AS sessions,
                        COALESCE(sum(r.turns), 0)::bigint AS session_turns,
                        COALESCE(sum(extract(epoch from r.last_turn_at - r.first_turn_at)), 0)::float8 AS seconds,
                        COALESCE(sum(r.total_tokens), 0)::bigint AS session_tokens,
                        COALESCE(sum(r.unordered_turns), 0)::bigint AS unordered,
                        COALESCE(sum(r.covered_turns), 0)::bigint AS covered,
                        COALESCE(sum(r.cache_hits), 0)::bigint AS hits,
                        COALESCE(sum(r.same_turns), 0)::bigint AS same_turns,
                        COALESCE(sum(r.same_hits), 0)::bigint AS same_hits,
                        COALESCE(sum(r.first_visit_turns), 0)::bigint AS first_turns,
                        COALESCE(sum(r.first_visit_hits), 0)::bigint AS first_hits,
                        COALESCE(sum(r.return_turns), 0)::bigint AS return_turns,
                        COALESCE(sum(r.return_hits), 0)::bigint AS return_hits,
                        COALESCE(sum(r.return_expired_misses), 0)::bigint AS expired,
                        COALESCE(sum(r.return_within_ttl_misses), 0)::bigint AS within_ttl,
                        COALESCE(sum(r.ttl_5m_turns), 0)::bigint AS ttl_5m,
                        COALESCE(sum(r.ttl_1h_turns), 0)::bigint AS ttl_1h
                 FROM smart_router_session_rollups r
                 WHERE r.router_group_id = mg.id
                   AND r.first_turn_at < ($3::text::date + 1)
                   AND r.last_turn_at >= $2::text::date
                   AND r.principal_kind = CASE WHEN $4::uuid IS NULL AND $5::uuid IS NOT NULL
                                               THEN 'user' ELSE 'api_key' END
                   AND r.principal_id = COALESCE($4::uuid, $5::uuid, r.principal_id)) s
               WHERE mg.router_profile_id = $1 AND mg.deleted_at IS NULL
               ORDER BY mg.name"#,
            profile,
            start,
            end,
            key,
            user,
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let tiers = sqlx::query!(
            r#"SELECT r.router_group_id AS "group_id!", t.key AS "tier!",
                      sum(t.value::bigint)::bigint AS "turns!"
               FROM smart_router_session_rollups r
               JOIN model_groups mg ON mg.id = r.router_group_id,
                    jsonb_each_text(r.tier_turns) t
               WHERE mg.router_profile_id = $1
                 AND r.first_turn_at < ($3::text::date + 1)
                 AND r.last_turn_at >= $2::text::date
                 AND r.principal_kind = CASE WHEN $4::uuid IS NULL AND $5::uuid IS NOT NULL
                                             THEN 'user' ELSE 'api_key' END
                 AND r.principal_id = COALESCE($4::uuid, $5::uuid, r.principal_id)
               GROUP BY r.router_group_id, t.key"#,
            profile,
            start,
            end,
            key,
            user,
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|row| {
                let mut tier_turns = serde_json::Map::new();
                for tier in tiers.iter().filter(|tier| tier.group_id == row.group_id) {
                    tier_turns.insert(
                        tier.tier.clone(),
                        Value::from(big(tier.turns, "tier_turns")?),
                    );
                }
                Ok(GroupBenchmark {
                    router: row.router,
                    router_type: row.router_type,
                    turns: big(row.turns, "turns")?,
                    total_tokens: big(row.tokens, "tokens")?,
                    token_recorded_turns: big(row.token_turns, "token_turns")?,
                    cost: row.cost,
                    saved_cost: row.saved,
                    estimated_turns: big(row.est_turns, "est_turns")?,
                    estimated_actual_cost: row.est_actual,
                    estimated_saved_cost: row.est_saved,
                    classifier_cost: row.classifier,
                    classifier_cost_recorded_turns: big(row.classifier_turns, "classifier_turns")?,
                    sessions: big(row.sessions, "sessions")?,
                    session_turns: big(row.session_turns, "session_turns")?,
                    session_seconds: row.seconds,
                    session_tokens: big(row.session_tokens, "session_tokens")?,
                    unordered_turns: big(row.unordered, "unordered")?,
                    covered_turns: big(row.covered, "covered")?,
                    cache_hits: big(row.hits, "hits")?,
                    same_turns: big(row.same_turns, "same_turns")?,
                    same_hits: big(row.same_hits, "same_hits")?,
                    first_visit_turns: big(row.first_turns, "first_turns")?,
                    first_visit_hits: big(row.first_hits, "first_hits")?,
                    return_turns: big(row.return_turns, "return_turns")?,
                    return_hits: big(row.return_hits, "return_hits")?,
                    return_expired_misses: big(row.expired, "expired")?,
                    return_within_ttl_misses: big(row.within_ttl, "within_ttl")?,
                    ttl_5m_turns: big(row.ttl_5m, "ttl_5m")?,
                    ttl_1h_turns: big(row.ttl_1h, "ttl_1h")?,
                    tier_turns: Value::Object(tier_turns),
                })
            })
            .collect()
    }
}
