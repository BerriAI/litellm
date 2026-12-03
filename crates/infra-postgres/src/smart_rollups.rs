//! The smart router rollups (design §8.24.7): a settled user turn of a routed request is folded
//! once into the session rollup of its key and of its user and into the daily rollup of its key,
//! in the transaction that records the event as folded. The session row is locked while it is
//! read and written, so the turns of one session are folded one at a time.

use std::collections::BTreeMap;

use litellm_domain::smart_routing::decision::RoutingDecision;
use litellm_domain::smart_routing::profile::RouterKind;
use litellm_domain::smart_routing::rollup::{
    Bucket, CACHE_TTL_1H_SECONDS, CACHE_TTL_5M_SECONDS, Miss, ModelClock, SessionState, apply,
    classify_turn,
};
use litellm_ports::jobs::{JobError, LeaderLease};
use litellm_ports::smart_rollups::{RollupStoreError, RollupTurn, SmartRollupStore, TurnOutcome};
use rust_decimal::Decimal;
use serde_json::{Map, Value, json};
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{to_uuid, ts_to_micros};
use crate::jobs::fence;
use crate::pools::PgPools;

/// The rollups through the admin pool; the leader's purge runs on the jobs pool.
#[derive(Debug, Clone)]
pub struct PgSmartRollupStore {
    pool: PgPool,
    jobs: PgPool,
}

impl PgSmartRollupStore {
    pub fn new(pools: &PgPools) -> PgSmartRollupStore {
        PgSmartRollupStore {
            pool: pools.admin().clone(),
            jobs: pools.jobs().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> RollupStoreError {
    RollupStoreError::Db(error.to_string())
}

fn fenced(error: JobError) -> RollupStoreError {
    match error {
        JobError::Fenced { mine, current } => RollupStoreError::Fenced { mine, current },
        other => db(other),
    }
}

fn corrupt(column: &'static str) -> RollupStoreError {
    RollupStoreError::Corrupt(format!("column {column}"))
}

/// The settled facts of the turn that only the `spend_events` row has.
struct Settled {
    decision: RoutingDecision,
    saved: Option<Decimal>,
}

/// One session rollup row: the cache bookkeeping and the sums.
struct Session {
    first_turn_at: i64,
    last_turn_at: i64,
    last_group: String,
    models: Value,
    turns: i32,
    unordered_turns: i32,
    covered_turns: i32,
    cache_hits: i32,
    same_turns: i32,
    same_hits: i32,
    first_visit_turns: i32,
    first_visit_hits: i32,
    return_turns: i32,
    return_hits: i32,
    return_expired_misses: i32,
    return_within_ttl_misses: i32,
    ttl_5m_turns: i32,
    ttl_1h_turns: i32,
    total_tokens: i64,
    cost: Decimal,
    saved_cost: Decimal,
    classifier_cost: Decimal,
    classifier_cost_recorded_turns: i32,
    tier_turns: Value,
    baseline_models: Value,
}

fn clocks(models: &Value) -> BTreeMap<String, ModelClock> {
    models
        .as_object()
        .map(|map| {
            map.iter()
                .filter_map(|(name, clock)| {
                    let at = clock.get("at")?.as_f64()?;
                    let ttl = clock
                        .get("ttl")
                        .and_then(Value::as_u64)
                        .and_then(|ttl| u32::try_from(ttl).ok());
                    Some((name.clone(), ModelClock { at, ttl }))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn clocks_json(models: &BTreeMap<String, ModelClock>) -> Value {
    Value::Object(
        models
            .iter()
            .map(|(name, clock)| (name.clone(), json!({"at": clock.at, "ttl": clock.ttl})))
            .collect::<Map<String, Value>>(),
    )
}

/// `counts[key] += 1` of a JSON object of counters.
fn bump(counts: &Value, key: &str) -> Value {
    let mut map = counts.as_object().cloned().unwrap_or_default();
    let next = map.get(key).and_then(Value::as_u64).unwrap_or(0) + 1;
    map.insert(key.to_owned(), json!(next));
    Value::Object(map)
}

fn epoch_seconds(micros: i64) -> f64 {
    micros as f64 / 1_000_000.0
}

impl Session {
    /// The session with `turn` folded in.
    fn fold(&mut self, turn: &RollupTurn, served: &str, settled: &Settled, turn_micros: i64) {
        let turn_at = epoch_seconds(turn_micros);
        let state = (self.turns > 0).then(|| SessionState {
            last_turn_at: epoch_seconds(self.last_turn_at),
            last_model: self.last_group.clone(),
            models: clocks(&self.models),
        });
        let bucket = classify_turn(state.as_ref(), served, turn_at, &turn.cache);
        let next = apply(state.as_ref(), served, turn_at, &turn.cache);
        let hit = turn.cache.covered && turn.cache.hit();
        let hit_count = i32::from(hit);
        self.turns += 1;
        self.covered_turns += i32::from(turn.cache.covered);
        self.cache_hits += hit_count;
        match bucket {
            Bucket::Unordered => self.unordered_turns += 1,
            Bucket::Same => {
                self.same_turns += 1;
                self.same_hits += hit_count;
            }
            Bucket::FirstVisit => {
                self.first_visit_turns += 1;
                self.first_visit_hits += hit_count;
            }
            Bucket::Return(miss) => {
                self.return_turns += 1;
                self.return_hits += hit_count;
                match miss {
                    Some(Miss::Expired) => self.return_expired_misses += 1,
                    Some(Miss::WithinTtl) => self.return_within_ttl_misses += 1,
                    None => {}
                }
            }
        }
        match turn.cache.write_ttl_seconds {
            Some(CACHE_TTL_5M_SECONDS) => self.ttl_5m_turns += 1,
            Some(CACHE_TTL_1H_SECONDS) => self.ttl_1h_turns += 1,
            _ => {}
        }
        if self.turns == 1 {
            self.first_turn_at = turn_micros;
        }
        self.last_turn_at = self.last_turn_at.max(turn_micros);
        self.last_group = next.last_model;
        self.models = clocks_json(&next.models);
        self.total_tokens += i64::try_from(turn.total_tokens).unwrap_or(i64::MAX);
        self.cost += turn.cost;
        self.saved_cost += settled.saved.unwrap_or(Decimal::ZERO);
        if let Some(cost) = settled.decision.classifier_cost {
            self.classifier_cost += cost.amount();
            self.classifier_cost_recorded_turns += 1;
        }
        if let Some(tier) = &settled.decision.tier {
            self.tier_turns = bump(&self.tier_turns, tier);
        }
        if let Some(model) = &settled.decision.savings_baseline_model {
            self.baseline_models = bump(&self.baseline_models, model);
        }
    }
}

async fn settled(
    conn: &mut PgConnection,
    turn: &RollupTurn,
) -> Result<Option<Settled>, RollupStoreError> {
    let row = sqlx::query!(
        "SELECT routing_decision, saved_spend FROM spend_events
         WHERE event_id = $1
           AND event_at = timestamptz 'epoch' + $2::bigint * interval '1 microsecond'",
        to_uuid(turn.event_id.ulid()),
        ts_to_micros(turn.event_at),
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    let Some(value) = row.as_ref().and_then(|row| row.routing_decision.clone()) else {
        return Ok(None);
    };
    let decision: RoutingDecision = match serde_json::from_value(value) {
        Ok(decision) => decision,
        Err(error) => {
            tracing::error!(event = "routing_decision_unreadable", event_id = %turn.event_id, %error);
            return Ok(None);
        }
    };
    // A semantic router records no routing decision of its own and is not rolled up.
    if decision.router_type == RouterKind::Semantic {
        return Ok(None);
    }
    Ok(Some(Settled {
        decision,
        saved: row.and_then(|row| row.saved_spend),
    }))
}

async fn fold_session(
    conn: &mut PgConnection,
    kind: &'static str,
    principal: Uuid,
    session_hash: &str,
    turn: &RollupTurn,
    served: &str,
    settled: &Settled,
) -> Result<(), RollupStoreError> {
    let micros = ts_to_micros(turn.event_at);
    let group = to_uuid(settled.decision.router_group_id.ulid());
    // The row exists, empty, before it is locked: two first turns cannot both insert it.
    sqlx::query!(
        "INSERT INTO smart_router_session_rollups
           (router_group_id, principal_kind, principal_id, session_hash, org_id, router_type,
            first_turn_at, last_turn_at, last_group)
         VALUES ($1, $2, $3, $4, $5, $6,
                 timestamptz 'epoch' + $7::bigint * interval '1 microsecond',
                 timestamptz 'epoch' + $7::bigint * interval '1 microsecond', $8)
         ON CONFLICT (router_group_id, principal_kind, principal_id, session_hash) DO NOTHING",
        group,
        kind,
        principal,
        session_hash,
        to_uuid(turn.org.ulid()),
        settled.decision.router_type.name(),
        micros,
        served,
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    let row = sqlx::query!(
        r#"SELECT (extract(epoch from first_turn_at) * 1000000)::bigint AS "first_us!",
                  (extract(epoch from last_turn_at) * 1000000)::bigint AS "last_us!",
                  last_group, models, turns, unordered_turns, covered_turns, cache_hits,
                  same_turns, same_hits, first_visit_turns, first_visit_hits, return_turns,
                  return_hits, return_expired_misses, return_within_ttl_misses, ttl_5m_turns,
                  ttl_1h_turns, total_tokens, cost, saved_cost, classifier_cost,
                  classifier_cost_recorded_turns, tier_turns, baseline_models
           FROM smart_router_session_rollups
           WHERE router_group_id = $1 AND principal_kind = $2 AND principal_id = $3
             AND session_hash = $4
           FOR UPDATE"#,
        group,
        kind,
        principal,
        session_hash,
    )
    .fetch_one(&mut *conn)
    .await
    .map_err(db)?;
    let mut session = Session {
        first_turn_at: row.first_us,
        last_turn_at: row.last_us,
        last_group: row.last_group,
        models: row.models,
        turns: row.turns,
        unordered_turns: row.unordered_turns,
        covered_turns: row.covered_turns,
        cache_hits: row.cache_hits,
        same_turns: row.same_turns,
        same_hits: row.same_hits,
        first_visit_turns: row.first_visit_turns,
        first_visit_hits: row.first_visit_hits,
        return_turns: row.return_turns,
        return_hits: row.return_hits,
        return_expired_misses: row.return_expired_misses,
        return_within_ttl_misses: row.return_within_ttl_misses,
        ttl_5m_turns: row.ttl_5m_turns,
        ttl_1h_turns: row.ttl_1h_turns,
        total_tokens: row.total_tokens,
        cost: row.cost,
        saved_cost: row.saved_cost,
        classifier_cost: row.classifier_cost,
        classifier_cost_recorded_turns: row.classifier_cost_recorded_turns,
        tier_turns: row.tier_turns,
        baseline_models: row.baseline_models,
    };
    session.fold(turn, served, settled, micros);
    sqlx::query!(
        "UPDATE smart_router_session_rollups SET
           first_turn_at = timestamptz 'epoch' + $5::bigint * interval '1 microsecond',
           last_turn_at = timestamptz 'epoch' + $6::bigint * interval '1 microsecond',
           last_group = $7, models = $8, turns = $9, unordered_turns = $10, covered_turns = $11,
           cache_hits = $12, same_turns = $13, same_hits = $14, first_visit_turns = $15,
           first_visit_hits = $16, return_turns = $17, return_hits = $18,
           return_expired_misses = $19, return_within_ttl_misses = $20, ttl_5m_turns = $21,
           ttl_1h_turns = $22, total_tokens = $23, cost = $24, saved_cost = $25,
           classifier_cost = $26, classifier_cost_recorded_turns = $27, tier_turns = $28,
           baseline_models = $29
         WHERE router_group_id = $1 AND principal_kind = $2 AND principal_id = $3
           AND session_hash = $4",
        group,
        kind,
        principal,
        session_hash,
        session.first_turn_at,
        session.last_turn_at,
        session.last_group,
        session.models,
        session.turns,
        session.unordered_turns,
        session.covered_turns,
        session.cache_hits,
        session.same_turns,
        session.same_hits,
        session.first_visit_turns,
        session.first_visit_hits,
        session.return_turns,
        session.return_hits,
        session.return_expired_misses,
        session.return_within_ttl_misses,
        session.ttl_5m_turns,
        session.ttl_1h_turns,
        session.total_tokens,
        session.cost,
        session.saved_cost,
        session.classifier_cost,
        session.classifier_cost_recorded_turns,
        session.tier_turns,
        session.baseline_models,
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    Ok(())
}

async fn fold_daily(
    conn: &mut PgConnection,
    key: Uuid,
    turn: &RollupTurn,
    settled: &Settled,
) -> Result<(), RollupStoreError> {
    let classifier = settled.decision.classifier_cost.map(|cost| cost.amount());
    sqlx::query!(
        "INSERT INTO smart_router_daily_rollups
           (day, principal_id, user_id, router_group_id, org_id, router_type, turns, total_tokens,
            token_recorded_turns, cost, saved_cost, classifier_cost, classifier_cost_recorded_turns)
         VALUES (((timestamptz 'epoch' + $1::bigint * interval '1 microsecond') AT TIME ZONE 'UTC')::date,
                 $2, $3, $4, $5, $6, 1, $7, $8, $9, $10, $11, $12)
         ON CONFLICT (day, principal_id, user_id, router_group_id) DO UPDATE SET
           turns = smart_router_daily_rollups.turns + 1,
           total_tokens = smart_router_daily_rollups.total_tokens + EXCLUDED.total_tokens,
           token_recorded_turns = smart_router_daily_rollups.token_recorded_turns
                                  + EXCLUDED.token_recorded_turns,
           cost = smart_router_daily_rollups.cost + EXCLUDED.cost,
           saved_cost = smart_router_daily_rollups.saved_cost + EXCLUDED.saved_cost,
           classifier_cost = smart_router_daily_rollups.classifier_cost + EXCLUDED.classifier_cost,
           classifier_cost_recorded_turns = smart_router_daily_rollups.classifier_cost_recorded_turns
                                            + EXCLUDED.classifier_cost_recorded_turns",
        ts_to_micros(turn.event_at),
        key,
        turn.user.map(|user| to_uuid(user.ulid())),
        to_uuid(settled.decision.router_group_id.ulid()),
        to_uuid(turn.org.ulid()),
        settled.decision.router_type.name(),
        i64::try_from(turn.total_tokens).unwrap_or(i64::MAX),
        i32::from(turn.total_tokens > 0),
        turn.cost,
        settled.saved.unwrap_or(Decimal::ZERO),
        classifier.unwrap_or(Decimal::ZERO),
        i32::from(classifier.is_some()),
    )
    .execute(conn)
    .await
    .map_err(db)?;
    Ok(())
}

impl SmartRollupStore for PgSmartRollupStore {
    async fn apply_turn(&self, turn: &RollupTurn) -> Result<TurnOutcome, RollupStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let Some(settled) = settled(&mut tx, turn).await? else {
            return Ok(TurnOutcome::NotRouted);
        };
        let first = sqlx::query!(
            "INSERT INTO smart_router_rollup_events (event_id, event_at)
             VALUES ($1, timestamptz 'epoch' + $2::bigint * interval '1 microsecond')
             ON CONFLICT (event_id) DO NOTHING",
            to_uuid(turn.event_id.ulid()),
            ts_to_micros(turn.event_at),
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        if first == 0 {
            return Ok(TurnOutcome::Duplicate);
        }
        let served = sqlx::query_scalar!(
            "SELECT name FROM model_groups WHERE id = $1",
            to_uuid(turn.served_group.ulid()),
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or_else(|| corrupt("served_group"))?;
        if let Some(session) = &turn.session {
            if let Some(key) = turn.key {
                fold_session(
                    &mut tx,
                    "api_key",
                    to_uuid(key.ulid()),
                    session,
                    turn,
                    &served,
                    &settled,
                )
                .await?;
            }
            if let Some(user) = turn.user {
                fold_session(
                    &mut tx,
                    "user",
                    to_uuid(user.ulid()),
                    session,
                    turn,
                    &served,
                    &settled,
                )
                .await?;
            }
        }
        if let Some(key) = turn.key {
            fold_daily(&mut tx, to_uuid(key.ulid()), turn, &settled).await?;
        }
        tx.commit().await.map_err(db)?;
        Ok(TurnOutcome::Applied)
    }

    async fn purge_applied_before(
        &self,
        lease: &LeaderLease,
        cutoff: jiff::Timestamp,
    ) -> Result<u64, RollupStoreError> {
        let mut tx = self.jobs.begin().await.map_err(db)?;
        fence(&mut tx, lease).await.map_err(fenced)?;
        let purged = sqlx::query!(
            "DELETE FROM smart_router_rollup_events
             WHERE applied_at < timestamptz 'epoch' + $1::bigint * interval '1 microsecond'",
            ts_to_micros(cutoff),
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        tx.commit().await.map_err(db)?;
        Ok(purged)
    }
}
