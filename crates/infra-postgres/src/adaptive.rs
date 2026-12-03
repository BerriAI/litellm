//! The adaptive router's persisted state (design §8.24.4): cell deltas added commutatively, so
//! any number of instances flush without electing a leader, and the session counter snapshots.

use litellm_domain::ids::RouterProfileId;
use litellm_domain::smart_routing::adaptive::bandit::{COLD_START_MASS, SAMPLE_CAP};
use litellm_domain::smart_routing::adaptive::request_type::RequestType;
use litellm_ports::adaptive::{
    AdaptiveStore, AdaptiveStoreError, CellDelta, FlushReport, SessionTotals, SessionWrite,
    StoredCell,
};
use sqlx::PgPool;

use crate::ids::to_uuid;
use crate::pools::PgPools;

/// The state through the admin pool.
#[derive(Debug, Clone)]
pub struct PgAdaptiveStore {
    pool: PgPool,
}

impl PgAdaptiveStore {
    pub fn new(pools: &PgPools) -> PgAdaptiveStore {
        PgAdaptiveStore {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> AdaptiveStoreError {
    AdaptiveStoreError::Db(error.to_string())
}

fn corrupt(column: &'static str) -> AdaptiveStoreError {
    AdaptiveStoreError::Corrupt(format!("column {column}"))
}

fn count(value: i64, column: &'static str) -> Result<u64, AdaptiveStoreError> {
    u64::try_from(value).map_err(|_| corrupt(column))
}

impl AdaptiveStore for PgAdaptiveStore {
    async fn flush_cells(&self, deltas: &[CellDelta]) -> Result<FlushReport, AdaptiveStoreError> {
        let mut report = FlushReport::default();
        let mut tx = self.pool.begin().await.map_err(db)?;
        for delta in deltas {
            // The model group is the one of the profile's owner scope; the owner's own group
            // shadows a gateway-wide one of the same name.
            let group = sqlx::query_scalar!(
                r#"SELECT mg.id AS "id!"
                   FROM model_groups mg JOIN router_profiles rp ON rp.id = $1
                   WHERE mg.name = $2 AND mg.deleted_at IS NULL
                     AND (mg.owner_org IS NOT DISTINCT FROM rp.owner_org
                          OR (rp.owner_org IS NOT NULL AND mg.owner_org IS NULL))
                   ORDER BY (mg.owner_org IS NULL)
                   LIMIT 1"#,
                to_uuid(delta.profile.ulid()),
                delta.model,
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(db)?;
            let Some(group) = group else {
                report.unknown_model += 1;
                continue;
            };
            // An update that would take alpha + beta (the prior mass included) past the cap is
            // dropped, in the insert and in the conflict update alike.
            let applied = sqlx::query!(
                r#"INSERT INTO adaptive_router_cells
                     (router_profile_id, request_type, model_group_id, alpha_delta, beta_delta, total_samples)
                   SELECT $1::uuid, $2::text, $3::uuid, $4::float8, $5::float8, 1::bigint
                   WHERE $4::float8 + $5::float8 + $6::float8 <= $7::float8
                   ON CONFLICT (router_profile_id, request_type, model_group_id) DO UPDATE SET
                     alpha_delta = adaptive_router_cells.alpha_delta + EXCLUDED.alpha_delta,
                     beta_delta = adaptive_router_cells.beta_delta + EXCLUDED.beta_delta,
                     total_samples = adaptive_router_cells.total_samples + 1,
                     updated_at = now()
                   WHERE adaptive_router_cells.alpha_delta + adaptive_router_cells.beta_delta
                         + EXCLUDED.alpha_delta + EXCLUDED.beta_delta + $6::float8 <= $7::float8"#,
                to_uuid(delta.profile.ulid()),
                delta.request_type.name(),
                group,
                delta.alpha,
                delta.beta,
                COLD_START_MASS,
                SAMPLE_CAP,
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?
            .rows_affected();
            if applied == 0 {
                report.dropped_over_cap += 1;
            } else {
                report.applied += 1;
            }
        }
        tx.commit().await.map_err(db)?;
        Ok(report)
    }

    async fn cells(&self, profile: RouterProfileId) -> Result<Vec<StoredCell>, AdaptiveStoreError> {
        sqlx::query!(
            r#"SELECT c.request_type, mg.name AS model, c.alpha_delta, c.beta_delta, c.total_samples
               FROM adaptive_router_cells c JOIN model_groups mg ON mg.id = c.model_group_id
               WHERE c.router_profile_id = $1
               ORDER BY c.request_type, mg.name"#,
            to_uuid(profile.ulid()),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(|row| {
            let request_type: RequestType = row
                .request_type
                .parse()
                .map_err(|_| corrupt("request_type"))?;
            Ok(StoredCell {
                request_type,
                model: row.model,
                alpha_delta: row.alpha_delta,
                beta_delta: row.beta_delta,
                total_samples: count(row.total_samples, "total_samples")?,
            })
        })
        .collect()
    }

    async fn session_totals(
        &self,
        profile: RouterProfileId,
    ) -> Result<Vec<SessionTotals>, AdaptiveStoreError> {
        sqlx::query!(
            r#"SELECT mg.name AS model, count(*) AS "sessions!",
                      COALESCE(sum(s.misalignment_count), 0)::bigint AS "misalignment!",
                      COALESCE(sum(s.stagnation_count), 0)::bigint AS "stagnation!",
                      COALESCE(sum(s.disengagement_count), 0)::bigint AS "disengagement!",
                      COALESCE(sum(s.satisfaction_count), 0)::bigint AS "satisfaction!",
                      COALESCE(sum(s.failure_count), 0)::bigint AS "failure!",
                      COALESCE(sum(s.loop_count), 0)::bigint AS "loops!",
                      COALESCE(sum(s.exhaustion_count), 0)::bigint AS "exhaustion!"
               FROM adaptive_router_sessions s JOIN model_groups mg ON mg.id = s.model_group_id
               WHERE s.router_profile_id = $1
               GROUP BY mg.name
               ORDER BY mg.name"#,
            to_uuid(profile.ulid()),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(|row| {
            Ok(SessionTotals {
                model: row.model,
                sessions: count(row.sessions, "sessions")?,
                misalignment: count(row.misalignment, "misalignment")?,
                stagnation: count(row.stagnation, "stagnation")?,
                disengagement: count(row.disengagement, "disengagement")?,
                satisfaction: count(row.satisfaction, "satisfaction")?,
                failure: count(row.failure, "failure")?,
                loops: count(row.loops, "loops")?,
                exhaustion: count(row.exhaustion, "exhaustion")?,
            })
        })
        .collect()
    }

    async fn record_session(&self, write: &SessionWrite) -> Result<bool, AdaptiveStoreError> {
        let counter = |value: u32| i32::try_from(value).unwrap_or(i32::MAX);
        let signals = &write.signals;
        // The model group is the one of the profile's owner scope, as for the cells.
        let written = sqlx::query!(
            r#"INSERT INTO adaptive_router_sessions
                 (router_profile_id, org_id, session_hash, model_group_id, classified_type,
                  misalignment_count, stagnation_count, disengagement_count, satisfaction_count,
                  failure_count, loop_count, exhaustion_count, turn_count, last_processed_turn,
                  clean_credit_awarded, terminal_status)
               SELECT $1::uuid, $2::uuid, $3::text, mg.id, $4::text,
                      $5::int4, $6::int4, $7::int4, $8::int4, $9::int4, $10::int4, $11::int4,
                      $12::int4, $13::int4, $14::bool, $15::int4
               FROM model_groups mg JOIN router_profiles rp ON rp.id = $1::uuid
               WHERE mg.name = $16::text AND mg.deleted_at IS NULL
                 AND (mg.owner_org IS NOT DISTINCT FROM rp.owner_org
                      OR (rp.owner_org IS NOT NULL AND mg.owner_org IS NULL))
               ORDER BY (mg.owner_org IS NULL)
               LIMIT 1
               ON CONFLICT (router_profile_id, org_id, session_hash, model_group_id) DO UPDATE SET
                 classified_type = EXCLUDED.classified_type,
                 misalignment_count = adaptive_router_sessions.misalignment_count + EXCLUDED.misalignment_count,
                 stagnation_count = adaptive_router_sessions.stagnation_count + EXCLUDED.stagnation_count,
                 disengagement_count = adaptive_router_sessions.disengagement_count + EXCLUDED.disengagement_count,
                 satisfaction_count = adaptive_router_sessions.satisfaction_count + EXCLUDED.satisfaction_count,
                 failure_count = adaptive_router_sessions.failure_count + EXCLUDED.failure_count,
                 loop_count = adaptive_router_sessions.loop_count + EXCLUDED.loop_count,
                 exhaustion_count = adaptive_router_sessions.exhaustion_count + EXCLUDED.exhaustion_count,
                 turn_count = adaptive_router_sessions.turn_count + EXCLUDED.turn_count,
                 last_processed_turn = GREATEST(adaptive_router_sessions.last_processed_turn, EXCLUDED.last_processed_turn),
                 clean_credit_awarded = adaptive_router_sessions.clean_credit_awarded OR EXCLUDED.clean_credit_awarded,
                 terminal_status = COALESCE(EXCLUDED.terminal_status, adaptive_router_sessions.terminal_status),
                 last_activity_at = now()"#,
            to_uuid(write.profile.ulid()),
            to_uuid(write.org.ulid()),
            write.session_hash,
            write.request_type.name(),
            counter(signals.misalignment),
            counter(signals.stagnation),
            counter(signals.disengagement),
            counter(signals.satisfaction),
            counter(signals.failure),
            counter(signals.loop_calls),
            counter(signals.exhaustion),
            counter(write.turns),
            counter(write.turn),
            write.clean_credit_awarded,
            write.terminal_status.map(i32::from),
            write.model,
        )
        .execute(&self.pool)
        .await
        .map_err(db)?
        .rows_affected();
        Ok(written > 0)
    }
}
