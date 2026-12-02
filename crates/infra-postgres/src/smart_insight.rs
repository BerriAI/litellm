//! Reads of the smart router's session rollups (design §8.24.7).

use litellm_ports::smart_insight::{
    InsightStoreError, RollupPrincipal, SessionRollup, SmartInsightRepo,
};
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
