//! The session summary fallback: a session whose Redis tally was lost is rebuilt from the request
//! log and the ledger (design §8.26.3). The count and the last model come from `request_logs`;
//! the cost is the ledger's, summed from `spend_events` of the session's requests.

use futures_util::future::BoxFuture;
use litellm_domain::ids::RequestId;
use litellm_ports::session_summary::{
    SessionKey, SessionOwner, SessionSummary, SessionSummaryFallback,
};
use sqlx::PgPool;

use crate::ids::to_uuid;
use crate::pools::PgPools;

/// How many of a session's most recent requests the rebuild looks at.
const REBUILD_LIMIT: i64 = 5_000;

#[derive(Debug, Clone)]
pub struct PgSessionFallback {
    pool: PgPool,
}

impl PgSessionFallback {
    pub fn new(pools: &PgPools) -> PgSessionFallback {
        PgSessionFallback {
            pool: pools.analytics().clone(),
        }
    }

    async fn rebuild(&self, k: &SessionKey) -> Result<Option<SessionSummary>, sqlx::Error> {
        let (user, key) = match k.owner() {
            SessionOwner::User(u) => (Some(to_uuid(u.ulid())), None),
            SessionOwner::Key(key) => (None, Some(to_uuid(key.ulid()))),
        };
        let rows = sqlx::query!(
            r#"SELECT l.request_id, mg.name AS "model?"
                 FROM request_logs l LEFT JOIN model_groups mg ON mg.id = l.served_group_id
                WHERE l.session_id = $1 AND l.team_id = $2
                  AND (($3::uuid IS NOT NULL AND l.user_id = $3) OR ($4::uuid IS NOT NULL AND l.key_id = $4))
                  AND l.started_at >= now() - interval '24 hours'
                ORDER BY l.started_at DESC LIMIT $5"#,
            k.session_id(),
            to_uuid(k.team().ulid()),
            user,
            key,
            REBUILD_LIMIT
        )
        .fetch_all(&self.pool)
        .await?;
        if rows.is_empty() {
            return Ok(None);
        }
        let last_model = rows
            .iter()
            .find_map(|r| r.model.clone())
            .unwrap_or_default();
        let requests = u64::try_from(rows.len()).unwrap_or(u64::MAX);
        let ids: Vec<uuid::Uuid> = rows
            .iter()
            .filter_map(|r| r.request_id.parse::<RequestId>().ok())
            .map(|id| to_uuid(id.ulid()))
            .collect();
        let cost = sqlx::query_scalar!(
            r#"SELECT COALESCE(sum(cost), 0) AS "cost!" FROM spend_events
                WHERE request_id = ANY($1) AND event_at >= now() - interval '25 hours'"#,
            &ids
        )
        .fetch_one(&self.pool)
        .await?;
        let units = (cost
            * rust_decimal::Decimal::from(10_u64.pow(litellm_ports::session_summary::COST_SCALE)))
        .round()
        .try_into()
        .unwrap_or(i64::MAX);
        Ok(Some(SessionSummary::from_tally(
            k.session_id(),
            requests,
            units,
            last_model,
        )))
    }
}

impl SessionSummaryFallback for PgSessionFallback {
    fn rebuild<'a>(&'a self, k: &'a SessionKey) -> BoxFuture<'a, Option<SessionSummary>> {
        Box::pin(async move {
            match PgSessionFallback::rebuild(self, k).await {
                Ok(summary) => summary,
                Err(error) => {
                    tracing::warn!(event = "session_summary_rebuild_failed", %error);
                    None
                }
            }
        })
    }
}
