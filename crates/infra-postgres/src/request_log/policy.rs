//! The stored `request-logging` rows, for the policy cache (design §8.26.4).

use litellm_domain::ids::{OrgId, TeamId};
use litellm_domain::request_log::RetentionPolicy;
use litellm_ports::request_log::{PolicyRows, RequestLogError, RequestLogPolicyRepo};
use sqlx::PgPool;

use crate::ids::from_uuid;
use crate::pools::PgPools;

#[derive(Debug, Clone)]
pub struct PgRequestLogPolicyRepo {
    pool: PgPool,
}

impl PgRequestLogPolicyRepo {
    pub fn new(pools: &PgPools) -> PgRequestLogPolicyRepo {
        PgRequestLogPolicyRepo {
            pool: pools.admin().clone(),
        }
    }
}

impl RequestLogPolicyRepo for PgRequestLogPolicyRepo {
    /// Reads every row. A row that cannot be read fails the whole load: skipping an override
    /// would silently widen the policy, so the caller keeps what it has.
    async fn load(&self) -> Result<PolicyRows, RequestLogError> {
        let rows = sqlx::query!(
            r#"SELECT owner_org, owner_team, value FROM settings WHERE namespace = 'request-logging'"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(|e| RequestLogError::Storage(e.to_string()))?;
        let mut out = PolicyRows::default();
        for row in rows {
            let policy: RetentionPolicy = serde_json::from_value(row.value).map_err(|e| {
                RequestLogError::Storage(format!("unreadable request-logging row: {e}"))
            })?;
            match (row.owner_org, row.owner_team) {
                (None, None) => out.platform = Some(policy),
                (Some(org), None) => out.orgs.push((OrgId::new(from_uuid(org)), policy)),
                (_, Some(team)) => out.teams.push((TeamId::new(from_uuid(team)), policy)),
            }
        }
        Ok(out)
    }
}
