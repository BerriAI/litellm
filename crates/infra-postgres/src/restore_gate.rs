//! The maintenance mode trail and the post-restore gate (design §13.1). Maintenance is a
//! bootstrap switch, so entering and lifting it are only visible as a change between two starts:
//! [`PgRestoreGate::record_maintenance`] compares the switch with the last `maintenance.*` audit row
//! and writes the transition. The gate re-applies what the isolated original timeline recorded
//! after the restore point (key revocations, response deletions) so that a restore never brings
//! an old permission or a deleted body back; its completion is the `restore_gate.verified` row
//! that a later lift refers to.

use jiff::Timestamp;
use litellm_domain::ids::ApiKeyId;
use sqlx::PgPool;
use ulid::Ulid;

use crate::ids::to_uuid;
use crate::pools::PgPools;

const ENTERED: &str = "maintenance.entered";
const LIFTED: &str = "maintenance.lifted";
/// Audit action of the completed gate.
pub const GATE_VERIFIED: &str = "restore_gate.verified";

/// A change of the maintenance switch between two starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaintenanceTransition {
    /// The state recorded by the last transition (off when none was recorded).
    pub previous_on: bool,
    /// The state of this start.
    pub now_on: bool,
    /// For a lift: a `restore_gate.verified` row exists after maintenance was entered.
    pub restore_gate_verified: bool,
}

/// What re-applying one recorded fact found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Applied {
    /// The restored database still had it alive and the gate revoked or deleted it.
    Reapplied,
    /// The restored database already had it revoked, expired or deleted.
    AlreadyApplied,
    /// The restored database has no such row (it was created after the restore point).
    Absent,
}

/// The restore gate and the maintenance trail over the admin pool.
#[derive(Debug, Clone)]
pub struct PgRestoreGate {
    pool: PgPool,
}

impl PgRestoreGate {
    pub fn new(pools: &PgPools) -> PgRestoreGate {
        PgRestoreGate {
            pool: pools.admin().clone(),
        }
    }

    /// Compares `now_on` with the last recorded state and, on a change, writes
    /// `maintenance.entered` or `maintenance.lifted` (actor: this instance, details: the previous
    /// state and, for a lift, whether the restore gate was verified since maintenance began).
    /// Serialized across instances, so a rolling start writes one row.
    pub async fn record_maintenance(
        &self,
        now_on: bool,
        instance: &str,
    ) -> Result<Option<MaintenanceTransition>, sqlx::Error> {
        let mut tx = self.pool.begin().await?;
        sqlx::query!(
            r#"SELECT 1 AS "one!" FROM (SELECT pg_advisory_xact_lock(hashtext('litellm.maintenance_transition'))) AS locked"#
        )
        .fetch_one(&mut *tx)
        .await?;
        let last = sqlx::query!(
            r#"SELECT action FROM audit_log WHERE action IN ('maintenance.entered', 'maintenance.lifted')
                ORDER BY at DESC, id DESC LIMIT 1"#
        )
        .fetch_optional(&mut *tx)
        .await?;
        let previous_on = last.as_ref().is_some_and(|row| row.action == ENTERED);
        if previous_on == now_on {
            tx.commit().await?;
            return Ok(None);
        }
        let restore_gate_verified = previous_on
            && sqlx::query_scalar!(
                r#"SELECT EXISTS (
                     SELECT 1 FROM audit_log v
                      WHERE v.action = 'restore_gate.verified'
                        AND v.at > COALESCE((SELECT max(at) FROM audit_log WHERE action = 'maintenance.entered'), '-infinity')
                   ) AS "verified!""#
            )
            .fetch_one(&mut *tx)
            .await?;
        let state = |on: bool| if on { "on" } else { "off" };
        sqlx::query!(
            "INSERT INTO audit_log (id, actor_kind, actor_id, action, target_kind, target_id, details)
             VALUES ($1, 'system', $2, $3, 'billing', 'maintenance', $4)",
            to_uuid(Ulid::new()),
            format!("instance:{instance}"),
            if now_on { ENTERED } else { LIFTED },
            serde_json::json!({
                "previous_state": state(previous_on),
                "state": state(now_on),
                "restore_gate_verified": restore_gate_verified,
            }),
        )
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(Some(MaintenanceTransition {
            previous_on,
            now_on,
            restore_gate_verified,
        }))
    }

    /// The state of the key and whether it is deleted; `None` when the database has no such key.
    pub async fn key_state(&self, key: ApiKeyId) -> Result<Option<(String, bool)>, sqlx::Error> {
        let row = sqlx::query!(
            r#"SELECT state, deleted_at IS NOT NULL AS "deleted!" FROM api_keys WHERE id = $1"#,
            to_uuid(key.ulid())
        )
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|row| (row.state, row.deleted)))
    }

    /// Soft-deletes the response (the same state `DELETE` leaves, so reads refuse it at once) and
    /// writes the audit row in the same transaction.
    pub async fn delete_response(
        &self,
        response_id: &str,
        actor_id: &str,
    ) -> Result<Applied, sqlx::Error> {
        let mut tx = self.pool.begin().await?;
        let deleted = sqlx::query_scalar!(
            r#"UPDATE responses SET deleted_at = clock_timestamp(), version = version + 1
                WHERE id = $1 AND deleted_at IS NULL RETURNING version AS "version!""#,
            response_id
        )
        .fetch_optional(&mut *tx)
        .await?;
        let applied = if deleted.is_some() {
            sqlx::query!(
                "INSERT INTO audit_log (id, actor_kind, actor_id, action, target_kind, target_id, details)
                 VALUES ($1, 'user', $2, 'restore_gate.response_deleted', 'response', $3, '{}')",
                to_uuid(Ulid::new()),
                actor_id,
                response_id
            )
            .execute(&mut *tx)
            .await?;
            Applied::Reapplied
        } else if sqlx::query_scalar!(
            r#"SELECT EXISTS (SELECT 1 FROM responses WHERE id = $1) AS "found!""#,
            response_id
        )
        .fetch_one(&mut *tx)
        .await?
        {
            Applied::AlreadyApplied
        } else {
            Applied::Absent
        };
        tx.commit().await?;
        Ok(applied)
    }

    /// Records that every fact of the extract was re-applied or already in force.
    pub async fn record_verified(
        &self,
        actor_id: &str,
        details: &serde_json::Value,
        at: Timestamp,
    ) -> Result<(), sqlx::Error> {
        sqlx::query!(
            "INSERT INTO audit_log (id, actor_kind, actor_id, action, target_kind, target_id, details)
             VALUES ($1, 'user', $2, 'restore_gate.verified', 'billing', 'restore', $3)",
            to_uuid(Ulid::new()),
            actor_id,
            serde_json::json!({ "checked_at": at.to_string(), "result": details }),
        )
        .execute(&self.pool)
        .await?;
        Ok(())
    }
}

/// A resource a gate record can name besides keys and responses (design 13.1: deletions and
/// narrowing of permissions after the restore point).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resource {
    Team,
    Project,
    Credential,
    McpServer,
    Prompt,
    Grant,
    Membership,
    ModelGroup,
    Deployment,
    SearchTool,
    Agent,
}

/// Whether the restored database still has a resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceState {
    /// No row: never existed in the restored database, or removed for good (credentials, grants and
    /// memberships are deleted, not marked).
    Gone,
    /// A row marked deleted.
    Deleted,
    /// A live row, which the gate must remove through the resource's own repository.
    Alive,
}

impl PgRestoreGate {
    /// The state of `id` in the table of `resource`.
    pub async fn resource_state(
        &self,
        resource: Resource,
        id: uuid::Uuid,
    ) -> Result<ResourceState, sqlx::Error> {
        let deleted: Option<bool> = match resource {
            Resource::Team => {
                sqlx::query_scalar!(
                    r#"SELECT deleted_at IS NOT NULL AS "deleted!" FROM teams WHERE id = $1"#,
                    id
                )
                .fetch_optional(&self.pool)
                .await?
            }
            Resource::Project => {
                sqlx::query_scalar!(
                    r#"SELECT deleted_at IS NOT NULL AS "deleted!" FROM projects WHERE id = $1"#,
                    id
                )
                .fetch_optional(&self.pool)
                .await?
            }
            Resource::McpServer => {
                sqlx::query_scalar!(
                    r#"SELECT deleted_at IS NOT NULL AS "deleted!" FROM mcp_servers WHERE id = $1"#,
                    id
                )
                .fetch_optional(&self.pool)
                .await?
            }
            Resource::Prompt => {
                sqlx::query_scalar!(
                    r#"SELECT deleted_at IS NOT NULL AS "deleted!" FROM prompts WHERE id = $1"#,
                    id
                )
                .fetch_optional(&self.pool)
                .await?
            }
            Resource::Credential => {
                sqlx::query_scalar!(
                    r#"SELECT false AS "deleted!" FROM credentials WHERE id = $1"#,
                    id
                )
                .fetch_optional(&self.pool)
                .await?
            }
            Resource::Grant => {
                sqlx::query_scalar!(
                    r#"SELECT false AS "deleted!" FROM grants WHERE id = $1"#,
                    id
                )
                .fetch_optional(&self.pool)
                .await?
            }
            Resource::Membership => {
                sqlx::query_scalar!(
                    r#"SELECT false AS "deleted!" FROM memberships WHERE id = $1"#,
                    id
                )
                .fetch_optional(&self.pool)
                .await?
            }
            Resource::ModelGroup => sqlx::query_scalar!(
                r#"SELECT deleted_at IS NOT NULL AS "deleted!" FROM model_groups WHERE id = $1"#,
                id
            )
            .fetch_optional(&self.pool)
            .await?,
            Resource::Deployment => {
                sqlx::query_scalar!(
                    r#"SELECT deleted_at IS NOT NULL AS "deleted!" FROM deployments WHERE id = $1"#,
                    id
                )
                .fetch_optional(&self.pool)
                .await?
            }
            Resource::SearchTool => sqlx::query_scalar!(
                r#"SELECT deleted_at IS NOT NULL AS "deleted!" FROM search_tools WHERE id = $1"#,
                id
            )
            .fetch_optional(&self.pool)
            .await?,
            Resource::Agent => {
                sqlx::query_scalar!(
                    r#"SELECT deleted_at IS NOT NULL AS "deleted!" FROM agents WHERE id = $1"#,
                    id
                )
                .fetch_optional(&self.pool)
                .await?
            }
        };
        Ok(match deleted {
            None => ResourceState::Gone,
            Some(true) => ResourceState::Deleted,
            Some(false) => ResourceState::Alive,
        })
    }

    /// The version of the live deployment `id`, which the deployment repository asks for to delete
    /// it; `None` when the deployment is missing or already deleted.
    pub async fn deployment_version(&self, id: uuid::Uuid) -> Result<Option<i64>, sqlx::Error> {
        sqlx::query_scalar!(
            "SELECT version FROM deployments WHERE id = $1 AND deleted_at IS NULL",
            id
        )
        .fetch_optional(&self.pool)
        .await
    }
}
