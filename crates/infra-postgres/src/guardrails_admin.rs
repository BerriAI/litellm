//! Management side of guardrail instance storage (design §8.22.6): tenant-visible lists, audited
//! writes that bump the configuration revision of the instance's scope, and the mounts.

use futures_util::future::BoxFuture;
use litellm_domain::ids::{GuardrailId, OrgId};
use litellm_ports::config::{ConfigScope, GuardrailConfigRow, MountScope};
use litellm_ports::guardrail::{GuardrailAdminRepo, GuardrailCreateOutcome};
use litellm_ports::idempotency::IdempotencyKey;
use litellm_ports::integration::{RepoError, Visibility};
use litellm_ports::tenancy::AuditEntry;
use serde_json::json;
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::guardrails::{InstanceRecord, instance_row};
use crate::ids::{from_uuid, to_uuid};
use crate::integrations::{repo_db, write_error};
use crate::integrations_admin::{Slot, take_slot};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, write_audit_details};

#[derive(Debug, Clone)]
pub struct PgGuardrailAdmin {
    admin: PgPool,
}

impl PgGuardrailAdmin {
    pub fn new(pools: &PgPools) -> PgGuardrailAdmin {
        PgGuardrailAdmin {
            admin: pools.admin().clone(),
        }
    }
}

fn uuid(id: GuardrailId) -> Uuid {
    to_uuid(id.ulid())
}

fn scope_of(row: &GuardrailConfigRow) -> ConfigScope {
    row.owner_org.map_or(ConfigScope::Global, ConfigScope::Org)
}

fn mount_parts(scope: MountScope) -> (&'static str, Uuid) {
    match scope {
        MountScope::Org(id) => ("org", to_uuid(id.ulid())),
        MountScope::Team(id) => ("team", to_uuid(id.ulid())),
        MountScope::Project(id) => ("project", to_uuid(id.ulid())),
        MountScope::Key(id) => ("key", to_uuid(id.ulid())),
        MountScope::ModelGroup(id) => ("model_group", to_uuid(id.ulid())),
        MountScope::Deployment(id) => ("deployment", to_uuid(id.ulid())),
    }
}

fn mount_of(kind: &str, id: Uuid) -> Result<MountScope, RepoError> {
    let ulid = from_uuid(id);
    use litellm_domain::ids::{ApiKeyId, DeploymentId, ModelGroupId, ProjectId, TeamId};
    match kind {
        "org" => Ok(MountScope::Org(OrgId::new(ulid))),
        "team" => Ok(MountScope::Team(TeamId::new(ulid))),
        "project" => Ok(MountScope::Project(ProjectId::new(ulid))),
        "key" => Ok(MountScope::Key(ApiKeyId::new(ulid))),
        "model_group" => Ok(MountScope::ModelGroup(ModelGroupId::new(ulid))),
        "deployment" => Ok(MountScope::Deployment(DeploymentId::new(ulid))),
        other => Err(repo_db(format!("mount scope kind {other}"))),
    }
}

fn limit(value: u32) -> i64 {
    i64::from(value)
}

async fn audit(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    action: &str,
    row: &GuardrailConfigRow,
) -> Result<(), RepoError> {
    write_audit_details(
        conn,
        entry,
        Audited {
            action,
            target_kind: "guardrail",
            target_id: row.id.to_string(),
            org: row.owner_org,
            team: None,
        },
        &json!({
            "name": row.name,
            "driver": row.driver,
            "status": row.status.as_str(),
            "version": row.version,
        }),
    )
    .await
    .map_err(repo_db)
}

async fn bump_scope(conn: &mut PgConnection, row: &GuardrailConfigRow) -> Result<(), RepoError> {
    bump(conn, &scope_of(row))
        .await
        .map(|_| ())
        .map_err(repo_db)
}

fn decoded(record: InstanceRecord) -> Result<GuardrailConfigRow, RepoError> {
    instance_row(record).map_err(repo_db)
}

fn names(row: &GuardrailConfigRow) -> Vec<String> {
    row.modes
        .iter()
        .map(|mode| mode.name().to_owned())
        .collect()
}

fn count(value: Option<u8>) -> Option<i32> {
    value.map(i32::from)
}

fn signed(value: Option<u32>) -> Result<Option<i32>, RepoError> {
    value.map(|v| i32::try_from(v).map_err(repo_db)).transpose()
}

impl PgGuardrailAdmin {
    async fn read(&self, id: GuardrailId) -> Result<Option<GuardrailConfigRow>, RepoError> {
        sqlx::query_as!(
            InstanceRecord,
            "SELECT id, name, driver, group_name, modes, params, credential_id, default_on, \
             enforced, priority, weight, run_in_parallel, scan_raw_request, stream_policy, \
             on_unreachable, on_error, timeout_ms, num_retries, in_spend, logging_only, \
             owner_org, status, version \
             FROM guardrail_configs WHERE id = $1",
            uuid(id)
        )
        .fetch_optional(&self.admin)
        .await
        .map_err(repo_db)?
        .map(decoded)
        .transpose()
    }

    async fn list(
        &self,
        visible: &Visibility,
        after: Option<GuardrailId>,
        max: u32,
    ) -> Result<Vec<GuardrailConfigRow>, RepoError> {
        let orgs: Vec<Uuid> = visible.orgs.iter().map(|o| to_uuid(o.ulid())).collect();
        sqlx::query_as!(
            InstanceRecord,
            "SELECT id, name, driver, group_name, modes, params, credential_id, default_on, \
             enforced, priority, weight, run_in_parallel, scan_raw_request, stream_policy, \
             on_unreachable, on_error, timeout_ms, num_retries, in_spend, logging_only, \
             owner_org, status, version \
             FROM guardrail_configs \
             WHERE ((owner_org IS NULL AND $1::boolean) OR owner_org = ANY($2)) \
               AND ($3::uuid IS NULL OR id > $3) ORDER BY id LIMIT $4",
            visible.platform,
            &orgs,
            after.map(uuid),
            limit(max)
        )
        .fetch_all(&self.admin)
        .await
        .map_err(repo_db)?
        .into_iter()
        .map(decoded)
        .collect()
    }

    async fn insert(
        &self,
        entry: &AuditEntry,
        row: &GuardrailConfigRow,
        idem: Option<&IdempotencyKey>,
    ) -> Result<GuardrailCreateOutcome, RepoError> {
        let mut tx = self.admin.begin().await.map_err(repo_db)?;
        if let Some(idem) = idem
            && let Slot::Replayed(id) = take_slot(&mut tx, idem, row.id).await?
        {
            return Ok(GuardrailCreateOutcome::Replayed(id));
        }
        sqlx::query!(
            "INSERT INTO guardrail_configs (id, name, driver, group_name, modes, params, \
             credential_id, default_on, enforced, priority, weight, run_in_parallel, \
             scan_raw_request, stream_policy, on_unreachable, on_error, timeout_ms, num_retries, \
             in_spend, logging_only, owner_org, status, version) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, \
                     $18, $19, $20, $21, $22, 1)",
            uuid(row.id),
            row.name,
            row.driver,
            row.group_name,
            &names(row),
            row.params,
            row.credential_id.map(|c| to_uuid(c.ulid())),
            row.default_on,
            row.enforced,
            row.priority,
            i32::try_from(row.weight).map_err(repo_db)?,
            row.run_in_parallel,
            row.scan_raw_request,
            row.stream_policy,
            row.on_unreachable.map(|f| f.as_str()),
            row.on_error.map(|f| f.as_str()),
            signed(row.timeout_ms)?,
            count(row.num_retries),
            row.in_spend,
            row.logging_only,
            row.owner_org.map(|o| to_uuid(o.ulid())),
            row.status.as_str(),
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        audit(&mut tx, entry, "guardrail.create", row).await?;
        bump_scope(&mut tx, row).await?;
        tx.commit().await.map_err(repo_db)?;
        Ok(GuardrailCreateOutcome::Created)
    }

    async fn replace(
        &self,
        entry: &AuditEntry,
        action: &str,
        row: &GuardrailConfigRow,
    ) -> Result<(), RepoError> {
        let mut tx = self.admin.begin().await.map_err(repo_db)?;
        let done = sqlx::query!(
            "UPDATE guardrail_configs SET name = $2, driver = $3, group_name = $4, modes = $5, \
             params = $6, credential_id = $7, default_on = $8, enforced = $9, priority = $10, \
             weight = $11, run_in_parallel = $12, scan_raw_request = $13, stream_policy = $14, \
             on_unreachable = $15, on_error = $16, timeout_ms = $17, num_retries = $18, \
             in_spend = $19, logging_only = $20, \
             status = $21, version = version + 1 WHERE id = $1 AND version = $22",
            uuid(row.id),
            row.name,
            row.driver,
            row.group_name,
            &names(row),
            row.params,
            row.credential_id.map(|c| to_uuid(c.ulid())),
            row.default_on,
            row.enforced,
            row.priority,
            i32::try_from(row.weight).map_err(repo_db)?,
            row.run_in_parallel,
            row.scan_raw_request,
            row.stream_policy,
            row.on_unreachable.map(|f| f.as_str()),
            row.on_error.map(|f| f.as_str()),
            signed(row.timeout_ms)?,
            count(row.num_retries),
            row.in_spend,
            row.logging_only,
            row.status.as_str(),
            i64::try_from(row.version).map_err(repo_db)?,
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        if done.rows_affected() == 0 {
            return Err(RepoError::Conflict);
        }
        audit(&mut tx, entry, action, row).await?;
        bump_scope(&mut tx, row).await?;
        tx.commit().await.map_err(repo_db)
    }

    async fn remove(&self, entry: &AuditEntry, row: &GuardrailConfigRow) -> Result<(), RepoError> {
        let mut tx = self.admin.begin().await.map_err(repo_db)?;
        let done = sqlx::query!("DELETE FROM guardrail_configs WHERE id = $1", uuid(row.id))
            .execute(&mut *tx)
            .await
            .map_err(repo_db)?;
        if done.rows_affected() == 0 {
            return Err(RepoError::NotFound);
        }
        audit(&mut tx, entry, "guardrail.delete", row).await?;
        bump_scope(&mut tx, row).await?;
        tx.commit().await.map_err(repo_db)
    }

    async fn read_mounts(&self, id: GuardrailId) -> Result<Vec<MountScope>, RepoError> {
        sqlx::query!(
            "SELECT scope_kind, scope_id FROM guardrail_mounts WHERE guardrail_id = $1 \
             ORDER BY scope_kind, scope_id",
            uuid(id)
        )
        .fetch_all(&self.admin)
        .await
        .map_err(repo_db)?
        .into_iter()
        .map(|r| mount_of(&r.scope_kind, r.scope_id))
        .collect()
    }

    async fn write_mounts(
        &self,
        entry: &AuditEntry,
        row: &GuardrailConfigRow,
        scopes: &[MountScope],
    ) -> Result<(), RepoError> {
        let mut tx = self.admin.begin().await.map_err(repo_db)?;
        sqlx::query!(
            "DELETE FROM guardrail_mounts WHERE guardrail_id = $1",
            uuid(row.id)
        )
        .execute(&mut *tx)
        .await
        .map_err(repo_db)?;
        for scope in scopes {
            let (kind, id) = mount_parts(*scope);
            sqlx::query!(
                "INSERT INTO guardrail_mounts (scope_kind, scope_id, guardrail_id) \
                 VALUES ($1, $2, $3) ON CONFLICT DO NOTHING",
                kind,
                id,
                uuid(row.id)
            )
            .execute(&mut *tx)
            .await
            .map_err(repo_db)?;
        }
        audit(&mut tx, entry, "guardrail.mounts", row).await?;
        for owner in self.mount_orgs(&mut tx, scopes).await? {
            bump(&mut tx, &owner).await.map_err(repo_db)?;
        }
        bump_scope(&mut tx, row).await?;
        tx.commit().await.map_err(repo_db)
    }

    async fn mount_orgs(
        &self,
        conn: &mut PgConnection,
        scopes: &[MountScope],
    ) -> Result<Vec<ConfigScope>, RepoError> {
        let mut out = vec![ConfigScope::Global];
        for scope in scopes {
            if let Some(owner) = self.owner_in(&mut *conn, *scope).await? {
                let owner = owner.map_or(ConfigScope::Global, ConfigScope::Org);
                if !out.contains(&owner) {
                    out.push(owner);
                }
            }
        }
        Ok(out)
    }

    async fn owner_in(
        &self,
        conn: &mut PgConnection,
        scope: MountScope,
    ) -> Result<Option<Option<OrgId>>, RepoError> {
        let org = |id: Uuid| Some(OrgId::new(from_uuid(id)));
        Ok(match scope {
            MountScope::Org(id) => sqlx::query_scalar!(
                "SELECT id FROM organizations WHERE id = $1",
                to_uuid(id.ulid())
            )
            .fetch_optional(conn)
            .await
            .map_err(repo_db)?
            .map(org),
            MountScope::Team(id) => {
                sqlx::query_scalar!("SELECT org_id FROM teams WHERE id = $1", to_uuid(id.ulid()))
                    .fetch_optional(conn)
                    .await
                    .map_err(repo_db)?
                    .map(org)
            }
            MountScope::Project(id) => sqlx::query_scalar!(
                "SELECT org_id FROM projects WHERE id = $1",
                to_uuid(id.ulid())
            )
            .fetch_optional(conn)
            .await
            .map_err(repo_db)?
            .map(org),
            MountScope::Key(id) => sqlx::query_scalar!(
                "SELECT org_id FROM api_keys WHERE id = $1",
                to_uuid(id.ulid())
            )
            .fetch_optional(conn)
            .await
            .map_err(repo_db)?
            .map(org),
            MountScope::ModelGroup(id) => sqlx::query_scalar!(
                "SELECT owner_org FROM model_groups WHERE id = $1",
                to_uuid(id.ulid())
            )
            .fetch_optional(conn)
            .await
            .map_err(repo_db)?
            .map(|owner| owner.and_then(org)),
            MountScope::Deployment(id) => sqlx::query_scalar!(
                "SELECT owner_org FROM deployments WHERE id = $1",
                to_uuid(id.ulid())
            )
            .fetch_optional(conn)
            .await
            .map_err(repo_db)?
            .map(|owner| owner.and_then(org)),
        })
    }
}

impl GuardrailAdminRepo for PgGuardrailAdmin {
    fn by_id(
        &self,
        id: GuardrailId,
    ) -> BoxFuture<'_, Result<Option<GuardrailConfigRow>, RepoError>> {
        Box::pin(self.read(id))
    }

    fn page<'a>(
        &'a self,
        visible: &'a Visibility,
        after: Option<GuardrailId>,
        max: u32,
    ) -> BoxFuture<'a, Result<Vec<GuardrailConfigRow>, RepoError>> {
        Box::pin(self.list(visible, after, max))
    }

    fn create_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        row: &'a GuardrailConfigRow,
        idem: Option<&'a IdempotencyKey>,
    ) -> BoxFuture<'a, Result<GuardrailCreateOutcome, RepoError>> {
        Box::pin(self.insert(entry, row, idem))
    }

    fn update_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        action: &'static str,
        row: &'a GuardrailConfigRow,
    ) -> BoxFuture<'a, Result<(), RepoError>> {
        Box::pin(self.replace(entry, action, row))
    }

    fn delete_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        row: &'a GuardrailConfigRow,
    ) -> BoxFuture<'a, Result<(), RepoError>> {
        Box::pin(self.remove(entry, row))
    }

    fn mounts(&self, id: GuardrailId) -> BoxFuture<'_, Result<Vec<MountScope>, RepoError>> {
        Box::pin(self.read_mounts(id))
    }

    fn replace_mounts_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        row: &'a GuardrailConfigRow,
        scopes: &'a [MountScope],
    ) -> BoxFuture<'a, Result<(), RepoError>> {
        Box::pin(self.write_mounts(entry, row, scopes))
    }

    fn mount_owner(
        &self,
        scope: MountScope,
    ) -> BoxFuture<'_, Result<Option<Option<OrgId>>, RepoError>> {
        Box::pin(async move {
            let mut conn = self.admin.acquire().await.map_err(repo_db)?;
            self.owner_in(&mut conn, scope).await
        })
    }
}
