//! Policy versions and attachments (design §8.23.2). The production version of each policy and the
//! attachments are read into the configuration snapshot, so that collecting the policies of a
//! request costs no database round trip; a draft or published version is read by id.

use std::collections::BTreeMap;
use std::str::FromStr;

use litellm_domain::ids::{ApiKeyId, OrgId, PolicyAttachmentId, PolicyId, TeamId};
use litellm_domain::platform::policy::state::{Effect, PolicyStatus, transition};
use litellm_domain::platform::policy::wire::{parse_condition, parse_pipeline};
use litellm_domain::platform::prompt::allowance::names_hash;
use litellm_ports::config::{
    ConfigScope, PolicyAttachmentRow, PolicyConfigs, PolicyRow, SnapshotError,
};
use litellm_ports::platform::{
    AttachmentRecord, DirectCounts, DraftChange, HolderBinding, NewAttachment, NewPolicyVersion,
    PolicyAdminError, PolicyAdminRepo, PolicyBindingRepo, PolicyHolder,
    PolicyRecord as AdminPolicy, PolicyRepo, PolicyRepoError, RequestShape,
};
use litellm_ports::tenancy::AuditEntry;
use serde_json::{Value, json};
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::snapshot::{db, decode, org_id, unsigned, version};
use crate::tenancy::{Audited, write_audit_details};

const TABLE: &str = "policies";

pub(crate) struct PolicyRows {
    pub(crate) global: PolicyConfigs,
    pub(crate) orgs: BTreeMap<OrgId, PolicyConfigs>,
}

struct PolicyRecord {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    version_no: i32,
    status: String,
    inherit_policy_name: Option<String>,
    guardrails_add: Vec<String>,
    guardrails_remove: Vec<String>,
    condition: Option<Value>,
    pipeline: Option<Value>,
    version: i64,
}

fn present(value: Option<Value>) -> Option<Value> {
    value.filter(|value| !value.is_null())
}

fn policy_row(r: PolicyRecord) -> Result<PolicyRow, SnapshotError> {
    let id = from_uuid(r.id);
    let status = PolicyStatus::from_str(&r.status)
        .map_err(|_| decode(TABLE, id, format!("status {}", r.status)))?;
    let condition = present(r.condition)
        .map(|value| parse_condition(&value))
        .transpose()
        .map_err(|error| decode(TABLE, id, error.to_string()))?;
    let pipeline = present(r.pipeline)
        .map(|value| parse_pipeline(&value))
        .transpose()
        .map_err(|error| decode(TABLE, id, error.to_string()))?;
    Ok(PolicyRow {
        id: PolicyId::new(id),
        owner_org: r.owner_org.map(org_id),
        name: r.name,
        version_no: unsigned(TABLE, r.id, "version_no", r.version_no)?,
        status,
        inherit: r.inherit_policy_name,
        add: r.guardrails_add,
        remove: r.guardrails_remove,
        condition,
        pipeline,
        version: version(TABLE, r.id, r.version)?,
    })
}

async fn fetch_production(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<PolicyRow>, SnapshotError> {
    let rows = sqlx::query_as!(
        PolicyRecord,
        "SELECT id, owner_org, name, version_no, status, inherit_policy_name, guardrails_add, \
         guardrails_remove, condition, pipeline, version FROM policies \
         WHERE status = 'production' AND deleted_at IS NULL \
         AND ((owner_org IS NULL AND $1::boolean) OR owner_org = ANY($2)) ORDER BY id",
        want_global,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter().map(policy_row).collect()
}

struct SnapshotAttachment {
    owner_org: Option<Uuid>,
    policy_name: String,
    is_global: bool,
    team_patterns: Vec<String>,
    key_patterns: Vec<String>,
    model_patterns: Vec<String>,
    tags: Vec<String>,
    priority: Option<i32>,
    is_default: bool,
    scope_orgs: Vec<Uuid>,
}

fn attachment_row(r: SnapshotAttachment) -> PolicyAttachmentRow {
    PolicyAttachmentRow {
        owner_org: r.owner_org.map(org_id),
        policy: r.policy_name,
        global: r.is_global,
        teams: r.team_patterns,
        keys: r.key_patterns,
        models: r.model_patterns,
        tags: r.tags,
        priority: r.priority,
        is_default: r.is_default,
        scope_orgs: r.scope_orgs.into_iter().map(org_id).collect(),
    }
}

async fn fetch_attachments(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<PolicyAttachmentRow>, SnapshotError> {
    let rows = sqlx::query_as!(
        SnapshotAttachment,
        "SELECT owner_org, policy_name, is_global, team_patterns, key_patterns, \
         model_patterns, tags, priority, is_default, scope_orgs FROM policy_attachments \
         WHERE (owner_org IS NULL AND $1::boolean) OR owner_org = ANY($2) ORDER BY id",
        want_global,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    Ok(rows.into_iter().map(attachment_row).collect())
}

pub(crate) async fn fetch_policies(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<PolicyRows, SnapshotError> {
    let mut out = PolicyRows {
        global: PolicyConfigs::default(),
        orgs: BTreeMap::new(),
    };
    for row in fetch_production(conn, want_global, org_ids).await? {
        match row.owner_org {
            None => out.global.production.push(row),
            Some(org) => out.orgs.entry(org).or_default().production.push(row),
        }
    }
    for row in fetch_attachments(conn, want_global, org_ids).await? {
        match row.owner_org {
            None => out.global.attachments.push(row),
            Some(org) => out.orgs.entry(org).or_default().attachments.push(row),
        }
    }
    Ok(out)
}

#[derive(Clone)]
pub struct PgPolicyRepo {
    pool: PgPool,
    analytics: PgPool,
}

impl PgPolicyRepo {
    pub fn new(pools: &PgPools) -> PgPolicyRepo {
        PgPolicyRepo {
            pool: pools.admin().clone(),
            analytics: pools.analytics().clone(),
        }
    }
}

impl PolicyRepo for PgPolicyRepo {
    async fn version(&self, id: PolicyId) -> Result<Option<PolicyRow>, PolicyRepoError> {
        let record = sqlx::query_as!(
            PolicyRecord,
            "SELECT id, owner_org, name, version_no, status, inherit_policy_name, \
             guardrails_add, guardrails_remove, condition, pipeline, version FROM policies \
             WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(|error| PolicyRepoError::Db(error.to_string()))?;
        record
            .map(policy_row)
            .transpose()
            .map_err(|error| match error {
                SnapshotError::Decode { .. } => PolicyRepoError::Corrupt,
                other => PolicyRepoError::Db(other.to_string()),
            })
    }
}

fn admin_db(error: impl std::fmt::Display) -> PolicyAdminError {
    PolicyAdminError::Db(error.to_string())
}

fn scope_of(owner: Option<OrgId>) -> ConfigScope {
    owner.map_or(ConfigScope::Global, ConfigScope::Org)
}

fn org_uuid(owner: Option<OrgId>) -> Option<Uuid> {
    owner.map(|org| to_uuid(org.ulid()))
}

fn in_org(owners: Option<&[OrgId]>) -> (bool, Vec<Uuid>) {
    match owners {
        None => (true, Vec::new()),
        Some(orgs) => (false, orgs.iter().map(|org| to_uuid(org.ulid())).collect()),
    }
}

struct DbPolicy {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    version_no: i32,
    status: String,
    parent_version_id: Option<Uuid>,
    inherit_policy_name: Option<String>,
    description: Option<String>,
    managed_by: Option<String>,
    guardrails_add: Vec<String>,
    guardrails_remove: Vec<String>,
    condition: Option<Value>,
    pipeline: Option<Value>,
    version: i64,
    created_us: i64,
    updated_us: i64,
}

fn record_of(r: DbPolicy) -> Result<AdminPolicy, PolicyAdminError> {
    let condition = present(r.condition.clone());
    let pipeline = present(r.pipeline.clone());
    let parent = r.parent_version_id.map(|id| PolicyId::new(from_uuid(id)));
    let (created, updated) = (r.created_us, r.updated_us);
    let managed_by = r.managed_by.clone();
    let row = policy_row(PolicyRecord {
        id: r.id,
        owner_org: r.owner_org,
        name: r.name,
        version_no: r.version_no,
        status: r.status,
        inherit_policy_name: r.inherit_policy_name,
        guardrails_add: r.guardrails_add,
        guardrails_remove: r.guardrails_remove,
        condition: r.condition,
        pipeline: r.pipeline,
        version: r.version,
    })
    .map_err(|_| PolicyAdminError::Corrupt)?;
    Ok(AdminPolicy {
        row,
        description: r.description,
        managed_by_seed: managed_by.as_deref() == Some("seed"),
        parent_version: parent,
        condition,
        pipeline,
        created_at: ts_from_micros(created).map_err(admin_db)?,
        updated_at: ts_from_micros(updated).map_err(admin_db)?,
    })
}

async fn fetch_record(
    conn: &mut PgConnection,
    id: PolicyId,
) -> Result<Option<AdminPolicy>, PolicyAdminError> {
    let row = sqlx::query_as!(
        DbPolicy,
        r#"SELECT id, owner_org, name, version_no, status, parent_version_id, inherit_policy_name,
                  description, managed_by, guardrails_add, guardrails_remove, condition, pipeline, version,
                  (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                  (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!"
             FROM policies WHERE id = $1 AND deleted_at IS NULL"#,
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(admin_db)?;
    row.map(record_of).transpose()
}

async fn lock_record(
    conn: &mut PgConnection,
    id: PolicyId,
    expected: u64,
) -> Result<AdminPolicy, PolicyAdminError> {
    sqlx::query!(
        "SELECT id FROM policies WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
        to_uuid(id.ulid())
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(admin_db)?
    .ok_or(PolicyAdminError::NotFound)?;
    let record = fetch_record(conn, id)
        .await?
        .ok_or(PolicyAdminError::NotFound)?;
    if record.row.version != expected {
        return Err(PolicyAdminError::VersionConflict);
    }
    Ok(record)
}

fn json_hash(value: Option<&Value>) -> Option<String> {
    use sha2::{Digest, Sha256};
    value.map(|value| hex::encode(Sha256::digest(value.to_string().as_bytes())))
}

fn policy_details(record: &AdminPolicy) -> Value {
    json!({
        "version_no": record.row.version_no,
        "status": record.row.status.as_str(),
        "add_hash": names_hash(&record.row.add),
        "remove_hash": names_hash(&record.row.remove),
        "condition_hash": json_hash(record.condition.as_ref()),
        "pipeline_hash": json_hash(record.pipeline.as_ref()),
    })
}

async fn audit_policy(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    action: &str,
    (id, owner): (PolicyId, Option<OrgId>),
    details: &Value,
) -> Result<(), PolicyAdminError> {
    let what = Audited {
        action,
        target_kind: "policy",
        target_id: id.to_string(),
        org: owner,
        team: None,
    };
    write_audit_details(conn, entry, what, details)
        .await
        .map_err(admin_db)
}

async fn bump_owner(conn: &mut PgConnection, owner: Option<OrgId>) -> Result<(), PolicyAdminError> {
    bump(conn, &scope_of(owner))
        .await
        .map(|_| ())
        .map_err(admin_db)
}

fn write_failure(error: sqlx::Error) -> PolicyAdminError {
    if error
        .as_database_error()
        .is_some_and(|d| d.code().as_deref() == Some("23505"))
    {
        PolicyAdminError::VersionConflict
    } else {
        admin_db(error)
    }
}

impl PolicyAdminRepo for PgPolicyRepo {
    async fn list(&self, orgs: Option<&[OrgId]>) -> Result<Vec<AdminPolicy>, PolicyAdminError> {
        let (all, ids) = in_org(orgs);
        let rows = sqlx::query_as!(
            DbPolicy,
            r#"SELECT id, owner_org, name, version_no, status, parent_version_id, inherit_policy_name,
                      description, managed_by, guardrails_add, guardrails_remove, condition, pipeline, version,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!"
                 FROM policies
                WHERE deleted_at IS NULL
                  AND ($1::boolean OR owner_org IS NULL OR owner_org = ANY($2))
                ORDER BY name, owner_org NULLS FIRST, version_no"#,
            all,
            &ids
        )
        .fetch_all(&self.pool)
        .await
        .map_err(admin_db)?;
        rows.into_iter().map(record_of).collect()
    }

    async fn get(&self, id: PolicyId) -> Result<Option<AdminPolicy>, PolicyAdminError> {
        let mut conn = self.pool.acquire().await.map_err(admin_db)?;
        fetch_record(&mut conn, id).await
    }

    async fn create_version(
        &self,
        entry: &AuditEntry,
        new: &NewPolicyVersion,
    ) -> Result<AdminPolicy, PolicyAdminError> {
        let mut tx = self.pool.begin().await.map_err(admin_db)?;
        let lock_key = format!(
            "policy:{}:{}",
            new.owner_org
                .map_or_else(String::new, |org| org.to_string()),
            new.name
        );
        sqlx::query!(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
            lock_key
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(admin_db)?;
        let newest = sqlx::query!(
            "SELECT id, version_no FROM policies
              WHERE owner_org IS NOT DISTINCT FROM $1 AND name = $2
              ORDER BY version_no DESC LIMIT 1",
            org_uuid(new.owner_org),
            new.name
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(admin_db)?;
        let version_no = newest.as_ref().map_or(1, |row| row.version_no + 1);
        sqlx::query!(
            "INSERT INTO policies (id, owner_org, name, version_no, status, parent_version_id,
                                   inherit_policy_name, description, guardrails_add,
                                   guardrails_remove, condition, pipeline)
             VALUES ($1, $2, $3, $4, 'draft', $5, $6, $7, $8, $9, $10, $11)",
            to_uuid(new.id.ulid()),
            org_uuid(new.owner_org),
            new.name,
            version_no,
            newest.map(|row| row.id),
            new.inherit,
            new.description,
            &new.add,
            &new.remove,
            new.condition,
            new.pipeline
        )
        .execute(&mut *tx)
        .await
        .map_err(write_failure)?;
        let record = fetch_record(&mut tx, new.id)
            .await?
            .ok_or(PolicyAdminError::NotFound)?;
        bump_owner(&mut tx, new.owner_org).await?;
        audit_policy(
            &mut tx,
            entry,
            "policy.create",
            (new.id, new.owner_org),
            &policy_details(&record),
        )
        .await?;
        tx.commit().await.map_err(admin_db)?;
        Ok(record)
    }

    async fn update_draft(
        &self,
        entry: &AuditEntry,
        id: PolicyId,
        expected: u64,
        change: &DraftChange,
    ) -> Result<AdminPolicy, PolicyAdminError> {
        let mut tx = self.pool.begin().await.map_err(admin_db)?;
        let current = lock_record(&mut tx, id, expected).await?;
        if current.row.status != PolicyStatus::Draft {
            return Err(PolicyAdminError::NotDraft);
        }
        let inherit = change
            .inherit
            .clone()
            .unwrap_or_else(|| current.row.inherit.clone());
        let description = change
            .description
            .clone()
            .unwrap_or_else(|| current.description.clone());
        let add = change
            .add
            .clone()
            .unwrap_or_else(|| current.row.add.clone());
        let remove = change
            .remove
            .clone()
            .unwrap_or_else(|| current.row.remove.clone());
        let condition = change
            .condition
            .clone()
            .unwrap_or_else(|| current.condition.clone());
        let pipeline = change
            .pipeline
            .clone()
            .unwrap_or_else(|| current.pipeline.clone());
        sqlx::query!(
            "UPDATE policies SET inherit_policy_name = $2, description = $3, guardrails_add = $4,
                    guardrails_remove = $5, condition = $6, pipeline = $7,
                    version = version + 1, updated_at = now()
              WHERE id = $1",
            to_uuid(id.ulid()),
            inherit,
            description,
            &add,
            &remove,
            condition,
            pipeline
        )
        .execute(&mut *tx)
        .await
        .map_err(admin_db)?;
        let record = fetch_record(&mut tx, id)
            .await?
            .ok_or(PolicyAdminError::NotFound)?;
        bump_owner(&mut tx, record.row.owner_org).await?;
        audit_policy(
            &mut tx,
            entry,
            "policy.update",
            (id, record.row.owner_org),
            &policy_details(&record),
        )
        .await?;
        tx.commit().await.map_err(admin_db)?;
        Ok(record)
    }

    async fn set_status(
        &self,
        entry: &AuditEntry,
        id: PolicyId,
        expected: u64,
        to: PolicyStatus,
    ) -> Result<AdminPolicy, PolicyAdminError> {
        let mut tx = self.pool.begin().await.map_err(admin_db)?;
        let current = lock_record(&mut tx, id, expected).await?;
        let effect = transition(current.row.status, to).map_err(PolicyAdminError::Transition)?;
        if effect == Effect::DemoteCurrentProduction {
            sqlx::query!(
                "UPDATE policies SET status = 'published', version = version + 1, updated_at = now()
                  WHERE owner_org IS NOT DISTINCT FROM $1 AND name = $2
                    AND status = 'production' AND deleted_at IS NULL AND id <> $3",
                org_uuid(current.row.owner_org),
                current.row.name,
                to_uuid(id.ulid())
            )
            .execute(&mut *tx)
            .await
            .map_err(admin_db)?;
        }
        sqlx::query!(
            "UPDATE policies SET status = $2,
                    published_at = CASE WHEN $2 = 'published' AND published_at IS NULL
                                        THEN now() ELSE published_at END,
                    production_at = CASE WHEN $2 = 'production' THEN now() ELSE production_at END,
                    version = version + 1, updated_at = now()
              WHERE id = $1",
            to_uuid(id.ulid()),
            to.as_str()
        )
        .execute(&mut *tx)
        .await
        .map_err(write_failure)?;
        let record = fetch_record(&mut tx, id)
            .await?
            .ok_or(PolicyAdminError::NotFound)?;
        bump_owner(&mut tx, record.row.owner_org).await?;
        audit_policy(
            &mut tx,
            entry,
            "policy.status",
            (id, record.row.owner_org),
            &json!({
                "from": current.row.status.as_str(),
                "to": to.as_str(),
                "version_no": record.row.version_no,
            }),
        )
        .await?;
        tx.commit().await.map_err(admin_db)?;
        Ok(record)
    }

    async fn delete(&self, entry: &AuditEntry, id: PolicyId) -> Result<(), PolicyAdminError> {
        let mut tx = self.pool.begin().await.map_err(admin_db)?;
        sqlx::query!(
            "SELECT id FROM policies WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(admin_db)?
        .ok_or(PolicyAdminError::NotFound)?;
        let record = fetch_record(&mut tx, id)
            .await?
            .ok_or(PolicyAdminError::NotFound)?;
        if record.row.status == PolicyStatus::Production {
            return Err(PolicyAdminError::ProductionDelete);
        }
        sqlx::query!(
            "UPDATE policies SET deleted_at = now(), updated_at = now(), version = version + 1
              WHERE id = $1",
            to_uuid(id.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(admin_db)?;
        bump_owner(&mut tx, record.row.owner_org).await?;
        audit_policy(
            &mut tx,
            entry,
            "policy.delete",
            (id, record.row.owner_org),
            &policy_details(&record),
        )
        .await?;
        tx.commit().await.map_err(admin_db)
    }

    async fn delete_versions(
        &self,
        entry: &AuditEntry,
        id: PolicyId,
    ) -> Result<u32, PolicyAdminError> {
        let mut tx = self.pool.begin().await.map_err(admin_db)?;
        sqlx::query!(
            "SELECT id FROM policies WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(admin_db)?
        .ok_or(PolicyAdminError::NotFound)?;
        let record = fetch_record(&mut tx, id)
            .await?
            .ok_or(PolicyAdminError::NotFound)?;
        let owner = record.row.owner_org.map(|org| to_uuid(org.ulid()));
        let versions = sqlx::query!(
            "SELECT version_no, status, managed_by FROM policies
              WHERE owner_org IS NOT DISTINCT FROM $1 AND name = $2 AND deleted_at IS NULL
              ORDER BY version_no
                FOR UPDATE",
            owner,
            record.row.name
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(admin_db)?;
        if versions
            .iter()
            .any(|row| row.status == PolicyStatus::Production.as_str())
        {
            return Err(PolicyAdminError::ProductionDelete);
        }
        if versions.iter().any(|row| row.managed_by.is_some()) {
            return Err(PolicyAdminError::SeedManaged);
        }
        let count = u32::try_from(versions.len()).map_err(|_| PolicyAdminError::Corrupt)?;
        sqlx::query!(
            "UPDATE policies SET deleted_at = now(), updated_at = now(), version = version + 1
              WHERE owner_org IS NOT DISTINCT FROM $1 AND name = $2 AND deleted_at IS NULL",
            owner,
            record.row.name
        )
        .execute(&mut *tx)
        .await
        .map_err(admin_db)?;
        bump_owner(&mut tx, record.row.owner_org).await?;
        let version_nos: Vec<i32> = versions.iter().map(|row| row.version_no).collect();
        audit_policy(
            &mut tx,
            entry,
            "policy.delete_versions",
            (id, record.row.owner_org),
            &json!({"version_nos": version_nos, "count": count}),
        )
        .await?;
        tx.commit().await.map_err(admin_db)?;
        Ok(count)
    }

    async fn attachments(
        &self,
        orgs: Option<&[OrgId]>,
    ) -> Result<Vec<AttachmentRecord>, PolicyAdminError> {
        let (all, ids) = in_org(orgs);
        let rows = sqlx::query_as!(
            DbAttachment,
            r#"SELECT id, owner_org, policy_name, is_global, team_patterns, key_patterns,
                      model_patterns, tags, priority, is_default, scope_orgs, version,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!"
                 FROM policy_attachments
                WHERE $1::boolean OR owner_org IS NULL OR owner_org = ANY($2)
                ORDER BY id"#,
            all,
            &ids
        )
        .fetch_all(&self.pool)
        .await
        .map_err(admin_db)?;
        rows.into_iter().map(attachment_record).collect()
    }

    async fn attachment(
        &self,
        id: PolicyAttachmentId,
    ) -> Result<Option<AttachmentRecord>, PolicyAdminError> {
        let mut conn = self.pool.acquire().await.map_err(admin_db)?;
        fetch_attachment(&mut conn, id).await
    }

    async fn create_attachment(
        &self,
        entry: &AuditEntry,
        new: &NewAttachment,
    ) -> Result<AttachmentRecord, PolicyAdminError> {
        let mut tx = self.pool.begin().await.map_err(admin_db)?;
        let scope_orgs: Vec<Uuid> = new
            .row
            .scope_orgs
            .iter()
            .map(|org| to_uuid(org.ulid()))
            .collect();
        sqlx::query!(
            "INSERT INTO policy_attachments (id, owner_org, policy_name, is_global, team_patterns,
                    key_patterns, model_patterns, tags, priority, is_default, scope_orgs)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)",
            to_uuid(new.id.ulid()),
            org_uuid(new.row.owner_org),
            new.row.policy,
            new.row.global,
            &new.row.teams,
            &new.row.keys,
            &new.row.models,
            &new.row.tags,
            new.row.priority,
            new.row.is_default,
            &scope_orgs
        )
        .execute(&mut *tx)
        .await
        .map_err(admin_db)?;
        let record = fetch_attachment(&mut tx, new.id)
            .await?
            .ok_or(PolicyAdminError::NotFound)?;
        bump_owner(&mut tx, new.row.owner_org).await?;
        audit_attachment(&mut tx, entry, "policy_attachment.create", &record).await?;
        tx.commit().await.map_err(admin_db)?;
        Ok(record)
    }

    async fn update_attachment(
        &self,
        entry: &AuditEntry,
        id: PolicyAttachmentId,
        expected: u64,
        row: &PolicyAttachmentRow,
    ) -> Result<AttachmentRecord, PolicyAdminError> {
        let mut tx = self.pool.begin().await.map_err(admin_db)?;
        let current = lock_attachment(&mut tx, id, expected).await?;
        let scope_orgs: Vec<Uuid> = row
            .scope_orgs
            .iter()
            .map(|org| to_uuid(org.ulid()))
            .collect();
        sqlx::query!(
            "UPDATE policy_attachments SET policy_name = $2, is_global = $3, team_patterns = $4,
                    key_patterns = $5, model_patterns = $6, tags = $7, priority = $8,
                    is_default = $9, scope_orgs = $10, version = version + 1, updated_at = now()
              WHERE id = $1",
            to_uuid(id.ulid()),
            row.policy,
            row.global,
            &row.teams,
            &row.keys,
            &row.models,
            &row.tags,
            row.priority,
            row.is_default,
            &scope_orgs
        )
        .execute(&mut *tx)
        .await
        .map_err(admin_db)?;
        let record = fetch_attachment(&mut tx, id)
            .await?
            .ok_or(PolicyAdminError::NotFound)?;
        bump_owner(&mut tx, current.row.owner_org).await?;
        audit_attachment(&mut tx, entry, "policy_attachment.update", &record).await?;
        tx.commit().await.map_err(admin_db)?;
        Ok(record)
    }

    async fn delete_attachment(
        &self,
        entry: &AuditEntry,
        id: PolicyAttachmentId,
    ) -> Result<(), PolicyAdminError> {
        let mut tx = self.pool.begin().await.map_err(admin_db)?;
        sqlx::query!(
            "SELECT id FROM policy_attachments WHERE id = $1 FOR UPDATE",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(admin_db)?
        .ok_or(PolicyAdminError::NotFound)?;
        let record = fetch_attachment(&mut tx, id)
            .await?
            .ok_or(PolicyAdminError::NotFound)?;
        sqlx::query!(
            "DELETE FROM policy_attachments WHERE id = $1",
            to_uuid(id.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(admin_db)?;
        bump_owner(&mut tx, record.row.owner_org).await?;
        audit_attachment(&mut tx, entry, "policy_attachment.delete", &record).await?;
        tx.commit().await.map_err(admin_db)
    }

    async fn request_shapes(
        &self,
        orgs: Option<&[OrgId]>,
        days: u32,
        limit: u32,
    ) -> Result<Vec<RequestShape>, PolicyAdminError> {
        let (all, ids) = in_org(orgs);
        let rows = sqlx::query!(
            r#"SELECT e.org_id, e.team_id, t.name AS team_name, e.key_id, k.name AS "key_name?",
                      g.name AS "model?", e.tags,
                      count(DISTINCT e.request_id) AS "requests!"
                 FROM spend_events e
                 JOIN teams t ON t.id = e.team_id
                 LEFT JOIN api_keys k ON k.id = e.key_id
                 LEFT JOIN model_groups g ON g.id = e.requested_group_id
                WHERE e.event_at > now() - make_interval(days => $2::int)
                  AND ($4::boolean OR e.org_id = ANY($1)) AND e.origin = 'user' AND e.kind = 'usage'
                GROUP BY e.org_id, e.team_id, t.name, e.key_id, k.name, g.name, e.tags
                LIMIT $3"#,
            &ids,
            i32::try_from(days).map_err(admin_db)?,
            i64::from(limit),
            all
        )
        .fetch_all(&self.analytics)
        .await
        .map_err(admin_db)?;
        rows.into_iter()
            .map(|r| {
                Ok(RequestShape {
                    org: OrgId::new(from_uuid(r.org_id)),
                    team_id: TeamId::new(from_uuid(r.team_id)),
                    team_alias: r.team_name,
                    key_id: r.key_id.map(|id| ApiKeyId::new(from_uuid(id))),
                    key_alias: r.key_name,
                    model: r.model,
                    tags: r.tags,
                    requests: u64::try_from(r.requests).map_err(admin_db)?,
                })
            })
            .collect()
    }

    async fn direct_counts(
        &self,
        orgs: Option<&[OrgId]>,
    ) -> Result<DirectCounts, PolicyAdminError> {
        let (all, ids) = in_org(orgs);
        let count = |n: i64| u64::try_from(n).map_err(admin_db);
        let keys = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM api_keys
                WHERE deleted_at IS NULL AND cardinality(policies) > 0
                  AND ($1::boolean OR org_id = ANY($2))"#,
            all,
            &ids
        )
        .fetch_one(&self.pool)
        .await
        .map_err(admin_db)?;
        let teams = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM teams
                WHERE deleted_at IS NULL AND cardinality(policies) > 0
                  AND ($1::boolean OR org_id = ANY($2))"#,
            all,
            &ids
        )
        .fetch_one(&self.pool)
        .await
        .map_err(admin_db)?;
        let projects = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM projects
                WHERE deleted_at IS NULL AND cardinality(policies) > 0
                  AND ($1::boolean OR org_id = ANY($2))"#,
            all,
            &ids
        )
        .fetch_one(&self.pool)
        .await
        .map_err(admin_db)?;
        let users = if all {
            sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM users
                    WHERE deleted_at IS NULL AND cardinality(policies) > 0"#
            )
            .fetch_one(&self.pool)
            .await
            .map_err(admin_db)?
        } else {
            0
        };
        Ok(DirectCounts {
            keys: count(keys)?,
            teams: count(teams)?,
            projects: count(projects)?,
            users: count(users)?,
        })
    }

    async fn guardrail_exists(
        &self,
        owner: Option<OrgId>,
        name: &str,
    ) -> Result<bool, PolicyAdminError> {
        sqlx::query_scalar!(
            r#"SELECT EXISTS (SELECT 1 FROM guardrail_configs
                               WHERE name = $1 AND (owner_org IS NULL OR owner_org = $2)) AS "found!""#,
            name,
            org_uuid(owner)
        )
        .fetch_one(&self.pool)
        .await
        .map_err(admin_db)
    }
}

struct DbAttachment {
    id: Uuid,
    owner_org: Option<Uuid>,
    policy_name: String,
    is_global: bool,
    team_patterns: Vec<String>,
    key_patterns: Vec<String>,
    model_patterns: Vec<String>,
    tags: Vec<String>,
    priority: Option<i32>,
    is_default: bool,
    scope_orgs: Vec<Uuid>,
    version: i64,
    created_us: i64,
    updated_us: i64,
}

fn attachment_record(r: DbAttachment) -> Result<AttachmentRecord, PolicyAdminError> {
    Ok(AttachmentRecord {
        id: PolicyAttachmentId::new(from_uuid(r.id)),
        row: PolicyAttachmentRow {
            owner_org: r.owner_org.map(org_id),
            policy: r.policy_name,
            global: r.is_global,
            teams: r.team_patterns,
            keys: r.key_patterns,
            models: r.model_patterns,
            tags: r.tags,
            priority: r.priority,
            is_default: r.is_default,
            scope_orgs: r.scope_orgs.into_iter().map(org_id).collect(),
        },
        version: u64::try_from(r.version).map_err(admin_db)?,
        created_at: ts_from_micros(r.created_us).map_err(admin_db)?,
        updated_at: ts_from_micros(r.updated_us).map_err(admin_db)?,
    })
}

async fn fetch_attachment(
    conn: &mut PgConnection,
    id: PolicyAttachmentId,
) -> Result<Option<AttachmentRecord>, PolicyAdminError> {
    let row = sqlx::query_as!(
        DbAttachment,
        r#"SELECT id, owner_org, policy_name, is_global, team_patterns, key_patterns,
                  model_patterns, tags, priority, is_default, scope_orgs, version,
                  (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                  (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!"
             FROM policy_attachments WHERE id = $1"#,
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(admin_db)?;
    row.map(attachment_record).transpose()
}

async fn lock_attachment(
    conn: &mut PgConnection,
    id: PolicyAttachmentId,
    expected: u64,
) -> Result<AttachmentRecord, PolicyAdminError> {
    sqlx::query!(
        "SELECT id FROM policy_attachments WHERE id = $1 FOR UPDATE",
        to_uuid(id.ulid())
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(admin_db)?
    .ok_or(PolicyAdminError::NotFound)?;
    let record = fetch_attachment(conn, id)
        .await?
        .ok_or(PolicyAdminError::NotFound)?;
    if record.version != expected {
        return Err(PolicyAdminError::VersionConflict);
    }
    Ok(record)
}

async fn audit_attachment(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    action: &str,
    record: &AttachmentRecord,
) -> Result<(), PolicyAdminError> {
    let what = Audited {
        action,
        target_kind: "policy_attachment",
        target_id: record.id.to_string(),
        org: record.row.owner_org,
        team: None,
    };
    let patterns = |list: &[String]| names_hash(list);
    write_audit_details(
        conn,
        entry,
        what,
        &json!({
            "policy_hash": names_hash(std::slice::from_ref(&record.row.policy)),
            "global": record.row.global,
            "teams_hash": patterns(&record.row.teams),
            "keys_hash": patterns(&record.row.keys),
            "models_hash": patterns(&record.row.models),
            "tags_hash": patterns(&record.row.tags),
            "priority": record.row.priority,
            "is_default": record.row.is_default,
            "scope_orgs": record.row.scope_orgs.len(),
        }),
    )
    .await
    .map_err(admin_db)
}

impl PolicyBindingRepo for PgPolicyRepo {
    async fn binding(
        &self,
        holder: PolicyHolder,
    ) -> Result<Option<HolderBinding>, PolicyAdminError> {
        let mut conn = self.pool.acquire().await.map_err(admin_db)?;
        read_binding(&mut conn, holder, false).await
    }

    async fn set_binding(
        &self,
        entry: &AuditEntry,
        holder: PolicyHolder,
        before: &[String],
        after: &[String],
    ) -> Result<(), PolicyAdminError> {
        let mut tx = self.pool.begin().await.map_err(admin_db)?;
        let current = read_binding(&mut tx, holder, true)
            .await?
            .ok_or(PolicyAdminError::NotFound)?;
        if names_hash(&current.policies) != names_hash(before) {
            return Err(PolicyAdminError::VersionConflict);
        }
        match holder {
            PolicyHolder::Team(id) => sqlx::query!(
                "UPDATE teams SET policies = $2, version = version + 1, updated_at = now()
                  WHERE id = $1",
                to_uuid(id.ulid()),
                after
            )
            .execute(&mut *tx)
            .await
            .map(|_| ()),
            PolicyHolder::Project(id) => sqlx::query!(
                "UPDATE projects SET policies = $2, version = version + 1, updated_at = now()
                  WHERE id = $1",
                to_uuid(id.ulid()),
                after
            )
            .execute(&mut *tx)
            .await
            .map(|_| ()),
            PolicyHolder::User(id) => sqlx::query!(
                "UPDATE users SET policies = $2, version = version + 1, updated_at = now()
                  WHERE id = $1",
                to_uuid(id.ulid()),
                after
            )
            .execute(&mut *tx)
            .await
            .map(|_| ()),
        }
        .map_err(admin_db)?;
        bump_owner(&mut tx, current.org).await?;
        let (kind, id) = match holder {
            PolicyHolder::Team(id) => ("team", id.to_string()),
            PolicyHolder::Project(id) => ("project", id.to_string()),
            PolicyHolder::User(id) => ("user", id.to_string()),
        };
        let what = Audited {
            action: "policy.bind",
            target_kind: kind,
            target_id: id,
            org: current.org,
            team: current.team,
        };
        write_audit_details(
            &mut tx,
            entry,
            what,
            &json!({
                "hash_before": names_hash(before),
                "hash_after": names_hash(after),
                "count": after.len(),
            }),
        )
        .await
        .map_err(admin_db)?;
        tx.commit().await.map_err(admin_db)
    }
}

async fn read_binding(
    conn: &mut PgConnection,
    holder: PolicyHolder,
    lock: bool,
) -> Result<Option<HolderBinding>, PolicyAdminError> {
    match holder {
        PolicyHolder::Team(id) => {
            let row = if lock {
                sqlx::query!(
                    "SELECT org_id, policies FROM teams WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
                    to_uuid(id.ulid())
                )
                .fetch_optional(conn)
                .await
                .map(|row| row.map(|r| (r.org_id, r.policies)))
            } else {
                sqlx::query!(
                    "SELECT org_id, policies FROM teams WHERE id = $1 AND deleted_at IS NULL",
                    to_uuid(id.ulid())
                )
                .fetch_optional(conn)
                .await
                .map(|row| row.map(|r| (r.org_id, r.policies)))
            }
            .map_err(admin_db)?;
            Ok(row.map(|(org, policies)| HolderBinding {
                org: Some(org_id(org)),
                team: Some(id),
                policies,
            }))
        }
        PolicyHolder::Project(id) => {
            let row = if lock {
                sqlx::query!(
                    "SELECT org_id, team_id, policies FROM projects
                      WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
                    to_uuid(id.ulid())
                )
                .fetch_optional(conn)
                .await
                .map(|row| row.map(|r| (r.org_id, r.team_id, r.policies)))
            } else {
                sqlx::query!(
                    "SELECT org_id, team_id, policies FROM projects
                      WHERE id = $1 AND deleted_at IS NULL",
                    to_uuid(id.ulid())
                )
                .fetch_optional(conn)
                .await
                .map(|row| row.map(|r| (r.org_id, r.team_id, r.policies)))
            }
            .map_err(admin_db)?;
            Ok(row.map(|(org, team, policies)| HolderBinding {
                org: Some(org_id(org)),
                team: Some(TeamId::new(from_uuid(team))),
                policies,
            }))
        }
        PolicyHolder::User(id) => {
            let row = if lock {
                sqlx::query!(
                    "SELECT policies FROM users WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
                    to_uuid(id.ulid())
                )
                .fetch_optional(conn)
                .await
                .map(|row| row.map(|r| r.policies))
            } else {
                sqlx::query!(
                    "SELECT policies FROM users WHERE id = $1 AND deleted_at IS NULL",
                    to_uuid(id.ulid())
                )
                .fetch_optional(conn)
                .await
                .map(|row| row.map(|r| r.policies))
            }
            .map_err(admin_db)?;
            Ok(row.map(|policies| HolderBinding {
                org: None,
                team: None,
                policies,
            }))
        }
    }
}
