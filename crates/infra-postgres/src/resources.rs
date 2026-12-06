//! Managed resources and their provider bindings in PostgreSQL (design §8.18.7).

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::admin::VisibleScope;
use litellm_domain::ids::{
    ApiKeyId, DeploymentId, ModelGroupId, OrgId, ServiceAccountId, TeamId, UserId,
};
use litellm_domain::jobs::bounds::{BatchEndpoint, GroupBound};
use litellm_domain::managed::ManagedId;
use litellm_domain::responses::Owner;
use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceState};
use litellm_ports::resources::{
    BindingRow, Finish, LostCopyEnd, LostCopyRow, MetadataPatch, NewBinding, NewLostCopy,
    NewResource, ResourceRepo, ResourceRow, ResourceStoreError,
};
use litellm_ports::responses::SealedBytes;
use serde_json::Value;
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::pools::PgPools;

const STATES: [ResourceState; 5] = [
    ResourceState::Creating,
    ResourceState::Active,
    ResourceState::Deleting,
    ResourceState::Deleted,
    ResourceState::Orphaned,
];
const BINDING_STATES: [BindingState; 5] = [
    BindingState::Creating,
    BindingState::Active,
    BindingState::Deleting,
    BindingState::Deleted,
    BindingState::Failed,
];

/// Resources through the admission pool, the compensation sweeps through the jobs pool.
#[derive(Debug, Clone)]
pub struct PgResourceRepo {
    pool: PgPool,
    jobs: PgPool,
}

impl PgResourceRepo {
    pub fn new(pools: &PgPools) -> PgResourceRepo {
        PgResourceRepo {
            pool: pools.admission().clone(),
            jobs: pools.jobs().clone(),
        }
    }
}

fn db(e: impl std::fmt::Display) -> ResourceStoreError {
    ResourceStoreError::Db(e.to_string())
}

/// The unique index that keeps one file attached to a vector store once.
const VECTOR_STORE_FILE_UNIQUE: &str = "managed_resources_vector_store_file";

fn corrupt(column: &'static str) -> ResourceStoreError {
    ResourceStoreError::Corrupt(format!("column {column}"))
}

fn limit(n: u32) -> i64 {
    i64::from(n)
}

fn ts(micros: i64) -> Result<Timestamp, ResourceStoreError> {
    ts_from_micros(micros).map_err(db)
}

struct RawResource {
    id: String,
    internal_id: Uuid,
    kind: String,
    parent_id: Option<String>,
    team_id: Uuid,
    org_id: Uuid,
    owner_user_id: Option<Uuid>,
    owner_service_account_id: Option<Uuid>,
    key_id: Uuid,
    state: String,
    placement: Vec<Uuid>,
    min_bindings: i32,
    min_bindings_any: bool,
    purpose: Option<String>,
    metadata: Value,
    bytes: Option<i64>,
    created_us: i64,
    expires_us: Option<i64>,
    deleted_us: Option<i64>,
    version: i64,
}

impl RawResource {
    fn into_row(self) -> Result<ResourceRow, ResourceStoreError> {
        let state = STATES
            .into_iter()
            .find(|s| s.name() == self.state)
            .ok_or_else(|| corrupt("state"))?;
        Ok(ResourceRow {
            id: ManagedId::parse(&self.id).map_err(|_| corrupt("id"))?,
            internal_id: from_uuid(self.internal_id),
            kind: self.kind,
            parent: self
                .parent_id
                .map(|p| ManagedId::parse(&p).map_err(|_| corrupt("parent_id")))
                .transpose()?,
            owner: Owner {
                org: OrgId::new(from_uuid(self.org_id)),
                team: TeamId::new(from_uuid(self.team_id)),
                user: self.owner_user_id.map(|u| UserId::new(from_uuid(u))),
                service_account: self
                    .owner_service_account_id
                    .map(|u| ServiceAccountId::new(from_uuid(u))),
            },
            key: ApiKeyId::new(from_uuid(self.key_id)),
            state,
            placement: self
                .placement
                .into_iter()
                .map(|g| ModelGroupId::new(from_uuid(g)))
                .collect(),
            min: if self.min_bindings_any {
                MinBindings::Any
            } else {
                MinBindings::All
            },
            required: u32::try_from(self.min_bindings).map_err(|_| corrupt("min_bindings"))?,
            purpose: self.purpose,
            metadata: self.metadata,
            bytes: self
                .bytes
                .map(|b| u64::try_from(b).map_err(|_| corrupt("bytes")))
                .transpose()?,
            created_at: ts(self.created_us)?,
            expires_at: self.expires_us.map(ts).transpose()?,
            deleted_at: self.deleted_us.map(ts).transpose()?,
            version: u64::try_from(self.version).map_err(|_| corrupt("version"))?,
        })
    }
}

fn rows(raw: Vec<RawResource>) -> Result<Vec<ResourceRow>, ResourceStoreError> {
    raw.into_iter().map(RawResource::into_row).collect()
}

struct RawBinding {
    resource_id: String,
    deployment_id: Uuid,
    provider_resource_id_enc: Vec<u8>,
    state: String,
    attempts: i32,
    last_error: Option<String>,
    updated_us: i64,
}

impl RawBinding {
    fn into_row(self) -> Result<BindingRow, ResourceStoreError> {
        Ok(BindingRow {
            resource: ManagedId::parse(&self.resource_id).map_err(|_| corrupt("resource_id"))?,
            deployment: DeploymentId::new(from_uuid(self.deployment_id)),
            provider_ref: SealedBytes::new(self.provider_resource_id_enc),
            state: BINDING_STATES
                .into_iter()
                .find(|s| s.name() == self.state)
                .ok_or_else(|| corrupt("state"))?,
            attempts: u32::try_from(self.attempts).map_err(|_| corrupt("attempts"))?,
            last_error: self.last_error,
            updated_at: ts(self.updated_us)?,
        })
    }
}

fn bindings_rows(raw: Vec<RawBinding>) -> Result<Vec<BindingRow>, ResourceStoreError> {
    raw.into_iter().map(RawBinding::into_row).collect()
}

fn ulid_uuid(id: Ulid) -> Uuid {
    to_uuid(id)
}

/// Writes the resource row in `state`: `creating` for a resource that still has to be bound, and
/// `active` for one that is complete when it is written (a job, an output of a job).
pub(crate) async fn insert_in<'e>(
    executor: impl sqlx::PgExecutor<'e>,
    r: &NewResource,
    state: ResourceState,
) -> Result<(), ResourceStoreError> {
    let placement: Vec<Uuid> = r.placement.iter().map(|g| ulid_uuid(g.ulid())).collect();
    let required = i32::try_from(r.required).map_err(|_| corrupt("min_bindings"))?;
    let bytes = r
        .bytes
        .map(|b| i64::try_from(b).map_err(|_| corrupt("bytes")))
        .transpose()?;
    sqlx::query!(
        "INSERT INTO managed_resources (id, internal_id, kind, parent_id, team_id,
                owner_user_id, owner_service_account_id, key_id, state, placement,
                min_bindings, min_bindings_any, purpose, metadata, bytes, expires_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $16, $9, $10, $11, $12, $13, $14,
                CASE WHEN $15::bigint IS NULL THEN NULL
                     ELSE timestamptz 'epoch' + $15::bigint * interval '1 microsecond' END)",
        r.id.as_str(),
        ulid_uuid(r.internal_id),
        r.kind,
        r.parent.as_ref().map(ManagedId::as_str),
        ulid_uuid(r.owner.team.ulid()),
        r.owner.user.map(|u| ulid_uuid(u.ulid())),
        r.owner.service_account.map(|u| ulid_uuid(u.ulid())),
        ulid_uuid(r.key.ulid()),
        &placement,
        required,
        r.min == MinBindings::Any,
        r.purpose,
        r.metadata,
        bytes,
        r.expires_at.map(ts_to_micros),
        state.name(),
    )
    .execute(executor)
    .await
    .map(drop)
    .map_err(
        |error| match error.as_database_error().and_then(|e| e.constraint()) {
            Some(VECTOR_STORE_FILE_UNIQUE) => ResourceStoreError::Duplicate,
            _ => db(error),
        },
    )
}

/// Writes the binding row of `b`, replacing the one of the same deployment.
pub(crate) async fn put_binding_in<'e>(
    executor: impl sqlx::PgExecutor<'e>,
    b: &NewBinding,
) -> Result<(), ResourceStoreError> {
    sqlx::query!(
        "INSERT INTO managed_resource_bindings
                (resource_id, deployment_id, provider_resource_id_enc, state, last_error)
         VALUES ($1, $2, $3, $4, $5)
         ON CONFLICT (resource_id, deployment_id) DO UPDATE
            SET provider_resource_id_enc = EXCLUDED.provider_resource_id_enc,
                state = EXCLUDED.state, last_error = EXCLUDED.last_error,
                updated_at = now()",
        b.resource.as_str(),
        ulid_uuid(b.deployment.ulid()),
        b.provider_ref.as_slice(),
        b.state.name(),
        b.last_error
    )
    .execute(executor)
    .await
    .map(drop)
    .map_err(db)
}

/// The team deletion event for the active resources of `team` (design §8.18.6.7): each moves to
/// `deleting` and its provider copies to `deleting`, as `transition` does for a delete. The
/// provider-side deletion is left to the compensation. Returns the resources moved.
pub(crate) async fn retire_team_resources(
    conn: &mut sqlx::PgConnection,
    team: Uuid,
) -> Result<u64, sqlx::Error> {
    let moved = sqlx::query_scalar!(
        "UPDATE managed_resources
            SET state = 'deleting', version = version + 1, deleted_at = COALESCE(deleted_at, now())
          WHERE team_id = $1 AND state = 'active'
          RETURNING id",
        team
    )
    .fetch_all(&mut *conn)
    .await?;
    sqlx::query!(
        "UPDATE managed_resource_bindings
            SET state = CASE WHEN state = 'active' THEN 'deleting' ELSE 'deleted' END,
                attempts = 0, updated_at = now()
          WHERE resource_id = ANY($1) AND state IN ('active', 'creating', 'failed')",
        &moved[..]
    )
    .execute(conn)
    .await?;
    Ok(u64::try_from(moved.len()).unwrap_or(u64::MAX))
}

impl ResourceRepo for PgResourceRepo {
    fn insert(&self, r: NewResource) -> BoxFuture<'_, Result<(), ResourceStoreError>> {
        Box::pin(async move { insert_in(&self.pool, &r, ResourceState::Creating).await })
    }

    fn get<'a>(
        &'a self,
        id: &'a ManagedId,
    ) -> BoxFuture<'a, Result<Option<ResourceRow>, ResourceStoreError>> {
        Box::pin(async move {
            sqlx::query_as!(
                RawResource,
                r#"SELECT r.id, r.internal_id, r.kind, r.parent_id, r.team_id, t.org_id,
                          r.owner_user_id, r.owner_service_account_id, r.key_id, r.state,
                          r.placement, r.min_bindings, r.min_bindings_any, r.purpose, r.metadata,
                          r.bytes, r.version,
                          (extract(epoch from r.created_at) * 1000000)::bigint AS "created_us!",
                          (extract(epoch from r.expires_at) * 1000000)::bigint AS "expires_us",
                          (extract(epoch from r.deleted_at) * 1000000)::bigint AS "deleted_us"
                     FROM managed_resources r JOIN teams t ON t.id = r.team_id
                    WHERE r.id = $1"#,
                id.as_str()
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?
            .map(RawResource::into_row)
            .transpose()
        })
    }

    fn list<'a>(
        &'a self,
        team: TeamId,
        kind: &'a str,
        after: Option<&'a ManagedId>,
        max: u32,
    ) -> BoxFuture<'a, Result<Vec<ResourceRow>, ResourceStoreError>> {
        Box::pin(async move {
            let raw = sqlx::query_as!(
                RawResource,
                r#"SELECT r.id, r.internal_id, r.kind, r.parent_id, r.team_id, t.org_id,
                          r.owner_user_id, r.owner_service_account_id, r.key_id, r.state,
                          r.placement, r.min_bindings, r.min_bindings_any, r.purpose, r.metadata,
                          r.bytes, r.version,
                          (extract(epoch from r.created_at) * 1000000)::bigint AS "created_us!",
                          (extract(epoch from r.expires_at) * 1000000)::bigint AS "expires_us",
                          (extract(epoch from r.deleted_at) * 1000000)::bigint AS "deleted_us"
                     FROM managed_resources r JOIN teams t ON t.id = r.team_id
                    WHERE r.team_id = $1 AND r.kind = $2 AND r.state IN ('creating', 'active')
                      AND ($3::text IS NULL OR r.id > $3)
                    ORDER BY r.id LIMIT $4"#,
                ulid_uuid(team.ulid()),
                kind,
                after.map(ManagedId::as_str),
                limit(max)
            )
            .fetch_all(&self.pool)
            .await
            .map_err(db)?;
            rows(raw)
        })
    }

    fn list_in_scope<'a>(
        &'a self,
        scope: &'a VisibleScope,
        kind: &'a str,
        after: Option<&'a ManagedId>,
        max: u32,
    ) -> BoxFuture<'a, Result<Vec<ResourceRow>, ResourceStoreError>> {
        Box::pin(async move {
            let (platform, orgs, teams) = match scope {
                VisibleScope::Platform => (true, Vec::new(), Vec::new()),
                VisibleScope::Orgs(orgs) => (
                    false,
                    orgs.iter().map(|o| to_uuid(o.ulid())).collect(),
                    Vec::new(),
                ),
                VisibleScope::Teams(teams) => (
                    false,
                    Vec::new(),
                    teams.iter().map(|t| to_uuid(t.ulid())).collect(),
                ),
                VisibleScope::Scoped { orgs, teams, .. } => (
                    false,
                    orgs.iter().map(|o| to_uuid(o.ulid())).collect(),
                    teams.iter().map(|t| to_uuid(t.ulid())).collect(),
                ),
                VisibleScope::Projects(_) | VisibleScope::Own { .. } | VisibleScope::Nothing => {
                    return Ok(Vec::new());
                }
            };
            let raw = sqlx::query_as!(
                RawResource,
                r#"SELECT r.id, r.internal_id, r.kind, r.parent_id, r.team_id, t.org_id,
                          r.owner_user_id, r.owner_service_account_id, r.key_id, r.state,
                          r.placement, r.min_bindings, r.min_bindings_any, r.purpose, r.metadata,
                          r.bytes, r.version,
                          (extract(epoch from r.created_at) * 1000000)::bigint AS "created_us!",
                          (extract(epoch from r.expires_at) * 1000000)::bigint AS "expires_us",
                          (extract(epoch from r.deleted_at) * 1000000)::bigint AS "deleted_us"
                     FROM managed_resources r JOIN teams t ON t.id = r.team_id
                    WHERE r.kind = $1 AND r.state IN ('creating', 'active')
                      AND ($2 OR t.org_id = ANY($3) OR r.team_id = ANY($4))
                      AND ($5::text IS NULL OR r.id > $5)
                    ORDER BY r.id LIMIT $6"#,
                kind,
                platform,
                &orgs,
                &teams,
                after.map(ManagedId::as_str),
                limit(max)
            )
            .fetch_all(&self.pool)
            .await
            .map_err(db)?;
            rows(raw)
        })
    }

    fn children<'a>(
        &'a self,
        parent: &'a ManagedId,
        after: Option<&'a ManagedId>,
        max: u32,
    ) -> BoxFuture<'a, Result<Vec<ResourceRow>, ResourceStoreError>> {
        Box::pin(async move {
            let raw = sqlx::query_as!(
                RawResource,
                r#"SELECT r.id, r.internal_id, r.kind, r.parent_id, r.team_id, t.org_id,
                          r.owner_user_id, r.owner_service_account_id, r.key_id, r.state,
                          r.placement, r.min_bindings, r.min_bindings_any, r.purpose, r.metadata,
                          r.bytes, r.version,
                          (extract(epoch from r.created_at) * 1000000)::bigint AS "created_us!",
                          (extract(epoch from r.expires_at) * 1000000)::bigint AS "expires_us",
                          (extract(epoch from r.deleted_at) * 1000000)::bigint AS "deleted_us"
                     FROM managed_resources r JOIN teams t ON t.id = r.team_id
                    WHERE r.parent_id = $1 AND r.state IN ('creating', 'active')
                      AND ($2::text IS NULL OR r.id > $2)
                    ORDER BY r.id LIMIT $3"#,
                parent.as_str(),
                after.map(ManagedId::as_str),
                limit(max)
            )
            .fetch_all(&self.pool)
            .await
            .map_err(db)?;
            rows(raw)
        })
    }

    fn child_by_file<'a>(
        &'a self,
        parent: &'a ManagedId,
        file: &'a str,
    ) -> BoxFuture<'a, Result<Option<ResourceRow>, ResourceStoreError>> {
        Box::pin(async move {
            sqlx::query_as!(
                RawResource,
                r#"SELECT r.id, r.internal_id, r.kind, r.parent_id, r.team_id, t.org_id,
                          r.owner_user_id, r.owner_service_account_id, r.key_id, r.state,
                          r.placement, r.min_bindings, r.min_bindings_any, r.purpose, r.metadata,
                          r.bytes, r.version,
                          (extract(epoch from r.created_at) * 1000000)::bigint AS "created_us!",
                          (extract(epoch from r.expires_at) * 1000000)::bigint AS "expires_us",
                          (extract(epoch from r.deleted_at) * 1000000)::bigint AS "deleted_us"
                     FROM managed_resources r JOIN teams t ON t.id = r.team_id
                    WHERE r.parent_id = $1 AND r.state IN ('creating', 'active')
                      AND r.metadata ->> 'file_id' = $2
                    ORDER BY r.id LIMIT 1"#,
                parent.as_str(),
                file
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?
            .map(RawResource::into_row)
            .transpose()
        })
    }

    fn active_by_kind<'a>(
        &'a self,
        kind: &'a str,
        after: Option<&'a ManagedId>,
        max: u32,
    ) -> BoxFuture<'a, Result<Vec<ResourceRow>, ResourceStoreError>> {
        Box::pin(async move {
            let raw = sqlx::query_as!(
                RawResource,
                r#"SELECT r.id, r.internal_id, r.kind, r.parent_id, r.team_id, t.org_id,
                          r.owner_user_id, r.owner_service_account_id, r.key_id, r.state,
                          r.placement, r.min_bindings, r.min_bindings_any, r.purpose, r.metadata,
                          r.bytes, r.version,
                          (extract(epoch from r.created_at) * 1000000)::bigint AS "created_us!",
                          (extract(epoch from r.expires_at) * 1000000)::bigint AS "expires_us",
                          (extract(epoch from r.deleted_at) * 1000000)::bigint AS "deleted_us"
                     FROM managed_resources r JOIN teams t ON t.id = r.team_id
                    WHERE r.kind = $1 AND r.state = 'active'
                      AND ($2::text IS NULL OR r.id > $2)
                    ORDER BY r.id LIMIT $3"#,
                kind,
                after.map(ManagedId::as_str),
                limit(max)
            )
            .fetch_all(&self.jobs)
            .await
            .map_err(db)?;
            rows(raw)
        })
    }

    fn put_binding(&self, b: NewBinding) -> BoxFuture<'_, Result<(), ResourceStoreError>> {
        Box::pin(async move { put_binding_in(&self.pool, &b).await })
    }

    fn adopt_binding(&self, b: NewBinding) -> BoxFuture<'_, Result<bool, ResourceStoreError>> {
        Box::pin(async move {
            let written = sqlx::query!(
                "INSERT INTO managed_resource_bindings
                        (resource_id, deployment_id, provider_resource_id_enc, state, last_error)
                 SELECT r.id, $2::uuid, $3::bytea, $4::text, $5::text
                   FROM managed_resources r
                  WHERE r.id = $1 AND r.state = 'active'
                    FOR SHARE OF r
                 ON CONFLICT (resource_id, deployment_id) DO UPDATE
                    SET provider_resource_id_enc = EXCLUDED.provider_resource_id_enc,
                        state = EXCLUDED.state, last_error = EXCLUDED.last_error,
                        updated_at = now()
                  WHERE managed_resource_bindings.state = 'failed'",
                b.resource.as_str(),
                ulid_uuid(b.deployment.ulid()),
                b.provider_ref.as_slice(),
                b.state.name(),
                b.last_error
            )
            .execute(&self.pool)
            .await
            .map_err(db)?;
            Ok(written.rows_affected() == 1)
        })
    }

    fn bindings<'a>(
        &'a self,
        id: &'a ManagedId,
    ) -> BoxFuture<'a, Result<Vec<BindingRow>, ResourceStoreError>> {
        Box::pin(async move {
            let raw = sqlx::query_as!(
                RawBinding,
                r#"SELECT resource_id, deployment_id, provider_resource_id_enc, state, attempts,
                          last_error,
                          (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!"
                     FROM managed_resource_bindings WHERE resource_id = $1
                    ORDER BY deployment_id"#,
                id.as_str()
            )
            .fetch_all(&self.pool)
            .await
            .map_err(db)?;
            bindings_rows(raw)
        })
    }

    fn bindings_of<'a>(
        &'a self,
        ids: &'a [ManagedId],
    ) -> BoxFuture<'a, Result<Vec<BindingRow>, ResourceStoreError>> {
        Box::pin(async move {
            let names: Vec<String> = ids.iter().map(|id| id.as_str().to_owned()).collect();
            let raw = sqlx::query_as!(
                RawBinding,
                r#"SELECT resource_id, deployment_id, provider_resource_id_enc, state, attempts,
                          last_error,
                          (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!"
                     FROM managed_resource_bindings WHERE resource_id = ANY($1)
                    ORDER BY resource_id, deployment_id"#,
                &names
            )
            .fetch_all(&self.pool)
            .await
            .map_err(db)?;
            bindings_rows(raw)
        })
    }

    fn transition<'a>(
        &'a self,
        id: &'a ManagedId,
        from: ResourceState,
        to: ResourceState,
        version: u64,
    ) -> BoxFuture<'a, Result<bool, ResourceStoreError>> {
        Box::pin(async move {
            let version = i64::try_from(version).map_err(|_| corrupt("version"))?;
            let mut tx = self.pool.begin().await.map_err(db)?;
            let moved = sqlx::query!(
                "UPDATE managed_resources
                    SET state = $3, version = version + 1,
                        deleted_at = CASE WHEN $3::text IN ('deleting', 'deleted')
                                          THEN COALESCE(deleted_at, now()) ELSE deleted_at END
                  WHERE id = $1 AND state = $2 AND version = $4",
                id.as_str(),
                from.name(),
                to.name(),
                version
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?
            .rows_affected();
            if moved != 1 {
                tx.rollback().await.map_err(db)?;
                return Ok(false);
            }
            if to == ResourceState::Deleting {
                sqlx::query!(
                    "UPDATE managed_resource_bindings
                        SET state = CASE WHEN state = 'active' THEN 'deleting' ELSE 'deleted' END,
                            attempts = 0, updated_at = now()
                      WHERE resource_id = $1 AND state IN ('active', 'creating', 'failed')",
                    id.as_str()
                )
                .execute(&mut *tx)
                .await
                .map_err(db)?;
                sqlx::query!(
                    "DELETE FROM batch_input_lines WHERE file_id = $1",
                    id.as_str()
                )
                .execute(&mut *tx)
                .await
                .map_err(db)?;
            }
            tx.commit().await.map_err(db)?;
            Ok(true)
        })
    }

    fn patch<'a>(
        &'a self,
        id: &'a ManagedId,
        version: u64,
        patch: &'a MetadataPatch,
    ) -> BoxFuture<'a, Result<bool, ResourceStoreError>> {
        Box::pin(async move {
            let version = i64::try_from(version).map_err(|_| corrupt("version"))?;
            let set_expiry = patch.expires_at.is_some();
            let expiry = patch.expires_at.flatten().map(ts_to_micros);
            let moved = sqlx::query!(
                "UPDATE managed_resources
                    SET metadata = COALESCE($3::jsonb, metadata),
                        expires_at = CASE WHEN NOT $4::boolean THEN expires_at
                                          WHEN $5::bigint IS NULL THEN NULL
                                          ELSE timestamptz 'epoch' + $5::bigint * interval '1 microsecond' END,
                        version = version + 1
                  WHERE id = $1 AND version = $2 AND state IN ('creating', 'active')",
                id.as_str(),
                version,
                patch.metadata.clone(),
                set_expiry,
                expiry
            )
            .execute(&self.pool)
            .await
            .map_err(db)?
            .rows_affected();
            Ok(moved == 1)
        })
    }

    fn claim_binding<'a>(
        &'a self,
        id: &'a ManagedId,
        deployment: DeploymentId,
        seen: u32,
    ) -> BoxFuture<'a, Result<Option<u32>, ResourceStoreError>> {
        Box::pin(async move {
            let seen = i32::try_from(seen).map_err(|_| corrupt("attempts"))?;
            sqlx::query_scalar!(
                "UPDATE managed_resource_bindings SET attempts = attempts + 1, updated_at = now()
                  WHERE resource_id = $1 AND deployment_id = $2 AND state = 'deleting'
                    AND attempts = $3
              RETURNING attempts",
                id.as_str(),
                ulid_uuid(deployment.ulid()),
                seen
            )
            .fetch_optional(&self.jobs)
            .await
            .map_err(db)?
            .map(|n| u32::try_from(n).map_err(|_| corrupt("attempts")))
            .transpose()
        })
    }

    fn finish_binding<'a>(
        &'a self,
        id: &'a ManagedId,
        deployment: DeploymentId,
        claimed: u32,
        to: BindingState,
        last_error: Option<&'a str>,
    ) -> BoxFuture<'a, Result<bool, ResourceStoreError>> {
        Box::pin(async move {
            let claimed = i32::try_from(claimed).map_err(|_| corrupt("attempts"))?;
            let moved = sqlx::query!(
                "UPDATE managed_resource_bindings
                    SET state = $4, last_error = $5, updated_at = now()
                  WHERE resource_id = $1 AND deployment_id = $2 AND attempts = $3
                    AND state = 'deleting'",
                id.as_str(),
                ulid_uuid(deployment.ulid()),
                claimed,
                to.name(),
                last_error
            )
            .execute(&self.jobs)
            .await
            .map_err(db)?
            .rows_affected();
            Ok(moved == 1)
        })
    }

    fn stale_creating(
        &self,
        before: Timestamp,
        max: u32,
    ) -> BoxFuture<'_, Result<Vec<ResourceRow>, ResourceStoreError>> {
        Box::pin(async move {
            let raw = sqlx::query_as!(
                RawResource,
                r#"SELECT r.id, r.internal_id, r.kind, r.parent_id, r.team_id, t.org_id,
                          r.owner_user_id, r.owner_service_account_id, r.key_id, r.state,
                          r.placement, r.min_bindings, r.min_bindings_any, r.purpose, r.metadata,
                          r.bytes, r.version,
                          (extract(epoch from r.created_at) * 1000000)::bigint AS "created_us!",
                          (extract(epoch from r.expires_at) * 1000000)::bigint AS "expires_us",
                          (extract(epoch from r.deleted_at) * 1000000)::bigint AS "deleted_us"
                     FROM managed_resources r JOIN teams t ON t.id = r.team_id
                    WHERE r.state = 'creating'
                      AND r.created_at < timestamptz 'epoch' + $1::bigint * interval '1 microsecond'
                    ORDER BY r.created_at LIMIT $2"#,
                ts_to_micros(before),
                limit(max)
            )
            .fetch_all(&self.jobs)
            .await
            .map_err(db)?;
            rows(raw)
        })
    }

    fn expired_active(
        &self,
        now: Timestamp,
        max: u32,
    ) -> BoxFuture<'_, Result<Vec<ResourceRow>, ResourceStoreError>> {
        Box::pin(async move {
            let raw = sqlx::query_as!(
                RawResource,
                r#"SELECT r.id, r.internal_id, r.kind, r.parent_id, r.team_id, t.org_id,
                          r.owner_user_id, r.owner_service_account_id, r.key_id, r.state,
                          r.placement, r.min_bindings, r.min_bindings_any, r.purpose, r.metadata,
                          r.bytes, r.version,
                          (extract(epoch from r.created_at) * 1000000)::bigint AS "created_us!",
                          (extract(epoch from r.expires_at) * 1000000)::bigint AS "expires_us",
                          (extract(epoch from r.deleted_at) * 1000000)::bigint AS "deleted_us"
                     FROM managed_resources r JOIN teams t ON t.id = r.team_id
                    WHERE r.state = 'active' AND r.expires_at IS NOT NULL
                      AND r.expires_at <= timestamptz 'epoch' + $1::bigint * interval '1 microsecond'
                    ORDER BY r.expires_at LIMIT $2"#,
                ts_to_micros(now),
                limit(max)
            )
            .fetch_all(&self.jobs)
            .await
            .map_err(db)?;
            rows(raw)
        })
    }

    fn pending_delete(
        &self,
        max: u32,
    ) -> BoxFuture<'_, Result<Vec<ResourceRow>, ResourceStoreError>> {
        Box::pin(async move {
            let raw = sqlx::query_as!(
                RawResource,
                r#"SELECT r.id, r.internal_id, r.kind, r.parent_id, r.team_id, t.org_id,
                          r.owner_user_id, r.owner_service_account_id, r.key_id, r.state,
                          r.placement, r.min_bindings, r.min_bindings_any, r.purpose, r.metadata,
                          r.bytes, r.version,
                          (extract(epoch from r.created_at) * 1000000)::bigint AS "created_us!",
                          (extract(epoch from r.expires_at) * 1000000)::bigint AS "expires_us",
                          (extract(epoch from r.deleted_at) * 1000000)::bigint AS "deleted_us"
                     FROM managed_resources r JOIN teams t ON t.id = r.team_id
                    WHERE r.state IN ('deleting', 'orphaned')
                    ORDER BY (SELECT min(b.updated_at) FROM managed_resource_bindings b
                               WHERE b.resource_id = r.id AND b.state = 'deleting') NULLS FIRST,
                             r.id
                    LIMIT $1"#,
                limit(max)
            )
            .fetch_all(&self.jobs)
            .await
            .map_err(db)?;
            rows(raw)
        })
    }

    fn insert_metered(
        &self,
        r: NewResource,
        quota: u64,
    ) -> BoxFuture<'_, Result<bool, ResourceStoreError>> {
        Box::pin(async move {
            let placement: Vec<Uuid> = r.placement.iter().map(|g| ulid_uuid(g.ulid())).collect();
            let required = i32::try_from(r.required).map_err(|_| corrupt("min_bindings"))?;
            let bytes = r
                .bytes
                .map(|b| i64::try_from(b).map_err(|_| corrupt("bytes")))
                .transpose()?;
            let quota = i64::try_from(quota).map_err(|_| corrupt("quota"))?;
            let owner_user = r.owner.user.map(|u| ulid_uuid(u.ulid()));
            let owner_account = r.owner.service_account.map(|u| ulid_uuid(u.ulid()));
            let lock_name = format!(
                "storage:{}:{}:{}",
                r.owner.team.ulid(),
                owner_user.map_or_else(|| "-".to_owned(), |u| u.to_string()),
                owner_account.map_or_else(|| "-".to_owned(), |u| u.to_string()),
            );
            let mut tx = self.pool.begin().await.map_err(db)?;
            sqlx::query!(
                "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
                lock_name
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
            let inserted = sqlx::query!(
                "INSERT INTO managed_resources (id, internal_id, kind, parent_id, team_id,
                        owner_user_id, owner_service_account_id, key_id, state, placement,
                        min_bindings, min_bindings_any, purpose, metadata, bytes, expires_at)
                 SELECT $1::text, $2::uuid, $3::text, $4::text, $5::uuid, $6::uuid, $7::uuid,
                        $8::uuid, 'creating', $9::uuid[], $10::int, $11::boolean, $12::text,
                        $13::jsonb, $14::bigint,
                        CASE WHEN $15::bigint IS NULL THEN NULL
                             ELSE timestamptz 'epoch' + $15::bigint * interval '1 microsecond' END
                  WHERE COALESCE((SELECT SUM(m.bytes) FROM managed_resources m
                                   WHERE m.team_id = $5::uuid
                                     AND m.owner_user_id IS NOT DISTINCT FROM $6::uuid
                                     AND m.owner_service_account_id IS NOT DISTINCT FROM $7::uuid
                                     AND m.kind = $3::text
                                     AND m.state IN ('creating', 'active')), 0)
                        + COALESCE($14::bigint, 0) <= $16::bigint",
                r.id.as_str(),
                ulid_uuid(r.internal_id),
                r.kind,
                r.parent.as_ref().map(ManagedId::as_str),
                ulid_uuid(r.owner.team.ulid()),
                owner_user,
                owner_account,
                ulid_uuid(r.key.ulid()),
                &placement,
                required,
                r.min == MinBindings::Any,
                r.purpose,
                r.metadata,
                bytes,
                r.expires_at.map(ts_to_micros),
                quota,
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?
            .rows_affected();
            tx.commit().await.map_err(db)?;
            Ok(inserted == 1)
        })
    }

    fn transition_finished<'a>(
        &'a self,
        id: &'a ManagedId,
        from: ResourceState,
        to: ResourceState,
        version: u64,
        finish: &'a Finish,
    ) -> BoxFuture<'a, Result<bool, ResourceStoreError>> {
        Box::pin(async move {
            let version = i64::try_from(version).map_err(|_| corrupt("version"))?;
            let bytes = i64::try_from(finish.bytes).map_err(|_| corrupt("bytes"))?;
            let mut tx = self.pool.begin().await.map_err(db)?;
            let moved = sqlx::query!(
                "UPDATE managed_resources
                    SET state = $3, version = version + 1, bytes = $5
                  WHERE id = $1 AND state = $2 AND version = $4",
                id.as_str(),
                from.name(),
                to.name(),
                version,
                bytes
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?
            .rows_affected();
            if moved != 1 {
                tx.rollback().await.map_err(db)?;
                return Ok(false);
            }
            for bound in &finish.bounds {
                sqlx::query!(
                    "INSERT INTO batch_input_bounds (file_id, endpoint, model_group_id, line_count,
                            input_token_bound, output_token_bound, image_units_bound, computed_with)
                     VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
                    id.as_str(),
                    bound.endpoint.url(),
                    ulid_uuid(bound.model_group.ulid()),
                    count(bound.line_count)?,
                    count(bound.input_tokens)?,
                    count(bound.output_tokens)?,
                    count(bound.image_units)?,
                    bound.computed_with
                )
                .execute(&mut *tx)
                .await
                .map_err(db)?;
            }
            tx.commit().await.map_err(db)?;
            Ok(true)
        })
    }

    fn bounds_of<'a>(
        &'a self,
        id: &'a ManagedId,
    ) -> BoxFuture<'a, Result<Vec<GroupBound>, ResourceStoreError>> {
        Box::pin(async move {
            let raw = sqlx::query!(
                "SELECT endpoint, model_group_id, line_count, input_token_bound,
                        output_token_bound, image_units_bound, computed_with
                   FROM batch_input_bounds WHERE file_id = $1
                  ORDER BY endpoint, model_group_id",
                id.as_str()
            )
            .fetch_all(&self.pool)
            .await
            .map_err(db)?;
            raw.into_iter()
                .map(|row| {
                    Ok::<GroupBound, ResourceStoreError>(GroupBound {
                        endpoint: BatchEndpoint::from_url(&row.endpoint)
                            .ok_or_else(|| corrupt("endpoint"))?,
                        model_group: ModelGroupId::new(from_uuid(row.model_group_id)),
                        line_count: unsigned(row.line_count)?,
                        input_tokens: unsigned(row.input_token_bound)?,
                        output_tokens: unsigned(row.output_token_bound)?,
                        image_units: unsigned(row.image_units_bound)?,
                        computed_with: row.computed_with,
                    })
                })
                .collect()
        })
    }

    fn put_batch_input<'a>(
        &'a self,
        id: &'a ManagedId,
        lines: SealedBytes,
    ) -> BoxFuture<'a, Result<(), ResourceStoreError>> {
        Box::pin(async move {
            sqlx::query!(
                "INSERT INTO batch_input_lines (file_id, lines_enc) VALUES ($1, $2)",
                id.as_str(),
                lines.as_slice()
            )
            .execute(&self.pool)
            .await
            .map_err(db)?;
            Ok(())
        })
    }

    fn batch_input_of<'a>(
        &'a self,
        id: &'a ManagedId,
    ) -> BoxFuture<'a, Result<Option<SealedBytes>, ResourceStoreError>> {
        Box::pin(async move {
            let kept = sqlx::query_scalar!(
                "SELECT lines_enc FROM batch_input_lines WHERE file_id = $1",
                id.as_str()
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?;
            Ok(kept.map(SealedBytes::new))
        })
    }

    fn stored_bytes<'a>(
        &'a self,
        owner: &'a Owner,
        kind: &'a str,
    ) -> BoxFuture<'a, Result<u64, ResourceStoreError>> {
        Box::pin(async move {
            let held = sqlx::query_scalar!(
                r#"SELECT COALESCE(SUM(bytes), 0)::bigint AS "held!"
                     FROM managed_resources
                    WHERE team_id = $1 AND owner_user_id IS NOT DISTINCT FROM $2
                      AND owner_service_account_id IS NOT DISTINCT FROM $3
                      AND kind = $4 AND state IN ('creating', 'active')"#,
                ulid_uuid(owner.team.ulid()),
                owner.user.map(|u| ulid_uuid(u.ulid())),
                owner.service_account.map(|u| ulid_uuid(u.ulid())),
                kind
            )
            .fetch_one(&self.pool)
            .await
            .map_err(db)?;
            unsigned(held)
        })
    }

    fn put_lost_copy(&self, copy: NewLostCopy) -> BoxFuture<'_, Result<(), ResourceStoreError>> {
        Box::pin(async move {
            sqlx::query!(
                "INSERT INTO lost_provider_copies
                   (id, resource_id, kind, team_id, owner_org, deployment_id, provider,
                    provider_object_enc, last_error, next_attempt_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9,
                         timestamptz 'epoch' + $10::bigint * interval '1 microsecond')",
                ulid_uuid(copy.id),
                copy.resource.as_str(),
                copy.kind,
                ulid_uuid(copy.team.ulid()),
                copy.credential_owner.map(|org| ulid_uuid(org.ulid())),
                ulid_uuid(copy.deployment.ulid()),
                copy.provider,
                copy.provider_ref.as_slice(),
                copy.last_error,
                ts_to_micros(copy.next_attempt_at)
            )
            .execute(&self.pool)
            .await
            .map(drop)
            .map_err(db)
        })
    }

    fn due_lost_copies(
        &self,
        now: Timestamp,
        max: u32,
    ) -> BoxFuture<'_, Result<Vec<LostCopyRow>, ResourceStoreError>> {
        Box::pin(async move {
            let rows = sqlx::query!(
                r#"SELECT c.id, c.resource_id, c.kind, c.team_id, t.org_id, c.deployment_id,
                          c.provider_object_enc, c.attempts,
                          (extract(epoch from c.created_at) * 1000000)::bigint AS "created_us!"
                     FROM lost_provider_copies c
                     JOIN teams t ON t.id = c.team_id
                    WHERE c.state = 'pending'
                      AND c.next_attempt_at
                          <= timestamptz 'epoch' + $1::bigint * interval '1 microsecond'
                    ORDER BY c.next_attempt_at
                    LIMIT $2"#,
                ts_to_micros(now),
                limit(max)
            )
            .fetch_all(&self.jobs)
            .await
            .map_err(db)?;
            rows.into_iter()
                .map(|r| {
                    Ok(LostCopyRow {
                        id: from_uuid(r.id),
                        resource: ManagedId::parse(&r.resource_id)
                            .map_err(|_| corrupt("resource_id"))?,
                        kind: r.kind,
                        team: TeamId::new(from_uuid(r.team_id)),
                        org: OrgId::new(from_uuid(r.org_id)),
                        deployment: DeploymentId::new(from_uuid(r.deployment_id)),
                        provider_ref: SealedBytes::new(r.provider_object_enc),
                        attempts: u32::try_from(r.attempts).map_err(|_| corrupt("attempts"))?,
                        created_at: ts(r.created_us)?,
                    })
                })
                .collect()
        })
    }

    fn claim_lost_copy(
        &self,
        id: Ulid,
        seen: u32,
    ) -> BoxFuture<'_, Result<Option<u32>, ResourceStoreError>> {
        Box::pin(async move {
            let seen = i32::try_from(seen).map_err(|_| corrupt("attempts"))?;
            sqlx::query_scalar!(
                "UPDATE lost_provider_copies SET attempts = attempts + 1, updated_at = now()
                  WHERE id = $1 AND state = 'pending' AND attempts = $2
              RETURNING attempts",
                ulid_uuid(id),
                seen
            )
            .fetch_optional(&self.jobs)
            .await
            .map_err(db)?
            .map(|n| u32::try_from(n).map_err(|_| corrupt("attempts")))
            .transpose()
        })
    }

    fn finish_lost_copy<'a>(
        &'a self,
        id: Ulid,
        claimed: u32,
        end: &'a LostCopyEnd,
    ) -> BoxFuture<'a, Result<bool, ResourceStoreError>> {
        Box::pin(async move {
            let claimed = i32::try_from(claimed).map_err(|_| corrupt("attempts"))?;
            let (state, next, error) = match end {
                LostCopyEnd::Deleted => ("deleted", None, None),
                LostCopyEnd::Retry {
                    next_attempt_at,
                    error,
                } => (
                    "pending",
                    Some(ts_to_micros(*next_attempt_at)),
                    Some(error.as_str()),
                ),
                LostCopyEnd::Exhausted { error } => ("exhausted", None, Some(error.as_str())),
            };
            let mut tx = self.jobs.begin().await.map_err(db)?;
            let ended = sqlx::query!(
                r#"UPDATE lost_provider_copies c
                      SET state = $3, last_error = $5, updated_at = now(),
                          next_attempt_at = COALESCE(
                              timestamptz 'epoch' + $4::bigint * interval '1 microsecond',
                              c.next_attempt_at)
                     FROM teams t
                    WHERE c.id = $1 AND c.attempts = $2 AND c.state = 'pending'
                      AND t.id = c.team_id
                RETURNING c.resource_id, c.deployment_id, t.org_id"#,
                ulid_uuid(id),
                claimed,
                state,
                next,
                error
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(db)?;
            let Some(ended) = ended else {
                return Ok(false);
            };
            if matches!(end, LostCopyEnd::Deleted) {
                sqlx::query!(
                    "INSERT INTO audit_log
                       (id, actor_kind, actor_id, action, target_kind, target_id, org_id, details)
                     VALUES (gen_random_uuid(), 'system', 'managed_resource_reconcile',
                             'managed_resource.lost_copy_deleted', 'managed_resource', $1, $2,
                             jsonb_build_object('deployment', $3::text))",
                    ended.resource_id,
                    ended.org_id,
                    DeploymentId::new(from_uuid(ended.deployment_id)).to_string()
                )
                .execute(&mut *tx)
                .await
                .map_err(db)?;
            }
            tx.commit().await.map_err(db)?;
            Ok(true)
        })
    }
}

fn count(value: u64) -> Result<i64, ResourceStoreError> {
    i64::try_from(value).map_err(|_| corrupt("bound"))
}

fn unsigned(value: i64) -> Result<u64, ResourceStoreError> {
    u64::try_from(value).map_err(|_| corrupt("bound"))
}
