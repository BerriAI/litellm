//! Management reads and writes of the router profiles (design §8.24.1, §8.11.4): every write
//! records its audit row and bumps the owner scope's configuration revision in the transaction
//! that changes the profile.

use std::collections::BTreeMap;

use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::{OrgId, RouterProfileId};
use litellm_domain::smart_routing::profile::{RouterKind, RouterProfileConfig};
use litellm_ports::config::ConfigScope;
use litellm_ports::router_profiles::{
    ProfileDraft, ProfileRow, ProfileVisibility, RouterProfileAdminRepo, RouterProfileStoreError,
};
use litellm_ports::tenancy::AuditEntry;
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, write_audit_details};

const NAME_INDEX: &str = "router_profiles_owner_name_live";

/// The profiles through the admin pool.
#[derive(Debug, Clone)]
pub struct PgRouterProfileAdminRepo {
    pool: PgPool,
}

impl PgRouterProfileAdminRepo {
    pub fn new(pools: &PgPools) -> PgRouterProfileAdminRepo {
        PgRouterProfileAdminRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> RouterProfileStoreError {
    RouterProfileStoreError::Db(error.to_string())
}

fn corrupt(column: &'static str) -> RouterProfileStoreError {
    RouterProfileStoreError::Corrupt(format!("column {column}"))
}

fn write_error(error: sqlx::Error) -> RouterProfileStoreError {
    match &error {
        sqlx::Error::Database(d) if d.constraint() == Some(NAME_INDEX) => {
            RouterProfileStoreError::Duplicate
        }
        _ => db(error),
    }
}

/// The columns of one stored profile.
struct Raw {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    kind: String,
    config: serde_json::Value,
    default_target: Option<String>,
    tags: Vec<String>,
    version: i64,
}

impl Raw {
    fn into_row(self) -> Result<ProfileRow, RouterProfileStoreError> {
        let kind: RouterKind = self.kind.parse().map_err(|_| corrupt("kind"))?;
        let config =
            RouterProfileConfig::from_stored(kind, self.config).map_err(|_| corrupt("config"))?;
        Ok(ProfileRow {
            id: RouterProfileId::new(from_uuid(self.id)),
            version: u64::try_from(self.version).map_err(|_| corrupt("version"))?,
            draft: ProfileDraft {
                org: self.owner_org.map(|o| OrgId::new(from_uuid(o))),
                name: self.name,
                config,
                default_target: self.default_target,
                tags: self.tags,
            },
        })
    }
}

fn scope_of(org: Option<OrgId>) -> ConfigScope {
    org.map_or(ConfigScope::Global, ConfigScope::Org)
}

fn stored(draft: &ProfileDraft) -> Result<serde_json::Value, RouterProfileStoreError> {
    draft.config.to_stored().map_err(db)
}

async fn audit_and_bump(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    action: &'static str,
    id: RouterProfileId,
    org: Option<OrgId>,
    name: &str,
) -> Result<(), RouterProfileStoreError> {
    write_audit_details(
        conn,
        audit,
        Audited {
            action,
            target_kind: "router_profile",
            target_id: id.to_string(),
            org,
            team: None,
        },
        &serde_json::json!({ "name": name }),
    )
    .await
    .map_err(db)?;
    bump(conn, &scope_of(org)).await.map_err(db)?;
    Ok(())
}

impl PgRouterProfileAdminRepo {
    /// Why a write of `id` in owner scope `scope` changed nothing: `Conflict` when the profile is
    /// there at another version, `NotFound` otherwise.
    async fn miss(
        &self,
        conn: &mut PgConnection,
        id: RouterProfileId,
        scope: Option<OrgId>,
    ) -> RouterProfileStoreError {
        let found = sqlx::query_scalar!(
            "SELECT version FROM router_profiles
             WHERE id = $1 AND owner_org IS NOT DISTINCT FROM $2 AND deleted_at IS NULL",
            to_uuid(id.ulid()),
            scope.map(|o| to_uuid(o.ulid())),
        )
        .fetch_optional(conn)
        .await;
        match found {
            Ok(Some(_)) => RouterProfileStoreError::Conflict,
            Ok(None) => RouterProfileStoreError::NotFound,
            Err(error) => db(error),
        }
    }
}

impl RouterProfileAdminRepo for PgRouterProfileAdminRepo {
    async fn get(&self, id: RouterProfileId) -> Result<ProfileRow, RouterProfileStoreError> {
        sqlx::query_as!(
            Raw,
            r#"SELECT id, owner_org, name, kind, config, default_target,
                      tags AS "tags!", version
               FROM router_profiles
               WHERE id = $1 AND deleted_at IS NULL"#,
            to_uuid(id.ulid()),
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .ok_or(RouterProfileStoreError::NotFound)?
        .into_row()
    }

    async fn list(
        &self,
        visible: &ProfileVisibility,
        after: Option<RouterProfileId>,
        limit: u32,
    ) -> Result<Vec<ProfileRow>, RouterProfileStoreError> {
        let (all, orgs): (bool, Vec<Uuid>) = match visible {
            ProfileVisibility::All => (true, Vec::new()),
            ProfileVisibility::Orgs(orgs) => {
                (false, orgs.iter().map(|o| to_uuid(o.ulid())).collect())
            }
        };
        sqlx::query_as!(
            Raw,
            r#"SELECT id, owner_org, name, kind, config, default_target,
                      tags AS "tags!", version
               FROM router_profiles
               WHERE deleted_at IS NULL
                 AND ($1::boolean OR owner_org = ANY($2::uuid[]))
                 AND ($3::uuid IS NULL OR id > $3)
               ORDER BY id
               LIMIT $4"#,
            all,
            &orgs,
            after.map(|a| to_uuid(a.ulid())),
            i64::from(limit),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(Raw::into_row)
        .collect()
    }

    async fn usable_groups(
        &self,
        owner: Option<OrgId>,
    ) -> Result<Vec<(String, ModelGroupKind)>, RouterProfileStoreError> {
        let rows = sqlx::query!(
            r#"SELECT mg.name, mg.kind
               FROM model_groups mg
               WHERE mg.deleted_at IS NULL
                 AND (mg.owner_org IS NOT DISTINCT FROM $1
                      OR ($1::uuid IS NOT NULL AND mg.owner_org IS NULL
                          AND EXISTS (SELECT 1 FROM grants g
                                      WHERE g.model_group_id = mg.id AND g.org_id = $1)))
               ORDER BY (mg.owner_org IS NULL), mg.name"#,
            owner.map(|o| to_uuid(o.ulid())),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let mut by_name = BTreeMap::new();
        for row in rows {
            let kind: ModelGroupKind = row.kind.parse().map_err(|_| corrupt("kind"))?;
            by_name.entry(row.name).or_insert(kind);
        }
        Ok(by_name.into_iter().collect())
    }

    async fn create(
        &self,
        audit: &AuditEntry,
        id: RouterProfileId,
        draft: &ProfileDraft,
    ) -> Result<ProfileRow, RouterProfileStoreError> {
        let config = stored(draft)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let version = sqlx::query_scalar!(
            r#"INSERT INTO router_profiles (id, owner_org, name, kind, config, default_target, tags)
               VALUES ($1, $2, $3, $4, $5, $6, $7)
               RETURNING version AS "version!""#,
            to_uuid(id.ulid()),
            draft.org.map(|o| to_uuid(o.ulid())),
            draft.name,
            draft.kind().name(),
            config,
            draft.default_target,
            &draft.tags,
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_error)?;
        audit_and_bump(
            &mut tx,
            audit,
            "router_profile.create",
            id,
            draft.org,
            &draft.name,
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(ProfileRow {
            id,
            version: u64::try_from(version).map_err(|_| corrupt("version"))?,
            draft: draft.clone(),
        })
    }

    async fn update(
        &self,
        audit: &AuditEntry,
        id: RouterProfileId,
        expected_version: u64,
        draft: &ProfileDraft,
    ) -> Result<ProfileRow, RouterProfileStoreError> {
        let config = stored(draft)?;
        let expected = i64::try_from(expected_version).map_err(|_| corrupt("version"))?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let updated = sqlx::query_scalar!(
            r#"UPDATE router_profiles
               SET name = $3, config = $4, default_target = $5, tags = $6,
                   version = version + 1, updated_at = now()
               WHERE id = $1 AND version = $2 AND deleted_at IS NULL
                 AND owner_org IS NOT DISTINCT FROM $7 AND kind = $8
               RETURNING version AS "version!""#,
            to_uuid(id.ulid()),
            expected,
            draft.name,
            config,
            draft.default_target,
            &draft.tags,
            draft.org.map(|o| to_uuid(o.ulid())),
            draft.kind().name(),
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?;
        let Some(version) = updated else {
            return Err(self.miss(&mut tx, id, draft.org).await);
        };
        audit_and_bump(
            &mut tx,
            audit,
            "router_profile.update",
            id,
            draft.org,
            &draft.name,
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(ProfileRow {
            id,
            version: u64::try_from(version).map_err(|_| corrupt("version"))?,
            draft: draft.clone(),
        })
    }

    async fn delete(
        &self,
        audit: &AuditEntry,
        id: RouterProfileId,
        scope: Option<OrgId>,
        expected_version: u64,
    ) -> Result<(), RouterProfileStoreError> {
        let expected = i64::try_from(expected_version).map_err(|_| corrupt("version"))?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let used = sqlx::query_scalar!(
            r#"SELECT count(*) AS "count!" FROM model_groups
               WHERE router_profile_id = $1 AND deleted_at IS NULL"#,
            to_uuid(id.ulid()),
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        if used > 0 {
            return Err(RouterProfileStoreError::InUse(
                u64::try_from(used).map_err(|_| corrupt("count"))?,
            ));
        }
        let name = sqlx::query_scalar!(
            "UPDATE router_profiles
             SET deleted_at = now(), version = version + 1, updated_at = now()
             WHERE id = $1 AND version = $2 AND deleted_at IS NULL
               AND owner_org IS NOT DISTINCT FROM $3
             RETURNING name",
            to_uuid(id.ulid()),
            expected,
            scope.map(|o| to_uuid(o.ulid())),
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let Some(name) = name else {
            return Err(self.miss(&mut tx, id, scope).await);
        };
        audit_and_bump(&mut tx, audit, "router_profile.delete", id, scope, &name).await?;
        tx.commit().await.map_err(db)
    }
}
