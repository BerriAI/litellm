//! Sandbox profiles, their grants and the `code_interpreter` tools in PostgreSQL (design §8.23.6).
//! Every write bumps the configuration revision of its scope and records its audit entry with the
//! outbox event in the same transaction. A price change publishes the next price override
//! revision in that transaction, so a profile never shows a price the overrides do not carry.

use std::collections::BTreeSet;

use litellm_domain::ids::{
    GrantId, OrgId, ProjectId, SandboxProfileId, SandboxToolId, TeamId, UserId,
};
use litellm_domain::sandbox::harness::Harness;
use litellm_domain::sandbox::profile::{
    Backend, EgressPolicy, ImageDigest, SandboxPrice, SandboxProfile, check_derived,
    price_entry_name,
};
use litellm_ports::config::{ConfigScope, Grantee};
use litellm_ports::platform::{
    AdmittedSandboxPrice, AgentScope, NewSandboxProfile, NewSandboxTool, SandboxProfileGrant,
    SandboxProfileRepo, SandboxRepoError, StoredSandboxProfile, StoredSandboxTool,
};
use litellm_ports::tenancy::AuditEntry;
use rust_decimal::Decimal;
use serde_json::{Map, Value, json};
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, grantee_columns, lock_live_grantee, write_audit_details};

const PROFILE_NAME_INDEX: &str = "sandbox_profiles_owner_name_live";
const TOOL_NAME_INDEX: &str = "sandbox_tools_owner_name_live";
pub(crate) const OVERRIDES_KEY: &str = "model_price_overrides";
pub(crate) const PRICE_LOCK: &str = "litellm.price_override_versions";

#[derive(Clone)]
pub struct PgSandboxProfileRepo {
    pool: PgPool,
}

impl PgSandboxProfileRepo {
    pub fn new(pools: &PgPools) -> PgSandboxProfileRepo {
        PgSandboxProfileRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> SandboxRepoError {
    SandboxRepoError::Db(error.to_string())
}

fn write_error(error: sqlx::Error) -> SandboxRepoError {
    let classified =
        error
            .as_database_error()
            .and_then(|d| match (d.code().as_deref(), d.constraint()) {
                (Some("23505"), Some(PROFILE_NAME_INDEX | TOOL_NAME_INDEX)) => {
                    Some(SandboxRepoError::DuplicateName)
                }
                (Some("23503"), _) => Some(SandboxRepoError::DanglingReference),
                _ => None,
            });
    classified.unwrap_or_else(|| db(error))
}

fn scope_of(owner: Option<OrgId>) -> ConfigScope {
    owner.map_or(ConfigScope::Global, ConfigScope::Org)
}

fn org_uuid(owner: Option<OrgId>) -> Option<Uuid> {
    owner.map(|org| to_uuid(org.ulid()))
}

async fn bump_scope(conn: &mut PgConnection, owner: Option<OrgId>) -> Result<(), SandboxRepoError> {
    bump(conn, &scope_of(owner)).await.map(|_| ()).map_err(db)
}

async fn audit(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    action: &str,
    target_kind: &str,
    target_id: String,
    owner: Option<OrgId>,
    details: &Value,
) -> Result<(), SandboxRepoError> {
    let what = Audited {
        action,
        target_kind,
        target_id,
        org: owner,
        team: None,
    };
    write_audit_details(conn, entry, what, details)
        .await
        .map_err(db)
}

fn version_i64(version: u64) -> Result<i64, SandboxRepoError> {
    i64::try_from(version).map_err(db)
}

struct ProfileDbRow {
    id: Uuid,
    owner_org: Option<Uuid>,
    parent_profile_id: Option<Uuid>,
    name: String,
    backend: String,
    image: Option<String>,
    cpu: Option<Decimal>,
    memory_mib: Option<i64>,
    disk_mib: Option<i64>,
    pids: Option<i32>,
    max_session_seconds: i32,
    max_turn_seconds: i32,
    egress_policy: Value,
    allowed_harnesses: Vec<String>,
    price_per_second: Option<Decimal>,
    price_per_session: Option<Decimal>,
    created_us: i64,
    updated_us: i64,
    version: i64,
}

impl ProfileDbRow {
    fn into_stored(self) -> Result<StoredSandboxProfile, SandboxRepoError> {
        let harnesses = self
            .allowed_harnesses
            .iter()
            .map(|name| name.parse::<Harness>())
            .collect::<Result<BTreeSet<_>, _>>()
            .map_err(|()| db("unreadable allowed_harnesses value"))?;
        let id = SandboxProfileId::new(from_uuid(self.id));
        // A NULL price was written before prices were required (ruling 94): the profile was
        // published at 0 then, so it bills 0 until an explicit price is set, and says so.
        let price_unstated = self.price_per_second.is_none() || self.price_per_session.is_none();
        if price_unstated {
            tracing::warn!(
                event = "sandbox_profile_price_unstated",
                profile = %id,
                "the sandbox profile was written without a price and bills 0; set an explicit price"
            );
        }
        let profile = SandboxProfile {
            backend: self.backend.parse().map_err(db)?,
            image: self
                .image
                .as_deref()
                .map(ImageDigest::parse)
                .transpose()
                .map_err(db)?,
            cpu: self.cpu,
            memory_mib: self.memory_mib.map(u64::try_from).transpose().map_err(db)?,
            disk_mib: self.disk_mib.map(u64::try_from).transpose().map_err(db)?,
            pids: self.pids.map(u32::try_from).transpose().map_err(db)?,
            max_session_seconds: u32::try_from(self.max_session_seconds).map_err(db)?,
            max_turn_seconds: u32::try_from(self.max_turn_seconds).map_err(db)?,
            egress: EgressPolicy::from_json(&self.egress_policy).map_err(db)?,
            allowed_harnesses: harnesses,
            price: SandboxPrice {
                per_second: self.price_per_second.unwrap_or(Decimal::ZERO),
                per_session: self.price_per_session.unwrap_or(Decimal::ZERO),
            },
        };
        Ok(StoredSandboxProfile {
            id,
            owner_org: self.owner_org.map(|org| OrgId::new(from_uuid(org))),
            parent: self
                .parent_profile_id
                .map(|id| SandboxProfileId::new(from_uuid(id))),
            name: self.name,
            profile,
            created_at: ts_from_micros(self.created_us).map_err(db)?,
            updated_at: ts_from_micros(self.updated_us).map_err(db)?,
            version: u64::try_from(self.version).map_err(db)?,
            price_unstated,
        })
    }
}

async fn fetch_profile(
    conn: &mut PgConnection,
    id: SandboxProfileId,
) -> Result<Option<StoredSandboxProfile>, SandboxRepoError> {
    let row = sqlx::query_as!(
        ProfileDbRow,
        r#"SELECT id, owner_org, parent_profile_id, name, backend, image, cpu, memory_mib, disk_mib,
                  pids, max_session_seconds, max_turn_seconds, egress_policy, allowed_harnesses,
                  price_per_second, price_per_session,
                  (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                  (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                  version
             FROM sandbox_profiles WHERE id = $1 AND deleted_at IS NULL"#,
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    row.map(ProfileDbRow::into_stored).transpose()
}

async fn lock_profile(
    conn: &mut PgConnection,
    id: SandboxProfileId,
    exclusive: bool,
) -> Result<StoredSandboxProfile, SandboxRepoError> {
    let uuid = to_uuid(id.ulid());
    let locked = if exclusive {
        sqlx::query_scalar!(
            "SELECT id FROM sandbox_profiles WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            uuid
        )
        .fetch_optional(&mut *conn)
        .await
    } else {
        sqlx::query_scalar!(
            "SELECT id FROM sandbox_profiles WHERE id = $1 AND deleted_at IS NULL FOR SHARE",
            uuid
        )
        .fetch_optional(&mut *conn)
        .await
    };
    locked.map_err(db)?.ok_or(SandboxRepoError::NotFound)?;
    fetch_profile(conn, id)
        .await?
        .ok_or(SandboxRepoError::NotFound)
}

async fn fetch_children(
    conn: &mut PgConnection,
    id: SandboxProfileId,
) -> Result<Vec<StoredSandboxProfile>, SandboxRepoError> {
    let rows = sqlx::query_as!(
        ProfileDbRow,
        r#"SELECT id, owner_org, parent_profile_id, name, backend, image, cpu, memory_mib, disk_mib,
                  pids, max_session_seconds, max_turn_seconds, egress_policy, allowed_harnesses,
                  price_per_second, price_per_session,
                  (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                  (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                  version
             FROM sandbox_profiles WHERE parent_profile_id = $1 AND deleted_at IS NULL
            ORDER BY id"#,
        to_uuid(id.ulid())
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter().map(ProfileDbRow::into_stored).collect()
}

struct OverrideRevision {
    revision: i64,
    content: Value,
}

async fn newest_overrides(conn: &mut PgConnection) -> Result<OverrideRevision, SandboxRepoError> {
    sqlx::query_as!(
        OverrideRevision,
        "SELECT revision, content FROM price_override_versions ORDER BY revision DESC LIMIT 1"
    )
    .fetch_one(conn)
    .await
    .map_err(db)
}

async fn overrides_at(conn: &mut PgConnection, revision: i64) -> Result<Value, SandboxRepoError> {
    sqlx::query_scalar!(
        "SELECT content FROM price_override_versions WHERE revision = $1",
        revision
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .ok_or(SandboxRepoError::NotFound)
}

fn price_in(content: &Value, profile: SandboxProfileId) -> Result<SandboxPrice, SandboxRepoError> {
    content
        .get(OVERRIDES_KEY)
        .and_then(|models| models.get(price_entry_name(profile)))
        .and_then(Value::as_object)
        .and_then(SandboxPrice::from_override_entry)
        .ok_or(SandboxRepoError::PriceOverride)
}

/// Publishes the next price override revision with the profile's entry set to `price`, or removed
/// when there is none.
async fn publish_price(
    conn: &mut PgConnection,
    profile: SandboxProfileId,
    price: Option<&SandboxPrice>,
) -> Result<(), SandboxRepoError> {
    let entry = price.map(|p| p.override_entry().map_err(db)).transpose()?;
    edit_overrides(conn, |models| match entry {
        Some(entry) => {
            models.insert(price_entry_name(profile), Value::Object(entry));
        }
        None => {
            models.remove(&price_entry_name(profile));
        }
    })
    .await?;
    // The overrides are part of the global price catalog, which an organization-scoped reload does
    // not rebuild (design §8.8: admission and settlement price under the snapshot's revision).
    bump(conn, &ConfigScope::Global)
        .await
        .map(|_| ())
        .map_err(db)
}

/// Retires an organization's sandbox profiles with their tools, grants and price entries. A tool
/// of another owner bound to one of the profiles goes too, so none keeps a deleted profile.
pub(crate) async fn retire_org_sandbox(
    conn: &mut PgConnection,
    org: Uuid,
) -> Result<(), SandboxRepoError> {
    let profiles = sqlx::query_scalar!(
        "SELECT id FROM sandbox_profiles WHERE owner_org = $1 AND deleted_at IS NULL
          ORDER BY id FOR UPDATE",
        org
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(db)?;
    sqlx::query!(
        "UPDATE sandbox_tools SET deleted_at = now(), updated_at = now(), version = version + 1
          WHERE deleted_at IS NULL AND (owner_org = $1 OR profile_id = ANY($2))",
        org,
        &profiles
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    if profiles.is_empty() {
        return Ok(());
    }
    sqlx::query!(
        "DELETE FROM grants WHERE sandbox_profile_id = ANY($1)",
        &profiles
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    sqlx::query!(
        "UPDATE sandbox_profiles SET deleted_at = now(), updated_at = now(), version = version + 1
          WHERE id = ANY($1)",
        &profiles
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    edit_overrides(conn, |models| {
        profiles.iter().for_each(|id| {
            models.remove(&price_entry_name(SandboxProfileId::new(from_uuid(*id))));
        });
    })
    .await
}

async fn edit_overrides(
    conn: &mut PgConnection,
    edit: impl FnOnce(&mut Map<String, Value>),
) -> Result<(), SandboxRepoError> {
    sqlx::query!(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        PRICE_LOCK
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    let newest = newest_overrides(conn).await?;
    let mut content = newest.content;
    let root = content
        .as_object_mut()
        .ok_or(SandboxRepoError::PriceOverride)?;
    let models = root
        .entry(OVERRIDES_KEY.to_owned())
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or(SandboxRepoError::PriceOverride)?;
    edit(models);
    let next = newest
        .revision
        .checked_add(1)
        .ok_or_else(|| db("revision overflow"))?;
    sqlx::query!(
        "INSERT INTO price_override_versions (revision, content) VALUES ($1, $2)",
        next,
        content
    )
    .execute(conn)
    .await
    .map_err(db)?;
    Ok(())
}

struct ProfileColumns {
    image: Option<String>,
    cpu: Option<Decimal>,
    memory_mib: Option<i64>,
    disk_mib: Option<i64>,
    pids: Option<i32>,
    max_session_seconds: i32,
    max_turn_seconds: i32,
    egress: Value,
    harnesses: Vec<String>,
}

fn columns(profile: &SandboxProfile) -> Result<ProfileColumns, SandboxRepoError> {
    Ok(ProfileColumns {
        image: profile
            .image
            .as_ref()
            .map(|image| image.as_str().to_owned()),
        cpu: profile.cpu,
        memory_mib: profile
            .memory_mib
            .map(i64::try_from)
            .transpose()
            .map_err(db)?,
        disk_mib: profile
            .disk_mib
            .map(i64::try_from)
            .transpose()
            .map_err(db)?,
        pids: profile.pids.map(i32::try_from).transpose().map_err(db)?,
        max_session_seconds: i32::try_from(profile.max_session_seconds).map_err(db)?,
        max_turn_seconds: i32::try_from(profile.max_turn_seconds).map_err(db)?,
        egress: profile.egress.to_json(),
        harnesses: profile
            .allowed_harnesses
            .iter()
            .map(|harness| harness.as_str().to_owned())
            .collect(),
    })
}

impl SandboxProfileRepo for PgSandboxProfileRepo {
    async fn create(
        &self,
        entry: &AuditEntry,
        new: &NewSandboxProfile,
    ) -> Result<StoredSandboxProfile, SandboxRepoError> {
        let cols = columns(&new.profile)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        if let Some(parent) = new.parent {
            let locked = lock_profile(&mut tx, parent, false).await?;
            check_derived(&locked.profile, &new.profile)
                .map_err(SandboxRepoError::NotTightening)?;
        }
        sqlx::query!(
            r#"INSERT INTO sandbox_profiles
                 (id, owner_org, parent_profile_id, name, backend, image, cpu, memory_mib, disk_mib,
                  pids, max_session_seconds, max_turn_seconds, egress_policy, allowed_harnesses,
                  price_per_second, price_per_session)
               VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)"#,
            to_uuid(new.id.ulid()),
            org_uuid(new.owner_org),
            new.parent.map(|parent| to_uuid(parent.ulid())),
            new.name,
            new.profile.backend.as_str(),
            cols.image,
            cols.cpu,
            cols.memory_mib,
            cols.disk_mib,
            cols.pids,
            cols.max_session_seconds,
            cols.max_turn_seconds,
            cols.egress,
            &cols.harnesses,
            new.profile.price.per_second,
            new.profile.price.per_session
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        publish_price(&mut tx, new.id, Some(&new.profile.price)).await?;
        bump_scope(&mut tx, new.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "sandbox_profile.create",
            "sandbox_profile",
            new.id.to_string(),
            new.owner_org,
            &json!({"name": new.name, "parent": new.parent.map(|id| id.to_string())}),
        )
        .await?;
        let stored = fetch_profile(&mut tx, new.id)
            .await?
            .ok_or(SandboxRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(stored)
    }

    async fn get(
        &self,
        id: SandboxProfileId,
    ) -> Result<Option<StoredSandboxProfile>, SandboxRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_profile(&mut conn, id).await
    }

    async fn list_all(&self) -> Result<Vec<StoredSandboxProfile>, SandboxRepoError> {
        let rows = sqlx::query_as!(
            ProfileDbRow,
            r#"SELECT id, owner_org, parent_profile_id, name, backend, image, cpu, memory_mib,
                      disk_mib, pids, max_session_seconds, max_turn_seconds, egress_policy,
                      allowed_harnesses, price_per_second, price_per_session,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM sandbox_profiles WHERE deleted_at IS NULL ORDER BY id"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(ProfileDbRow::into_stored).collect()
    }

    async fn list_visible(
        &self,
        scope: AgentScope,
    ) -> Result<Vec<StoredSandboxProfile>, SandboxRepoError> {
        let rows = sqlx::query_as!(
            ProfileDbRow,
            r#"SELECT p.id, p.owner_org, p.parent_profile_id, p.name, p.backend, p.image, p.cpu,
                      p.memory_mib, p.disk_mib, p.pids, p.max_session_seconds,
                      p.max_turn_seconds, p.egress_policy, p.allowed_harnesses,
                      p.price_per_second, p.price_per_session,
                      (extract(epoch from p.created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from p.updated_at) * 1000000)::bigint AS "updated_us!",
                      p.version
                 FROM sandbox_profiles p
                WHERE p.deleted_at IS NULL
                  AND (p.owner_org = $1
                       OR (p.owner_org IS NULL
                           AND EXISTS (SELECT 1 FROM grants g
                                        WHERE g.sandbox_profile_id = p.id
                                          AND (g.org_id = $1 OR g.team_id = $2
                                               OR g.project_id = $3))))
                ORDER BY p.id"#,
            to_uuid(scope.org.ulid()),
            scope.team.map(|t| to_uuid(t.ulid())),
            scope.project.map(|p| to_uuid(p.ulid()))
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(ProfileDbRow::into_stored).collect()
    }

    async fn update(
        &self,
        entry: &AuditEntry,
        id: SandboxProfileId,
        expected_version: u64,
        profile: &SandboxProfile,
    ) -> Result<u64, SandboxRepoError> {
        let cols = columns(profile)?;
        let cols_image = cols.image.clone();
        let mut tx = self.pool.begin().await.map_err(db)?;
        let current = lock_profile(&mut tx, id, true).await?;
        if current.version != expected_version {
            return Err(SandboxRepoError::VersionConflict);
        }
        if let Some(parent) = current.parent {
            let locked = lock_profile(&mut tx, parent, false).await?;
            check_derived(&locked.profile, profile).map_err(SandboxRepoError::NotTightening)?;
        }
        for child in fetch_children(&mut tx, id).await? {
            let followed = SandboxProfile {
                image: profile.image.clone(),
                ..child.profile
            };
            check_derived(profile, &followed).map_err(SandboxRepoError::NotTightening)?;
        }
        if current.profile.backend != profile.backend && tools_use(&mut tx, id).await? {
            return Err(SandboxRepoError::InUse);
        }
        let version = sqlx::query_scalar!(
            r#"UPDATE sandbox_profiles
                  SET backend = $2, image = $3, cpu = $4, memory_mib = $5, disk_mib = $6, pids = $7,
                      max_session_seconds = $8, max_turn_seconds = $9, egress_policy = $10,
                      allowed_harnesses = $11, price_per_second = $12, price_per_session = $13,
                      version = version + 1, updated_at = now()
                WHERE id = $1
            RETURNING version"#,
            to_uuid(id.ulid()),
            profile.backend.as_str(),
            cols.image,
            cols.cpu,
            cols.memory_mib,
            cols.disk_mib,
            cols.pids,
            cols.max_session_seconds,
            cols.max_turn_seconds,
            cols.egress,
            &cols.harnesses,
            profile.price.per_second,
            profile.price.per_session
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        if profile.price != current.profile.price {
            publish_price(&mut tx, id, Some(&profile.price)).await?;
        }
        if profile.image != current.profile.image {
            for owner in propagate_image(&mut tx, id, cols_image.as_deref()).await? {
                bump_scope(&mut tx, owner).await?;
            }
        }
        bump_scope(&mut tx, current.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "sandbox_profile.update",
            "sandbox_profile",
            id.to_string(),
            current.owner_org,
            &json!({}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        u64::try_from(version).map_err(db)
    }

    async fn delete(
        &self,
        entry: &AuditEntry,
        id: SandboxProfileId,
    ) -> Result<(), SandboxRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let current = lock_profile(&mut tx, id, true).await?;
        let uuid = to_uuid(id.ulid());
        let in_use = !fetch_children(&mut tx, id).await?.is_empty()
            || tools_use(&mut tx, id).await?
            || sessions_use(&mut tx, id).await?;
        if in_use {
            return Err(SandboxRepoError::InUse);
        }
        sqlx::query!("DELETE FROM grants WHERE sandbox_profile_id = $1", uuid)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        sqlx::query!(
            "UPDATE sandbox_profiles SET deleted_at = now(), updated_at = now(),
                    version = version + 1
              WHERE id = $1",
            uuid
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        publish_price(&mut tx, id, None).await?;
        bump_scope(&mut tx, current.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "sandbox_profile.delete",
            "sandbox_profile",
            id.to_string(),
            current.owner_org,
            &json!({}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn grant(
        &self,
        entry: &AuditEntry,
        id: GrantId,
        profile: SandboxProfileId,
        grantee: Grantee,
        created_by: UserId,
    ) -> Result<(), SandboxRepoError> {
        let (org, team, project) = grantee_columns(grantee);
        let mut tx = self.pool.begin().await.map_err(db)?;
        let live = lock_live_grantee(&mut tx, grantee).await.map_err(db)?;
        let current = lock_profile(&mut tx, profile, false).await?;
        if !live {
            return Err(SandboxRepoError::NotFound);
        }
        let grantee_org = sqlx::query_scalar!(
            r#"INSERT INTO grants (id, sandbox_profile_id, org_id, team_id, project_id,
                                   created_by_user_id)
               VALUES ($1, $2, $3, $4, $5, $6)
               RETURNING COALESCE(org_id, (SELECT t.org_id FROM teams t WHERE t.id = team_id),
                                  (SELECT p.org_id FROM projects p WHERE p.id = project_id))
                         AS "org!""#,
            to_uuid(id.ulid()),
            to_uuid(profile.ulid()),
            org,
            team,
            project,
            to_uuid(created_by.ulid())
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_error)?;
        let grantee_org = OrgId::new(from_uuid(grantee_org));
        if current.owner_org.is_some_and(|owner| owner != grantee_org) {
            return Err(SandboxRepoError::NotFound);
        }
        bump_scope(&mut tx, Some(grantee_org)).await?;
        audit(
            &mut tx,
            entry,
            "sandbox_profile.grant",
            "sandbox_profile",
            profile.to_string(),
            current.owner_org,
            &json!({"grant": id.to_string()}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn revoke_grant(
        &self,
        entry: &AuditEntry,
        profile: SandboxProfileId,
        id: GrantId,
    ) -> Result<(), SandboxRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let current = lock_profile(&mut tx, profile, false).await?;
        let grantee_org = sqlx::query_scalar!(
            r#"DELETE FROM grants WHERE id = $1 AND sandbox_profile_id = $2
               RETURNING COALESCE(org_id, (SELECT t.org_id FROM teams t WHERE t.id = team_id),
                                  (SELECT p.org_id FROM projects p WHERE p.id = project_id))
                         AS "org!""#,
            to_uuid(id.ulid()),
            to_uuid(profile.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(SandboxRepoError::NotFound)?;
        bump_scope(&mut tx, Some(OrgId::new(from_uuid(grantee_org)))).await?;
        audit(
            &mut tx,
            entry,
            "sandbox_profile.grant_revoke",
            "sandbox_profile",
            profile.to_string(),
            current.owner_org,
            &json!({"grant": id.to_string()}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn grants(
        &self,
        profile: SandboxProfileId,
    ) -> Result<Vec<SandboxProfileGrant>, SandboxRepoError> {
        let rows = sqlx::query!(
            r#"SELECT g.id, g.org_id, g.team_id, g.project_id,
                      COALESCE(g.org_id, t.org_id, p.org_id) AS "grantee_org!"
                 FROM grants g
                 LEFT JOIN teams t ON t.id = g.team_id
                 LEFT JOIN projects p ON p.id = g.project_id
                WHERE g.sandbox_profile_id = $1 ORDER BY g.id"#,
            to_uuid(profile.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|row| {
                let grantee = match (row.org_id, row.team_id, row.project_id) {
                    (Some(org), _, _) => Grantee::Org(OrgId::new(from_uuid(org))),
                    (None, Some(team), _) => Grantee::Team(TeamId::new(from_uuid(team))),
                    (None, None, Some(project)) => {
                        Grantee::Project(ProjectId::new(from_uuid(project)))
                    }
                    (None, None, None) => return Err(db("a grant has no grantee")),
                };
                Ok(SandboxProfileGrant {
                    id: GrantId::new(from_uuid(row.id)),
                    grantee,
                    org: OrgId::new(from_uuid(row.grantee_org)),
                })
            })
            .collect()
    }

    async fn admitted_price(
        &self,
        profile: SandboxProfileId,
    ) -> Result<AdmittedSandboxPrice, SandboxRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let newest = newest_overrides(&mut conn).await?;
        Ok(AdmittedSandboxPrice {
            revision: u64::try_from(newest.revision).map_err(db)?,
            price: price_in(&newest.content, profile)?,
        })
    }

    async fn price_at(
        &self,
        revision: u64,
        profile: SandboxProfileId,
    ) -> Result<AdmittedSandboxPrice, SandboxRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let content = overrides_at(&mut conn, version_i64(revision)?).await?;
        Ok(AdmittedSandboxPrice {
            revision,
            price: price_in(&content, profile)?,
        })
    }

    async fn create_tool(
        &self,
        entry: &AuditEntry,
        new: &NewSandboxTool,
    ) -> Result<StoredSandboxTool, SandboxRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let profile = lock_profile(&mut tx, new.profile, false).await?;
        if profile.profile.backend != new.backend {
            return Err(SandboxRepoError::BackendMismatch);
        }
        sqlx::query!(
            "INSERT INTO sandbox_tools (id, owner_org, name, backend, profile_id, config, enabled)
             VALUES ($1, $2, $3, $4, $5, $6, $7)",
            to_uuid(new.id.ulid()),
            org_uuid(new.owner_org),
            new.name,
            new.backend.as_str(),
            to_uuid(new.profile.ulid()),
            Value::Object(new.config.clone()),
            new.enabled
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        bump_scope(&mut tx, new.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "sandbox_tool.create",
            "sandbox_tool",
            new.id.to_string(),
            new.owner_org,
            &json!({"name": new.name, "profile": new.profile.to_string()}),
        )
        .await?;
        let stored = fetch_tool(&mut tx, new.id)
            .await?
            .ok_or(SandboxRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(stored)
    }

    async fn get_tool(
        &self,
        id: SandboxToolId,
    ) -> Result<Option<StoredSandboxTool>, SandboxRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_tool(&mut conn, id).await
    }

    async fn list_tools_all(&self) -> Result<Vec<StoredSandboxTool>, SandboxRepoError> {
        let rows = sqlx::query_as!(
            ToolDbRow,
            r#"SELECT id, owner_org, name, backend, profile_id, config, enabled,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM sandbox_tools WHERE deleted_at IS NULL ORDER BY id"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(ToolDbRow::into_stored).collect()
    }

    async fn list_tools_visible(
        &self,
        scope: AgentScope,
    ) -> Result<Vec<StoredSandboxTool>, SandboxRepoError> {
        let rows = sqlx::query_as!(
            ToolDbRow,
            r#"SELECT t.id, t.owner_org, t.name, t.backend, t.profile_id, t.config, t.enabled,
                      (extract(epoch from t.created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from t.updated_at) * 1000000)::bigint AS "updated_us!",
                      t.version
                 FROM sandbox_tools t
                WHERE t.deleted_at IS NULL
                  AND (t.owner_org = $1
                       OR (t.owner_org IS NULL
                           AND EXISTS (SELECT 1 FROM grants g
                                        WHERE g.sandbox_profile_id = t.profile_id
                                          AND (g.org_id = $1 OR g.team_id = $2
                                               OR g.project_id = $3))))
                ORDER BY t.id"#,
            to_uuid(scope.org.ulid()),
            scope.team.map(|t| to_uuid(t.ulid())),
            scope.project.map(|p| to_uuid(p.ulid()))
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(ToolDbRow::into_stored).collect()
    }

    async fn update_tool(
        &self,
        entry: &AuditEntry,
        id: SandboxToolId,
        expected_version: u64,
        config: &Map<String, Value>,
        enabled: bool,
    ) -> Result<u64, SandboxRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let updated = sqlx::query!(
            "UPDATE sandbox_tools SET config = $3, enabled = $4, version = version + 1,
                    updated_at = now()
              WHERE id = $1 AND version = $2 AND deleted_at IS NULL
          RETURNING version, owner_org",
            to_uuid(id.ulid()),
            version_i64(expected_version)?,
            Value::Object(config.clone()),
            enabled
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let Some(updated) = updated else {
            return Err(tool_conflict_or_missing(&mut tx, id).await?);
        };
        let owner = updated.owner_org.map(|org| OrgId::new(from_uuid(org)));
        bump_scope(&mut tx, owner).await?;
        audit(
            &mut tx,
            entry,
            "sandbox_tool.update",
            "sandbox_tool",
            id.to_string(),
            owner,
            &json!({"enabled": enabled}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        u64::try_from(updated.version).map_err(db)
    }

    async fn delete_tool(
        &self,
        entry: &AuditEntry,
        id: SandboxToolId,
    ) -> Result<(), SandboxRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let deleted = sqlx::query_scalar!(
            r#"UPDATE sandbox_tools SET deleted_at = now(), updated_at = now(),
                      version = version + 1
                WHERE id = $1 AND deleted_at IS NULL
            RETURNING owner_org AS "owner_org?""#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(SandboxRepoError::NotFound)?;
        let owner = deleted.map(|org| OrgId::new(from_uuid(org)));
        bump_scope(&mut tx, owner).await?;
        audit(
            &mut tx,
            entry,
            "sandbox_tool.delete",
            "sandbox_tool",
            id.to_string(),
            owner,
            &json!({}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }
}

async fn tools_use(
    conn: &mut PgConnection,
    profile: SandboxProfileId,
) -> Result<bool, SandboxRepoError> {
    sqlx::query_scalar!(
        r#"SELECT EXISTS (SELECT 1 FROM sandbox_tools
                           WHERE profile_id = $1 AND deleted_at IS NULL) AS "used!""#,
        to_uuid(profile.ulid())
    )
    .fetch_one(conn)
    .await
    .map_err(db)
}

async fn sessions_use(
    conn: &mut PgConnection,
    profile: SandboxProfileId,
) -> Result<bool, SandboxRepoError> {
    sqlx::query_scalar!(
        r#"SELECT EXISTS (SELECT 1 FROM harness_sessions
                           WHERE profile_id = $1
                             AND status IN ('creating', 'ready', 'running', 'idle')) AS "used!""#,
        to_uuid(profile.ulid())
    )
    .fetch_one(conn)
    .await
    .map_err(db)
}

struct ToolDbRow {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    backend: String,
    profile_id: Uuid,
    config: Value,
    enabled: bool,
    created_us: i64,
    updated_us: i64,
    version: i64,
}

impl ToolDbRow {
    fn into_stored(self) -> Result<StoredSandboxTool, SandboxRepoError> {
        let Value::Object(config) = self.config else {
            return Err(db("unreadable tool config"));
        };
        Ok(StoredSandboxTool {
            id: SandboxToolId::new(from_uuid(self.id)),
            owner_org: self.owner_org.map(|org| OrgId::new(from_uuid(org))),
            name: self.name,
            backend: self.backend.parse::<Backend>().map_err(db)?,
            profile: SandboxProfileId::new(from_uuid(self.profile_id)),
            config,
            enabled: self.enabled,
            created_at: ts_from_micros(self.created_us).map_err(db)?,
            updated_at: ts_from_micros(self.updated_us).map_err(db)?,
            version: u64::try_from(self.version).map_err(db)?,
        })
    }
}

async fn fetch_tool(
    conn: &mut PgConnection,
    id: SandboxToolId,
) -> Result<Option<StoredSandboxTool>, SandboxRepoError> {
    let row = sqlx::query_as!(
        ToolDbRow,
        r#"SELECT id, owner_org, name, backend, profile_id, config, enabled,
                  (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                  (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                  version
             FROM sandbox_tools WHERE id = $1 AND deleted_at IS NULL"#,
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    row.map(ToolDbRow::into_stored).transpose()
}

async fn tool_conflict_or_missing(
    conn: &mut PgConnection,
    id: SandboxToolId,
) -> Result<SandboxRepoError, SandboxRepoError> {
    let exists = sqlx::query_scalar!(
        "SELECT id FROM sandbox_tools WHERE id = $1 AND deleted_at IS NULL",
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    Ok(if exists.is_some() {
        SandboxRepoError::VersionConflict
    } else {
        SandboxRepoError::NotFound
    })
}

/// A new image of a profile reaches every profile derived from it, directly or not, so a derived
/// profile never runs an image its parent has left. Returns the owners whose configuration
/// changed.
async fn propagate_image(
    conn: &mut PgConnection,
    parent: SandboxProfileId,
    image: Option<&str>,
) -> Result<Vec<Option<OrgId>>, SandboxRepoError> {
    let rows = sqlx::query_scalar!(
        r#"WITH RECURSIVE descendants AS (
               SELECT id FROM sandbox_profiles
                WHERE parent_profile_id = $1 AND deleted_at IS NULL
               UNION
               SELECT p.id FROM sandbox_profiles p JOIN descendants d ON p.parent_profile_id = d.id
                WHERE p.deleted_at IS NULL)
           UPDATE sandbox_profiles SET image = $2, version = version + 1, updated_at = now()
            WHERE id IN (SELECT id FROM descendants)
        RETURNING owner_org AS "owner_org?""#,
        to_uuid(parent.ulid()),
        image
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    let mut owners: Vec<Option<OrgId>> = rows
        .into_iter()
        .map(|org| org.map(|org| OrgId::new(from_uuid(org))))
        .collect();
    owners.sort_by_key(|owner| owner.map(|org| org.to_string()));
    owners.dedup();
    Ok(owners)
}
