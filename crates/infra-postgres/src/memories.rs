//! Memories in PostgreSQL (design §8.23.5): rows whose value is ciphertext, unique per
//! organization and key, read through the reach of the caller.

use litellm_domain::ids::{MemoryId, OrgId, TeamId, UserId};
use litellm_ports::platform::{
    AdminReach, MemoryAdminFilter, MemoryAdminRepo, MemoryChange, MemoryKeyFilter, MemoryPage,
    MemoryQuery, MemoryReach, MemoryRepo, MemoryRepoError, NewMemory, StoredMemory,
};
use litellm_ports::tenancy::AuditEntry;
use serde_json::json;
use sqlx::PgPool;
use sqlx::error::ErrorKind;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

#[derive(Debug, Clone)]
pub struct PgMemoryRepo {
    pool: PgPool,
}

impl PgMemoryRepo {
    pub fn new(pools: &PgPools) -> PgMemoryRepo {
        PgMemoryRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> MemoryRepoError {
    MemoryRepoError::Db(error.to_string())
}

struct MemoryDbRow {
    id: Uuid,
    org_id: Uuid,
    team_id: Option<Uuid>,
    user_id: Option<Uuid>,
    key: String,
    value_ciphertext: Vec<u8>,
    dek_team_id: Uuid,
    metadata: serde_json::Value,
    created_by_user_id: Option<Uuid>,
    created_us: i64,
    updated_us: i64,
    version: i64,
}

impl MemoryDbRow {
    fn into_memory(self) -> Result<StoredMemory, MemoryRepoError> {
        Ok(StoredMemory {
            id: MemoryId::new(from_uuid(self.id)),
            org: OrgId::new(from_uuid(self.org_id)),
            team: self.team_id.map(|team| TeamId::new(from_uuid(team))),
            user: self.user_id.map(|user| UserId::new(from_uuid(user))),
            key: self.key,
            value_ciphertext: self.value_ciphertext,
            dek_team: TeamId::new(from_uuid(self.dek_team_id)),
            metadata: self.metadata,
            created_by: self
                .created_by_user_id
                .map(|user| UserId::new(from_uuid(user))),
            created_at: ts_from_micros(self.created_us).map_err(db)?,
            updated_at: ts_from_micros(self.updated_us).map_err(db)?,
            version: u64::try_from(self.version).map_err(db)?,
        })
    }
}

struct Reach {
    all: bool,
    user: Option<Uuid>,
    teams: Vec<Uuid>,
}

impl Reach {
    fn of(reach: &MemoryReach) -> Reach {
        match reach {
            MemoryReach::Org => Reach {
                all: true,
                user: None,
                teams: Vec::new(),
            },
            MemoryReach::Own { user, teams } => Reach {
                all: false,
                user: user.map(|user| to_uuid(user.ulid())),
                teams: teams.iter().map(|team| to_uuid(team.ulid())).collect(),
            },
        }
    }
}

struct KeyMatch {
    exact: Option<String>,
    prefix: Option<String>,
    id: Option<Uuid>,
}

fn like_prefix(text: &str) -> String {
    let mut pattern = String::with_capacity(text.len() + 1);
    for ch in text.chars() {
        if matches!(ch, '\\' | '%' | '_') {
            pattern.push('\\');
        }
        pattern.push(ch);
    }
    pattern.push('%');
    pattern
}

impl KeyMatch {
    fn of(filter: Option<&MemoryKeyFilter>) -> KeyMatch {
        match filter {
            None => KeyMatch {
                exact: None,
                prefix: None,
                id: None,
            },
            Some(MemoryKeyFilter::Exact(key)) => KeyMatch {
                exact: Some(key.clone()),
                prefix: None,
                id: None,
            },
            Some(MemoryKeyFilter::Prefix(prefix)) => KeyMatch {
                exact: None,
                prefix: Some(like_prefix(prefix)),
                id: None,
            },
            Some(MemoryKeyFilter::Search(text)) => KeyMatch {
                exact: None,
                prefix: Some(like_prefix(text)),
                id: text.parse::<MemoryId>().ok().map(|id| to_uuid(id.ulid())),
            },
        }
    }
}

fn write_failure(error: sqlx::Error) -> MemoryRepoError {
    match error
        .as_database_error()
        .map(sqlx::error::DatabaseError::kind)
    {
        Some(ErrorKind::UniqueViolation) => MemoryRepoError::DuplicateKey,
        Some(ErrorKind::ForeignKeyViolation) => MemoryRepoError::UnknownScope,
        _ => db(error),
    }
}

async fn audit(
    tx: &mut sqlx::PgConnection,
    entry: &AuditEntry,
    action: &str,
    memory: (MemoryId, OrgId, Option<TeamId>),
) -> Result<(), MemoryRepoError> {
    let what = Audited {
        action,
        target_kind: "memory",
        target_id: memory.0.to_string(),
        org: Some(memory.1),
        team: memory.2,
    };
    write_audit_details(tx, entry, what, &json!({}))
        .await
        .map_err(db)
}

impl MemoryRepo for PgMemoryRepo {
    async fn create(
        &self,
        entry: &AuditEntry,
        new: &NewMemory,
    ) -> Result<StoredMemory, MemoryRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let row = sqlx::query_as!(
            MemoryDbRow,
            r#"INSERT INTO memories (id, org_id, team_id, user_id, key, value_ciphertext,
                                     dek_team_id, metadata, created_by_user_id)
               VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
               RETURNING id, org_id, team_id, user_id, key, value_ciphertext, dek_team_id,
                         metadata, created_by_user_id,
                         (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                         (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                         version"#,
            to_uuid(new.id.ulid()),
            to_uuid(new.org.ulid()),
            new.team.map(|team| to_uuid(team.ulid())),
            new.user.map(|user| to_uuid(user.ulid())),
            new.key,
            new.value_ciphertext,
            to_uuid(new.dek_team.ulid()),
            new.metadata,
            new.created_by.map(|user| to_uuid(user.ulid()))
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_failure)?;
        audit(&mut tx, entry, "memory.create", (new.id, new.org, new.team)).await?;
        tx.commit().await.map_err(db)?;
        row.into_memory()
    }

    async fn find(
        &self,
        org: OrgId,
        key: &str,
        reach: &MemoryReach,
    ) -> Result<Option<StoredMemory>, MemoryRepoError> {
        let reach = Reach::of(reach);
        let row = sqlx::query_as!(
            MemoryDbRow,
            r#"SELECT id, org_id, team_id, user_id, key, value_ciphertext, dek_team_id, metadata,
                      created_by_user_id,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM memories
                WHERE org_id = $1 AND key = $2
                  AND ($3::bool OR user_id = $4 OR team_id = ANY($5::uuid[]))"#,
            to_uuid(org.ulid()),
            key,
            reach.all,
            reach.user,
            &reach.teams
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(MemoryDbRow::into_memory).transpose()
    }

    async fn list(&self, org: OrgId, query: &MemoryQuery) -> Result<MemoryPage, MemoryRepoError> {
        let reach = Reach::of(&query.reach);
        let key = KeyMatch::of(query.key.as_ref());
        let org = to_uuid(org.ulid());
        let limit = i64::try_from(query.limit).map_err(db)?;
        let offset = i64::try_from(query.offset).map_err(db)?;
        let total = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM memories
                WHERE org_id = $1
                  AND ($2::bool OR user_id = $3 OR team_id = ANY($4::uuid[]))
                  AND ($5::text IS NULL OR key = $5)
                  AND (($6::text IS NULL AND $7::uuid IS NULL)
                       OR ($6::text IS NOT NULL AND key LIKE $6 ESCAPE '\')
                       OR ($7::uuid IS NOT NULL AND id = $7))"#,
            org,
            reach.all,
            reach.user,
            &reach.teams,
            key.exact,
            key.prefix,
            key.id
        )
        .fetch_one(&self.pool)
        .await
        .map_err(db)?;
        let rows = sqlx::query_as!(
            MemoryDbRow,
            r#"SELECT id, org_id, team_id, user_id, key, value_ciphertext, dek_team_id, metadata,
                      created_by_user_id,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM memories
                WHERE org_id = $1
                  AND ($2::bool OR user_id = $3 OR team_id = ANY($4::uuid[]))
                  AND ($5::text IS NULL OR key = $5)
                  AND (($6::text IS NULL AND $7::uuid IS NULL)
                       OR ($6::text IS NOT NULL AND key LIKE $6 ESCAPE '\')
                       OR ($7::uuid IS NOT NULL AND id = $7))
                ORDER BY updated_at DESC, id
                LIMIT $8 OFFSET $9"#,
            org,
            reach.all,
            reach.user,
            &reach.teams,
            key.exact,
            key.prefix,
            key.id,
            limit,
            offset
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(MemoryPage {
            rows: rows
                .into_iter()
                .map(MemoryDbRow::into_memory)
                .collect::<Result<_, _>>()?,
            total: u64::try_from(total).map_err(db)?,
        })
    }

    async fn update(
        &self,
        entry: &AuditEntry,
        org: OrgId,
        id: MemoryId,
        change: &MemoryChange<'_>,
    ) -> Result<StoredMemory, MemoryRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let row = sqlx::query_as!(
            MemoryDbRow,
            r#"UPDATE memories
                  SET value_ciphertext = COALESCE($3, value_ciphertext),
                      metadata = COALESCE($4, metadata),
                      updated_at = now(), version = version + 1
                WHERE id = $1 AND org_id = $2
            RETURNING id, org_id, team_id, user_id, key, value_ciphertext, dek_team_id, metadata,
                      created_by_user_id,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version"#,
            to_uuid(id.ulid()),
            to_uuid(org.ulid()),
            change.value_ciphertext,
            change.metadata
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(MemoryRepoError::NotFound)?;
        let team = row.team_id.map(|team| TeamId::new(from_uuid(team)));
        audit(&mut tx, entry, "memory.update", (id, org, team)).await?;
        tx.commit().await.map_err(db)?;
        row.into_memory()
    }

    async fn delete(
        &self,
        entry: &AuditEntry,
        org: OrgId,
        id: MemoryId,
    ) -> Result<(), MemoryRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let gone = sqlx::query!(
            "DELETE FROM memories WHERE id = $1 AND org_id = $2 RETURNING team_id",
            to_uuid(id.ulid()),
            to_uuid(org.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(MemoryRepoError::NotFound)?;
        let team = gone.team_id.map(|team| TeamId::new(from_uuid(team)));
        audit(&mut tx, entry, "memory.delete", (id, org, team)).await?;
        tx.commit().await.map_err(db)
    }

    async fn scope_in_org(
        &self,
        org: OrgId,
        user: Option<UserId>,
        team: Option<TeamId>,
    ) -> Result<bool, MemoryRepoError> {
        sqlx::query_scalar!(
            r#"SELECT (($2::uuid IS NULL
                        OR EXISTS (SELECT 1 FROM memberships WHERE user_id = $2 AND org_id = $1)
                        OR EXISTS (SELECT 1 FROM users WHERE id = $2 AND home_org_id = $1))
                       AND ($3::uuid IS NULL
                            OR EXISTS (SELECT 1 FROM teams WHERE id = $3 AND org_id = $1)))
                      AS "in_org!""#,
            to_uuid(org.ulid()),
            user.map(|user| to_uuid(user.ulid())),
            team.map(|team| to_uuid(team.ulid()))
        )
        .fetch_one(&self.pool)
        .await
        .map_err(db)
    }
}

/// The organizations of an administrator's reach as the pair every admin listing binds.
pub(crate) fn reach_params(reach: &AdminReach) -> (bool, Vec<Uuid>) {
    match reach {
        AdminReach::All => (true, Vec::new()),
        AdminReach::Orgs(orgs) => (false, orgs.iter().map(|org| to_uuid(org.ulid())).collect()),
    }
}

impl MemoryAdminRepo for PgMemoryRepo {
    async fn list_in(
        &self,
        reach: &AdminReach,
        filter: &MemoryAdminFilter,
        after: Option<MemoryId>,
        limit: u64,
    ) -> Result<Vec<StoredMemory>, MemoryRepoError> {
        let (all, orgs) = reach_params(reach);
        let prefix = filter.key_prefix.as_deref().map(like_prefix);
        let rows = sqlx::query_as!(
            MemoryDbRow,
            r#"SELECT id, org_id, team_id, user_id, key, value_ciphertext, dek_team_id, metadata,
                      created_by_user_id,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM memories
                WHERE ($1::bool OR org_id = ANY($2::uuid[]))
                  AND ($3::uuid IS NULL OR org_id = $3)
                  AND ($4::uuid IS NULL OR user_id = $4)
                  AND ($5::uuid IS NULL OR team_id = $5)
                  AND ($6::text IS NULL OR key LIKE $6 ESCAPE '\')
                  AND ($7::uuid IS NULL OR id > $7)
                ORDER BY id
                LIMIT $8"#,
            all,
            &orgs,
            filter.org.map(|org| to_uuid(org.ulid())),
            filter.user.map(|user| to_uuid(user.ulid())),
            filter.team.map(|team| to_uuid(team.ulid())),
            prefix,
            after.map(|id| to_uuid(id.ulid())),
            i64::try_from(limit).map_err(db)?
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(MemoryDbRow::into_memory).collect()
    }

    async fn get_by_id(&self, id: MemoryId) -> Result<Option<StoredMemory>, MemoryRepoError> {
        let row = sqlx::query_as!(
            MemoryDbRow,
            r#"SELECT id, org_id, team_id, user_id, key, value_ciphertext, dek_team_id, metadata,
                      created_by_user_id,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM memories WHERE id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(MemoryDbRow::into_memory).transpose()
    }

    async fn update_at_version(
        &self,
        entry: &AuditEntry,
        id: MemoryId,
        expected: u64,
        change: &MemoryChange<'_>,
    ) -> Result<Option<StoredMemory>, MemoryRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let row = sqlx::query_as!(
            MemoryDbRow,
            r#"UPDATE memories
                  SET value_ciphertext = COALESCE($3, value_ciphertext),
                      metadata = COALESCE($4, metadata),
                      updated_at = now(), version = version + 1
                WHERE id = $1 AND version = $2
            RETURNING id, org_id, team_id, user_id, key, value_ciphertext, dek_team_id, metadata,
                      created_by_user_id,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version"#,
            to_uuid(id.ulid()),
            i64::try_from(expected).map_err(db)?,
            change.value_ciphertext,
            change.metadata
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let Some(row) = row else { return Ok(None) };
        let org = OrgId::new(from_uuid(row.org_id));
        let team = row.team_id.map(|team| TeamId::new(from_uuid(team)));
        audit(&mut tx, entry, "memory.update", (id, org, team)).await?;
        tx.commit().await.map_err(db)?;
        row.into_memory().map(Some)
    }

    async fn delete_row(
        &self,
        entry: &AuditEntry,
        org: OrgId,
        id: MemoryId,
    ) -> Result<(), MemoryRepoError> {
        MemoryRepo::delete(self, entry, org, id).await
    }
}
