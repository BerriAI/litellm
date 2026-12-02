//! Prompts and their versions in PostgreSQL (design §8.23.1). Every write bumps the configuration
//! revision of the prompt's scope and records its audit entry with the outbox event in the same
//! transaction. An audit entry names content hashes and never the template text.

use litellm_domain::ids::{
    CredentialId, OrgId, ProjectId, PromptId, PromptVersionId, TeamId, UserId,
};
use litellm_domain::platform::prompt::allowance::names_hash;
use litellm_domain::platform::prompt::select::{VersionKey, pick};
use litellm_domain::platform::prompt::template::{PromptTemplate, SourceKind, VersionOrigin};
use litellm_ports::config::ConfigScope;
use litellm_ports::idempotency::IdempotencyKey;
use litellm_ports::jobs::{JobError, LeaderLease};
use litellm_ports::platform::{
    AgentScope, CreatedPrompt, NewPrompt, NewSourcedPrompt, NewVersion, PatchedVersion, Prompt,
    PromptBindingRepo, PromptRepo, PromptRepoError, PromptSourceRepo, PromptSyncRepo,
    PromptSyncRun, PromptSyncStanding, PromptSyncState, PromptVersion, SourcedPlacement,
    SourcedPrompt, SourcedWrite, TeamBinding,
};
use litellm_ports::tenancy::AuditEntry;
use serde_json::{Value, json};
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::jobs::fence;
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, write_audit_details};

const NAME_INDEX: &str = "prompts_owner_name_live";
const SEED: &str = "seed";

#[derive(Clone)]
pub struct PgPromptRepo {
    pool: PgPool,
}

impl PgPromptRepo {
    pub fn new(pools: &PgPools) -> PgPromptRepo {
        PgPromptRepo {
            pool: pools.admin().clone(),
        }
    }

    async fn replay(&self, key: &IdempotencyKey) -> Result<Option<CreatedPrompt>, PromptRepoError> {
        let live = sqlx::query!(
            r#"SELECT request_sha256 = $3 AS "same!", resource_id
                 FROM idempotency_keys
                WHERE principal_id = $1 AND key = $2 AND expires_at > clock_timestamp()"#,
            key.principal_id,
            key.key,
            hex::encode(key.request_sha256)
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        let Some(record) = live else {
            return Ok(None);
        };
        if !record.same {
            return Err(PromptRepoError::IdempotencyMismatch);
        }
        let id: PromptId = record
            .resource_id
            .and_then(|text| text.parse().ok())
            .ok_or(PromptRepoError::NotFound)?;
        let prompt = self.get(id).await?.ok_or(PromptRepoError::NotFound)?;
        let version = self
            .versions(id)
            .await?
            .into_iter()
            .min_by_key(|version| (version.created_at, version.version_no))
            .ok_or(PromptRepoError::NotFound)?;
        Ok(Some(CreatedPrompt {
            prompt,
            version,
            replayed: true,
        }))
    }
}

fn db(error: impl std::fmt::Display) -> PromptRepoError {
    PromptRepoError::Db(error.to_string())
}

fn write_error(error: sqlx::Error) -> PromptRepoError {
    let duplicate = error.as_database_error().is_some_and(|d| {
        d.code().as_deref() == Some("23505") && d.constraint() == Some(NAME_INDEX)
    });
    if duplicate {
        PromptRepoError::DuplicateName
    } else {
        db(error)
    }
}

fn scope_of(owner: Option<OrgId>) -> ConfigScope {
    owner.map_or(ConfigScope::Global, ConfigScope::Org)
}

fn org_uuid(owner: Option<OrgId>) -> Option<Uuid> {
    owner.map(|org| to_uuid(org.ulid()))
}

async fn bump_scope(conn: &mut PgConnection, owner: Option<OrgId>) -> Result<(), PromptRepoError> {
    bump(conn, &scope_of(owner)).await.map(|_| ()).map_err(db)
}

async fn audit(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    action: &str,
    prompt: PromptId,
    owner: Option<OrgId>,
    details: &Value,
) -> Result<(), PromptRepoError> {
    let what = Audited {
        action,
        target_kind: "prompt",
        target_id: prompt.to_string(),
        org: owner,
        team: None,
    };
    write_audit_details(conn, entry, what, details)
        .await
        .map_err(db)
}

struct PromptDbRow {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    source_kind: String,
    description: Option<String>,
    managed_by: Option<String>,
    created_us: i64,
    updated_us: i64,
    version: i64,
}

impl PromptDbRow {
    fn into_prompt(self) -> Result<Prompt, PromptRepoError> {
        Ok(Prompt {
            id: PromptId::new(from_uuid(self.id)),
            owner_org: self.owner_org.map(|org| OrgId::new(from_uuid(org))),
            name: self.name,
            source_kind: self
                .source_kind
                .parse::<SourceKind>()
                .map_err(|_| db("unreadable source_kind value"))?,
            description: self.description,
            managed_by_seed: self.managed_by.as_deref() == Some(SEED),
            created_at: ts_from_micros(self.created_us).map_err(db)?,
            updated_at: ts_from_micros(self.updated_us).map_err(db)?,
            version: u64::try_from(self.version).map_err(db)?,
        })
    }
}

struct VersionDbRow {
    id: Uuid,
    prompt_id: Uuid,
    environment: String,
    version_no: i32,
    template: Value,
    content_hash: String,
    origin: String,
    created_by_user_id: Option<Uuid>,
    created_us: i64,
}

impl VersionDbRow {
    fn into_version(self) -> Result<PromptVersion, PromptRepoError> {
        Ok(PromptVersion {
            id: PromptVersionId::new(from_uuid(self.id)),
            prompt: PromptId::new(from_uuid(self.prompt_id)),
            environment: self.environment,
            version_no: u32::try_from(self.version_no).map_err(db)?,
            template: PromptTemplate::from_value(&self.template)
                .map_err(|_| db("unreadable template value"))?,
            content_hash: self.content_hash,
            origin: self
                .origin
                .parse::<VersionOrigin>()
                .map_err(|_| db("unreadable origin value"))?,
            created_by: self.created_by_user_id.map(|id| UserId::new(from_uuid(id))),
            created_at: ts_from_micros(self.created_us).map_err(db)?,
        })
    }
}

fn version_i64(version: u64) -> Result<i64, PromptRepoError> {
    i64::try_from(version).map_err(db)
}

async fn fetch_prompt(
    conn: &mut PgConnection,
    id: PromptId,
) -> Result<Option<Prompt>, PromptRepoError> {
    let row = sqlx::query_as!(
        PromptDbRow,
        r#"SELECT id, owner_org, name, source_kind, description, managed_by,
                  (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                  (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                  version
             FROM prompts WHERE id = $1 AND deleted_at IS NULL"#,
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    row.map(PromptDbRow::into_prompt).transpose()
}

async fn fetch_versions(
    conn: &mut PgConnection,
    prompt: PromptId,
) -> Result<Vec<PromptVersion>, PromptRepoError> {
    let rows = sqlx::query_as!(
        VersionDbRow,
        r#"SELECT v.id, v.prompt_id, v.environment, v.version_no, v.template, v.content_hash,
                  v.origin, v.created_by_user_id,
                  (extract(epoch from v.created_at) * 1000000)::bigint AS "created_us!"
             FROM prompt_versions v JOIN prompts p ON p.id = v.prompt_id
            WHERE v.prompt_id = $1 AND p.deleted_at IS NULL
            ORDER BY v.environment, v.version_no"#,
        to_uuid(prompt.ulid())
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter().map(VersionDbRow::into_version).collect()
}

async fn fetch_version(
    conn: &mut PgConnection,
    id: PromptVersionId,
) -> Result<PromptVersion, PromptRepoError> {
    sqlx::query_as!(
        VersionDbRow,
        r#"SELECT id, prompt_id, environment, version_no, template, content_hash, origin,
                  created_by_user_id,
                  (extract(epoch from created_at) * 1000000)::bigint AS "created_us!"
             FROM prompt_versions WHERE id = $1"#,
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .ok_or(PromptRepoError::NotFound)?
    .into_version()
}

struct Locked {
    owner: Option<OrgId>,
}

/// Locks the live prompt and checks that it is not seed-managed and is at `expected`.
async fn lock(
    conn: &mut PgConnection,
    id: PromptId,
    expected: Option<u64>,
) -> Result<Locked, PromptRepoError> {
    let row = sqlx::query!(
        "SELECT owner_org, managed_by, version FROM prompts
          WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .ok_or(PromptRepoError::NotFound)?;
    if row.managed_by.as_deref() == Some(SEED) {
        return Err(PromptRepoError::SeedManaged);
    }
    if let Some(expected) = expected
        && row.version != version_i64(expected)?
    {
        return Err(PromptRepoError::VersionConflict);
    }
    Ok(Locked {
        owner: row.owner_org.map(|org| OrgId::new(from_uuid(org))),
    })
}

async fn touch(conn: &mut PgConnection, id: PromptId) -> Result<(), PromptRepoError> {
    sqlx::query!(
        "UPDATE prompts SET version = version + 1, updated_at = now() WHERE id = $1",
        to_uuid(id.ulid())
    )
    .execute(conn)
    .await
    .map_err(db)?;
    Ok(())
}

impl PromptRepo for PgPromptRepo {
    async fn create(
        &self,
        entry: &AuditEntry,
        id: PromptId,
        version_id: PromptVersionId,
        new: &NewPrompt,
        created_by: Option<UserId>,
        idempotency: Option<&IdempotencyKey>,
    ) -> Result<CreatedPrompt, PromptRepoError> {
        if let Some(key) = idempotency
            && let Some(replay) = self.replay(key).await?
        {
            return Ok(replay);
        }
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!(
            "INSERT INTO prompts (id, owner_org, name, source_kind, description)
             VALUES ($1, $2, $3, $4, $5)",
            to_uuid(id.ulid()),
            org_uuid(new.owner_org),
            new.name,
            new.source_kind.as_str(),
            new.description
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        sqlx::query!(
            "INSERT INTO prompt_versions
               (id, prompt_id, environment, version_no, template, content_hash, origin,
                created_by_user_id)
             VALUES ($1, $2, $3, 1, $4, $5, 'api', $6)",
            to_uuid(version_id.ulid()),
            to_uuid(id.ulid()),
            new.environment,
            new.template.to_value(),
            new.template.content_hash(),
            created_by.map(|user| to_uuid(user.ulid()))
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        bump_scope(&mut tx, new.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "prompt.create",
            id,
            new.owner_org,
            &json!({
                "environment": new.environment,
                "version_no": 1,
                "content_hash": new.template.content_hash(),
            }),
        )
        .await?;
        if let Some(key) = idempotency {
            let recorded = sqlx::query!(
                "INSERT INTO idempotency_keys
                   (principal_id, key, request_sha256, completed, resource_id, expires_at)
                 VALUES ($1, $2, $3, true, $4, clock_timestamp() + interval '24 hours')",
                key.principal_id,
                key.key,
                hex::encode(key.request_sha256),
                id.to_string()
            )
            .execute(&mut *tx)
            .await;
            if let Err(error) = recorded {
                let raced = error
                    .as_database_error()
                    .is_some_and(|d| d.code().as_deref() == Some("23505"));
                drop(tx);
                if raced && let Some(replay) = self.replay(key).await? {
                    return Ok(replay);
                }
                return Err(db(error));
            }
        }
        let prompt = fetch_prompt(&mut tx, id)
            .await?
            .ok_or(PromptRepoError::NotFound)?;
        let version = fetch_version(&mut tx, version_id).await?;
        tx.commit().await.map_err(db)?;
        Ok(CreatedPrompt {
            prompt,
            version,
            replayed: false,
        })
    }

    async fn append_version(
        &self,
        entry: &AuditEntry,
        prompt: PromptId,
        expected_version: u64,
        new: &NewVersion<'_>,
    ) -> Result<PromptVersion, PromptRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let locked = lock(&mut tx, prompt, Some(expected_version)).await?;
        let version_no = sqlx::query_scalar!(
            r#"SELECT COALESCE(MAX(version_no), 0) + 1 AS "next!"
                 FROM prompt_versions WHERE prompt_id = $1 AND environment = $2"#,
            to_uuid(prompt.ulid()),
            new.environment
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        let hash = new.template.content_hash();
        sqlx::query!(
            "INSERT INTO prompt_versions
               (id, prompt_id, environment, version_no, template, content_hash, origin,
                created_by_user_id)
             VALUES ($1, $2, $3, $4, $5, $6, 'api', $7)",
            to_uuid(new.id.ulid()),
            to_uuid(prompt.ulid()),
            new.environment,
            version_no,
            new.template.to_value(),
            hash,
            new.created_by.map(|user| to_uuid(user.ulid()))
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        touch(&mut tx, prompt).await?;
        bump_scope(&mut tx, locked.owner).await?;
        audit(
            &mut tx,
            entry,
            "prompt.version_add",
            prompt,
            locked.owner,
            &json!({
                "environment": new.environment,
                "version_no": version_no,
                "content_hash": hash,
            }),
        )
        .await?;
        let version = fetch_version(&mut tx, new.id).await?;
        tx.commit().await.map_err(db)?;
        Ok(version)
    }

    async fn patch_version(
        &self,
        entry: &AuditEntry,
        prompt: PromptId,
        expected_version: u64,
        environment: &str,
        version_no: Option<u32>,
        template: &PromptTemplate,
    ) -> Result<PatchedVersion, PromptRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let locked = lock(&mut tx, prompt, Some(expected_version)).await?;
        let target = sqlx::query!(
            "SELECT id, version_no, content_hash FROM prompt_versions
              WHERE prompt_id = $1 AND environment = $2
                AND ($3::int IS NULL OR version_no = $3)
              ORDER BY version_no DESC LIMIT 1 FOR UPDATE",
            to_uuid(prompt.ulid()),
            environment,
            version_no.map(i32::try_from).transpose().map_err(db)?
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(PromptRepoError::NotFound)?;
        let hash_after = template.content_hash();
        sqlx::query!(
            "UPDATE prompt_versions SET template = $2, content_hash = $3 WHERE id = $1",
            target.id,
            template.to_value(),
            hash_after
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        touch(&mut tx, prompt).await?;
        bump_scope(&mut tx, locked.owner).await?;
        audit(
            &mut tx,
            entry,
            "prompt.version_patch",
            prompt,
            locked.owner,
            &json!({
                "environment": environment,
                "version_no": target.version_no,
                "hash_before": target.content_hash,
                "hash_after": hash_after,
            }),
        )
        .await?;
        let version = fetch_version(&mut tx, PromptVersionId::new(from_uuid(target.id))).await?;
        tx.commit().await.map_err(db)?;
        Ok(PatchedVersion {
            version,
            hash_before: target.content_hash,
        })
    }

    async fn soft_delete(
        &self,
        entry: &AuditEntry,
        prompt: PromptId,
    ) -> Result<(), PromptRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let locked = lock(&mut tx, prompt, None).await?;
        sqlx::query!(
            "DELETE FROM grants WHERE prompt_id = $1",
            to_uuid(prompt.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        sqlx::query!(
            "UPDATE prompts SET deleted_at = now(), updated_at = now(), version = version + 1
              WHERE id = $1",
            to_uuid(prompt.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        bump_scope(&mut tx, locked.owner).await?;
        audit(
            &mut tx,
            entry,
            "prompt.delete",
            prompt,
            locked.owner,
            &json!({}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn get(&self, id: PromptId) -> Result<Option<Prompt>, PromptRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_prompt(&mut conn, id).await
    }

    async fn list_all(&self) -> Result<Vec<Prompt>, PromptRepoError> {
        let rows = sqlx::query_as!(
            PromptDbRow,
            r#"SELECT id, owner_org, name, source_kind, description, managed_by,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM prompts WHERE deleted_at IS NULL ORDER BY id"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(PromptDbRow::into_prompt).collect()
    }

    async fn project_scopes(
        &self,
        projects: &[ProjectId],
    ) -> Result<std::collections::BTreeMap<ProjectId, (OrgId, TeamId)>, PromptRepoError> {
        let ids: Vec<Uuid> = projects.iter().map(|p| to_uuid(p.ulid())).collect();
        let rows = sqlx::query!(
            "SELECT p.id, p.org_id, p.team_id FROM projects p
               JOIN teams t ON t.id = p.team_id AND t.deleted_at IS NULL
              WHERE p.id = ANY($1) AND p.deleted_at IS NULL",
            &ids
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|r| {
                (
                    ProjectId::new(from_uuid(r.id)),
                    (
                        OrgId::new(from_uuid(r.org_id)),
                        TeamId::new(from_uuid(r.team_id)),
                    ),
                )
            })
            .collect())
    }

    async fn team_orgs(
        &self,
        teams: &[TeamId],
    ) -> Result<std::collections::BTreeMap<TeamId, OrgId>, PromptRepoError> {
        let ids: Vec<Uuid> = teams.iter().map(|t| to_uuid(t.ulid())).collect();
        let rows = sqlx::query!(
            "SELECT id, org_id FROM teams WHERE id = ANY($1) AND deleted_at IS NULL",
            &ids
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|r| {
                (
                    TeamId::new(from_uuid(r.id)),
                    OrgId::new(from_uuid(r.org_id)),
                )
            })
            .collect())
    }

    async fn list_visible(&self, scope: AgentScope) -> Result<Vec<Prompt>, PromptRepoError> {
        let rows = sqlx::query_as!(
            PromptDbRow,
            r#"SELECT p.id, p.owner_org, p.name, p.source_kind, p.description, p.managed_by,
                      (extract(epoch from p.created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from p.updated_at) * 1000000)::bigint AS "updated_us!",
                      p.version
                 FROM prompts p
                WHERE p.deleted_at IS NULL
                  AND (p.owner_org = $1
                       OR (p.owner_org IS NULL
                           AND EXISTS (SELECT 1 FROM grants g
                                        WHERE g.prompt_id = p.id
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
        rows.into_iter().map(PromptDbRow::into_prompt).collect()
    }

    async fn versions(&self, prompt: PromptId) -> Result<Vec<PromptVersion>, PromptRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_versions(&mut conn, prompt).await
    }

    async fn visible_prompt(
        &self,
        scope: AgentScope,
        name: &str,
    ) -> Result<Option<Prompt>, PromptRepoError> {
        let id = sqlx::query_scalar!(
            r#"SELECT p.id FROM prompts p
                WHERE p.name = $1 AND p.deleted_at IS NULL
                  AND (p.owner_org = $2
                       OR (p.owner_org IS NULL
                           AND EXISTS (SELECT 1 FROM grants g
                                        WHERE g.prompt_id = p.id
                                          AND (g.org_id = $2 OR g.team_id = $3
                                               OR g.project_id = $4))))
                ORDER BY (p.owner_org IS NULL)
                LIMIT 1"#,
            name,
            to_uuid(scope.org.ulid()),
            scope.team.map(|t| to_uuid(t.ulid())),
            scope.project.map(|p| to_uuid(p.ulid()))
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        let Some(id) = id else {
            return Ok(None);
        };
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_prompt(&mut conn, PromptId::new(from_uuid(id))).await
    }

    async fn resolve_visible(
        &self,
        scope: AgentScope,
        name: &str,
        environment: Option<&str>,
        version: Option<u32>,
    ) -> Result<Option<(Prompt, PromptVersion)>, PromptRepoError> {
        let Some(prompt) = self.visible_prompt(scope, name).await? else {
            return Ok(None);
        };
        let id = prompt.id;
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let versions = fetch_versions(&mut conn, id).await?;
        let keys: Vec<VersionKey> = versions
            .iter()
            .map(|row| VersionKey {
                environment: row.environment.clone(),
                version: row.version_no,
            })
            .collect();
        let Some(chosen) = pick(&keys, environment, version) else {
            return Ok(None);
        };
        Ok(versions
            .into_iter()
            .find(|row| row.environment == chosen.environment && row.version_no == chosen.version)
            .map(|row| (prompt, row)))
    }
}

impl PromptBindingRepo for PgPromptRepo {
    async fn team_binding(&self, team: TeamId) -> Result<Option<TeamBinding>, PromptRepoError> {
        let row = sqlx::query!(
            "SELECT org_id, allowed_prompts FROM teams WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(team.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(row.map(|row| TeamBinding {
            org: OrgId::new(from_uuid(row.org_id)),
            allowed_prompts: row.allowed_prompts,
        }))
    }

    async fn set_team_binding(
        &self,
        entry: &AuditEntry,
        team: TeamId,
        before: &[String],
        after: &[String],
    ) -> Result<(), PromptRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let current = sqlx::query!(
            "SELECT org_id, allowed_prompts FROM teams
              WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            to_uuid(team.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(PromptRepoError::NotFound)?;
        if names_hash(&current.allowed_prompts) != names_hash(before) {
            return Err(PromptRepoError::VersionConflict);
        }
        sqlx::query!(
            "UPDATE teams SET allowed_prompts = $2, version = version + 1, updated_at = now()
              WHERE id = $1",
            to_uuid(team.ulid()),
            after
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let org = OrgId::new(from_uuid(current.org_id));
        bump_scope(&mut tx, Some(org)).await?;
        let what = Audited {
            action: "team.prompts_bind",
            target_kind: "team",
            target_id: team.to_string(),
            org: Some(org),
            team: Some(team),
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
        .map_err(db)?;
        tx.commit().await.map_err(db)
    }
}

struct SourcedRow {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    source_kind: String,
    source_config: Value,
    credential_id: Option<Uuid>,
    tracked_refs: Vec<String>,
    description: Option<String>,
    managed_by: Option<String>,
    created_us: i64,
    updated_us: i64,
    version: i64,
}

impl SourcedRow {
    fn into_sourced(self) -> Result<SourcedPrompt, PromptRepoError> {
        let prompt = PromptDbRow {
            id: self.id,
            owner_org: self.owner_org,
            name: self.name,
            source_kind: self.source_kind,
            description: self.description,
            managed_by: self.managed_by,
            created_us: self.created_us,
            updated_us: self.updated_us,
            version: self.version,
        }
        .into_prompt()?;
        Ok(SourcedPrompt {
            prompt,
            config: self.source_config,
            credential: self
                .credential_id
                .map(|id| CredentialId::new(from_uuid(id))),
            tracked_refs: self.tracked_refs,
        })
    }
}

impl PromptSourceRepo for PgPromptRepo {
    async fn create_sourced(
        &self,
        entry: &AuditEntry,
        id: PromptId,
        new: &NewSourcedPrompt,
    ) -> Result<Prompt, PromptRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!(
            "INSERT INTO prompts (id, owner_org, name, source_kind, source_config, credential_id,
                                  tracked_refs, description)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
            to_uuid(id.ulid()),
            org_uuid(new.owner_org),
            new.name,
            new.source_kind.as_str(),
            new.config,
            new.credential.map(|credential| to_uuid(credential.ulid())),
            &new.tracked_refs,
            new.description
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        bump_scope(&mut tx, new.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "prompt.create_sourced",
            id,
            new.owner_org,
            &json!({"source_kind": new.source_kind.as_str(), "tracked_refs": new.tracked_refs.len()}),
        )
        .await?;
        let prompt = fetch_prompt(&mut tx, id)
            .await?
            .ok_or(PromptRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(prompt)
    }

    async fn sourced(&self, id: PromptId) -> Result<Option<SourcedPrompt>, PromptRepoError> {
        let row = sqlx::query_as!(
            SourcedRow,
            r#"SELECT id, owner_org, name, source_kind, source_config, credential_id, tracked_refs,
                      description, managed_by,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM prompts
                WHERE id = $1 AND deleted_at IS NULL
                  AND source_kind NOT IN ('inline', 'dotprompt')"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(SourcedRow::into_sourced).transpose()
    }

    async fn all_sourced(&self) -> Result<Vec<SourcedPrompt>, PromptRepoError> {
        let rows = sqlx::query_as!(
            SourcedRow,
            r#"SELECT id, owner_org, name, source_kind, source_config, credential_id, tracked_refs,
                      description, managed_by,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM prompts
                WHERE deleted_at IS NULL AND source_kind NOT IN ('inline', 'dotprompt')
                ORDER BY id"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(SourcedRow::into_sourced).collect()
    }

    async fn version_for_ref(
        &self,
        prompt: PromptId,
        environment: &str,
        source_ref: &str,
    ) -> Result<Option<PromptVersion>, PromptRepoError> {
        let row = sqlx::query_as!(
            VersionDbRow,
            r#"SELECT v.id, v.prompt_id, v.environment, v.version_no, v.template, v.content_hash,
                      v.origin, v.created_by_user_id,
                      (extract(epoch from v.created_at) * 1000000)::bigint AS "created_us!"
                 FROM prompt_versions v JOIN prompts p ON p.id = v.prompt_id
                WHERE v.prompt_id = $1 AND p.deleted_at IS NULL AND v.environment = $2
                  AND v.source_ref = $3
                ORDER BY v.version_no DESC LIMIT 1"#,
            to_uuid(prompt.ulid()),
            environment,
            source_ref
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(VersionDbRow::into_version).transpose()
    }

    async fn record_sourced_version(
        &self,
        entry: &AuditEntry,
        prompt: PromptId,
        version_id: PromptVersionId,
        placement: SourcedPlacement<'_>,
        template: &PromptTemplate,
    ) -> Result<SourcedWrite, PromptRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let locked = lock(&mut tx, prompt, None).await?;
        let hash = template.content_hash();
        let newest = sqlx::query_as!(
            VersionDbRow,
            r#"SELECT id, prompt_id, environment, version_no, template, content_hash, origin,
                      created_by_user_id,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!"
                 FROM prompt_versions
                WHERE prompt_id = $1 AND environment = $2 AND source_ref = $3
                ORDER BY version_no DESC LIMIT 1"#,
            to_uuid(prompt.ulid()),
            placement.environment,
            placement.source_ref
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        if let Some(newest) = newest
            && newest.content_hash == hash
        {
            return Ok(SourcedWrite::Unchanged(newest.into_version()?));
        }
        let version_no = sqlx::query_scalar!(
            r#"SELECT COALESCE(MAX(version_no), 0) + 1 AS "next!"
                 FROM prompt_versions WHERE prompt_id = $1 AND environment = $2"#,
            to_uuid(prompt.ulid()),
            placement.environment
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        sqlx::query!(
            "INSERT INTO prompt_versions
               (id, prompt_id, environment, version_no, template, content_hash, source_ref, origin)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
            to_uuid(version_id.ulid()),
            to_uuid(prompt.ulid()),
            placement.environment,
            version_no,
            template.to_value(),
            hash,
            placement.source_ref,
            placement.origin.as_str()
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        touch(&mut tx, prompt).await?;
        bump_scope(&mut tx, locked.owner).await?;
        audit(
            &mut tx,
            entry,
            "prompt.version_sourced",
            prompt,
            locked.owner,
            &json!({
                "environment": placement.environment,
                "version_no": version_no,
                "source_ref": placement.source_ref,
                "origin": placement.origin.as_str(),
                "content_hash": hash,
            }),
        )
        .await?;
        let version = fetch_version(&mut tx, version_id).await?;
        tx.commit().await.map_err(db)?;
        Ok(SourcedWrite::Inserted(version))
    }
}

struct SyncRow {
    prompt_id: Uuid,
    started_us: i64,
    finished_us: i64,
    refs: i32,
    failed_refs: i32,
    error_summary: Option<String>,
    last_success_us: Option<i64>,
}

impl SyncRow {
    fn into_standing(self) -> Result<PromptSyncStanding, PromptRepoError> {
        let count = |value: i32| u32::try_from(value).map_err(db);
        Ok(PromptSyncStanding {
            prompt: PromptId::new(from_uuid(self.prompt_id)),
            state: PromptSyncState {
                started_at: ts_from_micros(self.started_us).map_err(db)?,
                finished_at: ts_from_micros(self.finished_us).map_err(db)?,
                refs: count(self.refs)?,
                failed_refs: count(self.failed_refs)?,
                error_summary: self.error_summary,
                last_success_at: self
                    .last_success_us
                    .map(ts_from_micros)
                    .transpose()
                    .map_err(db)?,
            },
        })
    }
}

impl PromptSyncRepo for PgPromptRepo {
    async fn record_run(&self, lease: &LeaderLease, run: &PromptSyncRun) -> Result<(), JobError> {
        let count = |value: u32| i32::try_from(value).map_err(job_db);
        let outcome = if run.failed_refs == 0 {
            "success"
        } else {
            "failed"
        };
        let mut tx = self.pool.begin().await.map_err(job_db)?;
        fence(&mut tx, lease).await?;
        sqlx::query!(
            "INSERT INTO prompt_sync_runs
               (prompt_id, started_at, finished_at, outcome, refs, failed_refs, error_summary,
                last_success_at)
             VALUES ($1, timestamptz 'epoch' + $2::bigint * interval '1 microsecond',
                     timestamptz 'epoch' + $3::bigint * interval '1 microsecond', $4::text,
                     $5, $6, $7,
                     CASE WHEN $4::text = 'success'
                          THEN timestamptz 'epoch' + $3::bigint * interval '1 microsecond' END)
             ON CONFLICT (prompt_id) DO UPDATE SET
               started_at = EXCLUDED.started_at, finished_at = EXCLUDED.finished_at,
               outcome = EXCLUDED.outcome, refs = EXCLUDED.refs,
               failed_refs = EXCLUDED.failed_refs, error_summary = EXCLUDED.error_summary,
               last_success_at = COALESCE(EXCLUDED.last_success_at,
                                          prompt_sync_runs.last_success_at)",
            to_uuid(run.prompt.ulid()),
            run.started_at.as_microsecond(),
            run.finished_at.as_microsecond(),
            outcome,
            count(run.refs)?,
            count(run.failed_refs)?,
            run.cause
        )
        .execute(&mut *tx)
        .await
        .map_err(job_db)?;
        tx.commit().await.map_err(job_db)
    }

    async fn standings(
        &self,
        prompts: &[PromptId],
    ) -> Result<Vec<PromptSyncStanding>, PromptRepoError> {
        let ids: Vec<Uuid> = prompts.iter().map(|id| to_uuid(id.ulid())).collect();
        let rows = sqlx::query_as!(
            SyncRow,
            r#"SELECT prompt_id,
                      (extract(epoch from started_at) * 1000000)::bigint AS "started_us!",
                      (extract(epoch from finished_at) * 1000000)::bigint AS "finished_us!",
                      refs, failed_refs, error_summary,
                      (extract(epoch from last_success_at) * 1000000)::bigint AS "last_success_us"
                 FROM prompt_sync_runs
                WHERE prompt_id = ANY($1)"#,
            &ids
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(SyncRow::into_standing).collect()
    }
}

fn job_db(error: impl std::fmt::Display) -> JobError {
    JobError::Db(error.to_string())
}
