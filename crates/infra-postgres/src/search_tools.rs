//! Search tools and their grants in PostgreSQL (design §8.23.9). Every write bumps the
//! configuration revision of its scope and records its audit entry with the outbox event in the
//! same transaction. A tool references its credential, it never holds one.

use litellm_domain::ids::{CredentialId, GrantId, OrgId, ProjectId, SearchToolId, TeamId, UserId};
use std::collections::BTreeMap;

use litellm_domain::platform::prompt::allowance::names_hash;
use litellm_domain::platform::search::check_fallback_graph;
use litellm_ports::config::{ConfigScope, Grantee};
use litellm_ports::platform::{
    AgentScope, HolderAllowance, NewSearchTool, PolicyHolder, SearchAllowanceRepo, SearchRepoError,
    SearchToolGrant, SearchToolRepo, SearchToolSettings, StoredSearchTool,
};
use litellm_ports::tenancy::AuditEntry;
use serde_json::{Map, Value, json};
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, grantee_columns, lock_live_grantee, write_audit_details};

const NAME_INDEX: &str = "search_tools_owner_name_live";
const CREDENTIAL_KIND: &str = "api_key";

#[derive(Clone)]
pub struct PgSearchToolRepo {
    pool: PgPool,
}

impl PgSearchToolRepo {
    pub fn new(pools: &PgPools) -> PgSearchToolRepo {
        PgSearchToolRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> SearchRepoError {
    SearchRepoError::Db(error.to_string())
}

fn write_error(error: sqlx::Error) -> SearchRepoError {
    let classified =
        error
            .as_database_error()
            .and_then(|d| match (d.code().as_deref(), d.constraint()) {
                (Some("23505"), Some(NAME_INDEX)) => Some(SearchRepoError::DuplicateName),
                (Some("23503"), _) => Some(SearchRepoError::DanglingReference),
                _ => None,
            });
    classified.unwrap_or_else(|| db(error))
}

fn org_uuid(owner: Option<OrgId>) -> Option<Uuid> {
    owner.map(|org| to_uuid(org.ulid()))
}

async fn bump_scope(conn: &mut PgConnection, owner: Option<OrgId>) -> Result<(), SearchRepoError> {
    let scope = owner.map_or(ConfigScope::Global, ConfigScope::Org);
    bump(conn, &scope).await.map(|_| ()).map_err(db)
}

async fn audit(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    action: &str,
    target_id: String,
    owner: Option<OrgId>,
    details: &Value,
) -> Result<(), SearchRepoError> {
    let what = Audited {
        action,
        target_kind: "search_tool",
        target_id,
        org: owner,
        team: None,
    };
    write_audit_details(conn, entry, what, details)
        .await
        .map_err(db)
}

fn object(value: Value, what: &str) -> Result<Map<String, Value>, SearchRepoError> {
    match value {
        Value::Object(map) => Ok(map),
        _ => Err(db(format!("unreadable search tool {what}"))),
    }
}

struct ToolDbRow {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    provider: String,
    credential_id: Option<Uuid>,
    params: Value,
    info: Value,
    fallbacks: Vec<String>,
    created_us: i64,
    updated_us: i64,
    version: i64,
}

impl ToolDbRow {
    fn into_stored(self) -> Result<StoredSearchTool, SearchRepoError> {
        Ok(StoredSearchTool {
            id: SearchToolId::new(from_uuid(self.id)),
            owner_org: self.owner_org.map(|org| OrgId::new(from_uuid(org))),
            name: self.name,
            provider: self.provider,
            credential: self
                .credential_id
                .map(|id| CredentialId::new(from_uuid(id))),
            params: object(self.params, "params")?,
            info: object(self.info, "info")?,
            fallbacks: self.fallbacks,
            created_at: ts_from_micros(self.created_us).map_err(db)?,
            updated_at: ts_from_micros(self.updated_us).map_err(db)?,
            version: u64::try_from(self.version).map_err(db)?,
        })
    }
}

async fn fetch_tool(
    conn: &mut PgConnection,
    id: SearchToolId,
) -> Result<Option<StoredSearchTool>, SearchRepoError> {
    let row = sqlx::query_as!(
        ToolDbRow,
        r#"SELECT id, owner_org, name, provider, credential_id, params, info, fallbacks,
                  (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                  (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                  version
             FROM search_tools WHERE id = $1 AND deleted_at IS NULL"#,
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    row.map(ToolDbRow::into_stored).transpose()
}

async fn lock_tool(
    conn: &mut PgConnection,
    id: SearchToolId,
    exclusive: bool,
) -> Result<StoredSearchTool, SearchRepoError> {
    let uuid = to_uuid(id.ulid());
    let locked = if exclusive {
        sqlx::query_scalar!(
            "SELECT id FROM search_tools WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            uuid
        )
        .fetch_optional(&mut *conn)
        .await
    } else {
        sqlx::query_scalar!(
            "SELECT id FROM search_tools WHERE id = $1 AND deleted_at IS NULL FOR SHARE",
            uuid
        )
        .fetch_optional(&mut *conn)
        .await
    };
    locked.map_err(db)?.ok_or(SearchRepoError::NotFound)?;
    fetch_tool(conn, id).await?.ok_or(SearchRepoError::NotFound)
}

async fn check_credential(
    conn: &mut PgConnection,
    owner: Option<OrgId>,
    provider: &str,
    credential: Option<CredentialId>,
) -> Result<(), SearchRepoError> {
    let Some(credential) = credential else {
        return Ok(());
    };
    let row = sqlx::query!(
        "SELECT owner_org, owner_user_id, credential_kind, allowed_provider
           FROM credentials WHERE id = $1 FOR KEY SHARE",
        to_uuid(credential.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .ok_or(SearchRepoError::DanglingReference)?;
    let usable = row.owner_org == org_uuid(owner)
        && row.owner_user_id.is_none()
        && row.credential_kind == CREDENTIAL_KIND
        && row
            .allowed_provider
            .as_deref()
            .is_none_or(|allowed| allowed == provider);
    if usable {
        Ok(())
    } else {
        Err(SearchRepoError::CredentialNotUsable)
    }
}

/// Locks the owner's live tools in id order and refuses `fallbacks` of tool `id` named `name`
/// that name none of them or close a cycle. The lock serializes writers of one owner, so two
/// updates cannot each add half of a cycle; the order keeps two of them from deadlocking.
async fn check_fallbacks(
    conn: &mut PgConnection,
    owner: Option<OrgId>,
    (id, name): (SearchToolId, &str),
    fallbacks: &[String],
) -> Result<(), SearchRepoError> {
    let rows = sqlx::query!(
        "SELECT id, name, fallbacks FROM search_tools
          WHERE owner_org IS NOT DISTINCT FROM $1 AND deleted_at IS NULL
          ORDER BY id FOR UPDATE",
        org_uuid(owner)
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    let own = to_uuid(id.ulid());
    let others: BTreeMap<String, Vec<String>> = rows
        .into_iter()
        .filter(|row| row.id != own)
        .map(|row| (row.name, row.fallbacks))
        .collect();
    check_fallback_graph(name, fallbacks, &others).map_err(SearchRepoError::Fallbacks)
}

impl SearchToolRepo for PgSearchToolRepo {
    async fn create(
        &self,
        entry: &AuditEntry,
        new: &NewSearchTool,
    ) -> Result<StoredSearchTool, SearchRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        check_credential(&mut tx, new.owner_org, &new.provider, new.credential).await?;
        check_fallbacks(&mut tx, new.owner_org, (new.id, &new.name), &new.fallbacks).await?;
        sqlx::query!(
            "INSERT INTO search_tools (id, owner_org, name, provider, credential_id, params, info,
                                       fallbacks)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
            to_uuid(new.id.ulid()),
            org_uuid(new.owner_org),
            new.name,
            new.provider,
            new.credential.map(|id| to_uuid(id.ulid())),
            Value::Object(new.params.clone()),
            Value::Object(new.info.clone()),
            &new.fallbacks
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        bump_scope(&mut tx, new.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "search_tool.create",
            new.id.to_string(),
            new.owner_org,
            &json!({"name": new.name, "provider": new.provider, "fallbacks": new.fallbacks}),
        )
        .await?;
        let stored = fetch_tool(&mut tx, new.id)
            .await?
            .ok_or(SearchRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(stored)
    }

    async fn get(&self, id: SearchToolId) -> Result<Option<StoredSearchTool>, SearchRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_tool(&mut conn, id).await
    }

    async fn list_all(&self) -> Result<Vec<StoredSearchTool>, SearchRepoError> {
        let rows = sqlx::query_as!(
            ToolDbRow,
            r#"SELECT id, owner_org, name, provider, credential_id, params, info, fallbacks,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM search_tools WHERE deleted_at IS NULL ORDER BY id"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(ToolDbRow::into_stored).collect()
    }

    async fn list_visible(
        &self,
        scope: AgentScope,
    ) -> Result<Vec<StoredSearchTool>, SearchRepoError> {
        let rows = sqlx::query_as!(
            ToolDbRow,
            r#"SELECT t.id, t.owner_org, t.name, t.provider, t.credential_id, t.params, t.info,
                      t.fallbacks,
                      (extract(epoch from t.created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from t.updated_at) * 1000000)::bigint AS "updated_us!",
                      t.version
                 FROM search_tools t
                WHERE t.deleted_at IS NULL
                  AND (t.owner_org = $1
                       OR (t.owner_org IS NULL
                           AND EXISTS (SELECT 1 FROM grants g
                                        WHERE g.search_tool_id = t.id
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

    async fn list_visible_to_teams(
        &self,
        teams: &[TeamId],
    ) -> Result<Vec<StoredSearchTool>, SearchRepoError> {
        let teams: Vec<Uuid> = teams.iter().map(|team| to_uuid(team.ulid())).collect();
        let rows = sqlx::query_as!(
            ToolDbRow,
            r#"SELECT t.id, t.owner_org, t.name, t.provider, t.credential_id, t.params, t.info,
                      t.fallbacks,
                      (extract(epoch from t.created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from t.updated_at) * 1000000)::bigint AS "updated_us!",
                      t.version
                 FROM search_tools t
                WHERE t.deleted_at IS NULL
                  AND EXISTS (SELECT 1 FROM teams tm
                               WHERE tm.id = ANY($1) AND tm.deleted_at IS NULL
                                 AND (t.owner_org = tm.org_id
                                      OR (t.owner_org IS NULL
                                          AND EXISTS (SELECT 1 FROM grants g
                                                       WHERE g.search_tool_id = t.id
                                                         AND (g.org_id = tm.org_id
                                                              OR g.team_id = tm.id)))))
                ORDER BY t.id"#,
            &teams
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(ToolDbRow::into_stored).collect()
    }

    async fn update(
        &self,
        entry: &AuditEntry,
        id: SearchToolId,
        expected_version: u64,
        settings: &SearchToolSettings,
    ) -> Result<u64, SearchRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        // The owner and the name never change: they are read first so that the owner's rows, this
        // one among them, are locked in id order before anything else.
        let found = fetch_tool(&mut tx, id)
            .await?
            .ok_or(SearchRepoError::NotFound)?;
        check_fallbacks(
            &mut tx,
            found.owner_org,
            (id, &found.name),
            &settings.fallbacks,
        )
        .await?;
        let current = lock_tool(&mut tx, id, true).await?;
        if current.version != expected_version {
            return Err(SearchRepoError::VersionConflict);
        }
        check_credential(
            &mut tx,
            current.owner_org,
            &settings.provider,
            settings.credential,
        )
        .await?;
        let version = sqlx::query_scalar!(
            "UPDATE search_tools SET provider = $2, credential_id = $3, params = $4, info = $5,
                    fallbacks = $6, version = version + 1, updated_at = now()
              WHERE id = $1
          RETURNING version",
            to_uuid(id.ulid()),
            settings.provider,
            settings
                .credential
                .map(|credential| to_uuid(credential.ulid())),
            Value::Object(settings.params.clone()),
            Value::Object(settings.info.clone()),
            &settings.fallbacks
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_error)?;
        bump_scope(&mut tx, current.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "search_tool.update",
            id.to_string(),
            current.owner_org,
            &json!({"provider": settings.provider, "fallbacks": settings.fallbacks}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        u64::try_from(version).map_err(db)
    }

    async fn delete(&self, entry: &AuditEntry, id: SearchToolId) -> Result<(), SearchRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let current = lock_tool(&mut tx, id, true).await?;
        let uuid = to_uuid(id.ulid());
        let grantee_orgs = sqlx::query_scalar!(
            r#"DELETE FROM grants WHERE search_tool_id = $1
               RETURNING COALESCE(org_id, (SELECT t.org_id FROM teams t WHERE t.id = team_id),
                                  (SELECT p.org_id FROM projects p WHERE p.id = project_id))
                         AS "org!""#,
            uuid
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(db)?;
        sqlx::query!(
            "UPDATE search_tools SET deleted_at = now(), updated_at = now(),
                    version = version + 1
              WHERE id = $1",
            uuid
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let mut orgs: Vec<OrgId> = grantee_orgs
            .into_iter()
            .map(|org| OrgId::new(from_uuid(org)))
            .collect();
        orgs.sort_by_key(|org| org.to_string());
        orgs.dedup();
        for org in orgs {
            bump_scope(&mut tx, Some(org)).await?;
        }
        bump_scope(&mut tx, current.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "search_tool.delete",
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
        tool: SearchToolId,
        grantee: Grantee,
        created_by: UserId,
    ) -> Result<(), SearchRepoError> {
        let (org, team, project) = grantee_columns(grantee);
        let mut tx = self.pool.begin().await.map_err(db)?;
        let live = lock_live_grantee(&mut tx, grantee).await.map_err(db)?;
        let current = lock_tool(&mut tx, tool, false).await?;
        if !live {
            return Err(SearchRepoError::NotFound);
        }
        let grantee_org = sqlx::query_scalar!(
            r#"INSERT INTO grants (id, search_tool_id, org_id, team_id, project_id,
                                   created_by_user_id)
               VALUES ($1, $2, $3, $4, $5, $6)
               RETURNING COALESCE(org_id, (SELECT t.org_id FROM teams t WHERE t.id = team_id),
                                  (SELECT p.org_id FROM projects p WHERE p.id = project_id))
                         AS "org!""#,
            to_uuid(id.ulid()),
            to_uuid(tool.ulid()),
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
            return Err(SearchRepoError::NotFound);
        }
        bump_scope(&mut tx, Some(grantee_org)).await?;
        audit(
            &mut tx,
            entry,
            "search_tool.grant",
            tool.to_string(),
            current.owner_org,
            &json!({"grant": id.to_string()}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn revoke_grant(
        &self,
        entry: &AuditEntry,
        tool: SearchToolId,
        id: GrantId,
    ) -> Result<(), SearchRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let current = lock_tool(&mut tx, tool, false).await?;
        let grantee_org = sqlx::query_scalar!(
            r#"DELETE FROM grants WHERE id = $1 AND search_tool_id = $2
               RETURNING COALESCE(org_id, (SELECT t.org_id FROM teams t WHERE t.id = team_id),
                                  (SELECT p.org_id FROM projects p WHERE p.id = project_id))
                         AS "org!""#,
            to_uuid(id.ulid()),
            to_uuid(tool.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(SearchRepoError::NotFound)?;
        bump_scope(&mut tx, Some(OrgId::new(from_uuid(grantee_org)))).await?;
        audit(
            &mut tx,
            entry,
            "search_tool.grant_revoke",
            tool.to_string(),
            current.owner_org,
            &json!({"grant": id.to_string()}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn grants(&self, tool: SearchToolId) -> Result<Vec<SearchToolGrant>, SearchRepoError> {
        let rows = sqlx::query!(
            r#"SELECT g.id, g.org_id, g.team_id, g.project_id,
                      COALESCE(g.org_id, t.org_id, p.org_id) AS "grantee_org!"
                 FROM grants g
                 LEFT JOIN teams t ON t.id = g.team_id
                 LEFT JOIN projects p ON p.id = g.project_id
                WHERE g.search_tool_id = $1 ORDER BY g.id"#,
            to_uuid(tool.ulid())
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
                Ok(SearchToolGrant {
                    id: GrantId::new(from_uuid(row.id)),
                    grantee,
                    org: OrgId::new(from_uuid(row.grantee_org)),
                })
            })
            .collect()
    }
}

async fn read_allowance(
    conn: &mut PgConnection,
    holder: PolicyHolder,
) -> Result<Option<HolderAllowance>, SearchRepoError> {
    match holder {
        PolicyHolder::Team(id) => Ok(sqlx::query!(
            "SELECT org_id, allowed_search_tools FROM teams WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(conn)
        .await
        .map_err(db)?
        .map(|row| HolderAllowance {
            org: Some(OrgId::new(from_uuid(row.org_id))),
            team: Some(id),
            tools: row.allowed_search_tools,
        })),
        PolicyHolder::Project(id) => Ok(sqlx::query!(
            "SELECT org_id, team_id, allowed_search_tools FROM projects
              WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(conn)
        .await
        .map_err(db)?
        .map(|row| HolderAllowance {
            org: Some(OrgId::new(from_uuid(row.org_id))),
            team: Some(TeamId::new(from_uuid(row.team_id))),
            tools: row.allowed_search_tools,
        })),
        PolicyHolder::User(id) => Ok(sqlx::query!(
            "SELECT allowed_search_tools FROM users WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(conn)
        .await
        .map_err(db)?
        .map(|row| HolderAllowance {
            org: None,
            team: None,
            tools: row.allowed_search_tools,
        })),
    }
}

async fn lock_holder(conn: &mut PgConnection, holder: PolicyHolder) -> Result<(), SearchRepoError> {
    let locked = match holder {
        PolicyHolder::Team(id) => sqlx::query_scalar!(
            "SELECT id FROM teams WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            to_uuid(id.ulid())
        )
        .fetch_optional(conn)
        .await
        .map_err(db)?,
        PolicyHolder::Project(id) => sqlx::query_scalar!(
            "SELECT id FROM projects WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            to_uuid(id.ulid())
        )
        .fetch_optional(conn)
        .await
        .map_err(db)?,
        PolicyHolder::User(id) => sqlx::query_scalar!(
            "SELECT id FROM users WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            to_uuid(id.ulid())
        )
        .fetch_optional(conn)
        .await
        .map_err(db)?,
    };
    locked.map(|_| ()).ok_or(SearchRepoError::NotFound)
}

impl SearchAllowanceRepo for PgSearchToolRepo {
    async fn allowance(
        &self,
        holder: PolicyHolder,
    ) -> Result<Option<HolderAllowance>, SearchRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        read_allowance(&mut conn, holder).await
    }

    async fn set_allowance(
        &self,
        entry: &AuditEntry,
        holder: PolicyHolder,
        before: &[String],
        after: &[String],
    ) -> Result<(), SearchRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        lock_holder(&mut tx, holder).await?;
        let current = read_allowance(&mut tx, holder)
            .await?
            .ok_or(SearchRepoError::NotFound)?;
        if names_hash(&current.tools) != names_hash(before) {
            return Err(SearchRepoError::VersionConflict);
        }
        let (kind, id) = match holder {
            PolicyHolder::Team(id) => {
                sqlx::query!(
                    "UPDATE teams SET allowed_search_tools = $2, version = version + 1, updated_at = now()
                      WHERE id = $1",
                    to_uuid(id.ulid()),
                    after
                )
                .execute(&mut *tx)
                .await
                .map_err(db)?;
                ("team", id.to_string())
            }
            PolicyHolder::Project(id) => {
                sqlx::query!(
                    "UPDATE projects SET allowed_search_tools = $2, version = version + 1, updated_at = now()
                      WHERE id = $1",
                    to_uuid(id.ulid()),
                    after
                )
                .execute(&mut *tx)
                .await
                .map_err(db)?;
                ("project", id.to_string())
            }
            PolicyHolder::User(id) => {
                sqlx::query!(
                    "UPDATE users SET allowed_search_tools = $2, version = version + 1, updated_at = now()
                      WHERE id = $1",
                    to_uuid(id.ulid()),
                    after
                )
                .execute(&mut *tx)
                .await
                .map_err(db)?;
                ("user", id.to_string())
            }
        };
        bump_scope(&mut tx, current.org).await?;
        let what = Audited {
            action: "search_tools.allowance_set",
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
        .map_err(db)?;
        tx.commit().await.map_err(db)
    }

    async fn deny_by_default(&self, org: OrgId) -> Result<Option<bool>, SearchRepoError> {
        sqlx::query_scalar!(
            "SELECT search_tool_deny_by_default FROM organizations
              WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(org.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)
    }

    async fn set_deny_by_default(
        &self,
        entry: &AuditEntry,
        org: OrgId,
        value: bool,
    ) -> Result<(), SearchRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let before = sqlx::query_scalar!(
            "SELECT search_tool_deny_by_default FROM organizations
              WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            to_uuid(org.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(SearchRepoError::NotFound)?;
        sqlx::query!(
            "UPDATE organizations SET search_tool_deny_by_default = $2, version = version + 1,
                    updated_at = now()
              WHERE id = $1",
            to_uuid(org.ulid()),
            value
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        bump_scope(&mut tx, Some(org)).await?;
        let what = Audited {
            action: "search_tools.deny_by_default_set",
            target_kind: "organization",
            target_id: org.to_string(),
            org: Some(org),
            team: None,
        };
        write_audit_details(
            &mut tx,
            entry,
            what,
            &json!({"before": before, "after": value}),
        )
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)
    }
}
