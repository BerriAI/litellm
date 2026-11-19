//! The agent registry in PostgreSQL (design §8.23.7): rows, grants and the kill switch audit.
//! Every write bumps the configuration revision of the agent's scope and records its audit entry
//! with the outbox event in the same transaction.

use std::collections::BTreeMap;

use litellm_domain::ids::{AgentId, CredentialId, GrantId, OrgId, ProjectId, TeamId, UserId};
use litellm_domain::platform::agent::kill_switch::KillSwitchConfig;
use litellm_domain::platform::agent::price::AgentPrice;
use litellm_domain::platform::agent::record::{
    Agent, AgentSpec, CardVersion, ExecutionMode, Publicity,
};
use litellm_ports::config::{ConfigScope, Grantee};
use litellm_ports::platform::{
    AgentGrant, AgentRepo, AgentRepoError, AgentScope, SearchModelError, SearchModelSource,
};
use litellm_ports::tenancy::AuditEntry;
use serde_json::{Value, json};
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, grantee_columns, lock_live_grantee, write_audit_details};

const NAME_INDEX: &str = "agents_owner_name_live";

#[derive(Debug, Clone)]
pub struct PgAgentRepo {
    pool: PgPool,
}

impl PgAgentRepo {
    pub fn new(pools: &PgPools) -> PgAgentRepo {
        PgAgentRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> AgentRepoError {
    AgentRepoError::Db(error.to_string())
}

fn write_error(error: sqlx::Error) -> AgentRepoError {
    let classified =
        error
            .as_database_error()
            .and_then(|d| match (d.code().as_deref(), d.constraint()) {
                (Some("23505"), Some(NAME_INDEX)) => Some(AgentRepoError::DuplicateName),
                (Some("23503"), _) => Some(AgentRepoError::DanglingReference),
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

async fn bump_scope(conn: &mut PgConnection, owner: Option<OrgId>) -> Result<(), AgentRepoError> {
    bump(conn, &scope_of(owner)).await.map(|_| ()).map_err(db)
}

async fn audit(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    action: &str,
    agent: AgentId,
    owner: Option<OrgId>,
    details: &Value,
) -> Result<(), AgentRepoError> {
    let what = Audited {
        action,
        target_kind: "agent",
        target_id: agent.to_string(),
        org: owner,
        team: None,
    };
    write_audit_details(conn, entry, what, details)
        .await
        .map_err(db)
}

struct AgentDbRow {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    card: Value,
    card_version: String,
    backend_kind: String,
    backend_url: Option<String>,
    credential_id: Option<Uuid>,
    static_headers: Value,
    passthrough_headers: Vec<String>,
    kill_switch: Option<Value>,
    enabled: bool,
    execution_mode: String,
    price: Option<Value>,
    require_trace_id: bool,
    guardrails: Vec<String>,
    limit_policy: Option<Value>,
    visibility: String,
    identity_managed: bool,
    created_by_user_id: Option<Uuid>,
    created_us: i64,
    updated_us: i64,
    version: i64,
}

fn parsed<T: std::str::FromStr>(column: &str, text: &str) -> Result<T, AgentRepoError> {
    text.parse()
        .map_err(|_| db(format!("unreadable {column} value")))
}

fn decoded<T: serde::de::DeserializeOwned>(
    column: &str,
    value: Value,
) -> Result<T, AgentRepoError> {
    serde_json::from_value(value).map_err(|_| db(format!("unreadable {column} value")))
}

impl AgentDbRow {
    fn into_agent(self) -> Result<Agent, AgentRepoError> {
        let static_headers: BTreeMap<String, String> =
            decoded("static_headers", self.static_headers)?;
        let kill_switch: Option<KillSwitchConfig> = self
            .kill_switch
            .map(|value| decoded("kill_switch", value))
            .transpose()?;
        let price: Option<AgentPrice> = self
            .price
            .map(|value| decoded("price", value))
            .transpose()?;
        Ok(Agent {
            id: AgentId::new(from_uuid(self.id)),
            spec: AgentSpec {
                owner_org: self.owner_org.map(|org| OrgId::new(from_uuid(org))),
                name: self.name,
                card: self.card,
                card_version: parsed::<CardVersion>("card_version", &self.card_version)?,
                backend_kind: self.backend_kind,
                backend_url: self.backend_url,
                credential_id: self
                    .credential_id
                    .map(|id| CredentialId::new(from_uuid(id))),
                static_headers,
                passthrough_headers: self.passthrough_headers,
                kill_switch,
                enabled: self.enabled,
                execution_mode: parsed::<ExecutionMode>("execution_mode", &self.execution_mode)?,
                price,
                require_trace_id: self.require_trace_id,
                guardrails: self.guardrails,
                limit_policy: self.limit_policy,
            },
            visibility: parsed::<Publicity>("visibility", &self.visibility)?,
            identity_managed: self.identity_managed,
            created_by: self.created_by_user_id.map(|id| UserId::new(from_uuid(id))),
            created_at: ts_from_micros(self.created_us).map_err(db)?,
            updated_at: ts_from_micros(self.updated_us).map_err(db)?,
            version: u64::try_from(self.version).map_err(db)?,
        })
    }
}

struct Encoded {
    static_headers: Value,
    kill_switch: Option<Value>,
    price: Option<Value>,
}

fn encode(spec: &AgentSpec) -> Result<Encoded, AgentRepoError> {
    Ok(Encoded {
        static_headers: serde_json::to_value(&spec.static_headers).map_err(db)?,
        kill_switch: spec
            .kill_switch
            .as_ref()
            .map(serde_json::to_value)
            .transpose()
            .map_err(db)?,
        price: spec
            .price
            .as_ref()
            .map(serde_json::to_value)
            .transpose()
            .map_err(db)?,
    })
}

fn version_i64(version: u64) -> Result<i64, AgentRepoError> {
    i64::try_from(version).map_err(db)
}

async fn fetch_agent(
    conn: &mut PgConnection,
    id: AgentId,
) -> Result<Option<Agent>, AgentRepoError> {
    let row = sqlx::query_as!(
        AgentDbRow,
        r#"SELECT id, owner_org, name, card, card_version, backend_kind, backend_url, credential_id,
                  static_headers, passthrough_headers, kill_switch, enabled, execution_mode, price,
                  require_trace_id, guardrails, limit_policy, visibility, identity_managed,
                  created_by_user_id,
                  (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                  (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                  version
             FROM agents WHERE id = $1 AND deleted_at IS NULL"#,
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    row.map(AgentDbRow::into_agent).transpose()
}

async fn conflict_or_missing(
    conn: &mut PgConnection,
    id: AgentId,
) -> Result<AgentRepoError, AgentRepoError> {
    let live = sqlx::query_scalar!(
        "SELECT id FROM agents WHERE id = $1 AND deleted_at IS NULL",
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    Ok(if live.is_some() {
        AgentRepoError::VersionConflict
    } else {
        AgentRepoError::NotFound
    })
}

async fn live_owner(conn: &mut PgConnection, id: AgentId) -> Result<Option<OrgId>, AgentRepoError> {
    sqlx::query_scalar!(
        "SELECT owner_org FROM agents WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .map(|owner| owner.map(|org| OrgId::new(from_uuid(org))))
    .ok_or(AgentRepoError::NotFound)
}

impl AgentRepo for PgAgentRepo {
    async fn create(
        &self,
        entry: &AuditEntry,
        id: AgentId,
        spec: &AgentSpec,
        created_by: Option<UserId>,
    ) -> Result<Agent, AgentRepoError> {
        let encoded = encode(spec)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!(
            "INSERT INTO agents (id, owner_org, name, card, card_version, backend_kind, backend_url,
                                 credential_id, static_headers, passthrough_headers, kill_switch,
                                 enabled, execution_mode, price, require_trace_id, guardrails,
                                 limit_policy, created_by_user_id)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18)",
            to_uuid(id.ulid()),
            org_uuid(spec.owner_org),
            spec.name,
            spec.card,
            spec.card_version.as_str(),
            spec.backend_kind,
            spec.backend_url,
            spec.credential_id.map(|c| to_uuid(c.ulid())),
            encoded.static_headers,
            &spec.passthrough_headers,
            encoded.kill_switch,
            spec.enabled,
            spec.execution_mode.as_str(),
            encoded.price,
            spec.require_trace_id,
            &spec.guardrails,
            spec.limit_policy,
            created_by.map(|u| to_uuid(u.ulid()))
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        bump_scope(&mut tx, spec.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "agent.create",
            id,
            spec.owner_org,
            &json!({}),
        )
        .await?;
        let agent = fetch_agent(&mut tx, id)
            .await?
            .ok_or(AgentRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(agent)
    }

    async fn get(&self, id: AgentId) -> Result<Option<Agent>, AgentRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_agent(&mut conn, id).await
    }

    async fn list_all(&self) -> Result<Vec<Agent>, AgentRepoError> {
        let rows = sqlx::query_as!(
            AgentDbRow,
            r#"SELECT id, owner_org, name, card, card_version, backend_kind, backend_url,
                      credential_id, static_headers, passthrough_headers, kill_switch, enabled,
                      execution_mode, price, require_trace_id, guardrails, limit_policy,
                      visibility, identity_managed, created_by_user_id,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM agents WHERE deleted_at IS NULL ORDER BY id"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(AgentDbRow::into_agent).collect()
    }

    async fn list_visible(&self, scope: AgentScope) -> Result<Vec<Agent>, AgentRepoError> {
        let rows = sqlx::query_as!(
            AgentDbRow,
            r#"SELECT a.id, a.owner_org, a.name, a.card, a.card_version, a.backend_kind,
                      a.backend_url, a.credential_id, a.static_headers, a.passthrough_headers,
                      a.kill_switch, a.enabled, a.execution_mode, a.price, a.require_trace_id,
                      a.guardrails, a.limit_policy, a.visibility, a.identity_managed,
                      a.created_by_user_id,
                      (extract(epoch from a.created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from a.updated_at) * 1000000)::bigint AS "updated_us!",
                      a.version
                 FROM agents a
                WHERE a.deleted_at IS NULL
                  AND (a.owner_org = $1
                       OR (a.owner_org IS NULL
                           AND (EXISTS (SELECT 1 FROM grants g
                                         WHERE g.agent_id = a.id
                                           AND (g.org_id = $1 OR g.team_id = $2 OR g.project_id = $3))
                                OR EXISTS (SELECT 1 FROM grants g
                                             JOIN access_group_members m
                                               ON m.access_group_id = g.access_group_id
                                            WHERE m.agent_id = a.id
                                              AND (g.org_id = $1 OR g.team_id = $2
                                                   OR g.project_id = $3)))))
                ORDER BY a.id"#,
            to_uuid(scope.org.ulid()),
            scope.team.map(|t| to_uuid(t.ulid())),
            scope.project.map(|p| to_uuid(p.ulid()))
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(AgentDbRow::into_agent).collect()
    }

    async fn update(
        &self,
        entry: &AuditEntry,
        id: AgentId,
        expected_version: u64,
        spec: &AgentSpec,
    ) -> Result<u64, AgentRepoError> {
        let encoded = encode(spec)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let row = sqlx::query_scalar!(
            "UPDATE agents SET name = $4, card = $5, card_version = $6, backend_kind = $7,
                    backend_url = $8, credential_id = $9, static_headers = $10,
                    passthrough_headers = $11, kill_switch = $12, enabled = $13,
                    execution_mode = $14, price = $15, require_trace_id = $16, guardrails = $17,
                    limit_policy = $18, version = version + 1, updated_at = now()
              WHERE id = $1 AND version = $2 AND deleted_at IS NULL
                AND owner_org IS NOT DISTINCT FROM $3
          RETURNING version",
            to_uuid(id.ulid()),
            version_i64(expected_version)?,
            org_uuid(spec.owner_org),
            spec.name,
            spec.card,
            spec.card_version.as_str(),
            spec.backend_kind,
            spec.backend_url,
            spec.credential_id.map(|c| to_uuid(c.ulid())),
            encoded.static_headers,
            &spec.passthrough_headers,
            encoded.kill_switch,
            spec.enabled,
            spec.execution_mode.as_str(),
            encoded.price,
            spec.require_trace_id,
            &spec.guardrails,
            spec.limit_policy
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?;
        let Some(version) = row else {
            return Err(conflict_or_missing(&mut tx, id).await?);
        };
        bump_scope(&mut tx, spec.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "agent.update",
            id,
            spec.owner_org,
            &json!({}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        u64::try_from(version).map_err(db)
    }

    async fn make_public(
        &self,
        entry: &AuditEntry,
        id: AgentId,
        expected_version: u64,
    ) -> Result<u64, AgentRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let row = sqlx::query_scalar!(
            "UPDATE agents SET visibility = 'public', public = true, version = version + 1,
                    updated_at = now()
              WHERE id = $1 AND version = $2 AND deleted_at IS NULL AND owner_org IS NULL
          RETURNING version",
            to_uuid(id.ulid()),
            version_i64(expected_version)?
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let Some(version) = row else {
            return Err(conflict_or_missing(&mut tx, id).await?);
        };
        bump_scope(&mut tx, None).await?;
        audit(&mut tx, entry, "agent.make_public", id, None, &json!({})).await?;
        tx.commit().await.map_err(db)?;
        u64::try_from(version).map_err(db)
    }

    async fn delete(&self, entry: &AuditEntry, id: AgentId) -> Result<(), AgentRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let owner = live_owner(&mut tx, id).await?;
        let uuid = to_uuid(id.ulid());
        sqlx::query!("DELETE FROM grants WHERE agent_id = $1", uuid)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        sqlx::query!("DELETE FROM access_group_members WHERE agent_id = $1", uuid)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        sqlx::query!(
            "UPDATE agent_identities SET active = false, revision = revision + 1
              WHERE agent_id = $1",
            uuid
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        sqlx::query!(
            "INSERT INTO retired_agents (original_agent_id) VALUES ($1) ON CONFLICT DO NOTHING",
            uuid
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        sqlx::query!(
            "UPDATE agents SET deleted_at = now(), updated_at = now(), enabled = false,
                    version = version + 1
              WHERE id = $1",
            uuid
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        bump_scope(&mut tx, owner).await?;
        audit(&mut tx, entry, "agent.delete", id, owner, &json!({})).await?;
        tx.commit().await.map_err(db)
    }

    async fn record_kill_switch(
        &self,
        entry: &AuditEntry,
        id: AgentId,
        details: &Value,
        disable: bool,
    ) -> Result<(), AgentRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let owner = live_owner(&mut tx, id).await?;
        if disable {
            sqlx::query!(
                "UPDATE agents SET enabled = false, version = version + 1, updated_at = now()
                  WHERE id = $1",
                to_uuid(id.ulid())
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
            bump_scope(&mut tx, owner).await?;
        }
        audit(
            &mut tx,
            entry,
            "agent.kill_switch_fired",
            id,
            owner,
            details,
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn grant(
        &self,
        entry: &AuditEntry,
        id: GrantId,
        agent: AgentId,
        grantee: Grantee,
        created_by: UserId,
    ) -> Result<(), AgentRepoError> {
        let (org, team, project) = grantee_columns(grantee);
        let mut tx = self.pool.begin().await.map_err(db)?;
        let live = lock_live_grantee(&mut tx, grantee).await.map_err(db)?;
        let owner = live_owner(&mut tx, agent).await?;
        if !live {
            return Err(AgentRepoError::NotFound);
        }
        let grantee_org = sqlx::query_scalar!(
            r#"INSERT INTO grants (id, agent_id, org_id, team_id, project_id, created_by_user_id)
               VALUES ($1, $2, $3, $4, $5, $6)
               RETURNING COALESCE(org_id, (SELECT t.org_id FROM teams t WHERE t.id = team_id),
                                  (SELECT p.org_id FROM projects p WHERE p.id = project_id))
                         AS "org!""#,
            to_uuid(id.ulid()),
            to_uuid(agent.ulid()),
            org,
            team,
            project,
            to_uuid(created_by.ulid())
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_error)?;
        let grantee_org = OrgId::new(from_uuid(grantee_org));
        if owner.is_some_and(|owner| owner != grantee_org) {
            return Err(AgentRepoError::NotFound);
        }
        bump_scope(&mut tx, Some(grantee_org)).await?;
        audit(
            &mut tx,
            entry,
            "agent.grant",
            agent,
            owner,
            &json!({"grant": id.to_string()}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn revoke_grant(
        &self,
        entry: &AuditEntry,
        agent: AgentId,
        id: GrantId,
    ) -> Result<(), AgentRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let owner = live_owner(&mut tx, agent).await?;
        let grantee_org = sqlx::query_scalar!(
            r#"DELETE FROM grants WHERE id = $1 AND agent_id = $2
               RETURNING COALESCE(org_id, (SELECT t.org_id FROM teams t WHERE t.id = team_id),
                                  (SELECT p.org_id FROM projects p WHERE p.id = project_id))
                         AS "org!""#,
            to_uuid(id.ulid()),
            to_uuid(agent.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(AgentRepoError::NotFound)?;
        bump_scope(&mut tx, Some(OrgId::new(from_uuid(grantee_org)))).await?;
        audit(
            &mut tx,
            entry,
            "agent.grant_revoke",
            agent,
            owner,
            &json!({"grant": id.to_string()}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn grants(&self, agent: AgentId) -> Result<Vec<AgentGrant>, AgentRepoError> {
        let rows = sqlx::query!(
            r#"SELECT g.id, g.org_id, g.team_id, g.project_id,
                      COALESCE(g.org_id, t.org_id, p.org_id) AS "grantee_org!"
                 FROM grants g
                 LEFT JOIN teams t ON t.id = g.team_id
                 LEFT JOIN projects p ON p.id = g.project_id
                WHERE g.agent_id = $1 ORDER BY g.id"#,
            to_uuid(agent.ulid())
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
                Ok(AgentGrant {
                    id: GrantId::new(from_uuid(row.id)),
                    grantee,
                    org: OrgId::new(from_uuid(row.grantee_org)),
                })
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct PgSearchModels {
    pool: PgPool,
}

impl PgSearchModels {
    pub fn new(pools: &PgPools) -> PgSearchModels {
        PgSearchModels {
            pool: pools.admin().clone(),
        }
    }
}

impl SearchModelSource for PgSearchModels {
    async fn embedding_model(&self, org: OrgId) -> Result<Option<String>, SearchModelError> {
        let row = sqlx::query_scalar!(
            "SELECT skill_search_embedding_model FROM organizations
              WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(org.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(|error| SearchModelError(error.to_string()))?;
        Ok(row.flatten())
    }
}
