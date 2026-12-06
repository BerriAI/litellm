//! The identity check's reads of the agent registry (design §8.23.7): an agent with its binding,
//! the verified subjects, and the record that an identity authenticated.

use futures_util::future::BoxFuture;
use litellm_domain::ids::{AgentId, OrgId, TeamId, UserId};
use litellm_domain::platform::agent::identity::IdentityBinding;
use litellm_domain::platform::agent::record::ExecutionMode;
use litellm_ports::agent_identity::{
    AgentIdentityAdminRepo, AgentIdentityError, AgentIdentityRepo, BindingDraft, BindingWriteError,
    ManagedAgentRow, VerifiedSubjectLogin, VerifiedSubjectSink,
};
use litellm_ports::config::ConfigScope;
use litellm_ports::tenancy::AuditEntry;
use sqlx::{PgConnection, PgPool};

use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, write_audit_details};

#[derive(Debug, Clone)]
pub struct PgAgentIdentityRepo {
    pool: PgPool,
}

impl PgAgentIdentityRepo {
    pub fn new(pools: &PgPools) -> PgAgentIdentityRepo {
        PgAgentIdentityRepo {
            pool: pools.admission().clone(),
        }
    }

    /// The repository of the management API, which writes through the admin pool.
    pub fn admin(pools: &PgPools) -> PgAgentIdentityRepo {
        PgAgentIdentityRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> AgentIdentityError {
    AgentIdentityError::Db(error.to_string())
}

impl AgentIdentityRepo for PgAgentIdentityRepo {
    async fn agent(&self, id: AgentId) -> Result<Option<ManagedAgentRow>, AgentIdentityError> {
        let row = sqlx::query!(
            r#"SELECT a.owner_org, a.owner_team, a.owner_user, a.enabled, a.execution_mode,
                      a.identity_managed,
                      i.active AS "active?", i.issuer AS "issuer?", i.tenant_id AS "tenant_id?",
                      i.client_id AS "client_id?", i.service_principal_id,
                      i.required_roles AS "required_roles?", i.required_scopes AS "required_scopes?",
                      i.revision AS "revision?"
                 FROM agents a LEFT JOIN agent_identities i ON i.agent_id = a.id
                WHERE a.id = $1 AND a.deleted_at IS NULL"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        let Some(r) = row else { return Ok(None) };
        let mode = match r.execution_mode.as_str() {
            "autonomous" => ExecutionMode::Autonomous,
            "delegated" => ExecutionMode::Delegated,
            other => return Err(db(format!("execution_mode {other}"))),
        };
        let binding = match (
            r.active,
            r.issuer,
            r.tenant_id,
            r.client_id,
            r.required_roles,
            r.required_scopes,
            r.revision,
        ) {
            (
                Some(active),
                Some(issuer),
                Some(tenant_id),
                Some(client_id),
                Some(roles),
                Some(scopes),
                Some(revision),
            ) => Some(IdentityBinding {
                active,
                issuer,
                tenant_id,
                client_id,
                service_principal_id: r.service_principal_id,
                required_roles: roles.into_iter().collect(),
                required_scopes: scopes.into_iter().collect(),
                revision,
            }),
            _ => None,
        };
        Ok(Some(ManagedAgentRow {
            id,
            owner: r.owner_org.map(|o| OrgId::new(from_uuid(o))),
            owner_team: r.owner_team.map(|t| TeamId::new(from_uuid(t))),
            owner_user: r.owner_user.map(|u| UserId::new(from_uuid(u))),
            enabled: r.enabled,
            mode,
            identity_managed: r.identity_managed,
            binding,
        }))
    }

    async fn agent_of_application(
        &self,
        issuer: &str,
        tenant_id: &str,
        client_id: &str,
    ) -> Result<Option<AgentId>, AgentIdentityError> {
        let row = sqlx::query_scalar!(
            "SELECT i.agent_id FROM agent_identities i JOIN agents a ON a.id = i.agent_id
              WHERE i.issuer = $1 AND i.tenant_id = $2 AND i.client_id = $3
                AND i.active AND a.deleted_at IS NULL",
            issuer,
            tenant_id,
            client_id
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(row.map(|id| AgentId::new(from_uuid(id))))
    }

    async fn verified_subject(
        &self,
        issuer: &str,
        tenant_id: &str,
        oid: &str,
    ) -> Result<bool, AgentIdentityError> {
        sqlx::query_scalar!(
            r#"SELECT EXISTS (SELECT 1 FROM verified_subjects
                               WHERE issuer = $1 AND tenant_id = $2 AND oid = $3
                                 AND user_id IS NOT NULL) AS "known!""#,
            issuer,
            tenant_id,
            oid
        )
        .fetch_one(&self.pool)
        .await
        .map_err(db)
    }

    async fn touch_authenticated(
        &self,
        id: AgentId,
        revision: i64,
    ) -> Result<(), AgentIdentityError> {
        sqlx::query!(
            "UPDATE agent_identities SET last_authenticated_at = now()
              WHERE agent_id = $1 AND revision = $2",
            to_uuid(id.ulid()),
            revision
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(())
    }
}

fn write_db(error: impl std::fmt::Display) -> BindingWriteError {
    BindingWriteError::Db(error.to_string())
}

fn write_error(error: sqlx::Error) -> BindingWriteError {
    match &error {
        sqlx::Error::Database(d) if d.is_unique_violation() => BindingWriteError::Duplicate,
        _ => write_db(error),
    }
}

fn scope_of(owner: Option<OrgId>) -> ConfigScope {
    owner.map_or(ConfigScope::Global, ConfigScope::Org)
}

/// The application the agent was bound to, recorded as retired (once).
async fn retire(conn: &mut PgConnection, agent: AgentId) -> Result<(), BindingWriteError> {
    sqlx::query!(
        "INSERT INTO retired_agent_identities (id, agent_id, provider, issuer, tenant_id, client_id)
         SELECT $2, agent_id, provider, issuer, tenant_id, client_id
           FROM agent_identities WHERE agent_id = $1
         ON CONFLICT (provider, tenant_id, client_id) DO NOTHING",
        to_uuid(agent.ulid()),
        to_uuid(ulid::Ulid::new())
    )
    .execute(conn)
    .await
    .map_err(write_db)?;
    Ok(())
}

async fn audit_and_bump(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    action: &'static str,
    agent: AgentId,
    owner: Option<OrgId>,
) -> Result<(), BindingWriteError> {
    write_audit_details(
        conn,
        audit,
        Audited {
            action,
            target_kind: "agent",
            target_id: agent.to_string(),
            org: owner,
            team: None,
        },
        &serde_json::json!({}),
    )
    .await
    .map_err(write_db)?;
    bump(conn, &scope_of(owner)).await.map_err(write_db)?;
    Ok(())
}

impl AgentIdentityAdminRepo for PgAgentIdentityRepo {
    async fn bind(
        &self,
        audit: &AuditEntry,
        agent: AgentId,
        owner: Option<OrgId>,
        draft: &BindingDraft,
    ) -> Result<i64, BindingWriteError> {
        let id = to_uuid(agent.ulid());
        let mut tx = self.pool.begin().await.map_err(write_db)?;
        sqlx::query_scalar!(
            "SELECT id FROM agents WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_db)?
        .ok_or(BindingWriteError::NotFound)?;
        let replaced = sqlx::query_scalar!(
            r#"SELECT (provider, tenant_id, client_id) IS DISTINCT FROM ($2::text, $3::text, $4::text) AS "replaced!"
                 FROM agent_identities WHERE agent_id = $1"#,
            id,
            draft.provider,
            draft.tenant_id,
            draft.client_id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_db)?;
        if replaced == Some(true) {
            retire(&mut tx, agent).await?;
        }
        let revision = sqlx::query_scalar!(
            r#"INSERT INTO agent_identities
                 (agent_id, active, provider, issuer, tenant_id, client_id, service_principal_id,
                  required_roles, required_scopes)
               VALUES ($1, true, $2, $3, $4, $5, $6, $7, $8)
               ON CONFLICT (agent_id) DO UPDATE SET
                 active = true, provider = EXCLUDED.provider, issuer = EXCLUDED.issuer,
                 tenant_id = EXCLUDED.tenant_id, client_id = EXCLUDED.client_id,
                 service_principal_id = EXCLUDED.service_principal_id,
                 required_roles = EXCLUDED.required_roles,
                 required_scopes = EXCLUDED.required_scopes,
                 revision = agent_identities.revision + 1, last_authenticated_at = NULL
               RETURNING revision"#,
            id,
            draft.provider,
            draft.issuer,
            draft.tenant_id,
            draft.client_id,
            draft.service_principal_id,
            &draft.required_roles,
            &draft.required_scopes
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_error)?;
        sqlx::query!(
            "UPDATE agents SET identity_managed = true, updated_at = now() WHERE id = $1",
            id
        )
        .execute(&mut *tx)
        .await
        .map_err(write_db)?;
        audit_and_bump(&mut tx, audit, "agent.identity.bind", agent, owner).await?;
        tx.commit().await.map_err(write_db)?;
        Ok(revision)
    }

    async fn unbind(
        &self,
        audit: &AuditEntry,
        agent: AgentId,
        owner: Option<OrgId>,
    ) -> Result<(), BindingWriteError> {
        let id = to_uuid(agent.ulid());
        let mut tx = self.pool.begin().await.map_err(write_db)?;
        retire(&mut tx, agent).await?;
        let touched = sqlx::query!(
            "UPDATE agent_identities SET active = false, revision = revision + 1,
                    last_authenticated_at = NULL
              WHERE agent_id = $1",
            id
        )
        .execute(&mut *tx)
        .await
        .map_err(write_db)?
        .rows_affected();
        if touched == 0 {
            return Err(BindingWriteError::NotFound);
        }
        sqlx::query!(
            "UPDATE agents SET enabled = false, updated_at = now() WHERE id = $1",
            id
        )
        .execute(&mut *tx)
        .await
        .map_err(write_db)?;
        audit_and_bump(&mut tx, audit, "agent.identity.unbind", agent, owner).await?;
        tx.commit().await.map_err(write_db)
    }
}

impl VerifiedSubjectSink for PgAgentIdentityRepo {
    fn register<'a>(&'a self, login: VerifiedSubjectLogin) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            // The first user an object id is linked to keeps it: another account that arrives
            // with the same object id only refreshes nothing.
            let written = sqlx::query!(
                "INSERT INTO verified_subjects (id, issuer, tenant_id, oid, kind, user_id, verified_via)
                 VALUES ($1, $2, $3, $4, 'human', $5, 'sso_interactive')
                 ON CONFLICT (issuer, tenant_id, oid) DO UPDATE SET verified_at = now()
                   WHERE verified_subjects.user_id IS NOT DISTINCT FROM EXCLUDED.user_id",
                to_uuid(ulid::Ulid::new()),
                login.issuer,
                login.tenant_id,
                login.oid,
                to_uuid(login.user.ulid())
            )
            .execute(&self.pool)
            .await;
            if let Err(error) = written {
                tracing::error!(%error, "a verified subject could not be recorded");
            }
        })
    }
}
