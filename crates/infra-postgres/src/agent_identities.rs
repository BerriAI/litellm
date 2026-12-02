//! The identity check's reads of the agent registry (design §8.23.7): an agent with its binding,
//! the verified subjects, and the record that an identity authenticated.

use litellm_domain::ids::{AgentId, OrgId};
use litellm_domain::platform::agent::identity::IdentityBinding;
use litellm_domain::platform::agent::record::ExecutionMode;
use litellm_ports::agent_identity::{AgentIdentityError, AgentIdentityRepo, ManagedAgentRow};
use sqlx::PgPool;

use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;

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
}

fn db(error: impl std::fmt::Display) -> AgentIdentityError {
    AgentIdentityError::Db(error.to_string())
}

impl AgentIdentityRepo for PgAgentIdentityRepo {
    async fn agent(&self, id: AgentId) -> Result<Option<ManagedAgentRow>, AgentIdentityError> {
        let row = sqlx::query!(
            r#"SELECT a.owner_org, a.enabled, a.execution_mode, a.identity_managed,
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
