//! Reads the per-user credential flows of the MCP gateway need (design §8.10.9): the gateway user
//! behind a user id, and the upstream OAuth client a server is registered as.

use std::fmt;

use litellm_domain::ids::{CredentialId, McpServerId, OrgId, UserId};
use litellm_domain::mcp::auth::ClientAuthMethod;
use litellm_ports::mcp::{
    CredentialUser, CredentialUsers, UpstreamOAuthClient, UpstreamOAuthClients, UserCredentialError,
};
use sqlx::PgPool;
use url::Url;

use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;

fn db(e: impl fmt::Display) -> UserCredentialError {
    UserCredentialError::Db(e.to_string())
}

/// Resolves a user id to the user's home organization and email. Only an active user with a home
/// organization resolves: a disabled or deactivated user has no usable upstream credential, and a
/// user without a home organization has no organization key to open one with.
#[derive(Clone)]
pub struct PgCredentialUsers {
    pool: PgPool,
}

impl PgCredentialUsers {
    pub fn new(pools: &PgPools) -> PgCredentialUsers {
        PgCredentialUsers {
            pool: pools.admission().clone(),
        }
    }
}

impl fmt::Debug for PgCredentialUsers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PgCredentialUsers(..)")
    }
}

impl CredentialUsers for PgCredentialUsers {
    async fn resolve(&self, user: UserId) -> Result<Option<CredentialUser>, UserCredentialError> {
        let row = sqlx::query!(
            r#"SELECT home_org_id, email
                 FROM users
                WHERE id = $1 AND status = 'active' AND home_org_id IS NOT NULL"#,
            to_uuid(user.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(row.and_then(|row| {
            Some(CredentialUser {
                id: user,
                org: OrgId::new(from_uuid(row.home_org_id?)),
                email: Some(row.email),
            })
        }))
    }
}

/// Reads `mcp_oauth_clients` through the client the server row names.
#[derive(Clone)]
pub struct PgUpstreamOAuthClients {
    pool: PgPool,
}

impl PgUpstreamOAuthClients {
    pub fn new(pools: &PgPools) -> PgUpstreamOAuthClients {
        PgUpstreamOAuthClients {
            pool: pools.admission().clone(),
        }
    }
}

impl fmt::Debug for PgUpstreamOAuthClients {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PgUpstreamOAuthClients(..)")
    }
}

impl UpstreamOAuthClients for PgUpstreamOAuthClients {
    async fn for_server(
        &self,
        server: McpServerId,
    ) -> Result<Option<UpstreamOAuthClient>, UserCredentialError> {
        let row = sqlx::query!(
            r#"SELECT c.issuer, c.client_id, c.credential_id, c.redirect_uris, c.token_endpoint_auth_method
                 FROM mcp_servers s
                 JOIN mcp_oauth_clients c ON c.id = s.oauth_client_id
                WHERE s.id = $1 AND s.deleted_at IS NULL
                  AND (c.expires_at IS NULL OR c.expires_at > now())"#,
            to_uuid(server.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        let Some(row) = row else {
            return Ok(None);
        };
        let issuer = Url::parse(&row.issuer).map_err(|_| UserCredentialError::Unreadable)?;
        Ok(Some(UpstreamOAuthClient {
            issuer,
            client_id: row.client_id,
            credential_id: row.credential_id.map(|id| CredentialId::new(from_uuid(id))),
            redirect_uris: row.redirect_uris,
            auth_method: ClientAuthMethod::registered(&row.token_endpoint_auth_method)
                .ok_or(UserCredentialError::Unreadable)?,
        }))
    }
}
