//! What the MCP management plane reads about users and about the servers it may publish: the roles
//! users hold now (for `authz::owner_reach`) and the global servers marked for the public registry.

use std::collections::BTreeMap;

use litellm_domain::authz::RoleGrant;
use litellm_domain::ids::{OrgId, UserId};
use litellm_ports::mcp::{DirectoryError, PublicServer, PublicServers, UserRoles};
use sqlx::PgPool;

use crate::identity::user_grants;
use crate::ids::to_uuid;
use crate::pools::PgPools;

#[derive(Debug, Clone)]
pub struct PgMcpDirectory {
    pool: PgPool,
}

impl PgMcpDirectory {
    pub fn new(pools: &PgPools) -> PgMcpDirectory {
        PgMcpDirectory {
            pool: pools.admin().clone(),
        }
    }
}

fn failed(error: impl std::fmt::Display) -> DirectoryError {
    DirectoryError(error.to_string())
}

impl UserRoles for PgMcpDirectory {
    async fn held(
        &self,
        users: &[UserId],
    ) -> Result<BTreeMap<UserId, Vec<(RoleGrant, Option<OrgId>)>>, DirectoryError> {
        let mut conn = self.pool.acquire().await.map_err(failed)?;
        let mut out = BTreeMap::new();
        for user in users {
            let exists = sqlx::query_scalar!(
                r#"SELECT EXISTS (SELECT 1 FROM users WHERE id = $1) AS "exists!""#,
                to_uuid(user.ulid())
            )
            .fetch_one(&mut *conn)
            .await
            .map_err(failed)?;
            if exists {
                let held = user_grants(&mut conn, to_uuid(user.ulid()))
                    .await
                    .map_err(failed)?;
                out.insert(*user, held);
            }
        }
        Ok(out)
    }
}

impl PublicServers for PgMcpDirectory {
    async fn list(&self) -> Result<Vec<PublicServer>, DirectoryError> {
        let rows = sqlx::query!(
            r#"SELECT name AS "name!", description
                 FROM mcp_servers
                WHERE owner_org IS NULL AND public_listing AND network_exposure = 'public'
                  AND approval_status = 'active' AND deleted_at IS NULL
                ORDER BY name"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(failed)?;
        Ok(rows
            .into_iter()
            .map(|row| PublicServer {
                name: row.name,
                description: row.description,
            })
            .collect())
    }
}
