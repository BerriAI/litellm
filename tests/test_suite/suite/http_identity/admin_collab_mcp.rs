//! What the audit samples of the per-user MCP credentials and variables need on the sample rig:
//! the routes of a user's own credentials (the real use cases over real PostgreSQL and Redis, the
//! organization data key sealing every value) and the rows no route writes (a user variable a
//! server declares, an OAuth credential a browser authorization would store).
//!
//! The upstream OAuth side of a user credential is not exercised here, so the token source is the
//! one that always asks the user to authorize again; no sample reads a token.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use litellm_api_http::admin::extract::AdminAuthority;
use litellm_api_http::admin::mcp_me;
use litellm_api_http::session::PublicEdge;
use litellm_app::UlidGen;
use litellm_app::config::SnapshotHandle;
use litellm_app::mcp::credentials::{CredentialConfig, SetupLinks, UserCredentialService};
use litellm_app::mcp::me::CredentialAdminService;
use litellm_domain::ids::{McpServerId, UserId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::mcp_catalog::PgMcpCatalogRepo;
use litellm_infra_postgres::mcp_credentials::{PgUpstreamCredentials, PgUserVariables};
use litellm_infra_postgres::mcp_directory::PgMcpDirectory;
use litellm_infra_postgres::mcp_servers::PgMcpServerRepo;
use litellm_infra_postgres::mcp_user_directory::PgCredentialUsers;
use litellm_infra_redis::{KeySpace, RedisCredentialInvalidation};
use litellm_ports::mcp::{CredentialUser, UserOAuth, UserOAuthError};
use litellm_util::secret::SecretValue;
use ulid::Ulid;
use url::Url;

use super::Base;
use super::admin_collab::org_sealer;
use super::admin_identity::AdminRig;

/// A user OAuth token source that holds no token: every user must authorize again.
#[derive(Clone)]
struct NoUserOAuth;

impl UserOAuth for NoUserOAuth {
    async fn token(
        &self,
        _: &CredentialUser,
        _: McpServerId,
    ) -> Result<SecretValue, UserOAuthError> {
        Err(UserOAuthError::ReauthorizationRequired)
    }
}

/// The routes of a user's own MCP credentials and variables and of the administrators' view of
/// other users' credentials, as the gateway wires them: one credential service whose writes drop
/// the cached copies over Redis, sealing under the organization's data key.
pub(super) fn routes<Au: AdminAuthority>(
    base: &Base,
    snapshot: SnapshotHandle,
    auth: Au,
    edge: PublicEdge,
) -> Router {
    let links = SetupLinks::new(
        Url::parse("https://gw.example.test/").expect("the setup base address is a URL"),
    )
    .expect("the setup base address is an https URL");
    let user_credentials = Arc::new(UserCredentialService::new(
        PgUpstreamCredentials::new(&base.pools, org_sealer(base, snapshot.clone())),
        PgUserVariables::new(&base.pools, org_sealer(base, snapshot.clone())),
        NoUserOAuth,
        RedisCredentialInvalidation::new(
            base.client.clone(),
            KeySpace::new(base.redis.prefix()),
        ),
        links,
        CredentialConfig {
            variable_ttl: Duration::from_secs(300),
            variable_capacity: 100,
        },
    ));
    let credential_admin = Arc::new(CredentialAdminService::new(
        user_credentials,
        PgUpstreamCredentials::new(&base.pools, org_sealer(base, snapshot)),
        PgCredentialUsers::new(&base.pools),
        PgMcpDirectory::new(&base.pools),
        PgMcpServerRepo::new(&base.pools),
        PgMcpCatalogRepo::new(&base.pools),
        UlidGen,
    ));
    mcp_me::router(auth, credential_admin, edge)
}

/// The id a variable holds, as the type the seed needs it as.
fn captured<T: std::str::FromStr>(
    vars: &BTreeMap<String, String>,
    name: &str,
) -> Result<T, String> {
    vars.get(name)
        .ok_or_else(|| format!("`${{{name}}}` was never captured"))?
        .parse()
        .map_err(|_| format!("`${{{name}}}` is not an id of the kind the seed needs"))
}

/// The rows of the per-user credential samples that no management route writes. `None` for a name
/// this module does not own.
///
/// - `mcp_user_variable_declaration`: the server `${mcpcred_byok}` declares the user variable
///   `region`
/// - `mcp_user_oauth_credential`: the default administrator (`${oa_user}`) holds an OAuth
///   credential for the server `${mcpcred_oauth}`, as a completed browser authorization leaves it
/// - `mcp_user_api_key_credential`: the same user holds a key for `${mcpcred_byok}`
///
/// A removal never opens a sealed value, so the stored credential holds placeholder bytes.
pub(super) async fn seed(
    rig: &AdminRig,
    name: &str,
    vars: &mut BTreeMap<String, String>,
) -> Option<Result<(), String>> {
    match name {
        "mcp_user_variable_declaration" => Some(declare_variable(rig, vars).await),
        "mcp_user_oauth_credential" => {
            Some(store_placeholder(rig, vars, "mcpcred_oauth", "oauth").await)
        }
        "mcp_user_api_key_credential" => {
            Some(store_placeholder(rig, vars, "mcpcred_byok", "api_key").await)
        }
        _ => None,
    }
}

async fn declare_variable(rig: &AdminRig, vars: &BTreeMap<String, String>) -> Result<(), String> {
    let server: McpServerId = captured(vars, "mcpcred_byok")?;
    sqlx::query!(
        r#"UPDATE mcp_servers
              SET variables = '[{"name":"region","scope":"user","secret":false,"description":"the upstream region"}]'::jsonb
            WHERE id = $1"#,
        to_uuid(server.ulid())
    )
    .execute(&rig.base.pool)
    .await
    .map(|_| ())
    .map_err(|error| error.to_string())
}

async fn store_placeholder(
    rig: &AdminRig,
    vars: &BTreeMap<String, String>,
    server_var: &str,
    kind: &str,
) -> Result<(), String> {
    let user: UserId = captured(vars, "oa_user")?;
    let server: McpServerId = captured(vars, server_var)?;
    sqlx::query!(
        "INSERT INTO mcp_user_credentials (id, user_id, org_id, server_id, kind, ciphertext, dek_wrapped)
         VALUES ($1, $2, $3, $4, $5, decode('00', 'hex'), decode('00', 'hex'))",
        to_uuid(Ulid::new()),
        to_uuid(user.ulid()),
        to_uuid(rig.base.org.ulid()),
        to_uuid(server.ulid()),
        kind
    )
    .execute(&rig.base.pool)
    .await
    .map(|_| ())
    .map_err(|error| error.to_string())
}
