//! Per-user upstream credentials: BYOK keys, authorization code tokens and per-user variables
//! (design §8.10.8 step 7, §8.10.9).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use litellm_domain::ids::{McpServerId, UserId};
use litellm_domain::mcp::auth::UpstreamAuth;
use litellm_domain::mcp::variable::{McpVariable, Resolved, VarScope, merge};
use litellm_ports::mcp::{
    CredentialInvalidation, CredentialUser, NewUserCredential, StoredUserVariables,
    UpstreamCredentialStore, UserCredentialError, UserCredentialKind, UserOAuth, UserOAuthError,
    UserVariableStore,
};
use litellm_util::secret::SecretValue;
use moka::future::Cache;
use url::Url;

const MAX_BYOK_KEY_LEN: usize = 8192;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("the setup base url cannot carry a path")]
pub struct InvalidSetupBase;

/// Where the user completes what is missing: the connection page of the gateway.
#[derive(Debug, Clone)]
pub struct SetupLinks {
    base: Url,
}

impl SetupLinks {
    pub fn new(base: Url) -> Result<SetupLinks, InvalidSetupBase> {
        if base.cannot_be_a_base() {
            return Err(InvalidSetupBase);
        }
        Ok(SetupLinks { base })
    }

    fn link(&self, segments: &[&str], server: McpServerId) -> Url {
        let mut url = self.base.clone();
        if let Ok(mut path) = url.path_segments_mut() {
            path.pop_if_empty().extend(segments);
        }
        url.query_pairs_mut()
            .append_pair("server", &server.to_string());
        url
    }

    fn authorize(&self, server: McpServerId) -> Url {
        self.link(&["authorize", "flow"], server)
    }

    fn connect(&self, server: McpServerId) -> Url {
        self.link(&["connect"], server)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CredentialConfig {
    pub variable_ttl: Duration,
    pub variable_capacity: u64,
}

/// What the service needs to know about one server: its authentication variant, its declared
/// variables and the values of its `global` ones.
#[derive(Debug, Clone, Copy)]
pub struct ServerCredentials<'a> {
    pub id: McpServerId,
    pub auth: &'a UpstreamAuth,
    pub variables: &'a [McpVariable],
    pub global_values: &'a Resolved,
}

#[derive(Debug)]
pub enum TokenOutcome {
    Token(SecretValue),
    NeedsAuthorization { url: Url },
    NeedsVariables { names: Vec<String>, setup_url: Url },
    NeedsByok { setup_url: Url },
    /// The server has no per-user credential and every variable it needs is set.
    NoUserCredential,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingVars {
    pub server: McpServerId,
    pub names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CredError {
    #[error("the upstream identity is not the gateway user")]
    PrincipalMismatch,
    #[error("the upstream identity could not be verified")]
    IdentityUnverified,
    #[error("the server does not take a user supplied key")]
    NotByok,
    #[error("the key is empty, too long or contains control characters")]
    InvalidKey,
    #[error("`{0}` is not a variable the server declares for users")]
    UndeclaredVariable(String),
    #[error("the credential store, the oauth client or the invalidation channel is unavailable")]
    Unavailable,
}

fn store_failure(error: UserCredentialError) -> CredError {
    match error {
        UserCredentialError::Unreadable | UserCredentialError::Db(_) => CredError::Unavailable,
    }
}

fn user_variables<'a>(server: &ServerCredentials<'a>) -> impl Iterator<Item = &'a McpVariable> {
    server
        .variables
        .iter()
        .filter(|var| var.scope == VarScope::User)
}

pub struct UserCredentialService<S, V, A, I> {
    credentials: S,
    variables: V,
    oauth: A,
    invalidation: I,
    links: SetupLinks,
    cache: Cache<(UserId, McpServerId), Arc<StoredUserVariables>>,
    epoch: AtomicU64,
}

impl<S, V, A, I> std::fmt::Debug for UserCredentialService<S, V, A, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UserCredentialService(..)")
    }
}

impl<S, V, A, I> UserCredentialService<S, V, A, I>
where
    S: UpstreamCredentialStore,
    V: UserVariableStore,
    A: UserOAuth,
    I: CredentialInvalidation,
{
    pub fn new(
        credentials: S,
        variables: V,
        oauth: A,
        invalidation: I,
        links: SetupLinks,
        config: CredentialConfig,
    ) -> UserCredentialService<S, V, A, I> {
        UserCredentialService {
            credentials,
            variables,
            oauth,
            invalidation,
            links,
            cache: Cache::builder()
                .time_to_live(config.variable_ttl)
                .max_capacity(config.variable_capacity)
                .build(),
            epoch: AtomicU64::new(0),
        }
    }

    /// Drops the cached variables of one pair. Called for every change notification, including
    /// the ones this instance published.
    pub async fn evict(&self, user: UserId, server: McpServerId) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        self.cache.invalidate(&(user, server)).await;
    }

    pub async fn get_token(
        &self,
        user: &CredentialUser,
        server: &ServerCredentials<'_>,
    ) -> Result<TokenOutcome, CredError> {
        let missing = self.missing_variables(user, server).await?;
        if !missing.is_empty() {
            return Ok(TokenOutcome::NeedsVariables {
                names: missing,
                setup_url: self.links.connect(server.id),
            });
        }
        match server.auth {
            UpstreamAuth::Byok { .. } => self.byok_token(user, server.id).await,
            UpstreamAuth::Oauth2AuthorizationCode { .. } => {
                self.oauth_token(user, server.id).await
            }
            _ => Ok(TokenOutcome::NoUserCredential),
        }
    }

    /// The values to interpolate for `user`: non-empty global values first, then the user's own
    /// for variables still declared `user`.
    pub async fn resolve_variables(
        &self,
        user: &CredentialUser,
        server: &ServerCredentials<'_>,
    ) -> Result<Resolved, CredError> {
        let own = if user_variables(server).next().is_some() {
            self.user_values(user, server.id).await?
        } else {
            Resolved::new()
        };
        Ok(merge(server.global_values, &own, server.variables))
    }

    pub async fn variable_status(
        &self,
        user: &CredentialUser,
        servers: &[ServerCredentials<'_>],
    ) -> Result<Vec<MissingVars>, CredError> {
        let mut out = Vec::new();
        for server in servers {
            let names = self.missing_variables(user, server).await?;
            if !names.is_empty() {
                out.push(MissingVars {
                    server: server.id,
                    names,
                });
            }
        }
        Ok(out)
    }

    pub async fn store_byok(
        &self,
        user: &CredentialUser,
        server: &ServerCredentials<'_>,
        key: SecretValue,
    ) -> Result<(), CredError> {
        if !matches!(server.auth, UpstreamAuth::Byok { .. }) {
            return Err(CredError::NotByok);
        }
        let text = key.expose();
        if text.is_empty() || text.len() > MAX_BYOK_KEY_LEN || text.chars().any(char::is_control) {
            return Err(CredError::InvalidKey);
        }
        self.credentials
            .put(&NewUserCredential {
                user: user.id,
                org: user.org,
                server: server.id,
                kind: UserCredentialKind::ApiKey,
                secret: key,
                expires_at: None,
                scopes: Vec::new(),
                issuer: None,
                subject: None,
                binding_proof: None,
            })
            .await
            .map_err(store_failure)?;
        self.changed(user, server.id).await
    }

    /// Removes the user's key or authorization for the server. A failing invalidation is
    /// reported although the row is gone, so the caller retries until every cache is dropped.
    pub async fn revoke(
        &self,
        user: &CredentialUser,
        server: McpServerId,
    ) -> Result<(), CredError> {
        for kind in [UserCredentialKind::ApiKey, UserCredentialKind::OAuth] {
            self.credentials
                .delete(user.id, server, kind)
                .await
                .map_err(store_failure)?;
        }
        self.changed(user, server).await
    }

    /// Replaces the user's variables. Only names the server declares for users are accepted, and
    /// an empty value means unset.
    pub async fn store_variables(
        &self,
        user: &CredentialUser,
        server: &ServerCredentials<'_>,
        values: Resolved,
    ) -> Result<(), CredError> {
        if let Some(name) = values
            .keys()
            .find(|name| user_variables(server).all(|var| &var.name != *name))
        {
            return Err(CredError::UndeclaredVariable(name.clone()));
        }
        let kept: Resolved = values
            .into_iter()
            .filter(|(_, value)| !value.expose().is_empty())
            .collect();
        if kept.is_empty() {
            self.variables
                .delete(user.id, server.id)
                .await
                .map_err(store_failure)?;
        } else {
            self.variables
                .put(user.id, user.org, server.id, &kept)
                .await
                .map_err(store_failure)?;
        }
        self.changed(user, server.id).await
    }

    pub async fn clear_variables(
        &self,
        user: &CredentialUser,
        server: McpServerId,
    ) -> Result<(), CredError> {
        self.variables
            .delete(user.id, server)
            .await
            .map_err(store_failure)?;
        self.changed(user, server).await
    }

    async fn changed(&self, user: &CredentialUser, server: McpServerId) -> Result<(), CredError> {
        self.evict(user.id, server).await;
        self.invalidation
            .invalidate(user.id, server)
            .await
            .map_err(|_| CredError::Unavailable)
    }

    async fn missing_variables(
        &self,
        user: &CredentialUser,
        server: &ServerCredentials<'_>,
    ) -> Result<Vec<String>, CredError> {
        let resolved = self.resolve_variables(user, server).await?;
        Ok(user_variables(server)
            .filter(|var| !resolved.contains_key(&var.name))
            .map(|var| var.name.clone())
            .collect())
    }

    async fn user_values(
        &self,
        user: &CredentialUser,
        server: McpServerId,
    ) -> Result<Resolved, CredError> {
        let key = (user.id, server);
        if let Some(hit) = self.cache.get(&key).await {
            return Ok(hit.values.clone());
        }
        let epoch = self.epoch.load(Ordering::SeqCst);
        let stored = match self.variables.get(user.id, server).await {
            Ok(stored) => stored,
            Err(UserCredentialError::Unreadable) => None,
            Err(UserCredentialError::Db(_)) => return Err(CredError::Unavailable),
        };
        let Some(stored) = stored else {
            return Ok(Resolved::new());
        };
        let values = stored.values.clone();
        if self.epoch.load(Ordering::SeqCst) == epoch {
            self.cache.insert(key, Arc::new(stored)).await;
            if self.epoch.load(Ordering::SeqCst) != epoch {
                self.cache.invalidate(&key).await;
            }
        }
        Ok(values)
    }

    async fn byok_token(
        &self,
        user: &CredentialUser,
        server: McpServerId,
    ) -> Result<TokenOutcome, CredError> {
        match self
            .credentials
            .get(user.id, server, UserCredentialKind::ApiKey)
            .await
        {
            Ok(Some(stored)) => Ok(TokenOutcome::Token(stored.secret)),
            Ok(None) | Err(UserCredentialError::Unreadable) => Ok(TokenOutcome::NeedsByok {
                setup_url: self.links.connect(server),
            }),
            Err(UserCredentialError::Db(_)) => Err(CredError::Unavailable),
        }
    }

    async fn oauth_token(
        &self,
        user: &CredentialUser,
        server: McpServerId,
    ) -> Result<TokenOutcome, CredError> {
        match self.oauth.token(user, server).await {
            Ok(token) => Ok(TokenOutcome::Token(token)),
            Err(UserOAuthError::ReauthorizationRequired) => Ok(TokenOutcome::NeedsAuthorization {
                url: self.links.authorize(server),
            }),
            Err(UserOAuthError::PrincipalMismatch) => Err(CredError::PrincipalMismatch),
            Err(UserOAuthError::IdentityUnverified) => Err(CredError::IdentityUnverified),
            Err(UserOAuthError::Unavailable) => Err(CredError::Unavailable),
        }
    }
}
