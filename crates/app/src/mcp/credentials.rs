//! Per-user upstream credentials: BYOK keys, authorization code tokens and per-user variables
//! (design §8.10.8 step 7, §8.10.9).

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{IdentityProviderId, McpServerId, UserId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::mcp::auth::{SubjectSource, UpstreamAuth};
use litellm_domain::mcp::server::McpServerDef;
use litellm_domain::mcp::variable::{McpVariable, Resolved, VarScope, merge};
use litellm_ports::clock::Clock;
use litellm_ports::mcp::{
    AssertionRenewer, CredentialInvalidation, CredentialUser, CredentialUsers, IdJagDirectory,
    LoginCapture, LoginCaptureSink, LoginIdpKinds, NewUserCredential, RenewError, SsoAssertion,
    SsoAssertionStore, StoredSsoAssertion, StoredUserVariables, SubjectToken, TOKEN_TYPE_ID_TOKEN,
    TOKEN_TYPE_REFRESH_TOKEN, TokenLock, UpstreamCredentialStore, UserCredentialError,
    UserCredentialKind, UserOAuth, UserOAuthError, UserVariableStore,
};
use litellm_ports::tenancy::AuditEntry;
use litellm_util::secret::SecretValue;
use moka::future::Cache;
use url::Url;

use crate::license::{RuntimeDecision, RuntimeGate};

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
    NeedsAuthorization {
        url: Url,
    },
    NeedsVariables {
        names: Vec<String>,
        setup_url: Url,
    },
    NeedsByok {
        setup_url: Url,
    },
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
    #[error("a key rotation is in progress")]
    KekRotating,
}

fn store_failure(error: UserCredentialError) -> CredError {
    match error {
        UserCredentialError::StaleKek => CredError::KekRotating,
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
            UpstreamAuth::Oauth2AuthorizationCode { .. } => self.oauth_token(user, server.id).await,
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
        audit: &AuditEntry,
    ) -> Result<(), CredError> {
        if !matches!(server.auth, UpstreamAuth::Byok { .. }) {
            return Err(CredError::NotByok);
        }
        let text = key.expose();
        if text.is_empty() || text.len() > MAX_BYOK_KEY_LEN || text.chars().any(char::is_control) {
            return Err(CredError::InvalidKey);
        }
        self.credentials
            .put(
                &NewUserCredential {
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
                },
                audit,
            )
            .await
            .map_err(store_failure)?;
        self.changed(user, server.id).await
    }

    /// Removes the user's key or authorization for the server. A failing invalidation is
    /// reported although the row is gone, so the caller retries until every cache is dropped.
    /// `audit` mints one audit entry per removed credential kind: each is its own `audit_log` row.
    pub async fn revoke(
        &self,
        user: &CredentialUser,
        server: McpServerId,
        audit: &impl Fn() -> AuditEntry,
    ) -> Result<(), CredError> {
        for kind in [UserCredentialKind::ApiKey, UserCredentialKind::OAuth] {
            self.credentials
                .delete(user.id, server, kind, &audit())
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
        audit: &AuditEntry,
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
                .delete(user.id, server.id, audit)
                .await
                .map_err(store_failure)?;
        } else {
            self.variables
                .put(user.id, user.org, server.id, &kept, audit)
                .await
                .map_err(store_failure)?;
        }
        self.changed(user, server.id).await
    }

    pub async fn clear_variables(
        &self,
        user: &CredentialUser,
        server: McpServerId,
        audit: &AuditEntry,
    ) -> Result<(), CredError> {
        self.variables
            .delete(user.id, server, audit)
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
            Err(UserCredentialError::StaleKek) => return Err(CredError::KekRotating),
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
            Err(UserCredentialError::StaleKek) => Err(CredError::KekRotating),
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

/// The calling user's own delegated OAuth token for one MCP server, read through the MCP
/// per-user credential store (`mcp_user_credentials`) for a provider whose calls carry it (design
/// §7.3.5, user ruling 28 of 2026-12-04: microsoft_365_copilot). `None` when the user has not
/// authorized the server or must authorize it again; the store is never bypassed.
pub trait DelegatedTokens: Send + Sync {
    fn delegated<'a>(
        &'a self,
        user: UserId,
        server: McpServerId,
    ) -> BoxFuture<'a, Result<Option<SecretValue>, CredError>>;
}

/// [`DelegatedTokens`] over the per-user credential service and the user directory.
pub struct UserDelegatedTokens<S, V, A, I, U> {
    service: Arc<UserCredentialService<S, V, A, I>>,
    users: U,
}

impl<S, V, A, I, U> UserDelegatedTokens<S, V, A, I, U> {
    pub fn new(service: Arc<UserCredentialService<S, V, A, I>>, users: U) -> Self {
        UserDelegatedTokens { service, users }
    }
}

impl<S, V, A, I, U> DelegatedTokens for UserDelegatedTokens<S, V, A, I, U>
where
    S: UpstreamCredentialStore,
    V: UserVariableStore,
    A: UserOAuth,
    I: CredentialInvalidation,
    U: CredentialUsers,
{
    fn delegated<'a>(
        &'a self,
        user: UserId,
        server: McpServerId,
    ) -> BoxFuture<'a, Result<Option<SecretValue>, CredError>> {
        Box::pin(async move {
            let Some(user) = self
                .users
                .resolve(user)
                .await
                .map_err(|_| CredError::Unavailable)?
            else {
                return Ok(None);
            };
            match self.service.oauth_token(&user, server).await? {
                TokenOutcome::Token(token) => Ok(Some(token)),
                _ => Ok(None),
            }
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AssertionConfig {
    pub renew_lead: Duration,
    pub lock_ttl: Duration,
    pub lock_poll: Duration,
    pub wait: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum AssertionError {
    #[error("no usable login assertion is stored for the user")]
    Missing,
    #[error("the assertion store or the identity provider is unavailable")]
    Unavailable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreOutcome {
    Stored,
    NoIdJagServer,
}

fn assertion_store_failure(error: UserCredentialError) -> AssertionError {
    match error {
        UserCredentialError::Unreadable => AssertionError::Missing,
        UserCredentialError::StaleKek | UserCredentialError::Db(_) => AssertionError::Unavailable,
    }
}

/// Login assertions of users, kept only while an ID-JAG server could use them and renewed with the
/// IdP refresh token shortly before the id token expires. Only the user an assertion was issued
/// to can read it: rows are addressed by (user, identity provider).
pub struct SsoAssertions<S, R, L, D> {
    store: S,
    renewer: R,
    lock: L,
    directory: D,
    clock: Arc<dyn Clock>,
    cfg: AssertionConfig,
}

impl<S, R, L, D> SsoAssertions<S, R, L, D>
where
    S: SsoAssertionStore,
    R: AssertionRenewer,
    L: TokenLock,
    D: IdJagDirectory,
{
    pub fn new(
        store: S,
        renewer: R,
        lock: L,
        directory: D,
        clock: Arc<dyn Clock>,
        cfg: AssertionConfig,
    ) -> SsoAssertions<S, R, L, D> {
        SsoAssertions {
            store,
            renewer,
            lock,
            directory,
            clock,
            cfg,
        }
    }

    pub async fn store(
        &self,
        user: &CredentialUser,
        idp: IdentityProviderId,
        assertion: SsoAssertion,
    ) -> Result<StoreOutcome, AssertionError> {
        if !self.directory.exists_for(user.org) {
            return Ok(StoreOutcome::NoIdJagServer);
        }
        self.store
            .put(&StoredSsoAssertion {
                user: user.id,
                org: user.org,
                idp,
                assertion,
            })
            .await
            .map_err(assertion_store_failure)?;
        Ok(StoreOutcome::Stored)
    }

    pub async fn get(
        &self,
        user: UserId,
        idp: IdentityProviderId,
    ) -> Result<SsoAssertion, AssertionError> {
        let name = format!("sso:{user}:{idp}");
        let deadline = tokio::time::Instant::now() + self.cfg.wait;
        loop {
            let stored = self.read(user, idp).await?;
            if self.is_fresh(&stored.assertion) {
                return Ok(stored.assertion);
            }
            let Some(refresh) = stored.assertion.refresh_token.clone() else {
                return self.still_valid(stored.assertion);
            };
            match self.lock.try_acquire(&name, self.cfg.lock_ttl).await {
                Err(_) => return Err(AssertionError::Unavailable),
                Ok(Some(holder)) => {
                    let outcome = self.renew_locked(user, idp, &refresh).await;
                    if self.lock.release(&name, &holder).await.is_err() {
                        tracing::warn!(
                            "assertion renewal lock could not be released, it expires on its own"
                        );
                    }
                    return outcome;
                }
                Ok(None) if tokio::time::Instant::now() >= deadline => {
                    return Err(AssertionError::Unavailable);
                }
                Ok(None) => tokio::time::sleep(self.cfg.lock_poll).await,
            }
        }
    }

    async fn read(
        &self,
        user: UserId,
        idp: IdentityProviderId,
    ) -> Result<StoredSsoAssertion, AssertionError> {
        self.store
            .get(user, idp)
            .await
            .map_err(assertion_store_failure)?
            .ok_or(AssertionError::Missing)
    }

    fn is_fresh(&self, assertion: &SsoAssertion) -> bool {
        let lead = jiff::SignedDuration::try_from(self.cfg.renew_lead).unwrap_or_default();
        assertion
            .expires_at
            .checked_sub(lead)
            .is_ok_and(|renew_at| renew_at > self.clock.now())
    }

    fn still_valid(&self, assertion: SsoAssertion) -> Result<SsoAssertion, AssertionError> {
        if assertion.expires_at > self.clock.now() {
            Ok(assertion)
        } else {
            Err(AssertionError::Missing)
        }
    }

    async fn renew_locked(
        &self,
        user: UserId,
        idp: IdentityProviderId,
        refresh: &SecretValue,
    ) -> Result<SsoAssertion, AssertionError> {
        let current = self.read(user, idp).await?;
        if self.is_fresh(&current.assertion) {
            return Ok(current.assertion);
        }
        match self.renewer.renew(idp, refresh).await {
            Ok(mut renewed) => {
                renewed.refresh_token = renewed
                    .refresh_token
                    .or_else(|| current.assertion.refresh_token.clone());
                self.store
                    .put(&StoredSsoAssertion {
                        assertion: renewed.clone(),
                        ..current
                    })
                    .await
                    .map_err(assertion_store_failure)?;
                Ok(renewed)
            }
            Err(RenewError::Rejected) => {
                self.store
                    .delete(user, idp)
                    .await
                    .map_err(assertion_store_failure)?;
                Err(AssertionError::Missing)
            }
            Err(RenewError::Unavailable) => self
                .still_valid(current.assertion)
                .map_err(|_| AssertionError::Unavailable),
        }
    }
}

/// Stores the IdP tokens of a completed login for the user who logged in. A failure is logged and
/// never fails the login.
pub struct LoginAssertionCapture<S, R, L, D, U> {
    assertions: Arc<SsoAssertions<S, R, L, D>>,
    users: U,
}

impl<S, R, L, D, U> LoginAssertionCapture<S, R, L, D, U> {
    pub fn new(
        assertions: Arc<SsoAssertions<S, R, L, D>>,
        users: U,
    ) -> LoginAssertionCapture<S, R, L, D, U> {
        LoginAssertionCapture { assertions, users }
    }
}

impl<S, R, L, D, U> LoginCaptureSink for LoginAssertionCapture<S, R, L, D, U>
where
    S: SsoAssertionStore + 'static,
    R: AssertionRenewer + 'static,
    L: TokenLock + 'static,
    D: IdJagDirectory + 'static,
    U: CredentialUsers + 'static,
{
    fn capture<'a>(&'a self, login: LoginCapture) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let user = match self.users.resolve(login.user).await {
                Ok(Some(user)) => user,
                Ok(None) => return,
                Err(error) => {
                    tracing::warn!(%error, "login assertion not kept: the user could not be resolved");
                    return;
                }
            };
            let assertion = SsoAssertion {
                subject_token: login.tokens.id_token,
                refresh_token: login.tokens.refresh_token,
                expires_at: login.tokens.expires_at,
            };
            if let Err(error) = self
                .assertions
                .store(&user, login.provider, assertion)
                .await
            {
                tracing::warn!(%error, "login assertion not kept");
            }
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SubjectError {
    #[error("the token exchange feature is not licensed")]
    LicenseRequired,
    #[error("there is no subject token to exchange")]
    MissingSubject,
    #[error("the assertion store or the identity provider is unavailable")]
    Unavailable,
    #[error("the server does not authenticate with a token exchange")]
    NotExchange,
    #[error("the caller logged in through SAML, which issues no refresh token")]
    SamlLogin,
    #[error(
        "an IdP login is needed: the caller has no login identity provider, so no stored \
         assertion can be used"
    )]
    NoLoginProvider,
}

#[derive(Debug, Clone, Copy)]
pub struct SubjectRequest<'a> {
    pub server_id: McpServerId,
    pub server: &'a McpServerDef,
    pub user: UserId,
    pub idp: Option<IdentityProviderId>,
    pub downstream: Option<&'a SecretValue>,
}

/// Decides which subject token an upstream token exchange presents, after the license gate.
pub struct SubjectService<G, S, R, L, D> {
    gate: G,
    assertions: Arc<SsoAssertions<S, R, L, D>>,
    kinds: Arc<dyn LoginIdpKinds>,
}

fn is_exchange(auth: &UpstreamAuth) -> bool {
    matches!(
        auth,
        UpstreamAuth::Oauth2TokenExchange { .. } | UpstreamAuth::Oauth2IdJag { .. }
    )
}

impl<G, S, R, L, D> SubjectService<G, S, R, L, D>
where
    G: RuntimeGate,
    S: SsoAssertionStore,
    R: AssertionRenewer,
    L: TokenLock,
    D: IdJagDirectory,
{
    pub fn new(
        gate: G,
        assertions: Arc<SsoAssertions<S, R, L, D>>,
        kinds: Arc<dyn LoginIdpKinds>,
    ) -> SubjectService<G, S, R, L, D> {
        SubjectService {
            gate,
            assertions,
            kinds,
        }
    }

    /// Servers that do not exchange tokens are never affected by the license.
    pub fn ensure_licensed(
        &self,
        server_id: McpServerId,
        server: &McpServerDef,
    ) -> Result<(), SubjectError> {
        if !is_exchange(&server.auth) {
            return Ok(());
        }
        let scope = format!("mcp_server:{server_id}");
        match self.gate.runtime(FeatureId::McpIdpTokenExchange, &scope) {
            RuntimeDecision::Allowed => Ok(()),
            RuntimeDecision::Skip | RuntimeDecision::Block => Err(SubjectError::LicenseRequired),
        }
    }

    pub async fn subject(
        &self,
        request: &SubjectRequest<'_>,
    ) -> Result<SubjectToken, SubjectError> {
        self.ensure_licensed(request.server_id, request.server)?;
        match &request.server.auth {
            UpstreamAuth::Oauth2TokenExchange {
                subject_token_type, ..
            } => match request.downstream {
                Some(token) => Ok(subject_of(token.clone(), subject_token_type)),
                None => self.stored_subject(request, false).await,
            },
            UpstreamAuth::Oauth2IdJag { subject_source, .. } => match subject_source {
                SubjectSource::DownstreamToken => request
                    .downstream
                    .map(|token| subject_of(token.clone(), TOKEN_TYPE_ID_TOKEN))
                    .ok_or(SubjectError::MissingSubject),
                SubjectSource::StoredAssertion => self.stored_subject(request, false).await,
                SubjectSource::RefreshToken => {
                    if request.idp.is_some_and(|idp| self.kinds.is_saml(idp)) {
                        return Err(SubjectError::SamlLogin);
                    }
                    self.stored_subject(request, true).await
                }
            },
            _ => Err(SubjectError::NotExchange),
        }
    }

    async fn stored_subject(
        &self,
        request: &SubjectRequest<'_>,
        refresh: bool,
    ) -> Result<SubjectToken, SubjectError> {
        let idp = request.idp.ok_or(SubjectError::NoLoginProvider)?;
        let assertion =
            self.assertions
                .get(request.user, idp)
                .await
                .map_err(|error| match error {
                    AssertionError::Missing => SubjectError::MissingSubject,
                    AssertionError::Unavailable => SubjectError::Unavailable,
                })?;
        if refresh {
            return assertion
                .refresh_token
                .map(|token| subject_of(token, TOKEN_TYPE_REFRESH_TOKEN))
                .ok_or(SubjectError::MissingSubject);
        }
        Ok(subject_of(assertion.subject_token, TOKEN_TYPE_ID_TOKEN))
    }
}

fn subject_of(value: SecretValue, token_type: &str) -> SubjectToken {
    SubjectToken {
        value,
        token_type: token_type.to_owned(),
    }
}

/// What credential resolution needs of the per-user store: the token of the caller's own
/// credential and the variables the caller set.
pub trait UserUpstream: Send + Sync {
    fn token(
        &self,
        user: &CredentialUser,
        server: &ServerCredentials<'_>,
    ) -> impl Future<Output = Result<TokenOutcome, CredError>> + Send;

    fn variables(
        &self,
        user: &CredentialUser,
        server: &ServerCredentials<'_>,
    ) -> impl Future<Output = Result<Resolved, CredError>> + Send;
}

impl<S, V, A, I> UserUpstream for UserCredentialService<S, V, A, I>
where
    S: UpstreamCredentialStore,
    V: UserVariableStore,
    A: UserOAuth,
    I: CredentialInvalidation,
{
    fn token(
        &self,
        user: &CredentialUser,
        server: &ServerCredentials<'_>,
    ) -> impl Future<Output = Result<TokenOutcome, CredError>> + Send {
        self.get_token(user, server)
    }

    fn variables(
        &self,
        user: &CredentialUser,
        server: &ServerCredentials<'_>,
    ) -> impl Future<Output = Result<Resolved, CredError>> + Send {
        self.resolve_variables(user, server)
    }
}

/// The subject token an upstream token exchange presents.
pub trait ExchangeSubjects: Send + Sync {
    fn subject(
        &self,
        request: &SubjectRequest<'_>,
    ) -> impl Future<Output = Result<SubjectToken, SubjectError>> + Send;
}

impl<G, S, R, L, D> ExchangeSubjects for SubjectService<G, S, R, L, D>
where
    G: RuntimeGate,
    S: SsoAssertionStore,
    R: AssertionRenewer,
    L: TokenLock,
    D: IdJagDirectory,
{
    fn subject(
        &self,
        request: &SubjectRequest<'_>,
    ) -> impl Future<Output = Result<SubjectToken, SubjectError>> + Send {
        SubjectService::subject(self, request)
    }
}
