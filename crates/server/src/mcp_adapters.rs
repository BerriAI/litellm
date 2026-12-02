//! Production implementations of the ports the MCP credential stack is generic over (design
//! §8.10.9, plan P7 Tasks 13b, 18c and 40, E-ASM-11): the pieces that join an application service
//! to the infrastructure of the identity side, the configuration snapshot or the session
//! management, and so belong to no single infrastructure crate.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};

use litellm_api_http::mcp::legacy::LegacySessions;
use litellm_app::config::SnapshotHandle;
use litellm_app::identity::directory::IdentityDirectory;
use litellm_app::mcp::credentials::{ServerCredentials, TokenOutcome, UserUpstream};
use litellm_app::mcp::jobs::{DiscoveryOutcome, McpServerSource, OauthDiscovery};
use litellm_app::mcp::server_credentials::{ServerSecret, ServerSecrets};
use litellm_app::oauth::authorize::{BridgedGrant, UpstreamAuthError};
use litellm_domain::identity::provider::ProviderConfig;
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::{IdentityProviderId, McpServerId, OrgId};
use litellm_domain::mcp::auth::{ClientAuthMethod, UpstreamAuth};
use litellm_domain::mcp::session::SessionId;
use litellm_infra_identity::OpenIdClient;
use litellm_infra_mcp::ClientResponseSink;
use litellm_infra_mcp::oauth::{
    AuthorizationCodeClient, ClientCreds, Corroboration, ExchangeError, GatewayUser, OAuthHttp,
    UpstreamGrant, UpstreamOAuth, discover,
};
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_ports::identity::IdpError;
use litellm_ports::mcp::{
    AssertionRenewer, CredentialUser, IdJagDirectory, LegacySender, LoginIdpKinds,
    OAuthClientSecret, RenewError, SsoAssertion, SubjectToken, TokenLock, UpstreamCredentialStore,
    UpstreamOAuthClient, UpstreamOAuthClients, UpstreamTokenError, UpstreamTokens, UserOAuth,
    UserOAuthError,
};
use litellm_ports::oauth::IdTokenVerifier;
use litellm_ports::secrets::{OrgRowSealer, OrgSealError, UserSealed};
use litellm_ports::sessions::FlowStore;
use litellm_util::jws::SigningKey;
use litellm_util::secret::SecretValue;
use serde_json::Value;
use zeroize::Zeroizing;

/// A shared handle that is the port it points to, so one organization sealer, one token client set
/// and one per-user credential service serve every consumer that takes its port by value.
pub(crate) struct Shared<T>(pub(crate) Arc<T>);

impl<T> Clone for Shared<T> {
    fn clone(&self) -> Self {
        Shared(Arc::clone(&self.0))
    }
}

impl<T: OrgRowSealer> OrgRowSealer for Shared<T> {
    fn seal(
        &self,
        org: OrgId,
        aad: &[u8],
        plain: &[u8],
    ) -> impl Future<Output = Result<UserSealed, OrgSealError>> + Send {
        self.0.seal(org, aad, plain)
    }

    fn open(
        &self,
        org: OrgId,
        aad: &[u8],
        sealed: &UserSealed,
    ) -> impl Future<Output = Result<Zeroizing<Vec<u8>>, OrgSealError>> + Send {
        self.0.open(org, aad, sealed)
    }
}

impl<T: UpstreamTokens> UpstreamTokens for Shared<T> {
    fn client_credentials(
        &self,
        server: &litellm_domain::mcp::server::McpServerDef,
        client: &OAuthClientSecret,
    ) -> impl Future<Output = Result<SecretValue, UpstreamTokenError>> + Send {
        self.0.client_credentials(server, client)
    }

    fn exchange(
        &self,
        server: &litellm_domain::mcp::server::McpServerDef,
        subject: &SubjectToken,
        client: Option<&OAuthClientSecret>,
    ) -> impl Future<Output = Result<SecretValue, UpstreamTokenError>> + Send {
        self.0.exchange(server, subject, client)
    }

    fn id_jag(
        &self,
        user: litellm_domain::ids::UserId,
        server_id: McpServerId,
        server: &litellm_domain::mcp::server::McpServerDef,
        subject: &SubjectToken,
        client: &OAuthClientSecret,
    ) -> impl Future<Output = Result<SecretValue, UpstreamTokenError>> + Send {
        self.0.id_jag(user, server_id, server, subject, client)
    }
}

impl<T: UserUpstream> UserUpstream for Shared<T> {
    fn token(
        &self,
        user: &CredentialUser,
        server: &ServerCredentials<'_>,
    ) -> impl Future<Output = Result<TokenOutcome, litellm_app::mcp::credentials::CredError>> + Send
    {
        self.0.token(user, server)
    }

    fn variables(
        &self,
        user: &CredentialUser,
        server: &ServerCredentials<'_>,
    ) -> impl Future<
        Output = Result<
            litellm_domain::mcp::variable::Resolved,
            litellm_app::mcp::credentials::CredError,
        >,
    > + Send {
        self.0.variables(user, server)
    }
}

/// The identity directory, available once the identity side is built. The login capture and the
/// assertion renewer are constructed before it, and no login can complete before the server
/// listens, which is after the cell is filled.
pub(crate) type LateDirectory = Arc<OnceLock<IdentityDirectory<PgIdentityRepo>>>;

/// Whether an identity provider is a SAML one, read from the directory as it stands.
pub(crate) struct DirectoryIdpKinds(pub(crate) LateDirectory);

impl LoginIdpKinds for DirectoryIdpKinds {
    fn is_saml(&self, idp: IdentityProviderId) -> bool {
        self.0
            .get()
            .and_then(|directory| directory.provider(idp))
            .is_some_and(|provider| provider.row.kind == ProviderKind::Saml)
    }
}

/// Whether an active ID-JAG server is visible to an organization: one of its own or a global one.
pub(crate) struct SnapshotIdJagDirectory(pub(crate) SnapshotHandle);

impl IdJagDirectory for SnapshotIdJagDirectory {
    fn exists_for(&self, org: OrgId) -> bool {
        use litellm_domain::mcp::server::ApprovalStatus;
        let snapshot = self.0.load();
        let owned = snapshot
            .orgs
            .get(&org)
            .map(|config| config.mcp.servers.as_slice())
            .unwrap_or_default();
        owned
            .iter()
            .chain(snapshot.global.mcp.servers.iter())
            .any(|row| {
                row.def.approval_status == ApprovalStatus::Active
                    && matches!(row.def.auth, UpstreamAuth::Oauth2IdJag { .. })
            })
    }
}

/// Renews a login assertion at the OIDC provider it was issued by, with the refresh token the
/// provider issued at login. A provider that is not an OIDC one, or is no longer known, cannot
/// renew: the user has to sign in again.
pub(crate) struct OidcAssertionRenewer<C> {
    oidc: OpenIdClient,
    directory: LateDirectory,
    secrets: C,
}

impl<C> OidcAssertionRenewer<C> {
    pub(crate) fn new(
        oidc: OpenIdClient,
        directory: LateDirectory,
        secrets: C,
    ) -> OidcAssertionRenewer<C> {
        OidcAssertionRenewer {
            oidc,
            directory,
            secrets,
        }
    }
}

fn renew_failure(error: &IdpError) -> RenewError {
    match error {
        IdpError::Token | IdpError::IdTokenRejected(_) | IdpError::PolicyViolation => {
            RenewError::Rejected
        }
        IdpError::Discovery | IdpError::Jwks | IdpError::Unavailable => RenewError::Unavailable,
    }
}

impl<C: litellm_ports::identity::OidcCredentials> AssertionRenewer for OidcAssertionRenewer<C> {
    async fn renew(
        &self,
        idp: IdentityProviderId,
        refresh_token: &SecretValue,
    ) -> Result<SsoAssertion, RenewError> {
        let provider = self
            .directory
            .get()
            .and_then(|directory| directory.provider(idp))
            .ok_or(RenewError::Rejected)?;
        let ProviderConfig::Oidc(config) = &provider.config else {
            return Err(RenewError::Rejected);
        };
        let secret = self
            .secrets
            .client_secret(&provider.row)
            .await
            .map_err(|error| renew_failure(&error))?;
        let tokens = self
            .oidc
            .refresh_tokens(&provider.row, config, secret.as_ref(), refresh_token)
            .await
            .map_err(|error| {
                tracing::warn!(provider = %idp, %error, "mcp_login_assertion_renewal_failed");
                renew_failure(&error)
            })?;
        Ok(SsoAssertion {
            subject_token: tokens.id_token,
            refresh_token: tokens.refresh_token,
            expires_at: tokens.expires_at,
        })
    }
}

/// The per-user OAuth of authorization code servers: the registered OAuth client of the server, its
/// secret opened through the server credentials, and the stored token of the user refreshed
/// through [`AuthorizationCodeClient`].
///
/// The token endpoint and the discovery documents are reached through the client's own egress
/// policy (public addresses, direct), whoever owns the server.
pub(crate) struct UserOAuthAdapter<F, V, S, L, C, Sec> {
    client: AuthorizationCodeClient<F, V, S, L>,
    clients: C,
    secrets: Sec,
    snapshot: SnapshotHandle,
}

impl<F, V, S, L, C, Sec> UserOAuthAdapter<F, V, S, L, C, Sec> {
    pub(crate) fn new(
        client: AuthorizationCodeClient<F, V, S, L>,
        clients: C,
        secrets: Sec,
        snapshot: SnapshotHandle,
    ) -> UserOAuthAdapter<F, V, S, L, C, Sec> {
        UserOAuthAdapter {
            client,
            clients,
            secrets,
            snapshot,
        }
    }
}

fn exchange_failure(error: &ExchangeError) -> UserOAuthError {
    match error {
        ExchangeError::ReauthorizationRequired
        | ExchangeError::InvalidState
        | ExchangeError::NotAuthorizationCode => UserOAuthError::ReauthorizationRequired,
        ExchangeError::PrincipalMismatch => UserOAuthError::PrincipalMismatch,
        ExchangeError::IdentityUnverified => UserOAuthError::IdentityUnverified,
        _ => UserOAuthError::Unavailable,
    }
}

fn client_creds(
    registered: &UpstreamOAuthClient,
    secret: ServerSecret,
) -> Result<(ClientCreds, ClientAuthMethod), UserOAuthError> {
    let id = registered.client_id.clone();
    match secret {
        ServerSecret::None => Ok((ClientCreds::new(id, None), ClientAuthMethod::None)),
        ServerSecret::Client { secret, .. } => Ok((
            ClientCreds::new(id, Some(secret)),
            ClientAuthMethod::ClientSecretBasic,
        )),
        ServerSecret::Key(key) => {
            let signing = SigningKey::from_pem(key.pem.expose()).ok_or_else(|| {
                tracing::error!("mcp_oauth_client_key_unreadable");
                UserOAuthError::Unavailable
            })?;
            Ok((
                ClientCreds::with_signing_key(id, Arc::new(signing), key.kid),
                ClientAuthMethod::PrivateKeyJwt,
            ))
        }
        ServerSecret::Value(_) | ServerSecret::Aws(_) => Err(UserOAuthError::Unavailable),
    }
}

impl<F, V, S, L, C, Sec> UserOAuth for UserOAuthAdapter<F, V, S, L, C, Sec>
where
    F: FlowStore,
    V: IdTokenVerifier,
    S: UpstreamCredentialStore,
    L: TokenLock,
    C: UpstreamOAuthClients,
    Sec: ServerSecrets,
{
    async fn token(
        &self,
        user: &CredentialUser,
        server: McpServerId,
    ) -> Result<SecretValue, UserOAuthError> {
        let prepared = self.prepare(user, server).await?;
        let up = prepared.upstream(server);
        let gateway_user = gateway_user(user);
        self.client
            .token(&up, &gateway_user)
            .await
            .map(|token| token.access_token)
            .map_err(|error| {
                tracing::warn!(server = %server, code = error.code(), "mcp_user_token_unavailable");
                exchange_failure(&error)
            })
    }
}

/// What the instance channel delivers: responses of clients to server requests go to the session
/// manager, messages of legacy SSE clients to the legacy sessions this instance holds.
pub(crate) struct InstanceSink<M> {
    pub(crate) manager: Arc<M>,
    pub(crate) legacy: Arc<LegacySessions>,
}

impl<M: ClientResponseSink> ClientResponseSink for InstanceSink<M> {
    fn deliver(
        &self,
        sid: SessionId,
        rpc_id: String,
        body: Value,
    ) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        self.manager.deliver(sid, rpc_id, body)
    }

    fn deliver_legacy(
        &self,
        sid: SessionId,
        sender: LegacySender,
        body: Value,
    ) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        Box::pin(async move {
            self.legacy
                .deliver_forwarded(sid.as_str(), &sender, body)
                .await
        })
    }
}

/// The sandbox runner of `[sandbox_client]`, or none: without one every call reports the runner
/// unavailable, so a stdio server's health reads `unreachable` and nothing is started.
pub(crate) struct OptionalRunner(
    pub(crate) Option<litellm_infra_sandbox_client::client::SandboxClient>,
);

impl litellm_ports::sandbox::SandboxRunner for OptionalRunner {
    async fn ensure(
        &self,
        request: &litellm_ports::sandbox::EnsureRequest,
    ) -> Result<litellm_ports::sandbox::EnsureResponse, litellm_ports::sandbox::RunnerError> {
        match &self.0 {
            Some(runner) => litellm_ports::sandbox::SandboxRunner::ensure(runner, request).await,
            None => Err(litellm_ports::sandbox::RunnerError::Unavailable),
        }
    }

    async fn delete_instance(
        &self,
        instance: &litellm_domain::ids::InstanceId,
    ) -> Result<(), litellm_ports::sandbox::RunnerError> {
        match &self.0 {
            Some(runner) => {
                litellm_ports::sandbox::SandboxRunner::delete_instance(runner, instance).await
            }
            None => Err(litellm_ports::sandbox::RunnerError::Unavailable),
        }
    }

    async fn list_instances(
        &self,
        org: Option<OrgId>,
    ) -> Result<Vec<litellm_ports::sandbox::InstanceInfo>, litellm_ports::sandbox::RunnerError>
    {
        match &self.0 {
            Some(runner) => {
                litellm_ports::sandbox::SandboxRunner::list_instances(runner, org).await
            }
            None => Err(litellm_ports::sandbox::RunnerError::Unavailable),
        }
    }

    async fn bridge_client(
        &self,
        instance: &litellm_domain::ids::InstanceId,
    ) -> Result<litellm_ports::sandbox::BridgeEndpoint, litellm_ports::sandbox::RunnerError> {
        match &self.0 {
            Some(runner) => {
                litellm_ports::sandbox::SandboxRunner::bridge_client(runner, instance).await
            }
            None => Err(litellm_ports::sandbox::RunnerError::Unavailable),
        }
    }
}

fn gateway_user(user: &CredentialUser) -> GatewayUser {
    GatewayUser {
        id: user.id,
        org: user.org,
        email: user.email.clone(),
    }
}

/// What one upstream OAuth flow needs of a server, resolved once: the server row with the client
/// credential it runs as, the registered client and its opened secret.
struct PreparedUpstream {
    row: litellm_ports::config::McpServerRow,
    registered: UpstreamOAuthClient,
    creds: ClientCreds,
    client_auth: ClientAuthMethod,
}

impl PreparedUpstream {
    fn upstream(&self, id: McpServerId) -> UpstreamOAuth<'_> {
        UpstreamOAuth {
            id,
            server: &self.row.def,
            issuer: &self.registered.issuer,
            allowed_origins: &[],
            client: &self.creds,
            client_auth: self.client_auth,
            scopes: &[],
        }
    }
}

impl<F, V, S, L, C, Sec> UserOAuthAdapter<F, V, S, L, C, Sec>
where
    F: FlowStore,
    V: IdTokenVerifier,
    S: UpstreamCredentialStore,
    L: TokenLock,
    C: UpstreamOAuthClients,
    Sec: ServerSecrets,
{
    /// The server of the user's organization or of the platform, the client it is registered as
    /// and that client's opened secret.
    async fn prepare(
        &self,
        user: &CredentialUser,
        server: McpServerId,
    ) -> Result<PreparedUpstream, UserOAuthError> {
        let snapshot = self.snapshot.load();
        let owned = snapshot
            .orgs
            .get(&user.org)
            .map(|config| config.mcp.servers.as_slice())
            .unwrap_or_default();
        let mut row = owned
            .iter()
            .chain(snapshot.global.mcp.servers.iter())
            .find(|row| row.id == server)
            .cloned()
            .ok_or(UserOAuthError::Unavailable)?;
        let registered = self
            .clients
            .for_server(server)
            .await
            .map_err(|_| UserOAuthError::Unavailable)?
            .ok_or(UserOAuthError::ReauthorizationRequired)?;
        row.credential_id = registered.credential_id.or(row.credential_id);
        let secret = self.secrets.open(&row).await.map_err(|error| {
            tracing::error!(server = %server, %error, "mcp_oauth_client_secret_unavailable");
            UserOAuthError::Unavailable
        })?;
        let (creds, client_auth) = client_creds(&registered, secret)?;
        Ok(PreparedUpstream {
            row,
            registered,
            creds,
            client_auth,
        })
    }

    /// The upstream authorization URL `user` is sent to for `server`; the callback is `redirect`.
    pub(crate) async fn start(
        &self,
        user: &CredentialUser,
        server: McpServerId,
        redirect: &url::Url,
    ) -> Result<url::Url, UserOAuthError> {
        let prepared = self.prepare(user, server).await?;
        self.client
            .start(&prepared.upstream(server), &gateway_user(user), redirect)
            .await
            .map_err(|error| {
                tracing::warn!(server = %server, code = error.code(), "mcp_user_authorization_not_started");
                exchange_failure(&error)
            })
    }

    /// Exchanges the callback's code and stores the user's credential.
    pub(crate) async fn complete(
        &self,
        user: &CredentialUser,
        server: McpServerId,
        code: &str,
        state: &str,
        issuer: Option<&str>,
    ) -> Result<(), UserOAuthError> {
        let prepared = self.prepare(user, server).await?;
        self.client
            .exchange(
                &prepared.upstream(server),
                &gateway_user(user),
                code,
                state,
                issuer,
            )
            .await
            .map(|_| ())
            .map_err(|error| {
                tracing::warn!(server = %server, code = error.code(), "mcp_user_authorization_not_completed");
                exchange_failure(&error)
            })
    }
}

/// How a failure of an upstream exchange reads to the bridge: the upstream refusing a grant is
/// `Revoked`, which the client answers by authorizing again; an unreachable upstream is not.
fn bridge_failure(error: &ExchangeError) -> UpstreamAuthError {
    match error {
        ExchangeError::Rejected { error: Some(code) } if code == "invalid_grant" => {
            UpstreamAuthError::Revoked
        }
        ExchangeError::Blocked
        | ExchangeError::Timeout
        | ExchangeError::Unavailable
        | ExchangeError::Busy
        | ExchangeError::StoreUnavailable => UpstreamAuthError::Unavailable,
        _ => UpstreamAuthError::Failed,
    }
}

fn bridged_grant(grant: UpstreamGrant) -> BridgedGrant {
    BridgedGrant {
        access: grant.access_token,
        refresh: grant.refresh_token,
        expires_at: grant.expires_at,
        scopes: grant.scopes,
    }
}

impl<F, V, S, L, C, Sec> UserOAuthAdapter<F, V, S, L, C, Sec>
where
    F: FlowStore,
    V: IdTokenVerifier,
    S: UpstreamCredentialStore,
    L: TokenLock,
    C: UpstreamOAuthClients,
    Sec: ServerSecrets,
{
    /// Redeems the callback's code of a bridged authorization and hands the tokens back; nothing is
    /// stored.
    pub(crate) async fn redeem(
        &self,
        user: &CredentialUser,
        server: McpServerId,
        code: &str,
        state: &str,
        issuer: Option<&str>,
    ) -> Result<BridgedGrant, UpstreamAuthError> {
        let prepared = self.prepare(user, server).await.map_err(prepare_failure)?;
        self.client
            .exchange_unstored(
                &prepared.upstream(server),
                &gateway_user(user),
                code,
                state,
                issuer,
            )
            .await
            .map(bridged_grant)
            .map_err(|error| {
                tracing::warn!(server = %server, code = error.code(), "mcp_bridge_exchange_failed");
                bridge_failure(&error)
            })
    }

    /// Renews a bridged authorization with the refresh token its holder presents.
    pub(crate) async fn renew(
        &self,
        user: &CredentialUser,
        server: McpServerId,
        refresh: &SecretValue,
    ) -> Result<BridgedGrant, UpstreamAuthError> {
        let prepared = self.prepare(user, server).await.map_err(prepare_failure)?;
        self.client
            .refresh_unstored(&prepared.upstream(server), refresh)
            .await
            .map(bridged_grant)
            .map_err(|error| {
                tracing::warn!(server = %server, code = error.code(), "mcp_bridge_refresh_failed");
                bridge_failure(&error)
            })
    }
}

fn prepare_failure(error: UserOAuthError) -> UpstreamAuthError {
    match error {
        UserOAuthError::Unavailable => UpstreamAuthError::Unavailable,
        _ => UpstreamAuthError::Failed,
    }
}

impl<T: FlowStore> FlowStore for Shared<T> {
    fn put(
        &self,
        kind: litellm_ports::sessions::FlowKind,
        id: &str,
        value: &[u8],
        ttl: std::time::Duration,
    ) -> impl Future<Output = Result<(), litellm_ports::sessions::SessionStoreError>> + Send {
        self.0.put(kind, id, value, ttl)
    }

    fn take(
        &self,
        kind: litellm_ports::sessions::FlowKind,
        id: &str,
    ) -> impl Future<Output = Result<Option<Vec<u8>>, litellm_ports::sessions::SessionStoreError>> + Send
    {
        self.0.take(kind, id)
    }

    fn peek(
        &self,
        kind: litellm_ports::sessions::FlowKind,
        id: &str,
    ) -> impl Future<Output = Result<Option<Vec<u8>>, litellm_ports::sessions::SessionStoreError>> + Send
    {
        self.0.peek(kind, id)
    }
}

impl<T: litellm_ports::sessions::ReplayGuard> litellm_ports::sessions::ReplayGuard for Shared<T> {
    fn first_use(
        &self,
        assertion_id: &str,
        until: jiff::Timestamp,
    ) -> impl Future<Output = Result<bool, litellm_ports::sessions::SessionStoreError>> + Send {
        self.0.first_use(assertion_id, until)
    }
}

/// The resources the authorization server serves, read from the configuration snapshot: the
/// aggregate, and every active server by its name. A server that delegates its OAuth to the
/// gateway's bridge is relayed per server, one that passes the client through serves the
/// upstream's own protected resource document (RFC 9728, path appended to the origin).
#[derive(Clone)]
pub(crate) struct SnapshotResources(pub(crate) SnapshotHandle);

impl SnapshotResources {
    /// The organizations the teams belong to.
    fn orgs_of(&self, teams: &[litellm_domain::ids::TeamId]) -> Vec<litellm_domain::ids::OrgId> {
        let snapshot = self.0.load();
        snapshot
            .orgs
            .iter()
            .filter(|(_, org)| org.teams.iter().any(|team| teams.contains(&team.id)))
            .map(|(id, _)| *id)
            .collect()
    }

    /// The active server called `name`: of the platform, and of the organizations in `orgs`.
    fn server(
        &self,
        name: &str,
        orgs: &[litellm_domain::ids::OrgId],
    ) -> Option<litellm_ports::config::McpServerRow> {
        let snapshot = self.0.load();
        let owned = snapshot
            .orgs
            .iter()
            .filter(|(id, _)| orgs.contains(id))
            .flat_map(|(_, org)| org.mcp.servers.iter());
        owned
            .chain(snapshot.global.mcp.servers.iter())
            .find(|row| {
                row.def.name == name
                    && row.def.approval_status
                        == litellm_domain::mcp::server::ApprovalStatus::Active
            })
            .cloned()
    }

    /// Whether a toolset called `name` exists: one of the platform, and of the organizations in
    /// `orgs`.
    fn toolset(&self, name: &str, orgs: &[litellm_domain::ids::OrgId]) -> bool {
        let snapshot = self.0.load();
        let owned = snapshot
            .orgs
            .iter()
            .filter(|(id, _)| orgs.contains(id))
            .flat_map(|(_, org)| org.mcp.toolsets.iter());
        owned
            .chain(snapshot.global.mcp.toolsets.iter())
            .any(|row| row.name == name)
    }

    fn served(
        &self,
        scope: &litellm_domain::mcp::session::RouteScope,
        orgs: &[litellm_domain::ids::OrgId],
    ) -> bool {
        use litellm_domain::mcp::session::RouteScope;
        match scope {
            RouteScope::Aggregate | RouteScope::Proxy => true,
            RouteScope::Server(name) => self.server(name, orgs).is_some(),
            RouteScope::Toolset(name) => self.toolset(name, orgs),
        }
    }
}

impl litellm_app::oauth::authorize::ResourceDirectory for SnapshotResources {
    fn exists(
        &self,
        scope: &litellm_domain::mcp::session::RouteScope,
        teams: &[litellm_domain::ids::TeamId],
    ) -> bool {
        self.served(scope, &self.orgs_of(teams))
    }

    fn public(&self, scope: &litellm_domain::mcp::session::RouteScope) -> bool {
        self.served(scope, &[])
    }

    fn auth(
        &self,
        scope: &litellm_domain::mcp::session::RouteScope,
    ) -> litellm_app::oauth::authorize::ResourceAuth {
        use litellm_app::oauth::authorize::ResourceAuth;
        use litellm_domain::mcp::session::RouteScope;
        let RouteScope::Server(name) = scope else {
            return ResourceAuth::Gateway;
        };
        let Some(row) = self.server(name, &[]) else {
            return ResourceAuth::Gateway;
        };
        match &row.def.auth {
            UpstreamAuth::OauthDelegate { .. } => ResourceAuth::Relay,
            UpstreamAuth::OauthPassthrough => row
                .def
                .url
                .as_ref()
                .map(|url| {
                    let mut metadata = url.clone();
                    metadata.set_path(&format!(
                        "/.well-known/oauth-protected-resource{}",
                        url.path()
                    ));
                    metadata.set_query(None);
                    metadata.set_fragment(None);
                    metadata
                })
                .map_or(ResourceAuth::Gateway, |metadata| {
                    ResourceAuth::Passthrough {
                        metadata,
                        org: row.def.owner_org,
                    }
                }),
            _ => ResourceAuth::Gateway,
        }
    }
}

/// The actor of a logged in user as the credential administration sees them: the user and the
/// roles the user holds now.
pub(crate) struct UserActors<R>(pub(crate) R);

impl<R: litellm_ports::mcp::UserRoles> UserActors<R> {
    async fn actor(
        &self,
        user: litellm_domain::ids::UserId,
    ) -> Result<litellm_ports::tenancy::Actor, litellm_app::oauth::OAuthError> {
        let held = self.0.held(&[user]).await.map_err(|error| {
            tracing::error!(%error, "oauth_user_roles_unavailable");
            litellm_app::oauth::OAuthError::unavailable()
        })?;
        let grants = held
            .get(&user)
            .map(|rows| rows.iter().map(|(grant, _)| *grant).collect())
            .unwrap_or_default();
        Ok(litellm_ports::tenancy::Actor {
            subject: litellm_domain::authz::Subject {
                caller: litellm_domain::authz::Caller::Session { user },
                grants,
            },
            audit_id: format!("user:{user}"),
        })
    }
}

/// The actor a server draft's callback acts as: the creator, with the roles held now.
impl<R: litellm_ports::mcp::UserRoles> litellm_app::mcp::draft_oauth::UserActor for UserActors<R> {
    async fn actor(
        &self,
        user: litellm_domain::ids::UserId,
    ) -> Option<litellm_ports::tenancy::Actor> {
        UserActors::actor(self, user).await.ok()
    }
}

fn credential_failure(
    error: &litellm_app::mcp::me::CredentialAdminError,
) -> litellm_app::oauth::OAuthError {
    use litellm_app::mcp::me::CredentialAdminError;
    match error {
        CredentialAdminError::Unavailable => litellm_app::oauth::OAuthError::unavailable(),
        _ => litellm_app::oauth::OAuthError::access_denied("the server does not take a user key"),
    }
}

/// `ByokServers` over the credential administration: the user's own visible servers and the
/// user's own audited key write.
pub(crate) struct CredentialByok<C, R> {
    pub(crate) credentials: Arc<C>,
    pub(crate) actors: UserActors<R>,
}

impl<C, R> litellm_app::oauth::byok::ByokServers for CredentialByok<C, R>
where
    C: litellm_app::mcp::me::CredentialAdminFlows,
    R: litellm_ports::mcp::UserRoles,
{
    async fn target(
        &self,
        user: litellm_domain::ids::UserId,
        server: McpServerId,
    ) -> Result<Option<litellm_app::oauth::byok::ByokTarget>, litellm_app::oauth::OAuthError> {
        let actor = self.actors.actor(user).await?;
        let visible = self
            .credentials
            .visible_servers(&actor)
            .await
            .map_err(|error| credential_failure(&error))?;
        Ok(visible
            .into_iter()
            .find(|row| row.server == server && row.auth == "byok")
            .map(|row| litellm_app::oauth::byok::ByokTarget { name: row.name }))
    }

    async fn store_key(
        &self,
        user: litellm_domain::ids::UserId,
        server: McpServerId,
        key: SecretValue,
    ) -> Result<(), litellm_app::oauth::OAuthError> {
        let actor = self.actors.actor(user).await?;
        self.credentials
            .store_key(&actor, server, key)
            .await
            .map_err(|error| credential_failure(&error))
    }
}

/// `UpstreamAuthorizer` over the credential administration and the upstream OAuth adapter: which
/// visible servers want the user's own authorization, where to send the user, and the callback.
pub(crate) struct UpstreamConnect<C, R, U, F, V, S, L, Cl, Sec> {
    pub(crate) credentials: Arc<C>,
    pub(crate) actors: UserActors<R>,
    pub(crate) users: U,
    pub(crate) upstream: Arc<UserOAuthAdapter<F, V, S, L, Cl, Sec>>,
}

impl<C, R, U, F, V, S, L, Cl, Sec> UpstreamConnect<C, R, U, F, V, S, L, Cl, Sec>
where
    U: litellm_ports::mcp::CredentialUsers,
{
    async fn user(
        &self,
        user: litellm_domain::ids::UserId,
    ) -> Result<CredentialUser, litellm_app::oauth::authorize::UpstreamAuthError> {
        use litellm_app::oauth::authorize::UpstreamAuthError;
        self.users
            .resolve(user)
            .await
            .map_err(|_| UpstreamAuthError::Unavailable)?
            .ok_or(UpstreamAuthError::Unknown)
    }
}

fn upstream_failure(error: UserOAuthError) -> litellm_app::oauth::authorize::UpstreamAuthError {
    use litellm_app::oauth::authorize::UpstreamAuthError;
    match error {
        UserOAuthError::Unavailable => UpstreamAuthError::Unavailable,
        _ => UpstreamAuthError::Failed,
    }
}

impl<C, R, U, F, V, S, L, Cl, Sec> litellm_app::oauth::authorize::UpstreamAuthorizer
    for UpstreamConnect<C, R, U, F, V, S, L, Cl, Sec>
where
    C: litellm_app::mcp::me::CredentialAdminFlows,
    R: litellm_ports::mcp::UserRoles,
    U: litellm_ports::mcp::CredentialUsers,
    F: FlowStore,
    V: IdTokenVerifier,
    S: UpstreamCredentialStore,
    L: TokenLock,
    Cl: UpstreamOAuthClients,
    Sec: ServerSecrets,
{
    async fn pending(
        &self,
        user: litellm_domain::ids::UserId,
        scope: &litellm_domain::mcp::session::RouteScope,
    ) -> Result<
        Vec<litellm_app::oauth::authorize::ConnectServer>,
        litellm_app::oauth::authorize::UpstreamAuthError,
    > {
        use litellm_app::oauth::authorize::{ConnectServer, UpstreamAuthError};
        use litellm_domain::mcp::session::RouteScope;
        let actor = self
            .actors
            .actor(user)
            .await
            .map_err(|_| UpstreamAuthError::Unavailable)?;
        let visible = self
            .credentials
            .visible_servers(&actor)
            .await
            .map_err(|_| UpstreamAuthError::Unavailable)?;
        Ok(visible
            .into_iter()
            .filter(|row| row.auth == "oauth")
            .filter(|row| match scope {
                RouteScope::Aggregate | RouteScope::Proxy => true,
                RouteScope::Server(name) => *name == row.name,
                RouteScope::Toolset(_) => false,
            })
            .map(|row| ConnectServer {
                id: row.server,
                name: row.name,
                connected: row.credential.is_some(),
            })
            .collect())
    }

    async fn start(
        &self,
        user: litellm_domain::ids::UserId,
        server: McpServerId,
        redirect: &url::Url,
    ) -> Result<url::Url, litellm_app::oauth::authorize::UpstreamAuthError> {
        let user = self.user(user).await?;
        self.upstream
            .start(&user, server, redirect)
            .await
            .map_err(upstream_failure)
    }

    async fn complete(
        &self,
        user: litellm_domain::ids::UserId,
        server: McpServerId,
        code: &str,
        state: &str,
        issuer: Option<&str>,
    ) -> Result<(), litellm_app::oauth::authorize::UpstreamAuthError> {
        let user = self.user(user).await?;
        self.upstream
            .complete(&user, server, code, state, issuer)
            .await
            .map_err(upstream_failure)
    }

    async fn bridged(
        &self,
        user: litellm_domain::ids::UserId,
        name: &str,
    ) -> Result<Option<McpServerId>, UpstreamAuthError> {
        let actor = self
            .actors
            .actor(user)
            .await
            .map_err(|_| UpstreamAuthError::Unavailable)?;
        let visible = self
            .credentials
            .visible_servers(&actor)
            .await
            .map_err(|_| UpstreamAuthError::Unavailable)?;
        Ok(visible
            .into_iter()
            .find(|row| row.auth == "bridge" && row.name == name)
            .map(|row| row.server))
    }

    async fn redeem(
        &self,
        user: litellm_domain::ids::UserId,
        server: McpServerId,
        code: &str,
        state: &str,
        issuer: Option<&str>,
    ) -> Result<BridgedGrant, UpstreamAuthError> {
        let user = self.user(user).await?;
        self.upstream
            .redeem(&user, server, code, state, issuer)
            .await
    }

    async fn renew(
        &self,
        user: litellm_domain::ids::UserId,
        server: McpServerId,
        refresh: &SecretValue,
    ) -> Result<BridgedGrant, UpstreamAuthError> {
        let user = self.user(user).await?;
        self.upstream.renew(&user, server, refresh).await
    }
}

impl<T: litellm_app::oauth::authorize::UpstreamAuthorizer>
    litellm_app::oauth::authorize::UpstreamAuthorizer for Shared<T>
{
    fn pending(
        &self,
        user: litellm_domain::ids::UserId,
        scope: &litellm_domain::mcp::session::RouteScope,
    ) -> impl Future<
        Output = Result<
            Vec<litellm_app::oauth::authorize::ConnectServer>,
            litellm_app::oauth::authorize::UpstreamAuthError,
        >,
    > + Send {
        self.0.pending(user, scope)
    }

    fn start(
        &self,
        user: litellm_domain::ids::UserId,
        server: McpServerId,
        redirect: &url::Url,
    ) -> impl Future<Output = Result<url::Url, UpstreamAuthError>> + Send {
        self.0.start(user, server, redirect)
    }

    fn complete(
        &self,
        user: litellm_domain::ids::UserId,
        server: McpServerId,
        code: &str,
        state: &str,
        issuer: Option<&str>,
    ) -> impl Future<Output = Result<(), UpstreamAuthError>> + Send {
        self.0.complete(user, server, code, state, issuer)
    }

    fn bridged(
        &self,
        user: litellm_domain::ids::UserId,
        name: &str,
    ) -> impl Future<Output = Result<Option<McpServerId>, UpstreamAuthError>> + Send {
        self.0.bridged(user, name)
    }

    fn redeem(
        &self,
        user: litellm_domain::ids::UserId,
        server: McpServerId,
        code: &str,
        state: &str,
        issuer: Option<&str>,
    ) -> impl Future<Output = Result<BridgedGrant, UpstreamAuthError>> + Send {
        self.0.redeem(user, server, code, state, issuer)
    }

    fn renew(
        &self,
        user: litellm_domain::ids::UserId,
        server: McpServerId,
        refresh: &SecretValue,
    ) -> impl Future<Output = Result<BridgedGrant, UpstreamAuthError>> + Send {
        self.0.renew(user, server, refresh)
    }
}

/// `UserTeams` over the memberships of the user.
pub(crate) struct PgTeams(pub(crate) litellm_infra_postgres::oauth::PgUserTeams);

impl Clone for PgTeams {
    fn clone(&self) -> PgTeams {
        PgTeams(self.0.clone())
    }
}

impl litellm_app::oauth::authorize::UserTeams for PgTeams {
    async fn teams(
        &self,
        user: litellm_domain::ids::UserId,
    ) -> Result<Vec<litellm_app::oauth::authorize::TeamChoice>, litellm_app::oauth::OAuthError>
    {
        let teams = self.0.teams_of(user).await.map_err(|error| {
            tracing::error!(%error, "oauth_user_teams_unavailable");
            litellm_app::oauth::OAuthError::unavailable()
        })?;
        Ok(teams
            .into_iter()
            .map(|(id, name)| litellm_app::oauth::authorize::TeamChoice { id, name })
            .collect())
    }
}

/// The immutable stdio specs the runner client sends along with a request: the stored version a
/// `SpecRef` names, and only that version.
pub(crate) struct StoredSpecs<R>(pub(crate) R);

impl<R: litellm_ports::mcp::StdioSpecRepo + 'static>
    litellm_infra_sandbox_client::client::SpecResolver for StoredSpecs<R>
{
    fn resolve(
        &self,
        spec: litellm_ports::sandbox::SpecRef,
    ) -> futures_util::future::BoxFuture<
        '_,
        Result<litellm_domain::sandbox::wire::WireSpec, litellm_ports::sandbox::RunnerError>,
    > {
        use litellm_ports::sandbox::RunnerError;
        Box::pin(async move {
            let stored = self
                .0
                .get(spec.spec_id)
                .await
                .map_err(|error| {
                    tracing::error!(event = "stdio_spec_unavailable", %error);
                    RunnerError::Unavailable
                })?
                .ok_or_else(|| RunnerError::Rejected("spec_unknown".to_owned()))?;
            if stored.version != spec.version {
                return Err(RunnerError::Rejected("spec_version_mismatch".to_owned()));
            }
            Ok(stored.spec)
        })
    }
}

/// The MCP servers of the configuration snapshot: the platform's and every organization's.
pub(crate) struct SnapshotServers(pub(crate) SnapshotHandle);

impl McpServerSource for SnapshotServers {
    fn servers(&self) -> Vec<litellm_ports::config::McpServerRow> {
        let snapshot = self.0.load();
        snapshot
            .global
            .mcp
            .servers
            .iter()
            .chain(snapshot.orgs.values().flat_map(|org| org.mcp.servers.iter()))
            .cloned()
            .collect()
    }
}

/// Discovers the OAuth metadata of the authorization server a server's registered client names,
/// under the same policy and cache the authorization flows use.
pub(crate) struct MetadataDiscovery<F, C> {
    http: OAuthHttp,
    flows: F,
    clients: C,
}

impl<F, C> MetadataDiscovery<F, C> {
    pub(crate) fn new(http: OAuthHttp, flows: F, clients: C) -> MetadataDiscovery<F, C> {
        MetadataDiscovery {
            http,
            flows,
            clients,
        }
    }
}

impl<F: FlowStore, C: UpstreamOAuthClients> OauthDiscovery for MetadataDiscovery<F, C> {
    fn discover<'a>(
        &'a self,
        server: &'a litellm_ports::config::McpServerRow,
    ) -> futures_util::future::BoxFuture<'a, DiscoveryOutcome> {
        Box::pin(async move {
            let registered = match self.clients.for_server(server.id).await {
                Ok(Some(registered)) => registered,
                Ok(None) => return DiscoveryOutcome::NotApplicable,
                Err(error) => {
                    tracing::warn!(server = %server.id, ?error, "mcp_oauth_client_unreadable");
                    return DiscoveryOutcome::Failed;
                }
            };
            let corroboration = Corroboration {
                authorization_url: &registered.issuer,
                allowed_origins: &[],
            };
            match discover(&self.http, &self.flows, &registered.issuer, corroboration).await {
                Ok(_) => DiscoveryOutcome::Found,
                Err(error) => {
                    tracing::warn!(server = %server.id, ?error, "mcp_oauth_discovery_failed");
                    DiscoveryOutcome::Failed
                }
            }
        })
    }
}
