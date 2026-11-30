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
use litellm_app::mcp::server_credentials::{ServerSecret, ServerSecrets};
use litellm_domain::identity::provider::ProviderConfig;
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::{IdentityProviderId, McpServerId, OrgId};
use litellm_domain::mcp::auth::{ClientAuthMethod, UpstreamAuth};
use litellm_domain::mcp::session::SessionId;
use litellm_infra_identity::OpenIdClient;
use litellm_infra_mcp::ClientResponseSink;
use litellm_infra_mcp::oauth::{
    AuthorizationCodeClient, ClientCreds, ExchangeError, GatewayUser, UpstreamOAuth,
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
        let up = UpstreamOAuth {
            id: server,
            server: &row.def,
            issuer: &registered.issuer,
            allowed_origins: &[],
            client: &creds,
            client_auth,
            scopes: &[],
        };
        let gateway_user = GatewayUser {
            id: user.id,
            org: user.org,
            email: user.email.clone(),
        };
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

/// The sandbox runner of a deployment that configures none: every call reports it unavailable, so
/// a stdio server's health reads `unreachable` and nothing is started.
pub(crate) struct UnconfiguredRunner;

impl litellm_ports::sandbox::SandboxRunner for UnconfiguredRunner {
    async fn ensure(
        &self,
        _request: &litellm_ports::sandbox::EnsureRequest,
    ) -> Result<litellm_ports::sandbox::EnsureResponse, litellm_ports::sandbox::RunnerError> {
        Err(litellm_ports::sandbox::RunnerError::Unavailable)
    }

    async fn delete_instance(
        &self,
        _instance: &litellm_ports::sandbox::InstanceId,
    ) -> Result<(), litellm_ports::sandbox::RunnerError> {
        Err(litellm_ports::sandbox::RunnerError::Unavailable)
    }

    async fn list_instances(
        &self,
        _org: Option<OrgId>,
    ) -> Result<Vec<litellm_ports::sandbox::InstanceInfo>, litellm_ports::sandbox::RunnerError>
    {
        Err(litellm_ports::sandbox::RunnerError::Unavailable)
    }

    async fn bridge_client(
        &self,
        _instance: &litellm_ports::sandbox::InstanceId,
    ) -> Result<litellm_ports::sandbox::BridgeEndpoint, litellm_ports::sandbox::RunnerError> {
        Err(litellm_ports::sandbox::RunnerError::Unavailable)
    }
}
