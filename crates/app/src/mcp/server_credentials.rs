//! The upstream credential of an MCP server for a caller (design §8.10.8 step 7, §8.10.9): the
//! server level secret is opened and bound to the server's owner, then each authentication
//! variant turns it, the caller's own credentials and the downstream headers into the headers of
//! the upstream request. An organization's server never borrows a platform credential or the host
//! identity of the gateway process: without a credential of its own it is unavailable.

use std::future::Future;
use std::sync::Arc;

use litellm_domain::credential::CredentialPayload;
use litellm_domain::ids::{AgentId, CredentialId, McpServerId, ServiceAccountId, UserId};
use litellm_domain::integrations::binding::origin_matches;
use litellm_domain::mcp::auth::{ClientAuthMethod, UpstreamAuth};
use litellm_domain::mcp::server::{ApprovalStatus, McpServerDef, UpstreamTransport};
use litellm_domain::mcp::variable::{Resolved, VarScope, merge};
use litellm_domain::secret_ref::SecretField;
use litellm_ports::config::{CredentialRow, McpServerRow};
use litellm_ports::credentials::CredentialRepo;
use litellm_ports::mcp::{
    AwsIdentity, AwsKeys, ClientKey, CredentialSource, CredentialUser, CredentialUsers,
    HeaderBuildFailure, HeaderRequest, InboundHeaders, OAuthClientSecret, ResolvedCredential,
    SigningKeyRepo, SigningKeyRow, UpstreamHeaders, UpstreamSecret, UpstreamTokenError,
    UpstreamTokens,
};
use litellm_ports::secrets::{Envelope, SecretError, SecretResolver};
use litellm_util::jws::SigningKey;
use litellm_util::secret::SecretValue;

use super::McpPrincipal;
use super::catalog::{AccessIssue, CatalogCredentials, CredentialScope, ServerAccess};
use super::credentials::{
    CredError, ExchangeSubjects, ServerCredentials, SubjectError, SubjectRequest, TokenOutcome,
    UserUpstream,
};
use super::server_ops::{CredentialIssue, ProbeCredentials};
use crate::config::SnapshotHandle;
use crate::integrations::CredentialRows;
use crate::oauth::UpstreamSigningKeys;
use crate::secrets::CredentialService;
use futures_util::future::BoxFuture;
use http::{HeaderMap, HeaderName};
use litellm_domain::authz::AuthMethod;
use litellm_domain::ids::IdentityProviderId;
use sha2::{Digest, Sha256};
use std::collections::HashSet;

/// What a server's own credential holds, by kind.
#[derive(Debug, Clone)]
pub enum ServerSecret {
    None,
    Value(SecretValue),
    Aws(AwsIdentity),
    Client {
        client_id: String,
        secret: SecretValue,
    },
    Key(ClientKey),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SecretFailure {
    #[error("the server's credential is not available to it")]
    NotFound,
    #[error("the server's credential cannot be opened")]
    Invalid,
    #[error("the secret backend is unavailable")]
    Unavailable,
}

/// Opens the credential a server references, after binding it to the server's owner.
pub trait ServerSecrets: Send + Sync {
    fn open(
        &self,
        server: &McpServerRow,
    ) -> impl Future<Output = Result<ServerSecret, SecretFailure>> + Send;

    /// `credential` opened as a credential of `server`, bound to the server's owner exactly like
    /// the server's own credential: the next and retired signing keys of a `jwt_signer` server
    /// (design §8.10.9 E-JWT-4) are read through it, for their public half and their `kid` only.
    fn open_credential(
        &self,
        server: &McpServerRow,
        credential: CredentialId,
    ) -> impl Future<Output = Result<ServerSecret, SecretFailure>> + Send;

    /// The values of a server's global variables: the key/value map of the `integration_secret`
    /// credential the server references for them, bound to the server's owner and, for a server
    /// with a url, to an allowed origin of the credential. A server without one has no values.
    fn global_values(
        &self,
        server: &McpServerRow,
    ) -> impl Future<Output = Result<Resolved, SecretFailure>> + Send;

    /// The key of the server's linked `private_key_jwt` client: its `oauth_private_key` credential,
    /// bound to the server's owner.
    fn client_key(
        &self,
        server: &McpServerRow,
    ) -> impl Future<Output = Result<ClientKey, SecretFailure>> + Send;
}

pub struct CredentialServerSecrets<
    R: CredentialRepo,
    E: Envelope,
    S: SecretResolver,
    C: CredentialRows,
> {
    service: Arc<CredentialService<R, E>>,
    resolver: S,
    rows: C,
}

impl<R: CredentialRepo, E: Envelope, S: SecretResolver, C: CredentialRows>
    CredentialServerSecrets<R, E, S, C>
{
    pub fn new(service: Arc<CredentialService<R, E>>, resolver: S, rows: C) -> Self {
        Self {
            service,
            resolver,
            rows,
        }
    }

    async fn plain(
        &self,
        field: SecretField,
        platform: bool,
    ) -> Result<SecretValue, SecretFailure> {
        match field {
            SecretField::Inline(value) => Ok(value),
            SecretField::Reference(_) if !platform => Err(SecretFailure::Invalid),
            SecretField::Reference(reference) => {
                self.resolver
                    .resolve(&reference)
                    .await
                    .map_err(|error| match error {
                        SecretError::Transport(_) => SecretFailure::Unavailable,
                        _ => SecretFailure::Invalid,
                    })
            }
        }
    }

    /// Credential `id` when it belongs to the server's owner and to no user; any other is as absent
    /// as one that does not exist.
    fn bound_row(
        &self,
        id: CredentialId,
        server: &McpServerRow,
    ) -> Result<CredentialRow, SecretFailure> {
        let row = self.rows.row(id).ok_or(SecretFailure::NotFound)?;
        if row.owner_org != server.def.owner_org || row.owner_user_id.is_some() {
            return Err(SecretFailure::NotFound);
        }
        Ok(row)
    }

    async fn payload(&self, row: &CredentialRow) -> Result<CredentialPayload, SecretFailure> {
        self.service.open(row).await.map_err(|error| {
            tracing::error!(credential = %row.id, %error, "mcp_server_credential_unreadable");
            SecretFailure::Invalid
        })
    }

    async fn aws(
        &self,
        payload: litellm_domain::credential::AwsPayload,
        platform: bool,
    ) -> Result<ServerSecret, SecretFailure> {
        let keys = match (payload.access_key_id, payload.secret_access_key) {
            (Some(access_key_id), Some(secret)) => Some(AwsKeys {
                access_key_id,
                secret_access_key: self.plain(secret, platform).await?,
                session_token: match payload.session_token {
                    Some(token) => Some(self.plain(token, platform).await?),
                    None => None,
                },
            }),
            (None, None) if platform => None,
            _ => return Err(SecretFailure::Invalid),
        };
        Ok(ServerSecret::Aws(AwsIdentity {
            keys,
            role_arn: payload.role_arn,
            external_id: payload.external_id,
        }))
    }
}

impl<R: CredentialRepo, E: Envelope, S: SecretResolver, C: CredentialRows> ServerSecrets
    for CredentialServerSecrets<R, E, S, C>
{
    async fn global_values(&self, server: &McpServerRow) -> Result<Resolved, SecretFailure> {
        let Some(id) = server.variables_credential_id else {
            return Ok(Resolved::new());
        };
        let row = self.bound_row(id, server)?;
        if let Some(url) = &server.def.url
            && !row
                .allowed_origins
                .iter()
                .any(|entry| origin_matches(entry, url))
        {
            return Err(SecretFailure::NotFound);
        }
        let platform = server.def.owner_org.is_none();
        let CredentialPayload::IntegrationSecret(secret) = self.payload(&row).await? else {
            return Err(SecretFailure::Invalid);
        };
        let mut values = Resolved::new();
        for (name, field) in secret.values {
            values.insert(name, self.plain(field, platform).await?);
        }
        Ok(values)
    }

    async fn open(&self, server: &McpServerRow) -> Result<ServerSecret, SecretFailure> {
        let Some(id) = server.credential_id else {
            return Ok(ServerSecret::None);
        };
        self.open_credential(server, id).await
    }

    async fn open_credential(
        &self,
        server: &McpServerRow,
        id: CredentialId,
    ) -> Result<ServerSecret, SecretFailure> {
        let row = self.bound_row(id, server)?;
        let platform = server.def.owner_org.is_none();
        match self.payload(&row).await? {
            CredentialPayload::ApiKey(key) => Ok(ServerSecret::Value(
                self.plain(key.api_key, platform).await?,
            )),
            CredentialPayload::Aws(aws) => self.aws(aws, platform).await,
            CredentialPayload::OauthClientCredentials(client) => Ok(ServerSecret::Client {
                client_id: client.client_id,
                secret: self.plain(client.client_secret, platform).await?,
            }),
            CredentialPayload::OauthPrivateKey(key) => Ok(ServerSecret::Key(ClientKey {
                pem: self.plain(key.private_key_pem, platform).await?,
                kid: key.key_id,
            })),
            _ => Err(SecretFailure::Invalid),
        }
    }

    async fn client_key(&self, server: &McpServerRow) -> Result<ClientKey, SecretFailure> {
        let id = server
            .oauth_client
            .as_ref()
            .and_then(|client| client.credential_id)
            .ok_or(SecretFailure::NotFound)?;
        let row = self.bound_row(id, server)?;
        let platform = server.def.owner_org.is_none();
        match self.payload(&row).await? {
            CredentialPayload::OauthPrivateKey(key) => Ok(ClientKey {
                pem: self.plain(key.private_key_pem, platform).await?,
                kid: key.key_id,
            }),
            _ => Err(SecretFailure::Invalid),
        }
    }
}

pub struct ServerCredentialResolver<Sec, Hdr, Tok, Usr, Sub, Dir> {
    secrets: Sec,
    headers: Hdr,
    tokens: Tok,
    users: Usr,
    subjects: Sub,
    directory: Dir,
}

impl<Sec, Hdr, Tok, Usr, Sub, Dir> std::fmt::Debug
    for ServerCredentialResolver<Sec, Hdr, Tok, Usr, Sub, Dir>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ServerCredentialResolver(..)")
    }
}

fn internal(server: &McpServerRow, reason: &'static str) -> AccessIssue {
    tracing::error!(server = %server.id, reason, "mcp_upstream_credential_unavailable");
    AccessIssue::Internal
}

fn owner_source(def: &McpServerDef) -> CredentialSource {
    def.owner_org
        .map_or(CredentialSource::Platform, CredentialSource::Org)
}

/// Who a credential is resolved for: a gateway caller, or an administrator probing a saved server.
pub(crate) struct Caller<'a> {
    user: Option<UserId>,
    service_account: Option<ServiceAccountId>,
    /// The agent the gateway resolved for the caller's session; `None` outside an agent session
    /// and for an administrator or the gateway itself.
    agent: Option<AgentId>,
    idp: Option<IdentityProviderId>,
    downstream: Option<&'a SecretValue>,
    headers: &'a HeaderMap,
    consumed: &'a HashSet<HeaderName>,
    digest: [u8; 32],
}

impl<'a> Caller<'a> {
    fn of(principal: &'a McpPrincipal) -> Caller<'a> {
        Caller {
            user: principal.principal.user,
            service_account: principal.principal.service_account,
            agent: principal.agent,
            idp: idp_of(&principal.principal.via),
            downstream: principal.upstream_credential.as_ref(),
            headers: &principal.headers,
            consumed: &principal.consumed,
            digest: principal.digest(),
        }
    }

    /// The gateway itself, for a server probed with no user: no inbound headers, no downstream
    /// credential, no identity provider and no user, so only the server's own credential resolves.
    fn service(
        server: McpServerId,
        headers: &'a HeaderMap,
        consumed: &'a HashSet<HeaderName>,
    ) -> Caller<'a> {
        let mut hasher = Sha256::new();
        hasher.update(b"litellm-mcp-service-probe-v1");
        hasher.update(server.to_string().as_bytes());
        Caller {
            user: None,
            service_account: None,
            agent: None,
            idp: None,
            downstream: None,
            headers,
            consumed,
            digest: hasher.finalize().into(),
        }
    }

    /// An administrator with no downstream request: no inbound headers, no downstream credential
    /// and no identity provider, so only what the administrator owns resolves.
    fn administrator(
        user: UserId,
        headers: &'a HeaderMap,
        consumed: &'a HashSet<HeaderName>,
    ) -> Caller<'a> {
        let mut hasher = Sha256::new();
        hasher.update(b"litellm-mcp-probe-v1");
        hasher.update(user.to_string().as_bytes());
        Caller {
            user: Some(user),
            service_account: None,
            agent: None,
            idp: None,
            downstream: None,
            headers,
            consumed,
            digest: hasher.finalize().into(),
        }
    }
}

fn idp_of(method: &AuthMethod) -> Option<litellm_domain::ids::IdentityProviderId> {
    match method {
        AuthMethod::Jwt { provider }
        | AuthMethod::Introspection { provider }
        | AuthMethod::Webhook { provider }
        | AuthMethod::TrustedHeader { provider } => Some(*provider),
        AuthMethod::VirtualKey
        | AuthMethod::GatewayOAuth { .. }
        | AuthMethod::BridgeEnvelope { .. }
        | AuthMethod::System => None,
    }
}

/// The id of the server's linked client. The snapshot holds back a server that needs one and has
/// none, so a miss here is a configuration fault that slipped past it.
fn linked_client_id(row: &McpServerRow) -> Result<String, AccessIssue> {
    row.oauth_client
        .as_ref()
        .map(|client| client.client_id.clone())
        .ok_or_else(|| internal(row, "the server has no linked client for its auth method"))
}

fn token_issue(row: &McpServerRow, error: UpstreamTokenError) -> AccessIssue {
    match error {
        UpstreamTokenError::SubjectRejected => AccessIssue::AuthRequired,
        UpstreamTokenError::Misconfigured => internal(row, "the token configuration was refused"),
        UpstreamTokenError::Unavailable => internal(row, "the token endpoint is unavailable"),
    }
}

fn subject_issue(row: &McpServerRow, error: SubjectError) -> AccessIssue {
    match error {
        SubjectError::MissingSubject => AccessIssue::AuthRequired,
        SubjectError::LicenseRequired => internal(row, "token exchange is not licensed"),
        SubjectError::Unavailable => internal(row, "the subject token is unavailable"),
        SubjectError::NotExchange => internal(row, "the server does not exchange tokens"),
        SubjectError::NoLoginProvider => {
            tracing::warn!(
                server = %row.id,
                reason = "an IdP login is needed: the caller has no login identity provider, as a \
                          virtual key has none, so no stored assertion can be used",
                "mcp_auth_required"
            );
            AccessIssue::AuthRequired
        }
        SubjectError::SamlLogin => {
            tracing::warn!(
                server = %row.id,
                reason = "the caller logged in through SAML, which issues no refresh token to exchange",
                "mcp_auth_required"
            );
            AccessIssue::AuthRequired
        }
    }
}

fn cred_issue(row: &McpServerRow, error: CredError) -> AccessIssue {
    tracing::error!(server = %row.id, %error, "mcp_user_credential_failed");
    AccessIssue::Internal
}

struct Prepared {
    secret: UpstreamSecret,
    source: CredentialSource,
}

impl<Sec, Hdr, Tok, Usr, Sub, Dir> ServerCredentialResolver<Sec, Hdr, Tok, Usr, Sub, Dir>
where
    Sec: ServerSecrets,
    Hdr: UpstreamHeaders,
    Tok: UpstreamTokens,
    Usr: UserUpstream,
    Sub: ExchangeSubjects,
    Dir: CredentialUsers,
{
    pub fn new(
        secrets: Sec,
        headers: Hdr,
        tokens: Tok,
        users: Usr,
        subjects: Sub,
        directory: Dir,
    ) -> Self {
        Self {
            secrets,
            headers,
            tokens,
            users,
            subjects,
            directory,
        }
    }

    async fn credential_user(
        &self,
        principal: &Caller<'_>,
        row: &McpServerRow,
    ) -> Result<CredentialUser, AccessIssue> {
        let id = principal.user.ok_or(AccessIssue::AuthRequired)?;
        match self.directory.resolve(id).await {
            Ok(Some(user)) => Ok(user),
            Ok(None) => Err(internal(row, "the caller is not a gateway user")),
            Err(_) => Err(internal(row, "the caller's user record is unavailable")),
        }
    }

    async fn server_secret(&self, row: &McpServerRow) -> Result<ServerSecret, AccessIssue> {
        self.secrets.open(row).await.map_err(|error| {
            tracing::error!(server = %row.id, %error, "mcp_server_secret_unavailable");
            AccessIssue::Internal
        })
    }

    async fn subject(
        &self,
        principal: &Caller<'_>,
        row: &McpServerRow,
    ) -> Result<litellm_ports::mcp::SubjectToken, AccessIssue> {
        let user = principal.user.ok_or(AccessIssue::AuthRequired)?;
        self.subjects
            .subject(&SubjectRequest {
                server_id: row.id,
                server: &row.def,
                user,
                idp: principal.idp,
                downstream: principal.downstream,
            })
            .await
            .map_err(|error| subject_issue(row, error))
    }

    /// The values of the global variables a server declares, from the `integration_secret`
    /// credential it references for them. Only names declared `global` take a value, so the map
    /// never stands in for a user variable; a declared global variable without a value stays unset.
    async fn global_values(&self, row: &McpServerRow) -> Result<Resolved, AccessIssue> {
        let global = |name: &str| {
            row.variables
                .iter()
                .any(|variable| variable.scope == VarScope::Global && variable.name == name)
        };
        let stored = self.secrets.global_values(row).await.map_err(|error| {
            tracing::error!(server = %row.id, %error, "mcp_global_variable_unavailable");
            AccessIssue::Internal
        })?;
        Ok(stored
            .into_iter()
            .filter(|(name, _)| global(name))
            .collect())
    }

    async fn client_credentials(
        &self,
        row: &McpServerRow,
        method: ClientAuthMethod,
    ) -> Result<UpstreamSecret, AccessIssue> {
        let client = match method {
            ClientAuthMethod::ClientSecretBasic | ClientAuthMethod::ClientSecretPost => {
                match self.server_secret(row).await? {
                    ServerSecret::Client { client_id, secret } => OAuthClientSecret {
                        client_id,
                        secret: Some(secret),
                        key: None,
                    },
                    _ => {
                        return Err(internal(
                            row,
                            "the client credentials server has no client secret credential",
                        ));
                    }
                }
            }
            ClientAuthMethod::PrivateKeyJwt => OAuthClientSecret {
                client_id: linked_client_id(row)?,
                secret: None,
                key: Some(self.secrets.client_key(row).await.map_err(|error| {
                    tracing::error!(server = %row.id, %error, "mcp_client_key_unavailable");
                    AccessIssue::Internal
                })?),
            },
            ClientAuthMethod::None => OAuthClientSecret {
                client_id: linked_client_id(row)?,
                secret: None,
                key: None,
            },
        };
        let token = self
            .tokens
            .client_credentials(&row.def, &client)
            .await
            .map_err(|error| token_issue(row, error))?;
        Ok(UpstreamSecret::Value(token))
    }

    async fn id_jag(
        &self,
        principal: &Caller<'_>,
        row: &McpServerRow,
        user: &CredentialUser,
        resource_client_id: &str,
    ) -> Result<UpstreamSecret, AccessIssue> {
        let client = match self.server_secret(row).await? {
            ServerSecret::Client { client_id, secret } => OAuthClientSecret {
                client_id,
                secret: Some(secret),
                key: None,
            },
            ServerSecret::Key(key) => OAuthClientSecret {
                client_id: resource_client_id.to_owned(),
                secret: None,
                key: Some(key),
            },
            ServerSecret::None => OAuthClientSecret {
                client_id: resource_client_id.to_owned(),
                secret: None,
                key: None,
            },
            ServerSecret::Value(_) | ServerSecret::Aws(_) => {
                return Err(internal(
                    row,
                    "the credential does not fit an id-jag server",
                ));
            }
        };
        let subject = self.subject(principal, row).await?;
        let token = self
            .tokens
            .id_jag(user.id, row.id, &row.def, &subject, &client)
            .await
            .map_err(|error| token_issue(row, error))?;
        Ok(UpstreamSecret::Value(token))
    }

    /// The JWT the gateway signs for the caller. The subject is the authenticated principal, the
    /// user or else the service account; a caller with neither has no identity to sign for. The
    /// key is the server's own credential, its current key: a next or retired key of the rotation
    /// (design §8.10.9 E-JWT-4) is never read here. Inside an agent session the agent the gateway
    /// resolved is the outermost actor of `act`; no client value reaches the signer.
    async fn jwt_signer(
        &self,
        principal: &Caller<'_>,
        row: &McpServerRow,
    ) -> Result<UpstreamSecret, AccessIssue> {
        let ServerSecret::Key(key) = self.server_secret(row).await? else {
            return Err(internal(
                row,
                "the jwt signer server has no signing key credential",
            ));
        };
        let sub = principal
            .user
            .map(|user| user.to_string())
            .or_else(|| principal.service_account.map(|account| account.to_string()))
            .ok_or_else(|| internal(row, "the caller has no identity to sign for"))?;
        let token = self
            .tokens
            .jwt_signer(&row.def, &key, &sub, principal.agent)
            .map_err(|error| token_issue(row, error))?;
        Ok(UpstreamSecret::Value(token))
    }

    async fn exchange(
        &self,
        principal: &Caller<'_>,
        row: &McpServerRow,
    ) -> Result<UpstreamSecret, AccessIssue> {
        let client = match self.server_secret(row).await? {
            ServerSecret::None => None,
            ServerSecret::Client { client_id, secret } => Some(OAuthClientSecret {
                client_id,
                secret: Some(secret),
                key: None,
            }),
            ServerSecret::Value(_) | ServerSecret::Aws(_) | ServerSecret::Key(_) => {
                return Err(internal(
                    row,
                    "the credential does not fit a token exchange server",
                ));
            }
        };
        let subject = self.subject(principal, row).await?;
        let token = self
            .tokens
            .exchange(&row.def, &subject, client.as_ref())
            .await
            .map_err(|error| token_issue(row, error))?;
        Ok(UpstreamSecret::Value(token))
    }

    async fn prepare(
        &self,
        principal: &Caller<'_>,
        row: &McpServerRow,
        user: Option<&CredentialUser>,
        outcome: Option<TokenOutcome>,
    ) -> Result<Prepared, AccessIssue> {
        let def = &row.def;
        let owned = owner_source(def);
        let user_source = user.map_or(CredentialSource::Passthrough, |user| {
            CredentialSource::User(user.id)
        });
        match &def.auth {
            UpstreamAuth::None => Ok(Prepared {
                secret: UpstreamSecret::None,
                source: CredentialSource::None,
            }),
            UpstreamAuth::Static { .. } => match self.server_secret(row).await? {
                ServerSecret::Value(value) => Ok(Prepared {
                    secret: UpstreamSecret::Value(value),
                    source: owned,
                }),
                _ => Err(internal(row, "the static server has no api key credential")),
            },
            UpstreamAuth::AwsSigv4 { .. } => match self.server_secret(row).await? {
                ServerSecret::Aws(identity) => Ok(Prepared {
                    secret: UpstreamSecret::Aws(identity),
                    source: owned,
                }),
                ServerSecret::None if def.owner_org.is_none() => Ok(Prepared {
                    secret: UpstreamSecret::Aws(AwsIdentity {
                        keys: None,
                        role_arn: None,
                        external_id: None,
                    }),
                    source: CredentialSource::Platform,
                }),
                _ => Err(internal(
                    row,
                    "the sigv4 server has no credential of its own",
                )),
            },
            UpstreamAuth::Oauth2ClientCredentials {
                token_endpoint_auth,
                ..
            } => Ok(Prepared {
                secret: self.client_credentials(row, *token_endpoint_auth).await?,
                source: owned,
            }),
            UpstreamAuth::Oauth2AuthorizationCode { .. } | UpstreamAuth::Byok { .. } => {
                match outcome {
                    Some(TokenOutcome::Token(token)) => Ok(Prepared {
                        secret: UpstreamSecret::Value(token),
                        source: user_source,
                    }),
                    Some(
                        TokenOutcome::NeedsAuthorization { .. }
                        | TokenOutcome::NeedsByok { .. }
                        | TokenOutcome::NeedsVariables { .. },
                    ) => Err(AccessIssue::AuthRequired),
                    Some(TokenOutcome::NoUserCredential) | None => {
                        Err(internal(row, "the user credential store returned no token"))
                    }
                }
            }
            UpstreamAuth::Oauth2TokenExchange { .. } => Ok(Prepared {
                secret: self.exchange(principal, row).await?,
                source: user_source,
            }),
            UpstreamAuth::Oauth2IdJag {
                resource_client, ..
            } => {
                let user = user.ok_or(AccessIssue::AuthRequired)?;
                Ok(Prepared {
                    secret: self
                        .id_jag(principal, row, user, &resource_client.client_id)
                        .await?,
                    source: user_source,
                })
            }
            UpstreamAuth::JwtSigner { .. } => Ok(Prepared {
                secret: self.jwt_signer(principal, row).await?,
                source: owned,
            }),
            UpstreamAuth::TruePassthrough
            | UpstreamAuth::OauthDelegate { .. }
            | UpstreamAuth::OauthPassthrough => Ok(Prepared {
                secret: UpstreamSecret::None,
                source: CredentialSource::Passthrough,
            }),
        }
    }

    async fn access(
        &self,
        principal: &Caller<'_>,
        row: &McpServerRow,
    ) -> Result<ServerAccess, AccessIssue> {
        let def = &row.def;
        let Some(target) = &def.url else {
            return self.without_url(principal, row);
        };
        let declared_user = row.variables.iter().any(|var| var.scope == VarScope::User);
        let needs_user = declared_user
            || matches!(
                def.auth,
                UpstreamAuth::Byok { .. }
                    | UpstreamAuth::Oauth2AuthorizationCode { .. }
                    | UpstreamAuth::Oauth2IdJag { .. }
            );
        let user = if needs_user {
            Some(self.credential_user(principal, row).await?)
        } else {
            None
        };
        let global = self.global_values(row).await?;
        let credentials = ServerCredentials {
            id: row.id,
            auth: &def.auth,
            variables: &row.variables,
            global_values: &global,
        };
        let (outcome, variables) = match &user {
            Some(user) => {
                let outcome = self
                    .users
                    .token(user, &credentials)
                    .await
                    .map_err(|error| cred_issue(row, error))?;
                if matches!(outcome, TokenOutcome::NeedsVariables { .. }) {
                    return Err(AccessIssue::AuthRequired);
                }
                let values = self
                    .users
                    .variables(user, &credentials)
                    .await
                    .map_err(|error| cred_issue(row, error))?;
                (Some(outcome), values)
            }
            None => (None, merge(&global, &Resolved::new(), &row.variables)),
        };
        let prepared = self.prepare(principal, row, user.as_ref(), outcome).await?;
        let inbound = InboundHeaders {
            headers: principal.headers.clone(),
            consumed: principal.consumed.clone(),
        };
        let built = self
            .headers
            .build(
                &HeaderRequest {
                    server: def,
                    target,
                    allow_caller_override: row.allow_caller_credential_override,
                    variables: &variables,
                },
                &prepared.secret,
                &inbound,
            )
            .map_err(|failure| match failure {
                HeaderBuildFailure::UnresolvedVariables(names)
                    if names.iter().all(|name| {
                        row.variables
                            .iter()
                            .any(|var| &var.name == name && var.scope == VarScope::User)
                    }) =>
                {
                    AccessIssue::AuthRequired
                }
                HeaderBuildFailure::UnresolvedVariables(_) | HeaderBuildFailure::Refused => {
                    internal(row, "the upstream headers cannot be built")
                }
            })?;
        Ok(ServerAccess {
            scope: scope_of(principal, row, user.as_ref().map(|user| user.id)),
            credential: ResolvedCredential {
                headers: built.headers,
                kind: prepared.source,
                signer: built.signer,
            },
        })
    }

    fn without_url(
        &self,
        principal: &Caller<'_>,
        row: &McpServerRow,
    ) -> Result<ServerAccess, AccessIssue> {
        if !matches!(row.def.auth, UpstreamAuth::None) || row.credential_id.is_some() {
            return Err(internal(
                row,
                "a server without a url cannot carry an upstream credential",
            ));
        }
        Ok(ServerAccess {
            scope: scope_of(principal, row, None),
            credential: ResolvedCredential {
                headers: litellm_ports::mcp::OutboundHeaders::default(),
                kind: CredentialSource::None,
                signer: None,
            },
        })
    }
}

fn scope_of(principal: &Caller<'_>, row: &McpServerRow, user: Option<UserId>) -> CredentialScope {
    let def = &row.def;
    let per_user = matches!(
        def.auth,
        UpstreamAuth::Byok { .. }
            | UpstreamAuth::Oauth2AuthorizationCode { .. }
            | UpstreamAuth::Oauth2IdJag { .. }
            | UpstreamAuth::Oauth2TokenExchange { .. }
            | UpstreamAuth::JwtSigner { .. }
    ) || row.variables.iter().any(|var| var.scope == VarScope::User)
        // A stdio launch depends on the caller (per user and per session specs, request headers),
        // and the spec that decides is not known here: a catalog is never shared across callers.
        || def.transport == UpstreamTransport::Stdio;
    let caller_dependent = def.auth.forwards_caller_credential()
        || !def.forward_headers.is_empty()
        || row.allow_caller_credential_override;
    // A signed token that names an agent in `act` is the agent's, not its user's: a catalog read
    // under it is never shared with the user's own calls.
    let agent_token =
        matches!(def.auth, UpstreamAuth::JwtSigner { .. }) && principal.agent.is_some();
    match (per_user, user.or(principal.user)) {
        (true, _) if agent_token => CredentialScope::Principal(principal.digest),
        (true, Some(user)) => CredentialScope::User(user),
        (true, None) => CredentialScope::Principal(principal.digest),
        (false, _) if caller_dependent => CredentialScope::Principal(principal.digest),
        (false, _) => CredentialScope::Shared,
    }
}

impl<Sec, Hdr, Tok, Usr, Sub, Dir> CatalogCredentials
    for ServerCredentialResolver<Sec, Hdr, Tok, Usr, Sub, Dir>
where
    Sec: ServerSecrets,
    Hdr: UpstreamHeaders,
    Tok: UpstreamTokens,
    Usr: UserUpstream,
    Sub: ExchangeSubjects,
    Dir: CredentialUsers,
{
    async fn resolve(
        &self,
        principal: &McpPrincipal,
        server: &McpServerRow,
    ) -> Result<ServerAccess, AccessIssue> {
        let caller = Caller::of(principal);
        self.access(&caller, server).await
    }
}

impl<Sec, Hdr, Tok, Usr, Sub, Dir> ProbeCredentials
    for ServerCredentialResolver<Sec, Hdr, Tok, Usr, Sub, Dir>
where
    Sec: ServerSecrets,
    Hdr: UpstreamHeaders,
    Tok: UpstreamTokens,
    Usr: UserUpstream,
    Sub: ExchangeSubjects,
    Dir: CredentialUsers,
{
    fn resolve<'a>(
        &'a self,
        server: &'a McpServerRow,
        admin: UserId,
    ) -> BoxFuture<'a, Result<ResolvedCredential, CredentialIssue>> {
        Box::pin(async move {
            let headers = HeaderMap::new();
            let consumed = HashSet::new();
            let caller = Caller::administrator(admin, &headers, &consumed);
            match self.access(&caller, server).await {
                Ok(access) => Ok(access.credential),
                Err(AccessIssue::AuthRequired) => Err(CredentialIssue::Missing),
                Err(AccessIssue::Internal) => Err(CredentialIssue::Internal),
            }
        })
    }

    fn resolve_service<'a>(
        &'a self,
        server: &'a McpServerRow,
    ) -> BoxFuture<'a, Result<ResolvedCredential, CredentialIssue>> {
        Box::pin(async move {
            let headers = HeaderMap::new();
            let consumed = HashSet::new();
            let caller = Caller::service(server.id, &headers, &consumed);
            match self.access(&caller, server).await {
                Ok(access) => Ok(access.credential),
                Err(AccessIssue::AuthRequired) => Err(CredentialIssue::Missing),
                Err(AccessIssue::Internal) => Err(CredentialIssue::Internal),
            }
        })
    }
}

/// Whether `row` is an active `jwt_signer` server, whoever owns it: a server whose keys have a JWK
/// Set of their own (design §8.10.9 E-JWT-3, user ruling 2026-12-05).
fn active_signer(row: &McpServerRow) -> bool {
    matches!(row.def.auth, UpstreamAuth::JwtSigner { .. })
        && row.def.approval_status == ApprovalStatus::Active
}

/// Whether the shared JWK Set publishes the keys of `row`: an active platform `jwt_signer` server.
/// An organization's key is not in the shared set; it has its server's own route (E-JWT-3).
fn publishes(row: &McpServerRow) -> bool {
    row.def.owner_org.is_none() && active_signer(row)
}

/// The `kid` and public JWK of a signing key: an RSA private key of at least 2048 bits with a
/// non-empty `kid`. `None` for anything else, which is neither published nor accepted as a next
/// key.
pub(crate) fn signing_jwk(secret: &ServerSecret) -> Option<(String, serde_json::Value)> {
    let ServerSecret::Key(key) = secret else {
        return None;
    };
    let kid = key.kid.as_deref().filter(|kid| !kid.is_empty())?;
    let jwk = SigningKey::from_pem(key.pem.expose())?.rsa_public_jwk(kid)?;
    Some((kid.to_owned(), jwk))
}

/// Adds the public half of one opened key to `published`, unless it cannot be published or its
/// `kid` is taken: the same material under the same `kid` is published once, and different
/// material under a `kid` already published is left out, because the first key of the order wins.
fn offer(
    published: &mut Vec<serde_json::Value>,
    row: &McpServerRow,
    state: &'static str,
    opened: Result<ServerSecret, SecretFailure>,
) {
    let Some((_, jwk)) = opened.ok().as_ref().and_then(signing_jwk) else {
        tracing::error!(server = %row.id, state, "mcp_jwt_signer_key_unpublishable");
        return;
    };
    match published
        .iter()
        .find(|have| have.get("kid") == jwk.get("kid"))
    {
        Some(have) if *have == jwk => {}
        Some(_) => tracing::error!(server = %row.id, state, "mcp_jwt_signer_kid_collision"),
        None => published.push(jwk),
    }
}

/// The public keys of the active platform `jwt_signer` servers among `servers`, the keys an upstream
/// verifies the gateway's JWTs with (design §8.10.9 E-JWT-3, E-JWT-4). For each server the current
/// key (the server's credential) comes first, then its keys in `rotated` in their order: the next
/// key, published before it signs, and the retired keys whose window is still open. A key that
/// cannot be read, is not RSA or has no `kid` is left out and logged; so is a second key under a
/// `kid` already published with different key material. Publishing a key never makes it sign:
/// only the current key signs (`ServerCredentialResolver::jwt_signer`).
pub async fn published_signing_keys<Sec: ServerSecrets>(
    secrets: &Sec,
    servers: &[McpServerRow],
    rotated: &[SigningKeyRow],
) -> Vec<serde_json::Value> {
    let mut published: Vec<serde_json::Value> = Vec::new();
    for row in servers.iter().filter(|row| publishes(row)) {
        offer_server_keys(&mut published, secrets, row, rotated).await;
    }
    published
}

/// Offers the keys of `row` in their order: its current key, then its keys in `rotated` (the
/// other servers' rows are skipped and never opened).
async fn offer_server_keys<Sec: ServerSecrets>(
    published: &mut Vec<serde_json::Value>,
    secrets: &Sec,
    row: &McpServerRow,
    rotated: &[SigningKeyRow],
) {
    offer(published, row, "current", secrets.open(row).await);
    for key in rotated.iter().filter(|key| key.server == row.id) {
        let opened = secrets.open_credential(row, key.credential).await;
        offer(published, row, key.state.name(), opened);
    }
}

/// The active `jwt_signer` server `id` among `servers`, platform or organization owned: the server
/// whose own JWK Set `GET /.well-known/mcp-servers/{server_id}/jwks.json` serves (user ruling
/// 2026-12-05). `None` for an unknown id and for a server that is not an active `jwt_signer` one;
/// the caller answers all of them alike.
pub fn signing_server<'a>(
    servers: impl IntoIterator<Item = &'a McpServerRow>,
    id: McpServerId,
) -> Option<&'a McpServerRow> {
    servers
        .into_iter()
        .find(|row| row.id == id)
        .filter(|row| active_signer(row))
}

/// The public keys of the one server `row`: its current key, then its next key and its retired
/// keys whose window is still open, under the same rules as the shared set (only public halves,
/// one `kid` once, an unreadable key left out and logged). Only `row`'s own keys are published.
pub async fn server_signing_keys<Sec: ServerSecrets>(
    secrets: &Sec,
    row: &McpServerRow,
    rotated: &[SigningKeyRow],
) -> Vec<serde_json::Value> {
    let mut published: Vec<serde_json::Value> = Vec::new();
    offer_server_keys(&mut published, secrets, row, rotated).await;
    published
}

/// The keys the gateway publishes for its `jwt_signer` servers: their current keys from the
/// snapshot and their next and retired keys from the signing key store, read on every request so
/// that a retired key disappears when its window ends. The shared set holds platform servers only;
/// each active signer, an organization's included, also has a set of its own.
pub struct SignerJwks<Sec, K> {
    secrets: Sec,
    keys: K,
    snapshot: SnapshotHandle,
}

impl<Sec: ServerSecrets, K: SigningKeyRepo> SignerJwks<Sec, K> {
    pub fn new(secrets: Sec, keys: K, snapshot: SnapshotHandle) -> SignerJwks<Sec, K> {
        SignerJwks {
            secrets,
            keys,
            snapshot,
        }
    }

    /// The published next and retired keys of `servers`. A store failure publishes the current
    /// keys only: an upstream then refuses a token of a retired key early, which fails closed,
    /// instead of the JWKS route failing.
    async fn rotated(&self, servers: &[McpServerId]) -> Vec<SigningKeyRow> {
        self.keys
            .published_signing_keys(servers)
            .await
            .unwrap_or_else(|error| {
                tracing::error!(%error, "mcp_jwt_signer_rotated_keys_unreadable");
                Vec::new()
            })
    }
}

impl<Sec: ServerSecrets, K: SigningKeyRepo> UpstreamSigningKeys for SignerJwks<Sec, K> {
    fn keys(&self) -> BoxFuture<'_, Vec<serde_json::Value>> {
        Box::pin(async move {
            let snapshot = self.snapshot.load();
            let servers = &snapshot.global.mcp.servers;
            let ids: Vec<McpServerId> = servers
                .iter()
                .filter(|row| publishes(row))
                .map(|row| row.id)
                .collect();
            let rotated = if ids.is_empty() {
                Vec::new()
            } else {
                self.rotated(&ids).await
            };
            published_signing_keys(&self.secrets, servers, &rotated).await
        })
    }

    fn server_keys(&self, server: McpServerId) -> BoxFuture<'_, Option<Vec<serde_json::Value>>> {
        Box::pin(async move {
            let snapshot = self.snapshot.load();
            // Only the snapshot is consulted before the server is known to be an active signer, so
            // an unknown id and every other server answer alike without touching the key store.
            let platform = snapshot.global.mcp.servers.iter();
            let organizations = snapshot
                .orgs
                .values()
                .flat_map(|org| org.mcp.servers.iter());
            let row = signing_server(platform.chain(organizations), server)?.clone();
            let rotated = self.rotated(&[row.id]).await;
            Some(server_signing_keys(&self.secrets, &row, &rotated).await)
        })
    }
}
