//! Server operations beyond plain CRUD (design §8.10.15, plan P7 Task 30): drafts, import, the
//! connection tests, health, pins and the public listing flag.
//!
//! What goes upstream: a definition the client supplied (unsaved or in a draft) is probed with the
//! headers the client wrote into it and nothing of the gateway's, and only through the connector's
//! egress policy; a saved server is probed under the administrator's own credential for it. A
//! failed probe is reported as a class, never as the upstream's text.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use aes_gcm::aead::rand_core::RngCore;
use aes_gcm::aead::{Aead, KeyInit, OsRng, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{EventId, McpServerId, OrgId, UserId};
use litellm_domain::mcp::auth::{ClientAuthMethod, UpstreamAuth};
use litellm_domain::mcp::pin::ToolDef;
use litellm_domain::mcp::server::{ApprovalStatus, McpServerDef, ServerInvalid, UpstreamTransport};
use litellm_domain::mcp::variable::VarScope;
use litellm_domain::money::Money;
use litellm_domain::secret_ref::SCHEME;
use litellm_ports::clock::IdGen;
use litellm_ports::config::{ConfigScope, McpServerRow};
use litellm_ports::credentials::{CredentialRepo, NewCredential};
use litellm_ports::mcp::{
    CallContext, CallerScope, ConnectError, CredentialSource, McpServerRepo, NewUserCredential,
    OutboundHeaders, ResolvedCredential, UpstreamConnector, UpstreamCredentialStore, UpstreamError,
    UserCredentialKind,
};
pub use litellm_ports::mcp_server_ops::DRAFT_TTL;
use litellm_ports::mcp_server_ops::{
    DraftClientSecret, DraftOAuthClient, DraftStore, HealthErrorClass, HealthStatus, ImportEntry,
    PromotedCredential, PromotedOAuthClient, ServerOpsRepo,
};
use litellm_ports::sandbox::SandboxRunner;
use litellm_ports::secrets::{Envelope, KekStore, SubkeyPurpose, SubkeySource};
use litellm_ports::tenancy::{Actor, AuditEntry};
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

use super::servers::{
    IdempotencyRequest, ReferencedFacts, ServerAdminError, check, check_price_write,
    idempotency_key, stated_default_price, validate, visible,
};
use crate::admin::tenancy::audit_entry;
use crate::platform::{acting_user, allowed};
use crate::secrets::CredentialService;

const DRAFT_AAD: &[u8] = b"litellm-mcp-draft-v1";
const NONCE_LEN: usize = 12;

/// Bounds and identity of the operations, from configuration.
#[derive(Debug, Clone)]
pub struct ServerOpsConfig {
    /// Recorded as `checked_by_instance` on health rows.
    pub instance: String,
    /// An on-demand health check younger than this answers with the stored row.
    pub health_min_interval: Duration,
    /// The most servers one import carries.
    pub import_max: usize,
}

/// Why a probe failed, without the upstream's words. `Blocked` is the egress policy refusing the
/// destination; it is stored as `unreachable`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeFailure {
    Blocked,
    Class(HealthErrorClass),
}

impl ProbeFailure {
    pub fn class(self) -> HealthErrorClass {
        match self {
            Self::Blocked => HealthErrorClass::Unreachable,
            Self::Class(class) => class,
        }
    }

    /// The name a reply shows.
    pub fn name(self) -> &'static str {
        match self {
            Self::Blocked => "destination_refused",
            Self::Class(class) => class.name(),
        }
    }
}

/// What a probe connects as.
#[derive(Debug, Clone, Copy)]
pub enum ProbeTarget<'a> {
    /// A definition the client wrote: its own static headers and no gateway credential.
    Unsaved(&'a McpServerDef),
    /// A saved server under the administrator's credential for it.
    Saved {
        row: &'a McpServerRow,
        admin: UserId,
    },
    /// A saved server under its own credential, for the health job: no administrator takes part,
    /// so a server that needs a per-user credential cannot be probed this way.
    Service(&'a McpServerRow),
}

/// Connects to an upstream and reads what it offers, for the tests, the health check and the pin.
pub trait ServerProbe: Send + Sync {
    fn list_tools<'a>(
        &'a self,
        target: ProbeTarget<'a>,
    ) -> BoxFuture<'a, Result<Vec<ToolDef>, ProbeFailure>>;

    /// Whether the sandbox runner of a stdio server answers. No process is started.
    fn runner_reachable(&self) -> BoxFuture<'_, bool>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CredentialIssue {
    /// The administrator has no credential for the server.
    Missing,
    Internal,
}

/// The credential an administrator probes a saved server with: the server's own, or the
/// administrator's per-user one for a server that takes none of its own.
pub trait ProbeCredentials: Send + Sync {
    fn resolve<'a>(
        &'a self,
        server: &'a McpServerRow,
        admin: UserId,
    ) -> BoxFuture<'a, Result<ResolvedCredential, CredentialIssue>>;

    /// The server's own credential, with no administrator.
    fn resolve_service<'a>(
        &'a self,
        server: &'a McpServerRow,
    ) -> BoxFuture<'a, Result<ResolvedCredential, CredentialIssue>>;
}

/// Reads the runner's state for stdio health.
pub struct RunnerStatus<R>(pub R);

impl<R: SandboxRunner> RunnerStatus<R> {
    async fn reachable(&self) -> bool {
        self.0.list_instances(None).await.is_ok()
    }
}

/// Limits of one probe.
#[derive(Debug, Clone, Copy)]
pub struct ProbeLimits {
    pub timeout: Duration,
    pub max_pages: usize,
}

/// [`ServerProbe`] over the real upstream connector.
pub struct ConnectorProbe<Cr, R> {
    connector: Arc<dyn UpstreamConnector>,
    credentials: Cr,
    runner: RunnerStatus<R>,
    limits: ProbeLimits,
}

impl<Cr: ProbeCredentials, R: SandboxRunner> ConnectorProbe<Cr, R> {
    pub fn new(
        connector: Arc<dyn UpstreamConnector>,
        credentials: Cr,
        runner: R,
        limits: ProbeLimits,
    ) -> ConnectorProbe<Cr, R> {
        ConnectorProbe {
            connector,
            credentials,
            runner: RunnerStatus(runner),
            limits,
        }
    }
}

fn connect_failure(error: &ConnectError) -> ProbeFailure {
    match error {
        ConnectError::Blocked => ProbeFailure::Blocked,
        ConnectError::Timeout => ProbeFailure::Class(HealthErrorClass::Timeout),
        ConnectError::AuthRejected | ConnectError::InsufficientScope { .. } => {
            ProbeFailure::Class(HealthErrorClass::AuthRequired)
        }
        ConnectError::Unavailable
        | ConnectError::RunnerUnavailable
        | ConnectError::RunnerBusy { .. } => ProbeFailure::Class(HealthErrorClass::Unreachable),
        ConnectError::Protocol(_) => ProbeFailure::Class(HealthErrorClass::UpstreamError),
    }
}

fn upstream_failure(error: &UpstreamError) -> ProbeFailure {
    match error {
        UpstreamError::Timeout => ProbeFailure::Class(HealthErrorClass::Timeout),
        UpstreamError::AuthRejected | UpstreamError::InsufficientScope { .. } => {
            ProbeFailure::Class(HealthErrorClass::AuthRequired)
        }
        UpstreamError::Unavailable => ProbeFailure::Class(HealthErrorClass::Unreachable),
        UpstreamError::Cancelled => ProbeFailure::Class(HealthErrorClass::Internal),
        UpstreamError::SessionExpired | UpstreamError::Rpc { .. } | UpstreamError::Protocol(_) => {
            ProbeFailure::Class(HealthErrorClass::UpstreamError)
        }
    }
}

/// What a probe reports when its credential cannot be resolved.
fn issue_failure(issue: CredentialIssue) -> ProbeFailure {
    match issue {
        CredentialIssue::Missing => ProbeFailure::Class(HealthErrorClass::AuthRequired),
        CredentialIssue::Internal => ProbeFailure::Class(HealthErrorClass::Internal),
    }
}

/// The credential of an unsaved definition: the headers the client wrote and nothing else.
fn client_credential(def: &McpServerDef) -> ResolvedCredential {
    let headers: BTreeMap<String, SecretValue> = def
        .static_headers
        .iter()
        .map(|(name, value)| (name.clone(), SecretValue::new(value.clone())))
        .collect();
    ResolvedCredential {
        headers: OutboundHeaders::new(headers),
        kind: CredentialSource::None,
        signer: None,
    }
}

impl<Cr: ProbeCredentials, R: SandboxRunner> ConnectorProbe<Cr, R> {
    async fn run(&self, target: ProbeTarget<'_>) -> Result<Vec<ToolDef>, ProbeFailure> {
        let (def, credential) = match target {
            ProbeTarget::Unsaved(def) => (def, client_credential(def)),
            ProbeTarget::Saved { row, admin } => {
                let credential = self
                    .credentials
                    .resolve(row, admin)
                    .await
                    .map_err(issue_failure)?;
                (&row.def, credential)
            }
            ProbeTarget::Service(row) => {
                let credential = self
                    .credentials
                    .resolve_service(row)
                    .await
                    .map_err(issue_failure)?;
                (&row.def, credential)
            }
        };
        let caller = match target {
            ProbeTarget::Unsaved(_) => CallerScope::default(),
            ProbeTarget::Saved { row, admin } => CallerScope {
                org: row.def.owner_org,
                user: Some(admin),
                ..CallerScope::default()
            },
            ProbeTarget::Service(row) => CallerScope {
                org: row.def.owner_org,
                ..CallerScope::default()
            },
        };
        let cancel = CancellationToken::new();
        let ctx = CallContext {
            request_id: format!("probe-{}", ulid::Ulid::new()),
            principal_ref: None,
            deadline: self.limits.timeout,
            cancel: cancel.clone(),
            caller,
            server_requests: None,
        };
        let client = self
            .connector
            .connect(def, &credential, None, &ctx)
            .await
            .map_err(|error| connect_failure(&error))?;
        let mut tools = Vec::new();
        let mut seen = BTreeSet::new();
        let mut cursor: Option<String> = None;
        for _ in 0..self.limits.max_pages {
            let page = client
                .list_tools(cursor.as_deref(), &cancel)
                .await
                .map_err(|error| upstream_failure(&error))?;
            tools.extend(page.tools);
            match page.next_cursor {
                None => return Ok(tools),
                Some(next) => {
                    if !seen.insert(next.clone()) {
                        return Err(ProbeFailure::Class(HealthErrorClass::UpstreamError));
                    }
                    cursor = Some(next);
                }
            }
        }
        Err(ProbeFailure::Class(HealthErrorClass::UpstreamError))
    }
}

impl<Cr: ProbeCredentials, R: SandboxRunner> ServerProbe for ConnectorProbe<Cr, R> {
    fn list_tools<'a>(
        &'a self,
        target: ProbeTarget<'a>,
    ) -> BoxFuture<'a, Result<Vec<ToolDef>, ProbeFailure>> {
        Box::pin(async move {
            match tokio::time::timeout(self.limits.timeout, self.run(target)).await {
                Ok(result) => result,
                Err(_) => Err(ProbeFailure::Class(HealthErrorClass::Timeout)),
            }
        })
    }

    fn runner_reachable(&self) -> BoxFuture<'_, bool> {
        Box::pin(self.runner.reachable())
    }
}

/// The OAuth token a draft obtained as the administrator; it becomes the administrator's own
/// credential for the saved server.
#[derive(Debug, Clone)]
pub struct DraftOAuthToken {
    pub secret: SecretValue,
    pub expires_at: Option<Timestamp>,
    pub scopes: Vec<String>,
    pub issuer: Option<String>,
    pub subject: Option<String>,
}

/// Where what a draft obtained goes when the draft is saved: the token to the per-user credential
/// store, the secret of a confidential client to a credential row of the saved server.
pub trait DraftTokens: Send + Sync {
    fn migrate<'a>(
        &'a self,
        user: UserId,
        org: OrgId,
        server: McpServerId,
        token: &'a DraftOAuthToken,
        audit: &'a AuditEntry,
    ) -> BoxFuture<'a, Result<(), ServerAdminError>>;

    /// The sealed credential row that holds `secret`, the client secret of `client_id`, for a
    /// server of `scope`. Nothing is written: the repository stores the row in the transaction
    /// that creates the server.
    fn seal_client_secret<'a>(
        &'a self,
        scope: ConfigScope,
        server: McpServerId,
        client_id: &'a str,
        secret: &'a DraftClientSecret,
    ) -> BoxFuture<'a, Result<NewCredential, ServerAdminError>>;
}

/// The payload of an `oauth_client_credentials` credential, borrowed so that the only copy of the
/// secret that outlives the call is the zeroized serialization.
#[derive(Serialize)]
struct ClientCredentialsPayload<'a> {
    token_endpoint: &'a str,
    client_id: &'a str,
    client_secret: &'a str,
}

/// [`DraftTokens`] over the per-user upstream credential store and the credential service.
pub struct CredentialDraftTokens<S, R: CredentialRepo, E: Envelope, K> {
    store: S,
    sealing: Arc<CredentialService<R, E>>,
    kek: K,
}

impl<S, R: CredentialRepo, E: Envelope, K> CredentialDraftTokens<S, R, E, K> {
    pub fn new(store: S, sealing: Arc<CredentialService<R, E>>, kek: K) -> Self {
        CredentialDraftTokens {
            store,
            sealing,
            kek,
        }
    }
}

impl<S, R, E, K> DraftTokens for CredentialDraftTokens<S, R, E, K>
where
    S: UpstreamCredentialStore,
    R: CredentialRepo,
    E: Envelope,
    K: KekStore,
{
    fn seal_client_secret<'a>(
        &'a self,
        scope: ConfigScope,
        server: McpServerId,
        client_id: &'a str,
        secret: &'a DraftClientSecret,
    ) -> BoxFuture<'a, Result<NewCredential, ServerAdminError>> {
        Box::pin(async move {
            // A value that parses as a `secret://` reference would be resolved from the secret
            // backends when the client authenticates, so an authorization server could name a
            // platform secret as its own client secret: never stored.
            if secret.secret.expose().starts_with(SCHEME) {
                tracing::warn!(event = "mcp_draft_client_secret_refused", server = %server);
                return Err(ServerAdminError::DraftClientUnusable);
            }
            let payload = Zeroizing::new(
                serde_json::to_vec(&ClientCredentialsPayload {
                    token_endpoint: secret.token_endpoint.as_str(),
                    client_id,
                    client_secret: secret.secret.expose(),
                })
                .map_err(|_| ServerAdminError::Unavailable)?,
            );
            let active = self
                .kek
                .state()
                .await
                .map_err(|error| {
                    tracing::error!(event = "mcp_draft_client_secret_kek_unreadable", %error);
                    ServerAdminError::Unavailable
                })?
                .active;
            self.sealing
                .prepare_new(
                    scope,
                    None,
                    &format!("mcp-oauth-client-{server}"),
                    CredentialKind::OauthClientCredentials,
                    &payload,
                    None,
                    Vec::new(),
                    &active,
                )
                .map_err(|error| {
                    tracing::warn!(event = "mcp_draft_client_secret_refused", server = %server, %error);
                    ServerAdminError::DraftClientUnusable
                })
        })
    }

    fn migrate<'a>(
        &'a self,
        user: UserId,
        org: OrgId,
        server: McpServerId,
        token: &'a DraftOAuthToken,
        audit: &'a AuditEntry,
    ) -> BoxFuture<'a, Result<(), ServerAdminError>> {
        Box::pin(async move {
            let credential = NewUserCredential {
                user,
                org,
                server,
                kind: UserCredentialKind::OAuth,
                secret: token.secret.clone(),
                expires_at: token.expires_at,
                scopes: token.scopes.clone(),
                issuer: token.issuer.clone(),
                subject: token.subject.clone(),
                binding_proof: None,
            };
            self.store
                .put(&credential, audit)
                .await
                .map(drop)
                .map_err(|error| {
                    tracing::error!(event = "mcp_draft_token_migration_failed", %error);
                    ServerAdminError::Unavailable
                })
        })
    }
}

/// One draft as its creator sees it; the token is never shown.
#[derive(Debug, Clone)]
pub struct DraftContents {
    pub id: String,
    pub owner_org: Option<OrgId>,
    pub body: Value,
    pub oauth_client: Option<DraftOAuthClient>,
    pub has_oauth_token: bool,
}

#[derive(Serialize, Deserialize)]
struct StoredClientSecret {
    secret: String,
    token_endpoint: String,
}

#[derive(Serialize, Deserialize)]
struct StoredClient {
    issuer: String,
    client_id: String,
    redirect_uris: Vec<String>,
    expires_micros: Option<i64>,
    #[serde(default)]
    secret: Option<StoredClientSecret>,
    #[serde(default)]
    auth_method: Option<String>,
}

/// The method a promoted client authenticates with: the one its registration returned, or, when
/// the registration named none, the RFC 7591 default (`client_secret_basic` for a client with a
/// secret, `none` for one without). A method that does not fit the secret, or that a client
/// cannot be registered with, is not stored.
pub fn promoted_method(
    named: Option<&str>,
    has_secret: bool,
) -> Result<ClientAuthMethod, ServerAdminError> {
    let method = match named {
        None if has_secret => ClientAuthMethod::ClientSecretBasic,
        None => ClientAuthMethod::None,
        Some(name) => {
            ClientAuthMethod::registered(name).ok_or(ServerAdminError::DraftClientUnusable)?
        }
    };
    if (method == ClientAuthMethod::None) == has_secret {
        return Err(ServerAdminError::DraftClientUnusable);
    }
    Ok(method)
}

impl From<DraftOAuthClient> for StoredClient {
    fn from(client: DraftOAuthClient) -> StoredClient {
        StoredClient {
            issuer: client.issuer,
            client_id: client.client_id,
            redirect_uris: client.redirect_uris,
            expires_micros: client.expires_at.map(|at| at.as_microsecond()),
            auth_method: client.token_endpoint_auth_method,
            secret: client.client_secret.map(|held| StoredClientSecret {
                secret: held.secret.expose().to_owned(),
                token_endpoint: held.token_endpoint.to_string(),
            }),
        }
    }
}

impl StoredClient {
    /// The secret of the client as the repository seals it; `None` for a public client. An
    /// unreadable stored endpoint makes the secret unusable, never absent.
    fn client_secret(&self) -> Result<Option<DraftClientSecret>, ServerAdminError> {
        self.secret
            .as_ref()
            .map(|stored| -> Result<DraftClientSecret, ServerAdminError> {
                Ok(DraftClientSecret {
                    secret: SecretValue::new(stored.secret.clone()),
                    token_endpoint: stored
                        .token_endpoint
                        .parse()
                        .map_err(|_| ServerAdminError::DraftClientUnusable)?,
                })
            })
            .transpose()
    }
}

#[derive(Serialize, Deserialize)]
struct StoredToken {
    secret: String,
    expires_micros: Option<i64>,
    scopes: Vec<String>,
    issuer: Option<String>,
    subject: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct DraftRecord {
    creator: String,
    owner_org: Option<String>,
    body: Value,
    oauth_client: Option<StoredClient>,
    oauth_token: Option<StoredToken>,
}

fn micros_to_timestamp(micros: i64) -> Option<Timestamp> {
    Timestamp::from_microsecond(micros).ok()
}

impl DraftRecord {
    fn contents(&self, id: &str) -> Result<DraftContents, ServerAdminError> {
        let owner_org = self
            .owner_org
            .as_deref()
            .map(|raw| {
                raw.parse::<OrgId>()
                    .map_err(|_| ServerAdminError::Unavailable)
            })
            .transpose()?;
        Ok(DraftContents {
            id: id.to_owned(),
            owner_org,
            body: self.body.clone(),
            oauth_client: self.oauth_client.as_ref().map(|client| DraftOAuthClient {
                issuer: client.issuer.clone(),
                client_id: client.client_id.clone(),
                redirect_uris: client.redirect_uris.clone(),
                expires_at: client.expires_micros.and_then(micros_to_timestamp),
                client_secret: None,
                token_endpoint_auth_method: client.auth_method.clone(),
            }),
            has_oauth_token: self.oauth_token.is_some(),
        })
    }
}

fn draft_aad(id: &str, creator: UserId) -> Vec<u8> {
    [DRAFT_AAD, id.as_bytes(), creator.to_string().as_bytes()].concat()
}

/// A health row as a reply shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthView {
    pub status: HealthStatus,
    pub error_class: Option<HealthErrorClass>,
    pub checked_at: Option<Timestamp>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ProbeOutcome {
    Listed(Vec<ToolDef>),
    Failed(ProbeFailure),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeInput<'a> {
    Unsaved(&'a McpServerDef),
    Saved(McpServerId),
}

/// Why one server of an import was not written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportItemError {
    Forbidden,
    Invalid(ServerInvalid),
    NameTaken,
    PrefixTaken,
    /// Another server of the import failed, so nothing was written.
    NotApplied,
    Unavailable,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportItem {
    Created(McpServerId),
    Failed(ImportItemError),
}

/// The per-item results of an import; `committed` is false when nothing was written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportReport {
    pub committed: bool,
    pub items: Vec<ImportItem>,
}

pub trait ServerOpsFlows: Send + Sync + 'static {
    /// Each server comes with its default per-call price (ruling 108).
    fn import(
        &self,
        actor: &Actor,
        defs: Vec<(McpServerDef, Money)>,
    ) -> impl Future<Output = Result<ImportReport, ServerAdminError>> + Send;

    fn probe(
        &self,
        actor: &Actor,
        input: ProbeInput<'_>,
    ) -> impl Future<Output = Result<ProbeOutcome, ServerAdminError>> + Send;

    /// The stored health of a server; with `refresh` a check runs first unless the stored one is
    /// younger than the minimum interval.
    fn health(
        &self,
        actor: &Actor,
        id: McpServerId,
        refresh: bool,
    ) -> impl Future<Output = Result<HealthView, ServerAdminError>> + Send;

    /// Pins the tools the upstream offers now and returns them.
    fn pin(
        &self,
        actor: &Actor,
        id: McpServerId,
    ) -> impl Future<Output = Result<Vec<ToolDef>, ServerAdminError>> + Send;

    fn unpin(
        &self,
        actor: &Actor,
        id: McpServerId,
    ) -> impl Future<Output = Result<(), ServerAdminError>> + Send;

    fn set_public_listing(
        &self,
        actor: &Actor,
        id: McpServerId,
        listed: bool,
        expected_version: u64,
    ) -> impl Future<Output = Result<McpServerRow, ServerAdminError>> + Send;

    /// Stores a draft for its creator for five minutes and returns its id.
    fn create_draft(
        &self,
        actor: &Actor,
        def: &McpServerDef,
        body: Value,
    ) -> impl Future<Output = Result<String, ServerAdminError>> + Send;

    /// The draft, for its creator only; anyone else finds nothing.
    fn open_draft(
        &self,
        actor: &Actor,
        id: &str,
    ) -> impl Future<Output = Result<DraftContents, ServerAdminError>> + Send;

    fn discard_draft(
        &self,
        actor: &Actor,
        id: &str,
    ) -> impl Future<Output = Result<(), ServerAdminError>> + Send;

    /// Records what an OAuth flow of the draft obtained, so that saving the draft carries it over.
    fn attach_draft_oauth(
        &self,
        actor: &Actor,
        id: &str,
        client: Option<DraftOAuthClient>,
        token: Option<DraftOAuthToken>,
    ) -> impl Future<Output = Result<(), ServerAdminError>> + Send;

    /// The definition of the saved server `id` for an upstream registration of its OAuth client:
    /// only for a caller who may write the server's owner scope, and only while the server has no
    /// client yet.
    fn oauth_client_target(
        &self,
        actor: &Actor,
        id: McpServerId,
    ) -> impl Future<Output = Result<McpServerDef, ServerAdminError>> + Send;

    /// Stores the OAuth client a registration obtained for the saved server `id` the way saving a
    /// draft stores the client of the draft: a confidential client's secret becomes a credential
    /// row of the server's owner scope, in one transaction with the client row, audited.
    fn register_oauth_client(
        &self,
        actor: &Actor,
        id: McpServerId,
        client: DraftOAuthClient,
    ) -> impl Future<Output = Result<(), ServerAdminError>> + Send;

    /// Saves a draft as a server: creates it from `def`, carries over the OAuth client and token
    /// the draft obtained, and removes the draft.
    fn save_draft(
        &self,
        actor: &Actor,
        id: &str,
        def: McpServerDef,
        default_price: Money,
        idempotency: Option<IdempotencyRequest>,
    ) -> impl Future<Output = Result<McpServerId, ServerAdminError>> + Send;
}

pub struct ServerOps<R, G, P, D, K, T> {
    repo: R,
    ids: G,
    probe: P,
    drafts: D,
    keys: K,
    tokens: T,
    config: ServerOpsConfig,
}

impl<R, G, P, D, K, T> ServerOps<R, G, P, D, K, T> {
    pub fn new(
        repo: R,
        ids: G,
        probe: P,
        drafts: D,
        keys: K,
        tokens: T,
        config: ServerOpsConfig,
    ) -> ServerOps<R, G, P, D, K, T> {
        ServerOps {
            repo,
            ids,
            probe,
            drafts,
            keys,
            tokens,
            config,
        }
    }
}

/// A server that uses a credential of the calling user (or the caller's own) cannot be checked
/// with one of its own.
pub(crate) fn takes_user_credential(row: &McpServerRow) -> bool {
    matches!(
        row.def.auth,
        UpstreamAuth::Byok { .. }
            | UpstreamAuth::Oauth2AuthorizationCode { .. }
            | UpstreamAuth::Oauth2TokenExchange { .. }
            | UpstreamAuth::Oauth2IdJag { .. }
            | UpstreamAuth::OauthDelegate { .. }
            | UpstreamAuth::OauthPassthrough
            | UpstreamAuth::TruePassthrough
    ) || row.variables.iter().any(|v| v.scope == VarScope::User)
}

fn probe_failed(failure: ProbeFailure) -> ServerAdminError {
    ServerAdminError::ProbeFailed(failure.name())
}

impl<R, G, P, D, K, T> ServerOps<R, G, P, D, K, T>
where
    R: McpServerRepo + ServerOpsRepo,
    G: IdGen,
    P: ServerProbe,
    D: DraftStore,
    K: SubkeySource,
    T: DraftTokens,
{
    fn seal(
        &self,
        record: &DraftRecord,
        id: &str,
        creator: UserId,
    ) -> Result<Vec<u8>, ServerAdminError> {
        let plaintext = serde_json::to_vec(record).map_err(|_| ServerAdminError::Unavailable)?;
        let ring = self
            .keys
            .subkeys(SubkeyPurpose::McpDraft)
            .map_err(|_| ServerAdminError::Unavailable)?;
        let active = ring.first().ok_or(ServerAdminError::Unavailable)?;
        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(active.as_slice()));
        let mut nonce = [0_u8; NONCE_LEN];
        OsRng.fill_bytes(&mut nonce);
        let aad = draft_aad(id, creator);
        let sealed = cipher
            .encrypt(
                Nonce::from_slice(&nonce),
                Payload {
                    msg: &plaintext,
                    aad: &aad,
                },
            )
            .map_err(|_| ServerAdminError::Unavailable)?;
        Ok([nonce.as_slice(), &sealed].concat())
    }

    /// The record when `creator` sealed it for `id`; anything else is as absent.
    fn open(&self, raw: &[u8], id: &str, creator: UserId) -> Result<DraftRecord, ServerAdminError> {
        let (nonce, body) = raw
            .split_at_checked(NONCE_LEN)
            .ok_or(ServerAdminError::NotFound)?;
        let ring = self
            .keys
            .subkeys(SubkeyPurpose::McpDraft)
            .map_err(|_| ServerAdminError::Unavailable)?;
        let aad = draft_aad(id, creator);
        let opened = ring
            .iter()
            .find_map(|key| {
                Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key.as_slice()))
                    .decrypt(
                        Nonce::from_slice(nonce),
                        Payload {
                            msg: body,
                            aad: &aad,
                        },
                    )
                    .ok()
            })
            .ok_or(ServerAdminError::NotFound)?;
        let record: DraftRecord =
            serde_json::from_slice(&opened).map_err(|_| ServerAdminError::NotFound)?;
        if record.creator != creator.to_string() {
            return Err(ServerAdminError::NotFound);
        }
        Ok(record)
    }

    async fn load_draft(
        &self,
        actor: &Actor,
        id: &str,
    ) -> Result<(DraftRecord, UserId), ServerAdminError> {
        let user = acting_user(actor).ok_or(ServerAdminError::Forbidden)?;
        let raw = self
            .drafts
            .get(id)
            .await
            .map_err(|_| ServerAdminError::Unavailable)?
            .ok_or(ServerAdminError::NotFound)?;
        Ok((self.open(&raw, id, user)?, user))
    }

    async fn store_draft(
        &self,
        record: &DraftRecord,
        id: &str,
        user: UserId,
    ) -> Result<(), ServerAdminError> {
        let sealed = self.seal(record, id, user)?;
        self.drafts
            .put(id, sealed, DRAFT_TTL)
            .await
            .map_err(|_| ServerAdminError::Unavailable)
    }

    /// The client of a draft as the saved server gets it: a confidential client's secret becomes
    /// a sealed credential row of the server's owner scope, stored in the transaction that
    /// creates the server and audited in it. Nothing is stored here.
    async fn promote_client(
        &self,
        actor: &Actor,
        server: McpServerId,
        owner: Option<OrgId>,
        client: &StoredClient,
    ) -> Result<PromotedOAuthClient, ServerAdminError> {
        let credential = match client.client_secret()? {
            Some(held) => {
                let scope = owner.map_or(ConfigScope::Global, ConfigScope::Org);
                Some(PromotedCredential {
                    credential: self
                        .tokens
                        .seal_client_secret(scope, server, &client.client_id, &held)
                        .await?,
                    audit: audit_entry(actor, EventId::new(self.ids.ulid())),
                })
            }
            None => None,
        };
        let auth_method = promoted_method(client.auth_method.as_deref(), credential.is_some())?;
        Ok(PromotedOAuthClient {
            issuer: client.issuer.clone(),
            client_id: client.client_id.clone(),
            redirect_uris: client.redirect_uris.clone(),
            expires_at: client.expires_micros.and_then(micros_to_timestamp),
            credential,
            auth_method,
        })
    }

    async fn record_probe_health(
        &self,
        row: &McpServerRow,
        outcome: Result<(), ProbeFailure>,
    ) -> Result<HealthView, ServerAdminError> {
        let (status, class) = match outcome {
            Ok(()) => (HealthStatus::Healthy, None),
            Err(failure) => (HealthStatus::Unhealthy, Some(failure.class())),
        };
        self.repo
            .record_health(row.id, status, class, &self.config.instance)
            .await?;
        Ok(HealthView {
            status,
            error_class: class,
            checked_at: Some(Timestamp::now()),
        })
    }
}

fn import_error(error: litellm_ports::mcp::ServerRepoError) -> ImportItemError {
    use litellm_ports::mcp::ServerRepoError as E;
    match error {
        E::NameTaken => ImportItemError::NameTaken,
        E::PrefixTaken => ImportItemError::PrefixTaken,
        other => {
            tracing::error!(event = "mcp_server_import_failed", error = %other);
            ImportItemError::Unavailable
        }
    }
}

impl<R, G, P, D, K, T> ServerOpsFlows for ServerOps<R, G, P, D, K, T>
where
    R: McpServerRepo + ServerOpsRepo + 'static,
    G: IdGen + 'static,
    P: ServerProbe + 'static,
    D: DraftStore + 'static,
    K: SubkeySource + 'static,
    T: DraftTokens + 'static,
{
    async fn import(
        &self,
        actor: &Actor,
        defs: Vec<(McpServerDef, Money)>,
    ) -> Result<ImportReport, ServerAdminError> {
        if defs.len() > self.config.import_max {
            return Err(ServerAdminError::TooLarge);
        }
        let by = acting_user(actor).ok_or(ServerAdminError::Forbidden)?;
        for (_, price) in &defs {
            stated_default_price(*price)?;
        }
        let mut items: Vec<Option<ImportItemError>> = Vec::with_capacity(defs.len());
        let mut entries = Vec::with_capacity(defs.len());
        for (mut def, default_price) in defs {
            let write = Action::Write(AdminResource::McpServers);
            let price_write = Action::Write(AdminResource::McpToolPrices);
            if !allowed(actor, write, def.owner_org)
                || !allowed(actor, price_write, def.owner_org)
            {
                items.push(Some(ImportItemError::Forbidden));
                continue;
            }
            def.approval_status = ApprovalStatus::Active;
            match validate(actor, &def, ReferencedFacts::default()) {
                Ok(()) => items.push(None),
                Err(ServerAdminError::Invalid(reason)) => {
                    items.push(Some(ImportItemError::Invalid(reason)));
                    continue;
                }
                Err(_) => {
                    items.push(Some(ImportItemError::Unavailable));
                    continue;
                }
            }
            entries.push(ImportEntry {
                audit: audit_entry(actor, EventId::new(self.ids.ulid())),
                id: McpServerId::new(self.ids.ulid()),
                def,
                default_price,
            });
        }
        if items.iter().any(Option::is_some) {
            return Ok(ImportReport {
                committed: false,
                items: items
                    .into_iter()
                    .map(|error| ImportItem::Failed(error.unwrap_or(ImportItemError::NotApplied)))
                    .collect(),
            });
        }
        match self.repo.create_many(&entries, by).await {
            Ok(()) => Ok(ImportReport {
                committed: true,
                items: entries.iter().map(|e| ImportItem::Created(e.id)).collect(),
            }),
            Err(failure) => Ok(ImportReport {
                committed: false,
                items: (0..entries.len())
                    .map(|index| {
                        ImportItem::Failed(if index == failure.index {
                            import_error(failure.error.clone())
                        } else {
                            ImportItemError::NotApplied
                        })
                    })
                    .collect(),
            }),
        }
    }

    async fn probe(
        &self,
        actor: &Actor,
        input: ProbeInput<'_>,
    ) -> Result<ProbeOutcome, ServerAdminError> {
        let write = Action::Write(AdminResource::McpServers);
        let result = match input {
            ProbeInput::Unsaved(def) => {
                check(actor, write, def.owner_org)?;
                if matches!(
                    def.transport,
                    UpstreamTransport::Stdio | UpstreamTransport::Openapi
                ) {
                    return Err(ServerAdminError::NotTestable);
                }
                validate(actor, def, ReferencedFacts::default())?;
                self.probe.list_tools(ProbeTarget::Unsaved(def)).await
            }
            ProbeInput::Saved(id) => {
                let row = visible(&self.repo, actor, id).await?;
                check(actor, write, row.def.owner_org)?;
                if matches!(
                    row.def.transport,
                    UpstreamTransport::Stdio | UpstreamTransport::Openapi
                ) {
                    return Err(ServerAdminError::NotTestable);
                }
                let admin = acting_user(actor).ok_or(ServerAdminError::Forbidden)?;
                self.probe
                    .list_tools(ProbeTarget::Saved { row: &row, admin })
                    .await
            }
        };
        Ok(match result {
            Ok(tools) => ProbeOutcome::Listed(tools),
            Err(failure) => {
                tracing::info!(event = "mcp_server_probe_failed", class = failure.name());
                ProbeOutcome::Failed(failure)
            }
        })
    }

    async fn health(
        &self,
        actor: &Actor,
        id: McpServerId,
        refresh: bool,
    ) -> Result<HealthView, ServerAdminError> {
        let row = visible(&self.repo, actor, id).await?;
        let stored = self.repo.health(id).await?;
        let stored_view = stored.as_ref().map(|h| HealthView {
            status: h.status,
            error_class: h.error_class,
            checked_at: Some(h.checked_at),
        });
        if !refresh {
            return Ok(stored_view.unwrap_or(HealthView {
                status: HealthStatus::Unknown,
                error_class: None,
                checked_at: None,
            }));
        }
        if let Some(h) = &stored {
            let age_ms = Timestamp::now().as_millisecond() - h.checked_at.as_millisecond();
            let min_ms =
                i64::try_from(self.config.health_min_interval.as_millis()).unwrap_or(i64::MAX);
            if age_ms < min_ms {
                return Ok(stored_view.unwrap_or(HealthView {
                    status: h.status,
                    error_class: h.error_class,
                    checked_at: Some(h.checked_at),
                }));
            }
        }
        if takes_user_credential(&row) {
            self.repo
                .record_health(id, HealthStatus::Unknown, None, &self.config.instance)
                .await?;
            return Ok(HealthView {
                status: HealthStatus::Unknown,
                error_class: None,
                checked_at: Some(Timestamp::now()),
            });
        }
        match row.def.transport {
            UpstreamTransport::Stdio => {
                let reachable = self.probe.runner_reachable().await;
                let (status, class) = if reachable {
                    (HealthStatus::Reachable, None)
                } else {
                    (HealthStatus::Unhealthy, Some(HealthErrorClass::Unreachable))
                };
                self.repo
                    .record_health(id, status, class, &self.config.instance)
                    .await?;
                Ok(HealthView {
                    status,
                    error_class: class,
                    checked_at: Some(Timestamp::now()),
                })
            }
            UpstreamTransport::Openapi => {
                self.repo
                    .record_health(id, HealthStatus::Unknown, None, &self.config.instance)
                    .await?;
                Ok(HealthView {
                    status: HealthStatus::Unknown,
                    error_class: None,
                    checked_at: Some(Timestamp::now()),
                })
            }
            UpstreamTransport::Http | UpstreamTransport::Sse => {
                let admin = acting_user(actor).ok_or(ServerAdminError::Forbidden)?;
                let outcome = self
                    .probe
                    .list_tools(ProbeTarget::Saved { row: &row, admin })
                    .await
                    .map(drop);
                self.record_probe_health(&row, outcome).await
            }
        }
    }

    async fn pin(&self, actor: &Actor, id: McpServerId) -> Result<Vec<ToolDef>, ServerAdminError> {
        let row = visible(&self.repo, actor, id).await?;
        check(actor, Action::McpPin, row.def.owner_org)?;
        let admin = acting_user(actor).ok_or(ServerAdminError::Forbidden)?;
        if matches!(
            row.def.transport,
            UpstreamTransport::Stdio | UpstreamTransport::Openapi
        ) {
            return Err(ServerAdminError::NotTestable);
        }
        let tools = self
            .probe
            .list_tools(ProbeTarget::Saved { row: &row, admin })
            .await
            .map_err(|failure| {
                if failure == ProbeFailure::Class(HealthErrorClass::AuthRequired)
                    && takes_user_credential(&row)
                {
                    ServerAdminError::PinRequiresCredential
                } else {
                    probe_failed(failure)
                }
            })?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo.pin(&audit, id, &tools, admin).await?;
        Ok(tools)
    }

    async fn unpin(&self, actor: &Actor, id: McpServerId) -> Result<(), ServerAdminError> {
        let row = visible(&self.repo, actor, id).await?;
        check(actor, Action::McpPin, row.def.owner_org)?;
        let admin = acting_user(actor).ok_or(ServerAdminError::Forbidden)?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.pin(&audit, id, &[], admin).await?)
    }

    async fn set_public_listing(
        &self,
        actor: &Actor,
        id: McpServerId,
        listed: bool,
        expected_version: u64,
    ) -> Result<McpServerRow, ServerAdminError> {
        let row = visible(&self.repo, actor, id).await?;
        check(actor, Action::McpMakePublic, row.def.owner_org)?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self
            .repo
            .set_public_listing(&audit, id, listed, expected_version)
            .await?)
    }

    async fn create_draft(
        &self,
        actor: &Actor,
        def: &McpServerDef,
        body: Value,
    ) -> Result<String, ServerAdminError> {
        check(
            actor,
            Action::Write(AdminResource::McpServers),
            def.owner_org,
        )?;
        let user = acting_user(actor).ok_or(ServerAdminError::Forbidden)?;
        validate(actor, def, ReferencedFacts::default())?;
        let id = self.ids.ulid().to_string();
        let record = DraftRecord {
            creator: user.to_string(),
            owner_org: def.owner_org.map(|org| org.to_string()),
            body,
            oauth_client: None,
            oauth_token: None,
        };
        self.store_draft(&record, &id, user).await?;
        Ok(id)
    }

    async fn open_draft(&self, actor: &Actor, id: &str) -> Result<DraftContents, ServerAdminError> {
        let (record, _) = self.load_draft(actor, id).await?;
        record.contents(id)
    }

    async fn discard_draft(&self, actor: &Actor, id: &str) -> Result<(), ServerAdminError> {
        self.load_draft(actor, id).await?;
        self.drafts
            .delete(id)
            .await
            .map(drop)
            .map_err(|_| ServerAdminError::Unavailable)
    }

    async fn attach_draft_oauth(
        &self,
        actor: &Actor,
        id: &str,
        client: Option<DraftOAuthClient>,
        token: Option<DraftOAuthToken>,
    ) -> Result<(), ServerAdminError> {
        let (mut record, user) = self.load_draft(actor, id).await?;
        if let Some(client) = client {
            record.oauth_client = Some(StoredClient::from(client));
        }
        if let Some(token) = token {
            record.oauth_token = Some(StoredToken {
                secret: token.secret.expose().to_owned(),
                expires_micros: token.expires_at.map(|at| at.as_microsecond()),
                scopes: token.scopes,
                issuer: token.issuer,
                subject: token.subject,
            });
        }
        self.store_draft(&record, id, user).await
    }

    async fn oauth_client_target(
        &self,
        actor: &Actor,
        id: McpServerId,
    ) -> Result<McpServerDef, ServerAdminError> {
        let row = visible(&self.repo, actor, id).await?;
        check(
            actor,
            Action::Write(AdminResource::McpServers),
            row.def.owner_org,
        )?;
        if self.repo.has_oauth_client(id).await? {
            return Err(ServerAdminError::OauthClientExists);
        }
        Ok(row.def)
    }

    async fn register_oauth_client(
        &self,
        actor: &Actor,
        id: McpServerId,
        client: DraftOAuthClient,
    ) -> Result<(), ServerAdminError> {
        let row = visible(&self.repo, actor, id).await?;
        check(
            actor,
            Action::Write(AdminResource::McpServers),
            row.def.owner_org,
        )?;
        let promoted = self
            .promote_client(actor, id, row.def.owner_org, &StoredClient::from(client))
            .await?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.set_oauth_client(&audit, id, &promoted).await?)
    }

    async fn save_draft(
        &self,
        actor: &Actor,
        id: &str,
        mut def: McpServerDef,
        default_price: Money,
        idempotency: Option<IdempotencyRequest>,
    ) -> Result<McpServerId, ServerAdminError> {
        let (record, user) = self.load_draft(actor, id).await?;
        let contents = record.contents(id)?;
        check(
            actor,
            Action::Write(AdminResource::McpServers),
            def.owner_org,
        )?;
        check_price_write(actor, def.owner_org)?;
        if contents.owner_org != def.owner_org {
            return Err(ServerAdminError::Invalid(ServerInvalid::BadName(
                "owner_org",
            )));
        }
        def.approval_status = ApprovalStatus::Active;
        let default_price = stated_default_price(default_price)?;
        validate(actor, &def, ReferencedFacts::default())?;
        let server = McpServerId::new(self.ids.ulid());
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let key = idempotency_key(actor, idempotency);
        let promoted = match record.oauth_client.as_ref() {
            Some(client) => Some(
                self.promote_client(actor, server, def.owner_org, client)
                    .await?,
            ),
            None => None,
        };
        let created = self
            .repo
            .create(
                &audit,
                server,
                &def,
                default_price,
                &litellm_ports::mcp::ServerCredentialRefs::default(),
                user,
                promoted.as_ref(),
                key.as_ref(),
            )
            .await?;
        if let (Some(token), Some(org)) = (record.oauth_token.as_ref(), def.owner_org) {
            let token = DraftOAuthToken {
                secret: SecretValue::new(token.secret.clone()),
                expires_at: token.expires_micros.and_then(micros_to_timestamp),
                scopes: token.scopes.clone(),
                issuer: token.issuer.clone(),
                subject: token.subject.clone(),
            };
            let token_audit = audit_entry(actor, EventId::new(self.ids.ulid()));
            self.tokens
                .migrate(user, org, created, &token, &token_audit)
                .await?;
        }
        self.drafts
            .delete(id)
            .await
            .map_err(|_| ServerAdminError::Unavailable)?;
        Ok(created)
    }
}

impl<P: ServerProbe + ?Sized> ServerProbe for Arc<P> {
    fn list_tools<'a>(
        &'a self,
        target: ProbeTarget<'a>,
    ) -> BoxFuture<'a, Result<Vec<ToolDef>, ProbeFailure>> {
        (**self).list_tools(target)
    }

    fn runner_reachable(&self) -> BoxFuture<'_, bool> {
        (**self).runner_reachable()
    }
}
