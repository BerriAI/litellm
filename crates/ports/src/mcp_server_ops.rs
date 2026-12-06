//! Contracts of the server operations beyond plain CRUD (design §8.10.15, plan P7 Task 30):
//! import in one transaction, draft storage, health rows, pinned catalogs, the public listing
//! flag, promotion of a draft with its OAuth client, and OpenAPI spec rows.

use std::future::Future;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::ids::{McpOpenapiSpecId, McpServerId, OrgId, UserId};
use litellm_domain::mcp::auth::ClientAuthMethod;
use litellm_domain::mcp::pin::ToolDef;
use litellm_domain::mcp::server::McpServerDef;
use litellm_domain::money::Money;
use litellm_util::secret::SecretValue;
use url::Url;

use crate::config::McpServerRow;
use crate::credentials::NewCredential;

use crate::jobs::{JobError, LeaderLease};
use crate::mcp::ServerRepoError;
use crate::tenancy::AuditEntry;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HealthStatus {
    Healthy,
    Reachable,
    Unhealthy,
    Unknown,
}

impl HealthStatus {
    pub fn name(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::Reachable => "reachable",
            Self::Unhealthy => "unhealthy",
            Self::Unknown => "unknown",
        }
    }

    pub fn from_name(name: &str) -> Option<HealthStatus> {
        match name {
            "healthy" => Some(Self::Healthy),
            "reachable" => Some(Self::Reachable),
            "unhealthy" => Some(Self::Unhealthy),
            "unknown" => Some(Self::Unknown),
            _ => None,
        }
    }
}

/// The sanitized class of a failed check; the text of an upstream error is never stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HealthErrorClass {
    Timeout,
    Unreachable,
    UpstreamError,
    AuthRequired,
    Internal,
}

impl HealthErrorClass {
    pub fn name(self) -> &'static str {
        match self {
            Self::Timeout => "timeout",
            Self::Unreachable => "unreachable",
            Self::UpstreamError => "upstream_error",
            Self::AuthRequired => "auth_required",
            Self::Internal => "internal",
        }
    }

    pub fn from_name(name: &str) -> Option<HealthErrorClass> {
        match name {
            "timeout" => Some(Self::Timeout),
            "unreachable" => Some(Self::Unreachable),
            "upstream_error" => Some(Self::UpstreamError),
            "auth_required" => Some(Self::AuthRequired),
            "internal" => Some(Self::Internal),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerHealth {
    pub status: HealthStatus,
    pub error_class: Option<HealthErrorClass>,
    pub checked_at: Timestamp,
    pub checked_by_instance: Option<String>,
}

/// One server of an import.
#[derive(Debug, Clone)]
pub struct ImportEntry {
    pub audit: AuditEntry,
    pub id: McpServerId,
    pub def: McpServerDef,
    /// The server's default per-call price, written as its `*` price row (ruling 108).
    pub default_price: Money,
}

/// Why an import wrote nothing: the entry at `index` failed and the transaction rolled back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportFailure {
    pub index: usize,
    pub error: ServerRepoError,
}

/// The secret of a confidential client a draft registered, with the endpoint it authenticates at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftClientSecret {
    pub secret: SecretValue,
    pub token_endpoint: Url,
}

/// The OAuth client a draft obtained from its upstream, carried to the saved server.
/// `client_secret` is set only on what the relay attaches to the draft; reading a draft back
/// never returns it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftOAuthClient {
    pub issuer: String,
    pub client_id: String,
    pub redirect_uris: Vec<String>,
    pub expires_at: Option<Timestamp>,
    pub client_secret: Option<DraftClientSecret>,
    /// The method the registration returned; a client without one is public when it has no
    /// secret and `client_secret_basic` (the RFC 7591 default) when it has one.
    pub token_endpoint_auth_method: Option<String>,
}

/// A credential row of a promoted client's secret, already sealed, with the audit entry written
/// in the transaction that stores it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromotedCredential {
    pub credential: NewCredential,
    pub audit: AuditEntry,
}

/// The OAuth client of a draft as the repository links it to the saved server. A confidential
/// client's secret reaches the repository only as `credential`, sealed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromotedOAuthClient {
    pub issuer: String,
    pub client_id: String,
    pub redirect_uris: Vec<String>,
    pub expires_at: Option<Timestamp>,
    pub credential: Option<PromotedCredential>,
    pub auth_method: ClientAuthMethod,
}

pub trait ServerOpsRepo: Send + Sync {
    /// Inserts every entry in one transaction; the first failing entry rolls all of them back.
    fn create_many(
        &self,
        entries: &[ImportEntry],
        created_by: UserId,
    ) -> impl Future<Output = Result<(), ImportFailure>> + Send;

    fn health(
        &self,
        server: McpServerId,
    ) -> impl Future<Output = Result<Option<ServerHealth>, ServerRepoError>> + Send;

    fn record_health(
        &self,
        server: McpServerId,
        status: HealthStatus,
        error_class: Option<HealthErrorClass>,
        checked_by_instance: &str,
    ) -> impl Future<Output = Result<(), ServerRepoError>> + Send;

    /// Replaces the pinned catalog of the server with `tools` and audits it. An empty set removes
    /// the pin.
    fn pin(
        &self,
        audit: &AuditEntry,
        server: McpServerId,
        tools: &[ToolDef],
        pinned_by: UserId,
    ) -> impl Future<Output = Result<(), ServerRepoError>> + Send;

    /// Whether the live server already has an upstream OAuth client.
    fn has_oauth_client(
        &self,
        server: McpServerId,
    ) -> impl Future<Output = Result<bool, ServerRepoError>> + Send;

    /// Records the OAuth client a registration obtained for a saved server and makes it the
    /// server's client, the way a promoted draft's client is: the client row, the credential row
    /// of a confidential client's secret and their audit rows in one transaction.
    /// `OauthClientExists` when the server has a client already; `NotFound` when it is gone.
    fn set_oauth_client(
        &self,
        audit: &AuditEntry,
        server: McpServerId,
        client: &PromotedOAuthClient,
    ) -> impl Future<Output = Result<(), ServerRepoError>> + Send;

    /// Sets `public_listing` when the stored version is `expected_version`.
    fn set_public_listing(
        &self,
        audit: &AuditEntry,
        server: McpServerId,
        listed: bool,
        expected_version: u64,
    ) -> impl Future<Output = Result<McpServerRow, ServerRepoError>> + Send;
}

/// How long a draft lives (design §8.10.15).
pub const DRAFT_TTL: Duration = Duration::from_secs(300);

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DraftStoreError {
    #[error("the draft store is unavailable")]
    Unavailable,
}

/// Sealed drafts under their ids. The store never sees plaintext.
pub trait DraftStore: Send + Sync {
    fn put(
        &self,
        id: &str,
        sealed: Vec<u8>,
        ttl: Duration,
    ) -> impl Future<Output = Result<(), DraftStoreError>> + Send;

    fn get(
        &self,
        id: &str,
    ) -> impl Future<Output = Result<Option<Vec<u8>>, DraftStoreError>> + Send;

    /// Removes the draft and tells whether it was there.
    fn delete(&self, id: &str) -> impl Future<Output = Result<bool, DraftStoreError>> + Send;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredOpenApiSpec {
    pub id: McpOpenapiSpecId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub source_url: Option<String>,
    pub content: String,
    pub content_sha256: [u8; 32],
    pub fetched_at: Option<Timestamp>,
    pub version: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OpenApiSpecRepoError {
    #[error("not found")]
    NotFound,
    #[error("a spec with this name already exists in the same owner scope")]
    NameTaken,
    #[error("the spec changed since it was read")]
    VersionConflict,
    #[error("database error: {0}")]
    Db(String),
}

pub trait OpenApiSpecRepo: Send + Sync {
    fn create(
        &self,
        audit: &AuditEntry,
        spec: &StoredOpenApiSpec,
    ) -> impl Future<Output = Result<StoredOpenApiSpec, OpenApiSpecRepoError>> + Send;

    fn get(
        &self,
        id: McpOpenapiSpecId,
    ) -> impl Future<Output = Result<Option<StoredOpenApiSpec>, OpenApiSpecRepoError>> + Send;

    /// The specs of an administrator's visible scope (`reach`, from `visible_scope`), narrowed to
    /// the organization `org` when one is named.
    fn list(
        &self,
        reach: &crate::platform::AdminReach,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<StoredOpenApiSpec>, OpenApiSpecRepoError>> + Send;

    /// Replaces the content when the stored version is `expected_version`.
    fn refresh(
        &self,
        audit: &AuditEntry,
        id: McpOpenapiSpecId,
        content: &str,
        content_sha256: [u8; 32],
        fetched_at: Timestamp,
        expected_version: u64,
    ) -> impl Future<Output = Result<StoredOpenApiSpec, OpenApiSpecRepoError>> + Send;
}

/// The RFC 7591 client metadata the OAuth relay of a draft registers at an upstream authorization
/// server. The redirect URIs are the gateway's own callback; nothing the caller wrote goes
/// upstream as a redirect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpstreamRegistration {
    pub client_name: String,
    pub redirect_uris: Vec<String>,
    pub grant_types: Vec<String>,
    pub response_types: Vec<String>,
    pub token_endpoint_auth_method: String,
    pub application_type: Option<String>,
}

/// The client an upstream authorization server registered. The secret is `None` for a public
/// client; the registration management fields of the reply are never kept.
#[derive(Debug, Clone)]
pub struct UpstreamClient {
    pub issuer: Url,
    /// The token endpoint of the authorization server that registered the client.
    pub token_endpoint: Url,
    pub client_id: String,
    pub client_secret: Option<SecretValue>,
    pub token_endpoint_auth_method: Option<String>,
    pub redirect_uris: Vec<String>,
    pub secret_expires_at: Option<Timestamp>,
}

/// Why the upstream side of a draft's OAuth flow did not answer, without the upstream's own text.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RelayFault {
    /// The authorization server refused the metadata with an RFC 7591 error: the caller's to fix.
    #[error("the authorization server rejected the request: {code}")]
    Rejected {
        code: String,
        description: Option<String>,
    },
    /// A bare 401 or 403: the authorization server does not register this caller.
    #[error("the authorization server refused to register a client (HTTP {0})")]
    Refused(u16),
    /// The authorization server failed, answered out of contract, or blames the gateway.
    #[error("the authorization server failed: {0}")]
    UpstreamFault(String),
    #[error("the authorization server has no {0}")]
    Unsupported(&'static str),
    /// The authorization server publishes no registration endpoint: no client can be minted.
    #[error("the authorization server has no registration endpoint")]
    NoRegistration,
    #[error("the authorization server cannot be reached")]
    Unavailable,
    #[error("destination refused by the egress policy")]
    Blocked,
    #[error("the server does not authorize with an authorization code")]
    NotOAuth,
}

/// Who a draft's OAuth flow runs for. `draft` is the draft's id as the pseudo server id the flow
/// state is bound to: a draft has no server row.
#[derive(Debug, Clone, Copy)]
pub struct FlowTarget<'a> {
    pub draft: McpServerId,
    pub user: UserId,
    pub org: OrgId,
    pub email: Option<&'a str>,
    pub def: &'a McpServerDef,
}

/// The client a flow runs as. Only the draft's own client, a client id the caller supplied or an
/// ephemeral client ever appear here; there is no other source of client credentials.
#[derive(Debug, Clone, Copy)]
pub struct FlowClient<'a> {
    pub issuer: &'a Url,
    pub client_id: &'a str,
    pub secret: Option<&'a SecretValue>,
    pub auth_method: Option<&'a str>,
}

/// The tokens an upstream issued to a draft's flow; nothing of them is stored by the flow.
#[derive(Debug, Clone)]
pub struct DraftGrant {
    pub access: SecretValue,
    pub expires_at: Timestamp,
    pub scopes: Vec<String>,
}

/// The upstream half of a draft's OAuth flow: discovery from the server's own URL, RFC 7591
/// registration, the S256 authorization URL and the code redemption. Every request leaves through
/// the outbound OAuth policy; an upstream that does not corroborate its own endpoints is refused.
pub trait DraftUpstream: Send + Sync {
    /// The issuer of the authorization server of the server `def` describes (RFC 9728).
    fn issuer(&self, def: &McpServerDef) -> impl Future<Output = Result<Url, RelayFault>> + Send;

    /// Registers a client at that authorization server and returns what it registered.
    fn register(
        &self,
        def: &McpServerDef,
        request: &UpstreamRegistration,
    ) -> impl Future<Output = Result<UpstreamClient, RelayFault>> + Send;

    /// The upstream authorization URL of one flow, whose redirect URI is `redirect`. The flow
    /// state and the PKCE verifier stay with the upstream side, under the `state` of the URL.
    fn authorize(
        &self,
        target: &FlowTarget<'_>,
        client: &FlowClient<'_>,
        redirect: &Url,
        scopes: &[String],
    ) -> impl Future<Output = Result<Url, RelayFault>> + Send;

    /// Redeems the code of the callback. The state, the issuer and the verifier are checked, and
    /// the tokens go back to the caller instead of being stored.
    fn redeem(
        &self,
        target: &FlowTarget<'_>,
        client: &FlowClient<'_>,
        code: &str,
        state: &str,
        issuer: Option<&str>,
    ) -> impl Future<Output = Result<DraftGrant, RelayFault>> + Send;
}

/// Why a background job of the MCP side could not write: its lease was fenced, or the store failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum McpJobStoreError {
    #[error("{0}")]
    Fenced(JobError),
    #[error("database error: {0}")]
    Db(String),
}

/// What one OAuth record cleanup removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OauthPurge {
    pub grants: u64,
    pub clients: u64,
    pub upstream_clients: u64,
    /// Sealed credential rows of the removed upstream clients that nothing else referred to.
    pub credentials: u64,
}

/// The writes of the leader-elected MCP jobs (design §8.16). Every write starts with the fence of
/// the lease, so a deposed leader cannot commit after a newer one was elected.
pub trait McpJobStore: Send + Sync {
    /// Stores the health of a server. A server deleted meanwhile is not an error.
    fn record_health(
        &self,
        lease: &LeaderLease,
        server: McpServerId,
        status: HealthStatus,
        error_class: Option<HealthErrorClass>,
        checked_by_instance: &str,
    ) -> impl Future<Output = Result<(), McpJobStoreError>> + Send;

    /// The stored documents that name an address to be fetched again from.
    fn refreshable_specs(
        &self,
    ) -> impl Future<Output = Result<Vec<StoredOpenApiSpec>, McpJobStoreError>> + Send;

    /// Replaces the content of a spec when its stored version is `expected_version`; `false`
    /// when the spec changed or vanished meanwhile.
    fn refresh_spec(
        &self,
        lease: &LeaderLease,
        id: McpOpenapiSpecId,
        content: &str,
        content_sha256: [u8; 32],
        fetched_at: Timestamp,
        expected_version: u64,
    ) -> impl Future<Output = Result<bool, McpJobStoreError>> + Send;

    /// Deletes the grants that expired before `grants_expired_before` and the clients no grant
    /// uses that were last used (or, never used, created) before `clients_idle_since`, and the
    /// registered upstream clients of servers that expired before `grants_expired_before`.
    fn purge_oauth(
        &self,
        lease: &LeaderLease,
        grants_expired_before: Timestamp,
        clients_idle_since: Timestamp,
    ) -> impl Future<Output = Result<OauthPurge, McpJobStoreError>> + Send;
}
