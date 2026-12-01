//! Contracts of the server operations beyond plain CRUD (design §8.10.15, plan P7 Task 30):
//! import in one transaction, draft storage, health rows, pinned catalogs, the public listing
//! flag, promotion of a draft with its OAuth client, and OpenAPI spec rows.

use std::future::Future;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::ids::{McpOpenapiSpecId, McpServerId, OrgId, UserId};
use litellm_domain::mcp::pin::ToolDef;
use litellm_domain::mcp::server::McpServerDef;

use crate::config::McpServerRow;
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
}

/// Why an import wrote nothing: the entry at `index` failed and the transaction rolled back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportFailure {
    pub index: usize,
    pub error: ServerRepoError,
}

/// The OAuth client a draft obtained from its upstream, carried to the saved server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftOAuthClient {
    pub issuer: String,
    pub client_id: String,
    pub redirect_uris: Vec<String>,
    pub expires_at: Option<Timestamp>,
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

    fn list(
        &self,
        owner: Option<OrgId>,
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
