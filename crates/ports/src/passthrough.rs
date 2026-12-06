//! Contracts of the HTTP passthrough (design §8.18.9): the registry of configured endpoints, the
//! credential an endpoint injects and the egress that carries the request.

use std::fmt;
use std::future::Future;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use litellm_domain::ids::{ApiKeyId, CredentialId, OrgId, PassthroughEndpointId};
use litellm_domain::passthrough::acl::PassthroughRouteAcl;
use litellm_domain::passthrough::headers::UpstreamHeaders;
use litellm_domain::passthrough::route::HttpMethod;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::Value;
use url::Url;

use crate::config::DeploymentRow;
use crate::provider::ResolvedCredentials;
use crate::tenancy::AuditEntry;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PassthroughStoreError {
    #[error("passthrough storage failed: {0}")]
    Db(String),
    #[error("stored passthrough data is unreadable: {0}")]
    Corrupt(String),
    #[error("the path is already used by another endpoint of the owner")]
    PathTaken,
    #[error("the endpoint changed since it was read")]
    Conflict,
    /// No endpoint of that id in the owner scope: missing and another owner's are one answer.
    #[error("no such endpoint")]
    NotFound,
}

/// Whether callers of an endpoint must present an API key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointAuth {
    Required,
    None,
}

impl EndpointAuth {
    pub fn name(&self) -> &'static str {
        match self {
            EndpointAuth::Required => "required",
            EndpointAuth::None => "none",
        }
    }

    pub fn parse(name: &str) -> Option<EndpointAuth> {
        [EndpointAuth::Required, EndpointAuth::None]
            .into_iter()
            .find(|auth| auth.name() == name)
    }
}

/// The fields an endpoint is written with.
#[derive(Debug, Clone, PartialEq)]
pub struct EndpointDraft {
    /// `None`: a gateway-wide endpoint.
    pub org: Option<OrgId>,
    pub path: String,
    pub target: String,
    pub credential: Option<CredentialId>,
    pub auth: EndpointAuth,
    pub cost_per_request: Decimal,
    pub max_cost_per_request: Option<Decimal>,
    pub usage_parser: Option<Value>,
    pub body_limit_bytes: Option<u64>,
    pub allow_streaming: bool,
    pub methods: Vec<HttpMethod>,
    pub include_subpath: bool,
    pub allowed_headers: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EndpointRow {
    pub id: PassthroughEndpointId,
    pub version: u64,
    pub draft: EndpointDraft,
    /// The stored row states no `cost_per_request`: it was written before the price was required
    /// (ruling 107), so `draft.cost_per_request` reads 0 and the endpoint must be repriced.
    pub price_unstated: bool,
}

pub trait PassthroughRepo: Send + Sync {
    /// Every endpoint that is not deleted.
    fn live(&self) -> BoxFuture<'_, Result<Vec<EndpointRow>, PassthroughStoreError>>;

    /// Creates the endpoint (`expected_version` `None`, the path must be free) or replaces it
    /// while it is still at `expected_version`.
    fn write<'a>(
        &'a self,
        id: PassthroughEndpointId,
        expected_version: Option<u64>,
        draft: &'a EndpointDraft,
    ) -> BoxFuture<'a, Result<EndpointRow, PassthroughStoreError>>;

    /// Soft-deletes the endpoint of the owner scope `scope` while it is at `expected_version`.
    fn delete(
        &self,
        id: PassthroughEndpointId,
        scope: Option<OrgId>,
        expected_version: u64,
    ) -> BoxFuture<'_, Result<(), PassthroughStoreError>>;

    /// The owner of a credential: `None` when there is no such credential, `Some(None)` for a
    /// gateway-wide one.
    fn credential_owner(
        &self,
        id: CredentialId,
    ) -> BoxFuture<'_, Result<Option<Option<OrgId>>, PassthroughStoreError>>;

    /// The route lists of a key; `None` when the key does not exist.
    fn key_acl(
        &self,
        key: ApiKeyId,
    ) -> BoxFuture<'_, Result<Option<PassthroughRouteAcl>, PassthroughStoreError>>;
}

/// Why a credential cannot be injected. Never carries the credential.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CredentialRefusal {
    #[error("the credential does not exist or belongs to another owner")]
    NotOwned,
    #[error("the credential may not be sent to this origin")]
    OriginNotAllowed,
    #[error("the credential cannot be injected into a request")]
    Unusable,
    #[error("the credential store is unavailable")]
    Unavailable,
}

/// The credential an endpoint injects.
pub trait PassthroughCredentials: Send + Sync {
    /// The plaintext of `credential` for an endpoint owned by `owner` sending to `origin`
    /// (`scheme://host:port`). An implementation answers `NotOwned` unless the credential's owner
    /// is `owner`, and `OriginNotAllowed` when the credential lists origins and `origin` is not
    /// one of them.
    fn resolve<'a>(
        &'a self,
        owner: Option<OrgId>,
        credential: CredentialId,
        origin: &'a str,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, CredentialRefusal>>;

    /// The credential of `deployment` for a cloud provider route (user ruling 45 of 2026-12-05),
    /// resolved by the deployment provider's own rules: the key in the provider's format, an Azure
    /// AD token, a SigV4 signer or an IBM IAM token. Only the deployment's own `credential_id`
    /// among those of its owner is used, never a host identity or another credential;
    /// `OriginNotAllowed` when the credential lists origins and `origin` is not one of them, or an
    /// Azure AD token would go to a host that is not an Azure resource host. An implementation
    /// that serves no cloud provider route refuses every call.
    fn resolve_deployment<'a>(
        &'a self,
        _deployment: &'a DeploymentRow,
        _origin: &'a str,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, CredentialRefusal>> {
        Box::pin(std::future::ready(Err(CredentialRefusal::Unusable)))
    }
}

/// Which egress rules an upstream request follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpstreamScope {
    /// An organization's endpoint: always a direct connection, every resolved address checked.
    Org,
    /// A gateway-wide endpoint: the platform's egress and allowed networks.
    Global,
}

/// One request to an upstream. The URL is the checked target of an endpoint with the caller's
/// path and query appended below it; `credential_query` is a credential the target takes in its
/// query string.
pub struct UpstreamRequest {
    pub method: HttpMethod,
    pub url: Url,
    pub headers: UpstreamHeaders,
    pub credential_query: Option<(String, SecretValue)>,
    pub body: Bytes,
    pub scope: UpstreamScope,
    /// Set when a credential is injected: the connection may reach only the origin of `url`.
    pub bind_origin: bool,
    pub endpoint: PassthroughEndpointId,
}

impl fmt::Debug for UpstreamRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpstreamRequest")
            .field("method", &self.method)
            .field("host", &self.url.host_str())
            .field("headers", &self.headers)
            .field("scope", &self.scope)
            .field("endpoint", &self.endpoint)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultKind {
    /// The URL or an address it resolves to is not allowed.
    Policy,
    Connect,
    Timeout,
    Transport,
    Request,
}

/// A failed upstream exchange. `sent` is whether any request byte may have reached the upstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("upstream {kind:?} failure (sent {sent})")]
pub struct UpstreamFault {
    pub kind: FaultKind,
    pub sent: bool,
}

pub struct UpstreamResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: BoxStream<'static, Result<Bytes, UpstreamFault>>,
}

impl fmt::Debug for UpstreamResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpstreamResponse")
            .field("status", &self.status)
            .finish_non_exhaustive()
    }
}

/// The egress of the passthrough: sends the request without following a redirect and returns the
/// response head with its body as a stream. Dropping the stream closes the connection.
pub trait PassthroughUpstream: Send + Sync {
    fn send(
        &self,
        request: UpstreamRequest,
    ) -> BoxFuture<'_, Result<UpstreamResponse, UpstreamFault>>;
}

/// One WebSocket message. Text and binary stay apart: a provider's protocol reads them
/// differently, and audio that happens to be valid UTF-8 is still binary.
#[derive(Clone, PartialEq, Eq)]
pub enum SocketMessage {
    Text(String),
    Binary(Bytes),
}

impl SocketMessage {
    pub fn len(&self) -> usize {
        match self {
            SocketMessage::Text(text) => text.len(),
            SocketMessage::Binary(bytes) => bytes.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// Manual: frames carry user content, which never reaches a log.
impl fmt::Debug for SocketMessage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self {
            SocketMessage::Text(_) => "Text",
            SocketMessage::Binary(_) => "Binary",
        };
        f.debug_struct(kind)
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

/// The handshake with an upstream WebSocket. The URL is the checked target of an endpoint with
/// the caller's path and query appended below it, with the scheme `ws` or `wss`.
pub struct SocketRequest {
    pub url: Url,
    pub headers: UpstreamHeaders,
    pub credential_query: Option<(String, SecretValue)>,
    pub scope: UpstreamScope,
    pub endpoint: PassthroughEndpointId,
    /// The largest message either side may send; a larger one ends the connection.
    pub max_message_bytes: usize,
}

impl fmt::Debug for SocketRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SocketRequest")
            .field("host", &self.url.host_str())
            .field("headers", &self.headers)
            .field("scope", &self.scope)
            .field("endpoint", &self.endpoint)
            .finish_non_exhaustive()
    }
}

pub type SocketSink =
    std::pin::Pin<Box<dyn futures_util::Sink<SocketMessage, Error = UpstreamFault> + Send>>;

pub type SocketEvents = BoxStream<'static, Result<SocketMessage, UpstreamFault>>;

/// An open upstream WebSocket. `events` ends when the upstream closes; closing `sink` ends the
/// connection from the gateway side.
pub struct UpstreamSocket {
    pub sink: SocketSink,
    pub events: SocketEvents,
}

/// The egress of the WebSocket passthrough: connects without following a redirect, applies the
/// same address rules as [`PassthroughUpstream`], and returns the open connection.
pub trait PassthroughSocketUpstream: Send + Sync {
    fn connect(
        &self,
        request: SocketRequest,
    ) -> BoxFuture<'_, Result<UpstreamSocket, UpstreamFault>>;
}

/// Which endpoints a listing may return: every one, or only those of these organizations (a
/// gateway-wide endpoint is then out of reach).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EndpointVisibility {
    All,
    Orgs(Vec<OrgId>),
}

/// Management reads and writes of the registry. Every write records its `audit_log` row and bumps
/// the owner scope's configuration revision in the same transaction. The route table of every
/// instance rereads the registry on its own interval, so a write needs no push.
pub trait PassthroughAdminRepo: Send + Sync {
    /// The live endpoint `id`; `NotFound` for a missing or deleted one.
    fn get(
        &self,
        id: PassthroughEndpointId,
    ) -> impl Future<Output = Result<EndpointRow, PassthroughStoreError>> + Send;

    /// The live endpoints `visible` allows, ordered by id after `after`; the visibility is part
    /// of the query.
    fn list(
        &self,
        visible: &EndpointVisibility,
        after: Option<PassthroughEndpointId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<EndpointRow>, PassthroughStoreError>> + Send;

    fn create(
        &self,
        audit: &AuditEntry,
        id: PassthroughEndpointId,
        draft: &EndpointDraft,
    ) -> impl Future<Output = Result<EndpointRow, PassthroughStoreError>> + Send;

    /// Replaces the endpoint while it is at `expected_version`; the owner never changes.
    fn update(
        &self,
        audit: &AuditEntry,
        id: PassthroughEndpointId,
        expected_version: u64,
        draft: &EndpointDraft,
    ) -> impl Future<Output = Result<EndpointRow, PassthroughStoreError>> + Send;

    fn delete(
        &self,
        audit: &AuditEntry,
        id: PassthroughEndpointId,
        scope: Option<OrgId>,
        expected_version: u64,
    ) -> impl Future<Output = Result<(), PassthroughStoreError>> + Send;

    /// The owner of a credential: `None` when there is no such credential, `Some(None)` for a
    /// gateway-wide one.
    fn credential_owner(
        &self,
        id: CredentialId,
    ) -> impl Future<Output = Result<Option<Option<OrgId>>, PassthroughStoreError>> + Send;
}
