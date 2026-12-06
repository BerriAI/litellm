//! MCP gateway contracts (design §8.10, plan P7 Task 7): the Redis-backed session store and event
//! bus, upstream connectors and clients, per-user upstream credentials and the embedding index.
//!
//! Object safety: only [`UpstreamConnector`], [`UpstreamClient`] and [`LoginCaptureSink`] return `BoxFuture`, because the
//! transport is chosen at run time and callers hold `Arc<dyn ..>`. Every other trait here uses
//! `impl Future` and is used through generics, never through `&dyn`.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::future::Future;
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use crate::sandbox::SpecRef;
use futures_util::Stream;
use futures_util::future::BoxFuture;
use http::{HeaderMap, HeaderName};
use jiff::Timestamp;
use litellm_domain::ids::{
    AgentId, ApiKeyId, CredentialId, EndUserId, IdentityProviderId, InstanceId, McpServerId,
    McpStdioSpecId, McpToolId, OrgId, TeamId, UserId,
};
use litellm_domain::mcp::ServerEvent;
use litellm_domain::mcp::event_id::EventId;
use litellm_domain::mcp::permission::McpPermissionSet;
use litellm_domain::mcp::pin::{PinnedCatalog, ToolDef};
use litellm_domain::mcp::server::McpServerDef;
use litellm_domain::mcp::session::{
    McpSessionRecord, OwnedSession, OwnerFp, SessionCaps, SessionId, UpstreamRef,
};
use litellm_domain::mcp::variable::Resolved;
use litellm_domain::money::Money;
use litellm_domain::sandbox::wire::WireSpec;
use litellm_domain::usage::event::UsageEvent;
use litellm_util::secret::SecretValue;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::identity::IdpTokens;
use crate::tenancy::AuditEntry;

/// Why a session-store or event-bus operation failed. Never carries payloads or session ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum McpStoreError {
    /// The backend cannot be reached; callers fail closed.
    #[error("mcp session store unavailable")]
    Unavailable,
    #[error("mcp session store timed out")]
    Timeout,
    /// Stored data does not decode.
    #[error("mcp session store data is corrupt")]
    Corrupt,
    /// A lease or stream claim was superseded by a newer holder.
    #[error("mcp session store operation fenced")]
    Fenced,
}

/// A page of results; `next` is an opaque cursor, `None` at the end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Page<T> {
    pub items: Vec<T>,
    pub next: Option<String>,
}

/// One in-flight request lease. It expires on its own, so a dead instance never leaves a session
/// permanently busy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lease {
    pub sid: SessionId,
    pub instance: InstanceId,
    pub token: u64,
    pub expires_at: Timestamp,
}

/// The outcome of taking over the server-to-client stream of a session. `previous_owner` is the
/// instance that must be told to close its stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamClaim {
    pub epoch: u64,
    pub previous_owner: Option<InstanceId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CapOutcome {
    WithinCap,
    Evicted(Vec<SessionId>),
    RejectTooMany,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSummary {
    pub sid_prefix: String,
    pub client_name: Option<String>,
    pub client_version: Option<String>,
    pub user: Option<UserId>,
    pub key_alias: Option<String>,
    pub team: Option<TeamId>,
    pub client_ip: IpAddr,
    pub last_seen: Timestamp,
    pub in_flight: u32,
    pub instance_ids: Vec<InstanceId>,
}

/// A listed session with its whole id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdentifiedSession {
    pub sid: SessionId,
    pub summary: SessionSummary,
}

/// The resources a downstream session subscribed to, kept with the session record so that the
/// instance that takes over its stream can listen again. A session that is gone has none: `add`
/// is `Fenced` for it and `list` is empty.
pub trait McpSubscriptions: Send + Sync {
    fn add(
        &self,
        sid: &SessionId,
        server: McpServerId,
        uri: &str,
    ) -> impl Future<Output = Result<(), McpStoreError>> + Send;

    fn remove(
        &self,
        sid: &SessionId,
        server: McpServerId,
        uri: &str,
    ) -> impl Future<Output = Result<(), McpStoreError>> + Send;

    fn list(
        &self,
        sid: &SessionId,
    ) -> impl Future<Output = Result<Vec<(McpServerId, String)>, McpStoreError>> + Send;
}

/// Session records in Redis. Atomicity exists only inside one session (`claim_stream`, `create`,
/// `lease_in_flight`, `terminate`); the owner and organization indexes are advisory, so
/// `enforce_cap` is best effort and may be overshot by concurrent `initialize` calls.
pub trait McpSessionStore: Send + Sync {
    /// Stores the record and the original `initialize` request. A write failure is an error:
    /// `initialize` must fail instead of handing out a session that cannot be resumed.
    fn create(
        &self,
        sid: &SessionId,
        rec: &McpSessionRecord,
        init: &[u8],
    ) -> impl Future<Output = Result<(), McpStoreError>> + Send;

    /// The live record; a terminated session (tombstone) is `None`.
    fn load(
        &self,
        sid: &SessionId,
    ) -> impl Future<Output = Result<Option<McpSessionRecord>, McpStoreError>> + Send;

    /// The original `initialize` request stored with the record; `None` for a missing or terminated
    /// session.
    fn load_init(
        &self,
        sid: &SessionId,
    ) -> impl Future<Output = Result<Option<Vec<u8>>, McpStoreError>> + Send;

    /// Replaces the stored `initialize` request of a live session; `Fenced` when the session is gone
    /// (a write never recreates one).
    fn replace_init(
        &self,
        sid: &SessionId,
        init: &[u8],
    ) -> impl Future<Output = Result<(), McpStoreError>> + Send;

    /// Renews the idle lifetime; `false` when the session is gone (a touch never recreates one).
    fn touch(
        &self,
        sid: &SessionId,
        ttl: Duration,
    ) -> impl Future<Output = Result<bool, McpStoreError>> + Send;

    fn lease_in_flight(
        &self,
        sid: &SessionId,
        instance: &InstanceId,
        ttl: Duration,
    ) -> impl Future<Output = Result<Lease, McpStoreError>> + Send;

    fn release_in_flight(
        &self,
        lease: &Lease,
    ) -> impl Future<Output = Result<(), McpStoreError>> + Send;

    /// Deletes the record and leaves a tombstone for the replay window.
    fn terminate(&self, sid: &SessionId) -> impl Future<Output = Result<(), McpStoreError>> + Send;

    fn owner_sessions(
        &self,
        owner: &OwnerFp,
        limit: usize,
    ) -> impl Future<Output = Result<Vec<OwnedSession>, McpStoreError>> + Send;

    /// Advisory: reads the owner index, repairs it, evicts the oldest idle sessions above the cap.
    fn enforce_cap(
        &self,
        owner: &OwnerFp,
        caps: SessionCaps,
    ) -> impl Future<Output = Result<CapOutcome, McpStoreError>> + Send;

    fn list_by_org(
        &self,
        org: OrgId,
        cursor: Option<&str>,
        limit: usize,
    ) -> impl Future<Output = Result<Page<SessionSummary>, McpStoreError>> + Send;

    /// The same listing with the whole session id of each entry, for the management plane only:
    /// a full id is a bearer handle of the session, so it never reaches an ordinary caller.
    fn list_identified_by_org(
        &self,
        org: OrgId,
        cursor: Option<&str>,
        limit: usize,
    ) -> impl Future<Output = Result<Page<IdentifiedSession>, McpStoreError>> + Send;

    /// Atomic within the session's hash tag: bumps the stream epoch, takes ownership and returns
    /// the previous owner. Publishes nothing; the caller sends `InstanceMsg::Revoke`.
    fn claim_stream(
        &self,
        sid: &SessionId,
        instance: &InstanceId,
    ) -> impl Future<Output = Result<StreamClaim, McpStoreError>> + Send;

    /// Reads the current stream epoch, the cheap check a stream writer runs each keepalive.
    fn stream_epoch(
        &self,
        sid: &SessionId,
    ) -> impl Future<Output = Result<Option<u64>, McpStoreError>> + Send;

    fn record_upstream(
        &self,
        sid: &SessionId,
        server: McpServerId,
        upstream: &UpstreamRef,
    ) -> impl Future<Output = Result<(), McpStoreError>> + Send;

    /// Registers a server-to-client request (elicitation, sampling) awaiting the client's answer.
    fn register_pending(
        &self,
        sid: &SessionId,
        rpc_id: &str,
        instance: &InstanceId,
        ttl: Duration,
    ) -> impl Future<Output = Result<(), McpStoreError>> + Send;

    fn pending_owner(
        &self,
        sid: &SessionId,
        rpc_id: &str,
    ) -> impl Future<Output = Result<Option<InstanceId>, McpStoreError>> + Send;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ReplayError {
    /// The event id does not belong to the session or principal asking; nothing is returned.
    #[error("event id is foreign to this session or unbound")]
    ForeignOrUnbound,
    #[error("event store unavailable")]
    Unavailable,
}

pub type ReplayStream =
    Pin<Box<dyn Stream<Item = Result<(EventId, ServerEvent), ReplayError>> + Send>>;

/// The verified sender of a message forwarded to the holder of a legacy SSE stream: the owner
/// fingerprint (which includes the route scope), the principal reference and the permission
/// generation the receiving instance resolved for it. The holder accepts the message only when all
/// three still equal those of the stream it holds. No credential is part of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegacySender {
    pub owner: OwnerFp,
    pub principal_ref: String,
    pub generation: u64,
}

/// A message between gateway instances.
#[derive(Clone, PartialEq)]
pub enum InstanceMsg {
    NewEvents(SessionId),
    Revoke {
        sid: SessionId,
        epoch: u64,
    },
    ClientResponse {
        sid: SessionId,
        rpc_id: String,
        body: Value,
    },
    /// A message of a legacy SSE client that landed on an instance other than the one holding its
    /// stream.
    LegacyMessage {
        sid: SessionId,
        sender: LegacySender,
        body: Value,
    },
}

impl fmt::Debug for InstanceMsg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InstanceMsg::NewEvents(_) => f.write_str("NewEvents"),
            InstanceMsg::Revoke { epoch, .. } => f
                .debug_struct("Revoke")
                .field("epoch", epoch)
                .finish_non_exhaustive(),
            InstanceMsg::ClientResponse { .. } => f.write_str("ClientResponse"),
            InstanceMsg::LegacyMessage { .. } => f.write_str("LegacyMessage"),
        }
    }
}

pub type InstanceStream = Pin<Box<dyn Stream<Item = InstanceMsg> + Send>>;

/// Server-sent events of a session and instance-to-instance messages.
pub trait McpEventBus: Send + Sync {
    /// Appends to the session's stream, bounded by the replay window, and returns the event id
    /// (bound to the session, so a replay can never cross sessions).
    fn append(
        &self,
        sid: &SessionId,
        stream_id: &str,
        event: &ServerEvent,
    ) -> impl Future<Output = Result<EventId, McpStoreError>> + Send;

    /// Events after `last_event_id`, verified to belong to `sid` before any event is returned.
    fn replay_after(
        &self,
        sid: &SessionId,
        last_event_id: &str,
    ) -> impl Future<Output = Result<ReplayStream, ReplayError>> + Send;

    /// Records which session a request stream belongs to, on its first event.
    fn bind_stream(
        &self,
        stream_id: &str,
        sid: &SessionId,
    ) -> impl Future<Output = Result<(), McpStoreError>> + Send;

    /// One `SPUBLISH`, independent of any script.
    fn publish_instance(
        &self,
        instance: &InstanceId,
        msg: &InstanceMsg,
    ) -> impl Future<Output = Result<(), McpStoreError>> + Send;

    fn subscribe_instance(
        &self,
        instance: &InstanceId,
    ) -> impl Future<Output = Result<InstanceStream, McpStoreError>> + Send;
}

/// Why a legacy SSE message could not be relayed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RelayError {
    /// No live session of that owner has a holder: unknown, ended or someone else's.
    #[error("no holder for the session")]
    NotHeld,
    #[error("the relay is unavailable")]
    Unavailable,
}

/// The cross-instance side of the legacy SSE transport (design §8.10.5): the instance that holds a
/// client's SSE stream records itself as the holder, and a message that lands elsewhere is passed
/// to it. Only the session id and the message body travel; no credential does.
pub trait LegacyRelay: Send + Sync + fmt::Debug {
    /// Records this instance as the holder of a new session.
    fn register<'a>(
        &'a self,
        sid: &'a SessionId,
        origin: &'a litellm_domain::mcp::session::SessionOrigin,
    ) -> BoxFuture<'a, Result<(), RelayError>>;

    /// Keeps the record alive while the stream is open; `NotHeld` when it is gone.
    fn keep_alive<'a>(&'a self, sid: &'a SessionId) -> BoxFuture<'a, Result<(), RelayError>>;

    fn forget<'a>(&'a self, sid: &'a SessionId) -> BoxFuture<'a, ()>;

    /// Passes `body` to the holder of the session of `sender`. A session of another owner, or one
    /// opened under another principal or permission generation, is `NotHeld`, exactly like an
    /// unknown one.
    fn forward<'a>(
        &'a self,
        sid: &'a SessionId,
        sender: &'a LegacySender,
        body: Value,
    ) -> BoxFuture<'a, Result<(), RelayError>>;
}

/// Tells the instance that holds the streams of a session to close them now, used when an
/// administrator terminates the session.
pub trait SessionRevoker: Send + Sync {
    fn revoke<'a>(&'a self, sid: &'a SessionId) -> BoxFuture<'a, ()>;
}

/// Per-request context of an upstream call.
#[derive(Debug, Clone)]
pub struct CallContext {
    pub request_id: String,
    pub principal_ref: Option<String>,
    pub deadline: Duration,
    pub cancel: CancellationToken,
    /// Who the call is made for, which the launch of a stdio server depends on.
    pub caller: CallerScope,
    /// Set for a call of a server that may ask the gateway for sampling or elicitation: the
    /// connection then belongs to this one call (it is never pooled), so every request the server
    /// makes is answered for this call and no other.
    pub server_requests: Option<ServerRequests>,
}

/// What an upstream server may ask of the call it is working for (design §8.10.10).
#[derive(Debug, Clone)]
pub struct ServerRequests {
    /// The ledger request id of the tool call, the one the usage of a sampling request is booked
    /// under as its parent. It is not `CallContext::request_id`.
    pub ledger_request: litellm_domain::ids::RequestId,
    pub capabilities: ServerRequestCaps,
    pub handler: Arc<dyn ServerRequestHandler>,
}

/// The client capabilities the connection declares to the upstream.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ServerRequestCaps {
    pub sampling: bool,
    pub elicitation: bool,
    pub roots: bool,
}

/// A refusal the gateway answers an upstream request with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerRequestError {
    pub code: i64,
    pub message: String,
}

/// The notifications of an upstream that the gateway passes on while a call runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpstreamNotice {
    Progress,
    Message,
    ToolsListChanged,
    PromptsListChanged,
    ResourcesListChanged,
    ResourceUpdated,
}

/// A server as an upstream connection knows it: its owner and name, which identify it in the
/// configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpstreamServerRef {
    pub owner_org: Option<OrgId>,
    pub name: String,
}

/// Where the notifications of pooled upstream connections go. A call's own connection answers to
/// its handler instead.
pub trait UpstreamNoticeSink: Send + Sync {
    fn notice(&self, server: &UpstreamServerRef, kind: UpstreamNotice, params: Value);
}

/// The answers to the requests an upstream makes during one call. Parameters and results are the
/// MCP JSON as it came, so the gateway never reshapes what it does not decide.
pub trait ServerRequestHandler: Send + Sync + fmt::Debug {
    fn create_message<'a>(
        &'a self,
        params: Value,
    ) -> BoxFuture<'a, Result<Value, ServerRequestError>>;

    fn elicit<'a>(&'a self, params: Value) -> BoxFuture<'a, Result<Value, ServerRequestError>>;

    fn list_roots<'a>(&'a self) -> BoxFuture<'a, Result<Value, ServerRequestError>>;

    fn notice<'a>(&'a self, kind: UpstreamNotice, params: Value) -> BoxFuture<'a, ()>;
}

/// Who a call is made for, as far as the launch of a stdio server depends on it: the organization
/// the runner accounts the instance to, the user (per user variables and instance), the gateway
/// session (per session instance) and the downstream request headers a `request_header` entry
/// reads, by lower case name and without the headers that carried gateway credentials.
#[derive(Clone, Default)]
pub struct CallerScope {
    pub org: Option<OrgId>,
    pub user: Option<UserId>,
    pub session: Option<String>,
    pub headers: BTreeMap<String, SecretValue>,
}

impl fmt::Debug for CallerScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CallerScope")
            .field("org", &self.org)
            .field("user", &self.user)
            .field("session", &self.session)
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// Header names and values for an upstream request. `Debug` shows names only.
#[derive(Clone, Default)]
pub struct OutboundHeaders(BTreeMap<String, SecretValue>);

impl OutboundHeaders {
    pub fn new(headers: BTreeMap<String, SecretValue>) -> OutboundHeaders {
        OutboundHeaders(headers)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &SecretValue)> {
        self.0.iter().map(|(name, value)| (name.as_str(), value))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl fmt::Debug for OutboundHeaders {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.0.keys()).finish()
    }
}

/// Where the credential of an upstream call came from. Org-private servers never use `Platform`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CredentialSource {
    None,
    Platform,
    Org(OrgId),
    User(UserId),
    Passthrough,
}

impl CredentialSource {
    /// The source without any identifier, for diagnostics.
    pub fn name(&self) -> &'static str {
        match self {
            CredentialSource::None => "none",
            CredentialSource::Platform => "platform",
            CredentialSource::Org(_) => "org",
            CredentialSource::User(_) => "user",
            CredentialSource::Passthrough => "passthrough",
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("request signing failed")]
pub struct SignError;

/// Signs each outgoing request (AWS SigV4). `identity` names the signing identity without any
/// secret, so it can take part in the credential fingerprint.
pub trait RequestSigner: Send + Sync + fmt::Debug {
    fn identity(&self) -> String;

    fn sign<'a>(
        &'a self,
        req: &'a mut http::Request<bytes::Bytes>,
    ) -> BoxFuture<'a, Result<(), SignError>>;
}

#[derive(Debug, Clone)]
pub struct ResolvedCredential {
    pub headers: OutboundHeaders,
    pub kind: CredentialSource,
    pub signer: Option<Arc<dyn RequestSigner>>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConnectError {
    #[error("upstream mcp server unavailable")]
    Unavailable,
    #[error("upstream mcp server timed out")]
    Timeout,
    #[error("upstream rejected the credential")]
    AuthRejected,
    #[error("upstream requires more scope")]
    InsufficientScope { scope: Option<String> },
    #[error("destination refused by the egress policy")]
    Blocked,
    #[error("the sandbox runner is unavailable")]
    RunnerUnavailable,
    #[error("the sandbox runner is at its quota")]
    RunnerBusy { retry_after: Duration },
    #[error("upstream mcp protocol error: {0}")]
    Protocol(String),
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum UpstreamError {
    #[error("upstream mcp server unavailable")]
    Unavailable,
    #[error("upstream mcp server timed out")]
    Timeout,
    #[error("request cancelled")]
    Cancelled,
    #[error("upstream session expired")]
    SessionExpired,
    #[error("upstream rejected the credential")]
    AuthRejected,
    #[error("upstream requires more scope")]
    InsufficientScope { scope: Option<String> },
    #[error("upstream error {code}: {message}")]
    Rpc {
        code: i64,
        message: String,
        data: Option<Value>,
    },
    #[error("upstream mcp protocol error: {0}")]
    Protocol(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolPage {
    pub tools: Vec<ToolDef>,
    pub next_cursor: Option<String>,
}

/// Prompts and resources are passed through as JSON; the gateway only rewrites names and uris.
#[derive(Debug, Clone, PartialEq)]
pub struct ItemPage {
    pub items: Vec<Value>,
    pub next_cursor: Option<String>,
}

pub trait UpstreamConnector: Send + Sync {
    fn connect<'a>(
        &'a self,
        server: &'a McpServerDef,
        cred: &'a ResolvedCredential,
        session: Option<&'a UpstreamRef>,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Arc<dyn UpstreamClient>, ConnectError>>;
}

/// What a resumed 2026-07-28 `tools/call` carries to the upstream: the upstream's own
/// `requestState` (only ever the one the gateway sealed and opened again) and the answers the
/// downstream client gave to the inputs the upstream asked for.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ToolResume {
    pub request_state: Option<String>,
    pub input_responses: Option<Value>,
}

pub trait UpstreamClient: Send + Sync {
    /// The upstream session id to store in the gateway session, when the transport has one.
    fn session_id(&self) -> Option<String>;

    fn list_tools<'a>(
        &'a self,
        cursor: Option<&'a str>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ToolPage, UpstreamError>>;

    fn call_tool<'a>(
        &'a self,
        name: &'a str,
        arguments: Option<Value>,
        resume: Option<&'a ToolResume>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>>;

    /// The same call with the request `_meta` (a `progressToken`). A transport that cannot carry it
    /// makes the call without.
    fn call_tool_with_meta<'a>(
        &'a self,
        name: &'a str,
        arguments: Option<Value>,
        resume: Option<&'a ToolResume>,
        _meta: Option<Value>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        self.call_tool(name, arguments, resume, cancel)
    }

    fn list_prompts<'a>(
        &'a self,
        cursor: Option<&'a str>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>>;

    fn get_prompt<'a>(
        &'a self,
        name: &'a str,
        arguments: Option<Value>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>>;

    fn list_resources<'a>(
        &'a self,
        cursor: Option<&'a str>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>>;

    fn list_resource_templates<'a>(
        &'a self,
        cursor: Option<&'a str>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>>;

    fn read_resource<'a>(
        &'a self,
        uri: &'a str,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>>;

    fn subscribe<'a>(
        &'a self,
        uri: &'a str,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<(), UpstreamError>>;

    /// Tells the upstream to stop the request with this id.
    fn cancel<'a>(&'a self, request_id: &'a str) -> BoxFuture<'a, Result<(), UpstreamError>>;

    /// `logging/setLevel` at the upstream. A transport without logging refuses it.
    fn set_level<'a>(
        &'a self,
        _level: &'a str,
        _cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<(), UpstreamError>> {
        Box::pin(async {
            Err(UpstreamError::Protocol(
                "logging is not supported".to_owned(),
            ))
        })
    }
}

/// Proof of holding a [`TokenLock`]; only the holder can release it.
#[derive(Clone, PartialEq, Eq)]
pub struct LockHolder(String);

impl LockHolder {
    pub fn new(token: String) -> LockHolder {
        LockHolder(token)
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for LockHolder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LockHolder(..)")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TokenLockError {
    #[error("token lock unavailable")]
    Unavailable,
}

/// Single flight of upstream token refreshes across gateway instances. It guards no data and
/// stores no token: a lock that is lost or expires only costs an extra token request.
pub trait TokenLock: Send + Sync {
    /// Takes the lock when it is free; it frees itself after `ttl`.
    fn try_acquire(
        &self,
        key: &str,
        ttl: Duration,
    ) -> impl Future<Output = Result<Option<LockHolder>, TokenLockError>> + Send;

    /// Frees the lock only while `holder` still holds it; `false` when it had expired or another
    /// instance holds it now.
    fn release(
        &self,
        key: &str,
        holder: &LockHolder,
    ) -> impl Future<Output = Result<bool, TokenLockError>> + Send;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserCredentialKind {
    ApiKey,
    OAuth,
}

impl UserCredentialKind {
    pub fn name(&self) -> &'static str {
        match self {
            Self::ApiKey => "api_key",
            Self::OAuth => "oauth",
        }
    }

    pub fn from_name(name: &str) -> Option<UserCredentialKind> {
        match name {
            "api_key" => Some(Self::ApiKey),
            "oauth" => Some(Self::OAuth),
            _ => None,
        }
    }
}

/// A per-user upstream credential to store. The store seals `secret` under the organization key;
/// the ciphertext is bound to (user, server, kind, version).
#[derive(Debug, Clone)]
pub struct NewUserCredential {
    pub user: UserId,
    pub org: OrgId,
    pub server: McpServerId,
    pub kind: UserCredentialKind,
    pub secret: SecretValue,
    pub expires_at: Option<Timestamp>,
    pub scopes: Vec<String>,
    pub issuer: Option<String>,
    pub subject: Option<String>,
    pub binding_proof: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub struct StoredUserCredential {
    pub user: UserId,
    pub org: OrgId,
    pub server: McpServerId,
    pub kind: UserCredentialKind,
    pub secret: SecretValue,
    pub expires_at: Option<Timestamp>,
    pub scopes: Vec<String>,
    pub issuer: Option<String>,
    pub subject: Option<String>,
    pub binding_proof: Option<Vec<u8>>,
    pub version: u64,
}

/// Credential metadata for listings; never carries the secret.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserCredentialMeta {
    pub user: UserId,
    pub org: OrgId,
    pub kind: UserCredentialKind,
    pub expires_at: Option<Timestamp>,
    pub scopes: Vec<String>,
    pub version: u64,
    pub updated_at: Timestamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PutOutcome {
    Stored { version: u64 },
    Stale,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum UserCredentialError {
    /// The organization key was shredded or the row does not open under its binding.
    #[error("credential cannot be opened")]
    Unreadable,
    /// The organization key to create is not wrapped by the active KEK (a rotation is in
    /// progress); nothing was written and a retry succeeds.
    #[error("the organization data key is not wrapped by the active kek")]
    StaleKek,
    #[error("database error: {0}")]
    Db(String),
}

pub trait UpstreamCredentialStore: Send + Sync {
    fn get(
        &self,
        user: UserId,
        server: McpServerId,
        kind: UserCredentialKind,
    ) -> impl Future<Output = Result<Option<StoredUserCredential>, UserCredentialError>> + Send;

    /// Inserts or replaces the row and returns its new version. The audit row of the write is
    /// stored in the same transaction.
    fn put(
        &self,
        credential: &NewUserCredential,
        audit: &AuditEntry,
    ) -> impl Future<Output = Result<u64, UserCredentialError>> + Send;

    /// Replaces the row only if it still has `expected_version` (one `UPDATE .. WHERE version`),
    /// so of two concurrent refreshers exactly one stores. A refresh rotation is a system write,
    /// not an administrative event, and carries no audit row.
    fn put_if_version(
        &self,
        credential: &NewUserCredential,
        expected_version: u64,
    ) -> impl Future<Output = Result<PutOutcome, UserCredentialError>> + Send;

    /// Deletes the row; when a row existed its audit row is stored in the same transaction.
    fn delete(
        &self,
        user: UserId,
        server: McpServerId,
        kind: UserCredentialKind,
        audit: &AuditEntry,
    ) -> impl Future<Output = Result<bool, UserCredentialError>> + Send;

    fn list_for_server(
        &self,
        server: McpServerId,
    ) -> impl Future<Output = Result<Vec<UserCredentialMeta>, UserCredentialError>> + Send;

    fn delete_for_org(
        &self,
        org: OrgId,
    ) -> impl Future<Output = Result<u64, UserCredentialError>> + Send;
}

/// A user's values for the variables a server declares with scope `user`, sealed under the
/// organization key. The version is bound into the ciphertext and moves with every write.
#[derive(Debug, Clone)]
pub struct StoredUserVariables {
    pub values: Resolved,
    pub version: u64,
}

pub trait UserVariableStore: Send + Sync {
    fn get(
        &self,
        user: UserId,
        server: McpServerId,
    ) -> impl Future<Output = Result<Option<StoredUserVariables>, UserCredentialError>> + Send;

    /// Replaces the user's whole set and returns the new version. The audit row of the write is
    /// stored in the same transaction.
    fn put(
        &self,
        user: UserId,
        org: OrgId,
        server: McpServerId,
        values: &Resolved,
        audit: &AuditEntry,
    ) -> impl Future<Output = Result<u64, UserCredentialError>> + Send;

    /// Deletes the set; when one existed its audit row is stored in the same transaction.
    fn delete(
        &self,
        user: UserId,
        server: McpServerId,
        audit: &AuditEntry,
    ) -> impl Future<Output = Result<bool, UserCredentialError>> + Send;
}

/// The gateway user a per-user credential belongs to. `Debug` hides the email.
#[derive(Clone)]
pub struct CredentialUser {
    pub id: UserId,
    pub org: OrgId,
    pub email: Option<String>,
}

impl fmt::Debug for CredentialUser {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CredentialUser")
            .field("id", &self.id)
            .field("org", &self.org)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum UserOAuthError {
    /// There is no usable grant, or it was revoked: the user has to authorize again.
    #[error("the user has to authorize this server again")]
    ReauthorizationRequired,
    #[error("the upstream identity is not the gateway user")]
    PrincipalMismatch,
    #[error("the upstream identity could not be verified")]
    IdentityUnverified,
    #[error("the upstream authorization server or the credential store is unavailable")]
    Unavailable,
}

/// A valid access token of the user for a server that authenticates with an authorization code,
/// refreshed when needed. Implemented over `infra-mcp`'s `AuthorizationCodeClient`.
pub trait UserOAuth: Send + Sync {
    fn token(
        &self,
        user: &CredentialUser,
        server: McpServerId,
    ) -> impl Future<Output = Result<SecretValue, UserOAuthError>> + Send;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CredentialInvalidationError {
    #[error("credential invalidation channel unavailable")]
    Unavailable,
}

/// Tells every gateway instance, and the token hot cache, that the credential or variables of one
/// (user, server) pair changed, so each drops what it holds for it.
pub trait CredentialInvalidation: Send + Sync {
    fn invalidate(
        &self,
        user: UserId,
        server: McpServerId,
    ) -> impl Future<Output = Result<(), CredentialInvalidationError>> + Send;
}

pub const TOKEN_TYPE_ID_TOKEN: &str = "urn:ietf:params:oauth:token-type:id_token";
pub const TOKEN_TYPE_REFRESH_TOKEN: &str = "urn:ietf:params:oauth:token-type:refresh_token";

/// The identity token an upstream token exchange presents, with its RFC 8693 token type.
#[derive(Clone)]
pub struct SubjectToken {
    pub value: SecretValue,
    pub token_type: String,
}

impl fmt::Debug for SubjectToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubjectToken")
            .field("token_type", &self.token_type)
            .finish_non_exhaustive()
    }
}

/// What the IdP issued at a user's login: the id token that serves as subject of exchanges, the
/// refresh token that renews it, and the id token's expiry.
#[derive(Debug, Clone)]
pub struct SsoAssertion {
    pub subject_token: SecretValue,
    pub refresh_token: Option<SecretValue>,
    pub expires_at: Timestamp,
}

#[derive(Debug, Clone)]
pub struct StoredSsoAssertion {
    pub user: UserId,
    pub org: OrgId,
    pub idp: IdentityProviderId,
    pub assertion: SsoAssertion,
}

/// Login assertions sealed under the organization key, one row per (user, identity provider).
pub trait SsoAssertionStore: Send + Sync {
    fn get(
        &self,
        user: UserId,
        idp: IdentityProviderId,
    ) -> impl Future<Output = Result<Option<StoredSsoAssertion>, UserCredentialError>> + Send;

    /// Inserts or replaces the row.
    fn put(
        &self,
        stored: &StoredSsoAssertion,
    ) -> impl Future<Output = Result<(), UserCredentialError>> + Send;

    fn delete(
        &self,
        user: UserId,
        idp: IdentityProviderId,
    ) -> impl Future<Output = Result<bool, UserCredentialError>> + Send;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RenewError {
    /// The IdP refused the refresh token: the user has to sign in again.
    #[error("the identity provider refused the refresh token")]
    Rejected,
    #[error("the identity provider is unavailable")]
    Unavailable,
}

/// Renews a login assertion with the IdP refresh token it was issued with.
pub trait AssertionRenewer: Send + Sync {
    fn renew(
        &self,
        idp: IdentityProviderId,
        refresh_token: &SecretValue,
    ) -> impl Future<Output = Result<SsoAssertion, RenewError>> + Send;
}

/// Whether an identity provider is a SAML one. A SAML login issues no refresh token.
pub trait LoginIdpKinds: Send + Sync {
    fn is_saml(&self, idp: IdentityProviderId) -> bool;
}

/// Whether any ID-JAG server is visible to an organization, which decides whether a login
/// assertion is worth keeping.
pub trait IdJagDirectory: Send + Sync {
    fn exists_for(&self, org: OrgId) -> bool;
}

/// The gateway user behind a user id, with the organization the user's credentials belong to.
pub trait CredentialUsers: Send + Sync {
    fn resolve(
        &self,
        user: UserId,
    ) -> impl Future<Output = Result<Option<CredentialUser>, UserCredentialError>> + Send;
}

#[derive(Debug, Clone)]
pub struct LoginCapture {
    pub user: UserId,
    pub provider: IdentityProviderId,
    pub tokens: IdpTokens,
}

/// Told about every completed OIDC login. It cannot fail the login, so it reports nothing back.
pub trait LoginCaptureSink: Send + Sync {
    fn capture<'a>(&'a self, login: LoginCapture) -> BoxFuture<'a, ()>;
}

/// A catalog alert, written as one `event_outbox` row of kind `mcp`.
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogAlert {
    pub event_id: litellm_domain::ids::EventId,
    pub alert_type: &'static str,
    pub server: McpServerId,
    pub org: Option<OrgId>,
    /// The outbox deduplication key; an alert whose key exists is not written again.
    pub dedup_key: String,
    pub metadata: Value,
}

/// One tool of an upstream catalog as `mcp_tools` records it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolIdentity {
    pub id: McpToolId,
    pub name: String,
    pub description_hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CatalogRepoError {
    #[error("database error: {0}")]
    Db(String),
}

/// Catalog state kept in PostgreSQL: the admin pins, the tool identity table and the catalog
/// alerts. None of it is read or written per request: pins and writes happen when a catalog is
/// refreshed.
pub trait McpCatalogRepo: Send + Sync {
    /// The pinned catalog of a server; `None` when the server is not pinned.
    fn pinned(
        &self,
        server: McpServerId,
    ) -> impl Future<Output = Result<Option<PinnedCatalog>, CatalogRepoError>> + Send;

    /// Inserts the tools not seen before and refreshes `last_seen_at` and the description hash of
    /// the others, in one statement.
    fn record_tools(
        &self,
        server: McpServerId,
        tools: &[ToolIdentity],
    ) -> impl Future<Output = Result<(), CatalogRepoError>> + Send;

    /// The identity `mcp_tools` holds for a tool of a server; `None` when the tool was never
    /// recorded.
    fn tool_id(
        &self,
        server: McpServerId,
        tool_name: &str,
    ) -> impl Future<Output = Result<Option<McpToolId>, CatalogRepoError>> + Send;

    /// Writes one `mcp` outbox alert unless `alert.dedup_key` already exists; `true` when written.
    fn record_alert(
        &self,
        alert: &CatalogAlert,
    ) -> impl Future<Output = Result<bool, CatalogRepoError>> + Send;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ToolUsageError {
    #[error("only the zero-cost usage of a free mcp tool call takes this path")]
    NotAFreeToolEvent,
    #[error("database error: {0}")]
    Db(String),
}

/// The usage event of a free tool call (§8.10.16: its price an explicit 0.0, user ruling
/// 2026-12-06) with no hard budget: it has no billing operation, so it never enters the admission
/// transaction and goes to the event outbox on its own.
pub trait ToolUsageEmitter: Send + Sync {
    /// Writes `event` once: the same `event_id` is not written twice. Only a zero-cost event of
    /// an `McpTool` resource is accepted, because a priced call settles through the ledger.
    fn emit(&self, event: &UsageEvent) -> impl Future<Output = Result<(), ToolUsageError>> + Send;
}

/// A principal whose own `mcp_permissions` row is not configuration snapshot data, so it is read
/// at every request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PermissionSubject {
    Key(ApiKeyId),
    User(UserId),
    EndUser(EndUserId),
    Agent(AgentId),
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PermissionRepoError {
    #[error("database error: {0}")]
    Db(String),
}

/// The permission rows of keys, users, end users and agents.
pub trait McpPermissionRepo: Send + Sync {
    /// The rows that exist for `subjects`; a subject without a row is absent from the result.
    fn subject_permissions(
        &self,
        subjects: &[PermissionSubject],
    ) -> impl Future<
        Output = Result<BTreeMap<PermissionSubject, McpPermissionSet>, PermissionRepoError>,
    > + Send;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum EmbeddingIndexError {
    #[error("embedding index unavailable")]
    Unavailable,
    #[error("an index key is `<scope>/<id>`")]
    InvalidKey,
    #[error("a vector is empty or holds a non-finite value")]
    InvalidVector,
}

pub trait EmbeddingIndex: Send + Sync {
    fn upsert(
        &self,
        key: &str,
        vector: &[f32],
    ) -> impl Future<Output = Result<(), EmbeddingIndexError>> + Send;

    /// The `k` keys nearest to `query` among those under `scope`, best first.
    fn top_k(
        &self,
        query: &[f32],
        k: usize,
        scope: &str,
    ) -> impl Future<Output = Result<Vec<(String, f32)>, EmbeddingIndexError>> + Send;
}

/// Headers of the downstream request and the names the authentication layer consumed as
/// gateway credentials (virtual key, UI session, bridge token). A consumed header is never
/// forwarded, whatever the server configuration says.
#[derive(Clone, Default)]
pub struct InboundHeaders {
    pub headers: HeaderMap,
    pub consumed: HashSet<HeaderName>,
}

impl fmt::Debug for InboundHeaders {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InboundHeaders")
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("consumed", &self.consumed)
            .finish()
    }
}

#[derive(Debug, Clone)]
pub struct AwsKeys {
    pub access_key_id: String,
    pub secret_access_key: SecretValue,
    pub session_token: Option<SecretValue>,
}

/// What a SigV4 server signs with. `keys` absent means the host identity of the gateway process,
/// which only a platform server may use.
#[derive(Debug, Clone)]
pub struct AwsIdentity {
    pub keys: Option<AwsKeys>,
    pub role_arn: Option<String>,
    pub external_id: Option<String>,
}

/// The server level secret an authentication variant turns into headers or a signature.
#[derive(Debug, Clone)]
pub enum UpstreamSecret {
    None,
    Value(SecretValue),
    Aws(AwsIdentity),
}

#[derive(Debug, Clone)]
pub struct ClientKey {
    pub pem: SecretValue,
    pub kid: Option<String>,
}

/// The OAuth client of a server: an id with a secret or a signing key.
#[derive(Debug, Clone)]
pub struct OAuthClientSecret {
    pub client_id: String,
    pub secret: Option<SecretValue>,
    pub key: Option<ClientKey>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HeaderBuildFailure {
    #[error("unresolved variables: {}", .0.join(", "))]
    UnresolvedVariables(Vec<String>),
    #[error("the upstream request cannot be authenticated as configured")]
    Refused,
}

/// What of a server the header builder needs besides the secret and the inbound headers.
#[derive(Debug, Clone, Copy)]
pub struct HeaderRequest<'a> {
    pub server: &'a McpServerDef,
    pub target: &'a url::Url,
    pub allow_caller_override: bool,
    pub variables: &'a Resolved,
}

pub struct BuiltHeaders {
    pub headers: OutboundHeaders,
    pub signer: Option<Arc<dyn RequestSigner>>,
}

impl fmt::Debug for BuiltHeaders {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuiltHeaders")
            .field("headers", &self.headers)
            .field("signed", &self.signer.is_some())
            .finish()
    }
}

/// Builds the headers and the signer of an upstream request for the authentication variant of
/// the server. Implemented over `infra-mcp`'s `HeaderBuilder`.
pub trait UpstreamHeaders: Send + Sync {
    fn build(
        &self,
        request: &HeaderRequest<'_>,
        secret: &UpstreamSecret,
        inbound: &InboundHeaders,
    ) -> Result<BuiltHeaders, HeaderBuildFailure>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum UpstreamTokenError {
    /// The subject token was refused: the caller has to authenticate again.
    #[error("the identity provider refused the subject token")]
    SubjectRejected,
    #[error("the token configuration of this server was refused")]
    Misconfigured,
    #[error("the token endpoint or its cache is unavailable")]
    Unavailable,
}

/// Access tokens the gateway obtains for an upstream server, cached and single flighted by the
/// implementation. Implemented over `infra-mcp`'s token clients.
pub trait UpstreamTokens: Send + Sync {
    fn client_credentials(
        &self,
        server: &McpServerDef,
        client: &OAuthClientSecret,
    ) -> impl Future<Output = Result<SecretValue, UpstreamTokenError>> + Send;

    fn exchange(
        &self,
        server: &McpServerDef,
        subject: &SubjectToken,
        client: Option<&OAuthClientSecret>,
    ) -> impl Future<Output = Result<SecretValue, UpstreamTokenError>> + Send;

    fn id_jag(
        &self,
        user: UserId,
        server_id: McpServerId,
        server: &McpServerDef,
        subject: &SubjectToken,
        client: &OAuthClientSecret,
    ) -> impl Future<Output = Result<SecretValue, UpstreamTokenError>> + Send;

    /// A JWT the gateway signs for `server` (a `jwt_signer` server) with `key`, on behalf of the
    /// caller `sub`. `agent` is the agent the gateway resolved for the session the call runs in,
    /// never a value the client sent; with one, the RFC 8693 `act` claim names the agent as the
    /// current actor with the gateway nested under it. Everything else in the token comes from
    /// the server's configuration.
    fn jwt_signer(
        &self,
        server: &McpServerDef,
        key: &ClientKey,
        sub: &str,
        agent: Option<AgentId>,
    ) -> Result<SecretValue, UpstreamTokenError>;
}

/// What launching a stdio server needs, resolved for one call: the spec version, the instance
/// isolation key (`shared`, `user:<id>` or `session:<gateway session id>`), the organization the
/// runner accounts it to, and the resolved secret entries sealed for the runner.
#[derive(Clone)]
pub struct StdioLaunch {
    pub server: McpServerId,
    pub spec: SpecRef,
    pub org: OrgId,
    pub isolation_key: String,
    pub env: Vec<(String, SecretValue)>,
}

impl fmt::Debug for StdioLaunch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StdioLaunch")
            .field("server", &self.server)
            .field("spec", &self.spec)
            .field("isolation_key", &self.isolation_key)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum StdioInputError {
    #[error("a value the stdio server needs is not available")]
    Missing,
    #[error("a value is not allowed in a process environment")]
    Invalid,
    #[error("the stdio inputs could not be resolved")]
    Unavailable,
}

/// Resolves variables, credentials and request headers into the launch of a stdio server.
pub trait StdioInputs: Send + Sync {
    fn resolve<'a>(
        &'a self,
        server: &'a McpServerDef,
        cred: &'a ResolvedCredential,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<StdioLaunch, StdioInputError>>;
}

/// Told when a gateway session ends, so per-session upstream state can be released.
pub trait SessionEndHook: Send + Sync {
    fn session_ended<'a>(&'a self, session_id: &'a str) -> BoxFuture<'a, ()>;
}

/// One immutable version of a stdio spec. A version is never changed, only deprecated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredStdioSpec {
    pub id: McpStdioSpecId,
    pub version: u32,
    pub spec: WireSpec,
    pub created_by: UserId,
    pub created_at: Timestamp,
    pub deprecated_at: Option<Timestamp>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewStdioSpec {
    pub id: McpStdioSpecId,
    pub spec: WireSpec,
    pub created_by: UserId,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StdioSpecRepoError {
    #[error("not found")]
    NotFound,
    #[error("another version of this spec was created at the same time")]
    Conflict,
    #[error("database error: {0}")]
    Db(String),
}

pub trait StdioSpecRepo: Send + Sync {
    /// Stores `new` as the next version of its name (the version in `new.spec` is replaced) and
    /// audits it in the same transaction.
    fn create(
        &self,
        audit: &AuditEntry,
        new: &NewStdioSpec,
    ) -> impl Future<Output = Result<StoredStdioSpec, StdioSpecRepoError>> + Send;

    fn get(
        &self,
        id: McpStdioSpecId,
    ) -> impl Future<Output = Result<Option<StoredStdioSpec>, StdioSpecRepoError>> + Send;

    /// Every version, by name and version.
    fn list(&self)
    -> impl Future<Output = Result<Vec<StoredStdioSpec>, StdioSpecRepoError>> + Send;

    /// Marks a version deprecated and audits it. Deprecating twice keeps the first time.
    fn deprecate(
        &self,
        audit: &AuditEntry,
        id: McpStdioSpecId,
    ) -> impl Future<Output = Result<StoredStdioSpec, StdioSpecRepoError>> + Send;
}

const _: Option<&dyn UpstreamClient> = None;
const _: Option<&dyn UpstreamConnector> = None;
const _: Option<&dyn LoginCaptureSink> = None;

/// One settings document and the version it was read at.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredMcpSettings {
    pub value: Value,
    pub version: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum McpSettingsRepoError {
    #[error("the settings changed since they were read")]
    VersionConflict,
    #[error("the organization does not exist")]
    UnknownOrg,
    #[error("database error: {0}")]
    Db(String),
}

/// The platform document (`owner = None`) and the document of each organization.
pub trait McpSettingsRepo: Send + Sync {
    fn get(
        &self,
        owner: Option<OrgId>,
    ) -> impl Future<Output = Result<Option<StoredMcpSettings>, McpSettingsRepoError>> + Send;

    /// Creates the document (`expected = None`) or replaces it when its version is `expected`.
    /// Bumps the configuration revision of the owner's scope and audits in the same transaction.
    fn put(
        &self,
        audit: &AuditEntry,
        owner: Option<OrgId>,
        value: &Value,
        expected: Option<u64>,
    ) -> impl Future<Output = Result<StoredMcpSettings, McpSettingsRepoError>> + Send;
}

/// The credentials a server references: the one its auth uses and the `integration_secret` one
/// that holds the values of its global variables.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServerCredentialRefs {
    pub credential: Option<CredentialId>,
    pub variables: Option<CredentialId>,
    pub client: LinkedClientChange,
}

/// The linked client a write gives a `client_credentials` server that authenticates with
/// `private_key_jwt` or `none`: its id and, for `private_key_jwt`, the `oauth_private_key`
/// credential holding its key. The method and the issuer (the token endpoint) come from the
/// server's auth.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkedClientWrite {
    pub client_id: String,
    pub credential: Option<CredentialId>,
}

/// What a write does with the linked client: keep the one there is, replace it (the old row is
/// deleted, its credential kept), or remove it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum LinkedClientChange {
    #[default]
    Keep,
    Replace(LinkedClientWrite),
    Remove,
}

/// What the write path reads about a credential an MCP server references: its kind and owners.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReferencedCredential {
    pub kind: litellm_domain::credential::CredentialKind,
    pub owner_org: Option<OrgId>,
    pub owner_user: Option<UserId>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ServerRepoError {
    #[error("the server does not exist")]
    NotFound,
    #[error("a live server with this name already exists in the same owner scope")]
    NameTaken,
    #[error("another live server already uses this short prefix")]
    PrefixTaken,
    #[error("the server changed since it was read")]
    VersionConflict,
    #[error("the settings are not valid for this server")]
    InvalidSettings,
    #[error("the server is not waiting for a decision")]
    NotReviewable,
    #[error("the idempotency key was used with a different request")]
    IdempotencyMismatch,
    #[error("the server already has an upstream OAuth client")]
    OauthClientExists,
    #[error("the server already has a next signing key")]
    NextKeyExists,
    #[error("the server has no next signing key to promote")]
    NoNextKey,
    #[error("the credential is or was a signing key already")]
    SigningKeyTaken,
    #[error("database error: {0}")]
    Db(String),
}

/// The rotation state of a signing key of a `jwt_signer` server beside its current key, the
/// server's own credential (design §8.10.9 E-JWT-4). Neither state ever signs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SigningKeyState {
    /// Added by an administrator: published, waiting to be promoted.
    Next,
    /// The current key before the last promotion: published until its window ends.
    Retired,
}

impl SigningKeyState {
    pub fn name(self) -> &'static str {
        match self {
            SigningKeyState::Next => "next",
            SigningKeyState::Retired => "retired",
        }
    }

    pub fn parse(name: &str) -> Option<SigningKeyState> {
        match name {
            "next" => Some(SigningKeyState::Next),
            "retired" => Some(SigningKeyState::Retired),
            _ => None,
        }
    }
}

/// A next or retired signing key of a `jwt_signer` server. The key material stays in the
/// credential store; the row names the credential only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SigningKeyRow {
    pub server: McpServerId,
    pub credential: litellm_domain::ids::CredentialId,
    pub state: SigningKeyState,
    pub created_at: Timestamp,
    /// When the key stopped being current; `None` for a next key.
    pub retired_at: Option<Timestamp>,
    /// Until when the public key of a retired key is published; `None` for a next key.
    pub publish_until: Option<Timestamp>,
}

/// The two-phase rotation of the signing keys of `jwt_signer` servers (design §8.10.9 E-JWT-4).
/// The current key is the server's `credential_id`; this store holds the next and retired keys.
pub trait SigningKeyRepo: Send + Sync {
    /// The next and retired keys of `server`, the next one first, then the retired ones newest
    /// first.
    fn signing_keys(
        &self,
        server: McpServerId,
    ) -> impl Future<Output = Result<Vec<SigningKeyRow>, ServerRepoError>> + Send;

    /// The keys of `servers` whose public half is published now: every next key, and every retired
    /// key whose window has not ended by the database clock. Next keys come before retired ones.
    fn published_signing_keys(
        &self,
        servers: &[McpServerId],
    ) -> impl Future<Output = Result<Vec<SigningKeyRow>, ServerRepoError>> + Send;

    /// Records `credential` as the next key of the live server `server` and audits it.
    /// `NextKeyExists` when the server has one already; `SigningKeyTaken` when the credential is
    /// the current key of a live server or already a next or retired key anywhere, so that a
    /// retired private key can never become a current, signing key again.
    fn add_next_signing_key(
        &self,
        audit: &AuditEntry,
        server: McpServerId,
        credential: litellm_domain::ids::CredentialId,
        added_by: UserId,
    ) -> impl Future<Output = Result<SigningKeyRow, ServerRepoError>> + Send;

    /// In one transaction: the next key of `server`, which must still be `next`, becomes the
    /// server's credential (its current, signing key); the credential it replaces, when there is
    /// one, becomes a retired key published until the promotion time plus `overlap`; the version
    /// and config version of the server and the revision of its owner scope are raised and the
    /// promotion is audited. `NoNextKey` when `next` is no longer the server's next key.
    fn promote_signing_key(
        &self,
        audit: &AuditEntry,
        server: McpServerId,
        next: litellm_domain::ids::CredentialId,
        promoted_by: UserId,
        overlap: Duration,
    ) -> impl Future<Output = Result<crate::config::McpServerRow, ServerRepoError>> + Send;
}

/// Management of server rows (design §8.10.15). Every write bumps the revision of the owner scope
/// and writes its audit entry in the same transaction.
pub trait McpServerRepo: Send + Sync {
    fn get(
        &self,
        id: McpServerId,
    ) -> impl Future<Output = Result<Option<crate::config::McpServerRow>, ServerRepoError>> + Send;

    /// The kind and owners of a credential; `None` when it does not exist.
    fn credential(
        &self,
        id: CredentialId,
    ) -> impl Future<Output = Result<Option<ReferencedCredential>, ServerRepoError>> + Send;

    /// The organization a live team belongs to.
    fn team_org(
        &self,
        team: litellm_domain::ids::TeamId,
    ) -> impl Future<Output = Result<Option<OrgId>, ServerRepoError>> + Send;

    /// The live servers of one owner scope (`None`: the global scope), every approval status.
    fn list(
        &self,
        owner: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<crate::config::McpServerRow>, ServerRepoError>> + Send;

    /// The live servers of an administrator's visible scope (`reach`, from `visible_scope`), every
    /// approval status, narrowed to the organization `org` when one is named.
    fn list_visible(
        &self,
        reach: &crate::platform::AdminReach,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<crate::config::McpServerRow>, ServerRepoError>> + Send;

    /// Inserts a server. A definition that is `pending_review` records `created_by` as submitter.
    /// `credentials` are the references the write path checked.
    /// `default_price` is written as the server's `*` row in `mcp_tool_prices` (ruling 108).
    /// `client` is linked to the new server and `idempotency` recorded in the same transaction;
    /// when the key made a server before, that server's id is returned and nothing is written.
    #[allow(clippy::too_many_arguments)]
    fn create(
        &self,
        audit: &AuditEntry,
        id: McpServerId,
        def: &McpServerDef,
        default_price: Money,
        credentials: &ServerCredentialRefs,
        created_by: UserId,
        client: Option<&crate::mcp_server_ops::PromotedOAuthClient>,
        idempotency: Option<&crate::idempotency::IdempotencyKey>,
    ) -> impl Future<Output = Result<McpServerId, ServerRepoError>> + Send;

    /// Writes the mutable part of the definition (alias, short prefix, url, protocol, auth, static
    /// and forwarded headers, visibility, network exposure), the credential references and the
    /// settings (features, timeout, rpm, concurrency) when the stored version is `expected`, and
    /// raises the version and the config version. A default sampling model group the server's owner
    /// cannot use is `InvalidSettings`. A `default_price` replaces the server's `*` price row in
    /// the same transaction; `None` keeps the row there is (or its absence, ruling 108).
    #[allow(clippy::too_many_arguments)]
    fn update(
        &self,
        audit: &AuditEntry,
        id: McpServerId,
        def: &McpServerDef,
        default_price: Option<Money>,
        credentials: &ServerCredentialRefs,
        settings: &crate::config::ServerSettings,
        expected_version: u64,
        updated_by: UserId,
    ) -> impl Future<Output = Result<crate::config::McpServerRow, ServerRepoError>> + Send;

    fn delete(
        &self,
        audit: &AuditEntry,
        id: McpServerId,
    ) -> impl Future<Output = Result<(), ServerRepoError>> + Send;

    /// Decides a submission: `approve` makes it `active` (from `pending_review` or `rejected`) and
    /// raises the config version, rejecting needs `pending_review`.
    fn review(
        &self,
        audit: &AuditEntry,
        id: McpServerId,
        reviewer: UserId,
        approve: bool,
        notes: Option<&str>,
    ) -> impl Future<Output = Result<crate::config::McpServerRow, ServerRepoError>> + Send;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ToolsetRepoError {
    #[error("the toolset does not exist")]
    NotFound,
    #[error("a toolset with this name already exists in the same owner scope")]
    NameTaken,
    #[error("the toolset changed since it was read")]
    VersionConflict,
    #[error("a listed server does not exist or is not visible to the toolset")]
    UnknownServer,
    #[error("the toolset is still granted")]
    InUse,
    #[error("database error: {0}")]
    Db(String),
}

/// Management of toolsets (design §8.10.7). A write bumps the revision of the owner scope and
/// writes its audit entry in the same transaction.
pub trait McpToolsetRepo: Send + Sync {
    fn get(
        &self,
        id: litellm_domain::ids::McpToolsetId,
    ) -> impl Future<Output = Result<Option<crate::config::McpToolsetRow>, ToolsetRepoError>> + Send;

    /// The toolsets of an administrator's visible scope (`reach`, from `visible_scope`), narrowed
    /// to the organization `org` when one is named.
    fn list(
        &self,
        reach: &crate::platform::AdminReach,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<crate::config::McpToolsetRow>, ToolsetRepoError>> + Send;

    fn create(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::McpToolsetId,
        owner: Option<OrgId>,
        name: &str,
        tools: &litellm_domain::mcp::permission::ToolsetDef,
    ) -> impl Future<Output = Result<(), ToolsetRepoError>> + Send;

    fn replace_tools(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::McpToolsetId,
        expected_version: u64,
        tools: &litellm_domain::mcp::permission::ToolsetDef,
    ) -> impl Future<Output = Result<crate::config::McpToolsetRow, ToolsetRepoError>> + Send;

    fn delete(
        &self,
        audit: &AuditEntry,
        id: litellm_domain::ids::McpToolsetId,
    ) -> impl Future<Output = Result<(), ToolsetRepoError>> + Send;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("directory error: {0}")]
pub struct DirectoryError(pub String);

/// The roles users hold now, as `authz::owner_reach` takes them (every role row with the
/// organization of its membership, `None` for a platform role), read from the database and never
/// from a request. A user that does not exist has no entry.
/// The role rows of each user, with the organization of each membership.
pub type HeldRoles = BTreeMap<UserId, Vec<(litellm_domain::authz::RoleGrant, Option<OrgId>)>>;

pub trait UserRoles: Send + Sync {
    fn held(
        &self,
        users: &[UserId],
    ) -> impl Future<Output = Result<HeldRoles, DirectoryError>> + Send;
}

/// What the public registry shows of one server: the name and the description, nothing that
/// reaches the upstream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicServer {
    pub name: String,
    pub description: Option<String>,
}

/// The active, undeleted global servers marked `public_listing` whose network exposure is
/// `public`, ordered by name.
pub trait PublicServers: Send + Sync {
    fn list(&self) -> impl Future<Output = Result<Vec<PublicServer>, DirectoryError>> + Send;
}

/// The OAuth client a server's authorization code flow runs as, the one `mcp_servers.oauth_client_id`
/// names: where the user authorizes, the client id, and the credential row holding the client
/// secret (absent for a public client).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpstreamOAuthClient {
    pub issuer: url::Url,
    pub client_id: String,
    pub credential_id: Option<litellm_domain::ids::CredentialId>,
    pub redirect_uris: Vec<String>,
    /// How the client authenticates at the token endpoint, as registered.
    pub auth_method: litellm_domain::mcp::auth::ClientAuthMethod,
}

/// Reads the registered upstream OAuth client of a server.
pub trait UpstreamOAuthClients: Send + Sync {
    /// The client of `server`; `None` when the server has none registered or it expired, in which
    /// case no user can have authorized yet.
    fn for_server(
        &self,
        server: McpServerId,
    ) -> impl Future<Output = Result<Option<UpstreamOAuthClient>, UserCredentialError>> + Send;
}
