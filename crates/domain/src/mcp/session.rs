//! Downstream MCP session records, owner fingerprints and the per-owner cap (design §8.10.5).

use std::collections::BTreeMap;
use std::fmt;
use std::net::IpAddr;
use std::time::Duration;

use jiff::Timestamp;
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::server::ProtocolVersion;
use crate::ids::{InstanceId, McpServerId, OrgId, TeamId, UserId};
use crate::state::mcp_session::McpSessionState;

pub const DEFAULT_PER_OWNER_SESSIONS: u32 = 100;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionId(String);

impl SessionId {
    pub fn new(raw: impl Into<String>) -> Option<SessionId> {
        let raw = raw.into();
        let visible_ascii = raw.bytes().all(|b| (0x21..=0x7e).contains(&b));
        (!raw.is_empty() && raw.len() <= 128 && visible_ascii).then_some(SessionId(raw))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The resource a request is scoped to, carrying the canonical (unique) name of the server or
/// toolset because that name is what the resource URL and the token audience are built from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RouteScope {
    Aggregate,
    Server(String),
    Toolset(String),
    Proxy,
}

impl RouteScope {
    pub fn kind(&self) -> &'static str {
        match self {
            RouteScope::Aggregate => "aggregate",
            RouteScope::Server(_) => "server",
            RouteScope::Toolset(_) => "toolset",
            RouteScope::Proxy => "proxy",
        }
    }

    pub fn tag(&self) -> String {
        match self {
            RouteScope::Aggregate => "aggregate".to_owned(),
            RouteScope::Server(name) => format!("server:{name}"),
            RouteScope::Toolset(name) => format!("toolset:{name}"),
            RouteScope::Proxy => "proxy".to_owned(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OwnerFp(String);

impl OwnerFp {
    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn parse(raw: &str) -> Option<OwnerFp> {
        let lower_hex = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
        (raw.len() == 64 && raw.bytes().all(lower_hex)).then(|| OwnerFp(raw.to_owned()))
    }
}

fn feed(hasher: &mut Sha256, part: &[u8]) {
    hasher.update((part.len() as u64).to_be_bytes());
    hasher.update(part);
}

/// A stable principal id (key id, user id or OAuth subject) identifies the owner by itself. Without
/// one, the credential digest together with the route scope and `x-mcp-servers` does. `None` when
/// neither exists: such a request cannot own a session.
pub fn owner_fingerprint(
    principal_ref: Option<&str>,
    creds_digest: Option<[u8; 32]>,
    scope: &RouteScope,
    x_mcp_servers: Option<&str>,
) -> Option<OwnerFp> {
    let mut hasher = Sha256::new();
    match (principal_ref.filter(|p| !p.is_empty()), creds_digest) {
        (Some(principal), _) => {
            feed(&mut hasher, b"litellm-mcp-owner-v1|principal");
            feed(&mut hasher, principal.as_bytes());
        }
        (None, Some(digest)) => {
            feed(&mut hasher, b"litellm-mcp-owner-v1|credential");
            feed(&mut hasher, &digest);
            feed(&mut hasher, scope.tag().as_bytes());
            feed(&mut hasher, x_mcp_servers.unwrap_or_default().as_bytes());
        }
        (None, None) => return None,
    }
    Some(OwnerFp(hex::encode(hasher.finalize())))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownstreamTransport {
    StreamableHttp,
    LegacySse,
}

persisted_names!(DownstreamTransport, name, {
    StreamableHttp => "streamable_http",
    LegacySse => "legacy_sse",
});

/// One upstream MCP session of a gateway session, isolated by (session, server, credential).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpstreamRef {
    pub upstream_session_id: String,
    pub credential_fp: [u8; 32],
    pub config_version: u64,
}

/// Who a session belongs to, for the organization index and the admin listing. Stored in the
/// session record only, so it lives and dies with the session. `Debug` prints no field.
#[derive(Clone, PartialEq, Eq)]
pub struct SessionMeta {
    pub org: Option<OrgId>,
    pub user: Option<UserId>,
    pub team: Option<TeamId>,
    pub key_alias: Option<String>,
    pub client_ip: IpAddr,
}

impl fmt::Debug for SessionMeta {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SessionMeta(..)")
    }
}

/// Who is calling, placed in the request extensions by the authentication middleware of the
/// downstream transport and read by the ownership layer and the session manager.
#[derive(Clone)]
pub struct SessionOrigin {
    pub owner_fp: OwnerFp,
    pub principal_ref: String,
    pub config_generation: u64,
    pub scope: RouteScope,
    pub meta: SessionMeta,
}

impl fmt::Debug for SessionOrigin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionOrigin")
            .field("scope", &self.scope)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, PartialEq)]
pub struct McpSessionRecord {
    pub owner_fp: OwnerFp,
    pub principal_ref: String,
    pub config_generation: u64,
    pub scope: RouteScope,
    pub protocol_version: ProtocolVersion,
    pub client_caps: Value,
    pub client_info: Value,
    pub upstream: BTreeMap<McpServerId, UpstreamRef>,
    pub stream_owner: Option<InstanceId>,
    pub stream_epoch: u64,
    pub created_at: Timestamp,
    pub last_seen: Timestamp,
    pub state: McpSessionState,
    pub transport: DownstreamTransport,
    pub meta: SessionMeta,
}

impl fmt::Debug for McpSessionRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpSessionRecord")
            .field("scope", &self.scope)
            .field("state", &self.state)
            .field("stream_epoch", &self.stream_epoch)
            .finish_non_exhaustive()
    }
}

/// A session with requests in flight never idles out. A `last_seen` in the future (clock skew
/// between instances) never extends the deadline: it counts as zero elapsed time.
pub fn idle_expired(
    rec: &McpSessionRecord,
    now: Timestamp,
    idle: Duration,
    in_flight: u32,
) -> bool {
    if in_flight > 0 {
        return false;
    }
    let elapsed = now.duration_since(rec.last_seen);
    !elapsed.is_negative() && elapsed.unsigned_abs() >= idle
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionCaps {
    pub per_owner: u32,
}

impl Default for SessionCaps {
    fn default() -> SessionCaps {
        SessionCaps {
            per_owner: DEFAULT_PER_OWNER_SESSIONS,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedSession {
    pub id: SessionId,
    pub last_seen: Timestamp,
    pub in_flight: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvictPlan {
    Admit,
    Evict(SessionId),
    RejectTooMany,
}

/// Decides what `initialize` does for an owner that already holds `owned` sessions: below the cap
/// admit, at the cap evict the oldest idle session, and when all of them are in flight reject.
pub fn evict_plan(owned: &[OwnedSession], caps: SessionCaps) -> EvictPlan {
    let cap = usize::try_from(caps.per_owner).unwrap_or(usize::MAX);
    if owned.len() < cap {
        return EvictPlan::Admit;
    }
    owned
        .iter()
        .filter(|s| s.in_flight == 0)
        .min_by(|a, b| a.last_seen.cmp(&b.last_seen).then_with(|| a.id.cmp(&b.id)))
        .map_or(EvictPlan::RejectTooMany, |s| EvictPlan::Evict(s.id.clone()))
}
