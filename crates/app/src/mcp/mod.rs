//! MCP gateway use cases (design §8.10).

pub mod access;
pub mod authz;
pub mod bridge;
pub mod call;
pub mod catalog;
pub mod continuation;
pub mod credentials;
pub mod discovery;
pub mod draft_oauth;
pub mod embedded_catalog;
pub mod features;
pub mod jobs;
pub mod me;
pub mod openapi_specs;
pub mod permissions;
pub mod public_registry;
pub mod round;
pub mod sandbox_instances;
pub mod semantic_filter;
pub mod server_credentials;
pub mod server_ops;
pub mod servers;
pub mod session;
pub mod sessions;
pub mod settings;
pub mod stdio_inputs;
pub mod stdio_specs;
pub mod tool_registry;
pub mod toolsets;

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::future::Future;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::{HeaderMap, HeaderName};
use litellm_domain::ids::{AgentId, McpServerId};
use litellm_domain::mcp::filter::ScanVerdict;
use litellm_domain::mcp::permission::Effective;
use litellm_domain::mcp::pin::ToolDef;
use litellm_util::secret::SecretValue;
use sha2::{Digest, Sha256};

use crate::auth::Principal;

/// The header that carries the gateway session of a streamable HTTP request.
const SESSION_HEADER: &str = "mcp-session-id";

/// The caller of an MCP request after authorization: who it is, what it may reach, and the
/// caller supplied credential for the upstream when the server accepts one.
#[derive(Clone)]
pub struct McpPrincipal {
    pub principal: Arc<Principal>,
    pub access: Effective,
    pub upstream_credential: Option<SecretValue>,
    /// The header names the authentication layer consumed as gateway credentials, the only
    /// source of the set that is never forwarded upstream.
    pub consumed: HashSet<HeaderName>,
    /// The downstream request headers, the source of the headers an upstream server is
    /// configured to receive.
    pub headers: HeaderMap,
    /// The client address of the request, for the request log of a tool call made over HTTP.
    pub client_ip: Option<std::net::IpAddr>,
    /// The agent the gateway resolved for the session (the agent the authenticated key acts as),
    /// whose permission layer the authorization applied. No client header or field sets it. It is
    /// the outermost actor of the RFC 8693 `act` claim of a `jwt_signer` token (design §8.10.9).
    pub agent: Option<AgentId>,
}

impl fmt::Debug for McpPrincipal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpPrincipal")
            .field("key", &self.principal.key)
            .field("org", &self.principal.org)
            .finish_non_exhaustive()
    }
}

impl McpPrincipal {
    /// A stable digest of the identity ids, so that state sealed for one caller (a catalog
    /// cursor) is refused for another.
    pub fn digest(&self) -> [u8; 32] {
        let p = &self.principal;
        let mut hasher = Sha256::new();
        hasher.update(b"litellm-mcp-principal-v1");
        for part in [
            p.key.map(|id| id.to_string()),
            p.user.map(|id| id.to_string()),
            p.service_account.map(|id| id.to_string()),
            Some(p.org.to_string()),
            Some(p.team.to_string()),
            p.project.map(|id| id.to_string()),
        ] {
            let part = part.unwrap_or_default();
            hasher.update((part.len() as u64).to_be_bytes());
            hasher.update(part.as_bytes());
        }
        // Two agents of one owner can share every id above (a managed agent identity has no key
        // and no user), so the agent of the session is part of the identity when there is one.
        if let Some(agent) = self.agent {
            let part = agent.to_string();
            hasher.update(b"agent");
            hasher.update((part.len() as u64).to_be_bytes());
            hasher.update(part.as_bytes());
        }
        hasher.finalize().into()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the description scan is unavailable")]
pub struct ScanUnavailable;

/// Why a guardrail refused a step of a tool call. The text is shown to the model as the result,
/// so it never carries upstream content.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookRefusal {
    pub reason: String,
}

/// What a guardrail sees of a tool call: the server, the tool by the name the server knows, and
/// the arguments as they stand at this step.
#[derive(Debug, Clone, Copy)]
pub struct HookCall<'a> {
    pub server: McpServerId,
    pub tool: &'a str,
    pub arguments: &'a serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PreVerdict {
    Proceed,
    Rewrite(serde_json::Map<String, serde_json::Value>),
    Reject(HookRefusal),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DuringVerdict {
    Pass,
    Abort(HookRefusal),
}

#[derive(Debug, Clone, PartialEq)]
pub enum PostVerdict {
    Pass,
    Replace(serde_json::Value),
    Reject(HookRefusal),
}

/// The guardrail set of one tool call, resolved once when the call starts (design §8.10.8 step 3)
/// so that a configuration change mid-call cannot change which guardrails see it.
pub trait FrozenMcpHooks: Send + Sync {
    fn pre_call<'a>(&'a self, call: &'a HookCall<'a>) -> BoxFuture<'a, PreVerdict>;

    /// Runs beside the upstream call; an `Abort` cancels the upstream call.
    fn during_call<'a>(&'a self, call: &'a HookCall<'a>) -> BoxFuture<'a, DuringVerdict>;

    fn post_call<'a>(
        &'a self,
        call: &'a HookCall<'a>,
        result: &'a serde_json::Value,
    ) -> BoxFuture<'a, PostVerdict>;

    /// A cost the guardrail (a plugin) puts on a call that ran, in place of the tool's price.
    /// It only counts up to what was reserved: the pipeline settles any excess at the reservation
    /// and records the difference, so a plugin never pushes a hard budget over its limit.
    fn cost_override<'a>(
        &'a self,
        _call: &'a HookCall<'a>,
        _result: &'a serde_json::Value,
    ) -> BoxFuture<'a, Option<litellm_domain::money::Money>> {
        Box::pin(async { None })
    }

    /// Whether any guardrail applies to this call, as far as the hooks know after `pre_call` ran.
    /// Anything but a settled `None` keeps the request log from storing the call's bodies.
    fn guardrails(&self) -> HookGuardrails {
        HookGuardrails::Unknown
    }
}

/// What a frozen hook set knows of the guardrails of its call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookGuardrails {
    /// Not resolved, or resolution failed: nothing is known.
    Unknown,
    /// Resolution completed and no guardrail applies.
    None,
    /// At least one guardrail applies.
    Bound,
}

#[derive(Debug, Clone, Copy)]
pub struct NoFrozenHooks;

impl FrozenMcpHooks for NoFrozenHooks {
    fn guardrails(&self) -> HookGuardrails {
        HookGuardrails::None
    }

    fn pre_call<'a>(&'a self, _call: &'a HookCall<'a>) -> BoxFuture<'a, PreVerdict> {
        Box::pin(async { PreVerdict::Proceed })
    }

    fn during_call<'a>(&'a self, _call: &'a HookCall<'a>) -> BoxFuture<'a, DuringVerdict> {
        Box::pin(async { DuringVerdict::Pass })
    }

    fn post_call<'a>(
        &'a self,
        _call: &'a HookCall<'a>,
        _result: &'a serde_json::Value,
    ) -> BoxFuture<'a, PostVerdict> {
        Box::pin(async { PostVerdict::Pass })
    }
}

/// The guardrail attachment point of the MCP gateway (P8). `NoMcpHooks` is the assembly without
/// a configured guardrail.
pub trait McpCallHooks: Send + Sync {
    /// The guardrails of one call, fixed for its whole duration.
    fn freeze(&self, principal: &McpPrincipal, server: McpServerId) -> Arc<dyn FrozenMcpHooks>;

    /// The version of the guardrail configuration that scans tool descriptions, `None` when no
    /// guardrail does. It takes part in the scan cache key.
    fn description_scan_version(&self) -> Option<u64>;

    /// Scans the descriptions of one batch of tools. A tool that is absent from the result
    /// passes.
    fn scan_descriptions(
        &self,
        server: McpServerId,
        batch: &[ToolDef],
    ) -> impl Future<Output = Result<BTreeMap<String, ScanVerdict>, ScanUnavailable>> + Send;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct NoMcpHooks;

impl McpCallHooks for NoMcpHooks {
    fn freeze(&self, _principal: &McpPrincipal, _server: McpServerId) -> Arc<dyn FrozenMcpHooks> {
        Arc::new(NoFrozenHooks)
    }

    fn description_scan_version(&self) -> Option<u64> {
        None
    }

    async fn scan_descriptions(
        &self,
        _server: McpServerId,
        _batch: &[ToolDef],
    ) -> Result<BTreeMap<String, ScanVerdict>, ScanUnavailable> {
        Ok(BTreeMap::new())
    }
}

impl McpPrincipal {
    /// What a stdio server's launch may depend on: the user and organization the call is made
    /// for, the gateway session of the request (`Mcp-Session-Id`, which the ownership layer has
    /// already proved belongs to this caller), and the downstream headers, without those that
    /// carried gateway credentials. A request outside a session has none, so a per session spec
    /// does not launch for it.
    pub fn caller_scope(&self) -> litellm_ports::mcp::CallerScope {
        litellm_ports::mcp::CallerScope {
            org: Some(self.principal.org),
            user: self.principal.user,
            session: self
                .headers
                .get(SESSION_HEADER)
                .and_then(|value| value.to_str().ok())
                .filter(|value| !value.is_empty())
                .map(str::to_owned),
            headers: self
                .headers
                .iter()
                .filter(|(name, _)| !self.consumed.contains(*name))
                .filter_map(|(name, value)| {
                    value.to_str().ok().map(|text| {
                        (
                            name.as_str().to_owned(),
                            litellm_util::secret::SecretValue::new(text),
                        )
                    })
                })
                .collect(),
        }
    }
}
