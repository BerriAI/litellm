//! MCP gateway use cases (design §8.10).

pub mod authz;
pub mod catalog;
pub mod credentials;
pub mod discovery;
pub mod server_credentials;

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::future::Future;
use std::sync::Arc;

use http::{HeaderMap, HeaderName};
use litellm_domain::ids::McpServerId;
use litellm_domain::mcp::filter::ScanVerdict;
use litellm_domain::mcp::permission::Effective;
use litellm_domain::mcp::pin::ToolDef;
use litellm_util::secret::SecretValue;
use sha2::{Digest, Sha256};

use crate::auth::Principal;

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
        hasher.finalize().into()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the description scan is unavailable")]
pub struct ScanUnavailable;

/// The guardrail attachment point of the MCP gateway (P8). `NoMcpHooks` is the assembly without
/// a configured guardrail.
pub trait McpCallHooks: Send + Sync {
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
