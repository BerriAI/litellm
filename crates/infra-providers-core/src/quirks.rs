//! Difference hooks of the "OpenAI compatible, with differences" providers (§7.4.4). A hook only
//! rewrites the protocol layer; it never touches billing, limits or routing, never adds a
//! parameter outside the support table (the parameter check runs again after it), never changes
//! the meaning of normalized usage and never bypasses `UrlPolicy`. Request rewrites are Task 11b,
//! response rewrites Task 39.

use std::collections::BTreeMap;

use http::HeaderMap;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::Endpoint;
use litellm_ports::provider::{FrozenBody, ModelFlags, Protocol, ProtocolSet};
use litellm_protocol::{chat, completions, embeddings, messages, responses};
use serde_json::value::RawValue;
use url::Url;

use crate::spec::ValidatedSpec;

/// The compile-time hook table, keyed by the id a spec's `quirks` names.
pub type QuirkRegistry = phf::Map<&'static str, &'static dyn CompatQuirks>;

/// What a hook sees of the call.
#[derive(Debug, Clone, Copy)]
pub struct QuirkCx<'a> {
    pub spec: &'a ValidatedSpec,
    pub protocol: Protocol,
    pub model: &'a str,
    /// What the catalog (or the spec's unknown-model profile) says the model can do.
    pub flags: ModelFlags,
}

/// The upstream request after the parameter matrix.
pub struct UpstreamRequest {
    pub body: FrozenBody,
    pub headers: HeaderMap,
}

pub enum UpstreamResponse {
    Chat(chat::Response),
    Messages(messages::Response),
    Responses(responses::Response),
    Completions(completions::Response),
    Embeddings(embeddings::Response),
}

pub enum UpstreamChunk {
    Chat(chat::Chunk),
    Messages(messages::StreamEvent),
    Responses(responses::StreamEvent),
    Completions(completions::Chunk),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkAction {
    Keep,
    Drop,
}

/// The fields a hook rewrote, written to the trace; lossy ones feed the lossy counter.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QuirkReport {
    pub rewritten: Vec<&'static str>,
    pub lossy: Vec<&'static str>,
}

impl QuirkReport {
    pub const NONE: QuirkReport = QuirkReport {
        rewritten: Vec::new(),
        lossy: Vec::new(),
    };
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("quirk hook `{quirk}` failed: {reason}")]
pub struct QuirkError {
    pub quirk: &'static str,
    pub reason: String,
}

/// Provider-specific usage fields named by the spec's `usage.extras` (ADR-001).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsageExtras {
    pub counts: BTreeMap<String, u64>,
}

pub trait CompatQuirks: Send + Sync {
    fn id(&self) -> &'static str;
    fn protocols(&self) -> ProtocolSet;

    /// Whether the hook reads `QuirkCx::flags`, which makes the spec declare an unknown-model
    /// profile.
    fn reads_flags(&self) -> bool {
        false
    }

    fn rewrite_request(
        &self,
        _cx: &QuirkCx<'_>,
        _req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        Ok(QuirkReport::NONE)
    }

    fn rewrite_response(
        &self,
        _cx: &QuirkCx<'_>,
        _resp: &mut UpstreamResponse,
    ) -> Result<QuirkReport, QuirkError> {
        Ok(QuirkReport::NONE)
    }

    fn rewrite_chunk(
        &self,
        _cx: &QuirkCx<'_>,
        _chunk: &mut UpstreamChunk,
    ) -> Result<ChunkAction, QuirkError> {
        Ok(ChunkAction::Keep)
    }

    /// Whether `rewrite_raw` runs for this call. Reading a body twice costs, so it is opt-in.
    fn rewrites_raw(&self, _cx: &QuirkCx<'_>) -> bool {
        false
    }

    /// Rewrites a response body or one stream event as JSON before it is parsed into the typed
    /// protocol, for an upstream whose shape the typed protocol cannot hold.
    fn rewrite_raw(
        &self,
        _cx: &QuirkCx<'_>,
        _body: &mut serde_json::Value,
    ) -> Result<(), QuirkError> {
        Ok(())
    }

    /// Runs before the spec's `errors.rules`; `None` falls back to them.
    fn classify_error(
        &self,
        _cx: &QuirkCx<'_>,
        _status: u16,
        _headers: &HeaderMap,
        _body: &[u8],
    ) -> Option<UpstreamErrorClass> {
        None
    }

    fn usage_extras(&self, _raw: &RawValue) -> Result<UsageExtras, QuirkError> {
        Ok(UsageExtras::default())
    }

    /// A per-model URL; the result still goes through `UrlPolicy` and the credential origin.
    fn resolve_url(&self, _cx: &QuirkCx<'_>, _endpoint: &Endpoint) -> Option<Url> {
        None
    }
}
