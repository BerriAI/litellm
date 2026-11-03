//! Provider ports (design §7.2, ADR-001): the per-protocol call traits every adapter implements,
//! the views and values a call carries, and the registry the router dispatches through.
//!
//! Methods return `BoxFuture` so the traits stay object safe: the registry holds adapters as
//! `Arc<dyn …>` keyed by `ProviderId` (D42).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use http::HeaderName;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::catalog::CatalogEntry;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_protocol::{chat, completions, embeddings, messages, responses};
use litellm_util::secret::SecretValue;
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::config::DeploymentRow;

/// An API surface a provider can serve natively.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Protocol {
    Chat,
    Messages,
    Responses,
    TextCompletion,
    GenerateContent,
    Interactions,
    A2a,
    Embeddings,
}

impl Protocol {
    pub const ALL: [Protocol; 8] = [
        Protocol::Chat,
        Protocol::Messages,
        Protocol::Responses,
        Protocol::TextCompletion,
        Protocol::GenerateContent,
        Protocol::Interactions,
        Protocol::A2a,
        Protocol::Embeddings,
    ];

    fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

const _: () = assert!(
    Protocol::ALL.len() <= u8::BITS as usize,
    "ProtocolSet is one bit per protocol"
);

/// A set of protocols.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ProtocolSet(u8);

impl ProtocolSet {
    pub const EMPTY: ProtocolSet = ProtocolSet(0);

    pub fn with(self, protocol: Protocol) -> ProtocolSet {
        ProtocolSet(self.0 | protocol.bit())
    }

    pub fn contains(self, protocol: Protocol) -> bool {
        self.0 & protocol.bit() != 0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Members in `Protocol::ALL` order.
    pub fn iter(self) -> impl Iterator<Item = Protocol> {
        Protocol::ALL.into_iter().filter(move |p| self.contains(*p))
    }
}

impl FromIterator<Protocol> for ProtocolSet {
    fn from_iter<I: IntoIterator<Item = Protocol>>(iter: I) -> ProtocolSet {
        iter.into_iter().fold(ProtocolSet::EMPTY, ProtocolSet::with)
    }
}

/// The adapter a deployment's `provider` names.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProviderId(pub String);

impl fmt::Display for ProviderId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// One deployment as an adapter sees it for one call, borrowed from the configuration snapshot.
#[derive(Debug, Clone, Copy)]
pub struct DeploymentView<'a> {
    pub row: &'a DeploymentRow,
    /// The `{capture}` of a wildcard group's requested model (§8.4.2.2).
    pub captured_model: Option<&'a str>,
    /// `Endpoint::Url`'s base URL, or the Service URL chosen for a K8s endpoint.
    pub base_url: &'a Url,
    pub provider_params: &'a BTreeMap<String, String>,
}

/// The model a deployment calls: the template of a wildcard group with the captured model put
/// in (§8.4.2.2); borrowed when there is nothing to put in.
pub fn upstream_model_of<'a>(row: &'a DeploymentRow, captured: Option<&str>) -> Cow<'a, str> {
    captured.map_or(Cow::Borrowed(row.upstream_model.as_str()), |model| {
        Cow::Owned(
            row.upstream_model
                .replace(litellm_domain::router::policy::CAPTURE_PLACEHOLDER, model),
        )
    })
}

fn names_claude(model: &str) -> bool {
    model
        .as_bytes()
        .windows(6)
        .any(|window| window.eq_ignore_ascii_case(b"claude"))
}

/// Providers that serve Anthropic's Claude models beside Anthropic itself.
const CLAUDE_HOSTS: [&str; 3] = ["bedrock", "bedrock_converse", "vertex_ai"];
const ANTHROPIC: &str = "anthropic";

/// The family whose thinking signatures a deployment accepts, the one derivation of it (§8.3):
/// Anthropic's own API and Claude on Bedrock or Vertex AI (a `claude` model or an `anthropic`
/// publisher parameter) are one family, every other deployment is its provider's own.
pub fn signature_family(d: &DeploymentView<'_>) -> String {
    let model = upstream_model_of(d.row, d.captured_model);
    let publisher_is_anthropic = d
        .provider_params
        .get("publisher")
        .is_some_and(|publisher| publisher.eq_ignore_ascii_case(ANTHROPIC));
    let claude_on_shared_host = CLAUDE_HOSTS.contains(&d.row.provider.as_str())
        && (publisher_is_anthropic || names_claude(&model));
    if claude_on_shared_host {
        ANTHROPIC.to_owned()
    } else {
        d.row.provider.clone()
    }
}

/// Signs a request with AWS SigV4 (Bedrock, SageMaker).
pub trait AwsCredentials: Send + Sync {
    fn sign<'a>(
        &'a self,
        req: &'a mut http::Request<Bytes>,
        service: &'a str,
        region: &'a str,
        at: SystemTime,
    ) -> BoxFuture<'a, Result<(), SigningError>>;
}

/// The signer could not obtain credentials or sign; the message never carries key material.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("aws request signing failed: {0}")]
pub struct SigningError(pub String);

/// Plaintext credentials of one call, decrypted through the credential plaintext cache.
#[derive(Clone)]
pub enum ResolvedCredentials {
    Header {
        name: HeaderName,
        value: SecretValue,
    },
    Query {
        name: String,
        value: SecretValue,
    },
    AwsSigV4(Arc<dyn AwsCredentials>),
    GcpToken(SecretValue),
    AzureAd(SecretValue),
    None,
}

impl fmt::Debug for ResolvedCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ResolvedCredentials::Header { name, .. } => f
                .debug_struct("Header")
                .field("name", name)
                .finish_non_exhaustive(),
            ResolvedCredentials::Query { name, .. } => f
                .debug_struct("Query")
                .field("name", name)
                .finish_non_exhaustive(),
            ResolvedCredentials::AwsSigV4(_) => f.write_str("AwsSigV4(..)"),
            ResolvedCredentials::GcpToken(_) => f.write_str("GcpToken(..)"),
            ResolvedCredentials::AzureAd(_) => f.write_str("AzureAd(..)"),
            ResolvedCredentials::None => f.write_str("None"),
        }
    }
}

/// The upstream request body after freezing: the `litellm` object is removed and the tightened
/// output cap is written. Large fields stay raw JSON (§5.3), so no `serde_json::Value` tree.
#[derive(Clone)]
pub enum FrozenBody {
    Chat(chat::Request),
    Messages(messages::Request),
    Completions(completions::Request),
    Embeddings(embeddings::Request),
    Responses(responses::Request),
}

impl FrozenBody {
    pub fn protocol(&self) -> Protocol {
        match self {
            FrozenBody::Chat(_) => Protocol::Chat,
            FrozenBody::Messages(_) => Protocol::Messages,
            FrozenBody::Completions(_) => Protocol::TextCompletion,
            FrozenBody::Embeddings(_) => Protocol::Embeddings,
            FrozenBody::Responses(_) => Protocol::Responses,
        }
    }
}

// Manual: the body may carry request-level credentials and prompt content.
impl fmt::Debug for FrozenBody {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FrozenBody::{:?}(..)", self.protocol())
    }
}

/// The only input of `CostBoundProvider::bound`; rebuilt after a bridge or a fallback.
#[derive(Clone)]
pub struct FrozenRequest {
    pub body: FrozenBody,
    /// The client's request bytes, reused by retries and recording comparison.
    pub raw: Bytes,
    /// From count_tokens or the tokenizer.
    pub input_tokens: Option<u64>,
    pub n: u32,
    pub has_images: bool,
    pub image_count: u32,
    pub tool_schema_bytes: u64,
    pub streaming: bool,
}

impl FrozenRequest {
    pub fn protocol(&self) -> Protocol {
        self.body.protocol()
    }
}

// Manual: the client's bytes and the body may carry request-level credentials.
impl fmt::Debug for FrozenRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FrozenRequest")
            .field("protocol", &self.protocol())
            .field("raw_len", &self.raw.len())
            .field("input_tokens", &self.input_tokens)
            .field("n", &self.n)
            .field("has_images", &self.has_images)
            .field("image_count", &self.image_count)
            .field("tool_schema_bytes", &self.tool_schema_bytes)
            .field("streaming", &self.streaming)
            .finish_non_exhaustive()
    }
}

/// One model an upstream lists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListedModel {
    pub id: String,
    pub created: Option<i64>,
    pub owned_by: Option<String>,
}

/// A request parameter the deployment does not support, under `reject` (or `n`, always).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("parameter `{name}` is not supported by this deployment")]
pub struct UnsupportedParam {
    pub name: String,
}

/// The request parameters a deployment accepts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParamMatrix {
    pub supported: BTreeSet<String>,
}

impl ParamMatrix {
    /// The unsupported names in `params` to drop, in order. `reject` refuses the first one; `n`
    /// is refused under every policy, since dropping it would silently return one choice (§7.2).
    pub fn check(
        &self,
        params: &[&str],
        policy: UnsupportedPolicy,
    ) -> Result<Vec<String>, UnsupportedParam> {
        params
            .iter()
            .filter(|name| !self.supported.contains(**name))
            .map(|name| match policy {
                UnsupportedPolicy::Drop if *name != "n" => Ok((*name).to_owned()),
                _ => Err(UnsupportedParam {
                    name: (*name).to_owned(),
                }),
            })
            .collect()
    }
}

/// What an adapter offers for one deployment; values come from the §7.3.8 capability matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capabilities {
    pub native: ProtocolSet,
    pub params: ParamMatrix,
    pub usage_source: BTreeMap<Protocol, UsageSource>,
    /// Most inputs one embeddings call may carry.
    pub max_batch: Option<u32>,
    /// Name of the public tokenizer that counts this model's input (D33).
    pub tokenizer: Option<&'static str>,
    /// The adapter implements `CountTokensProvider` for this deployment.
    pub count_tokens_native: bool,
    /// The adapter encodes an assistant prefill for the protocols it serves, so that a stream cut
    /// after some text can be continued on this deployment (D46); whether the model accepts one is
    /// the catalog's `supports_assistant_prefill`.
    pub assistant_prefill: bool,
}

/// A failed upstream attempt. `status` is kept beside `class` for the cooldown rules (§8.3).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("upstream {} error (status {status:?}, sent {sent})", class.name())]
pub struct UpstreamError {
    pub class: UpstreamErrorClass,
    pub status: Option<u16>,
    pub provider_code: Option<String>,
    pub retry_after: Option<Duration>,
    /// Whether any request byte may have reached the upstream; `false` settles as not invoked.
    pub sent: bool,
}

/// One item of a streamed response; the stream ends with its `Usage`.
#[derive(Debug, Clone)]
pub enum StreamItem<C> {
    Event(C),
    Usage(Usage),
}

pub enum Outcome<R, C> {
    Complete(R, Usage),
    Stream(BoxStream<'static, Result<StreamItem<C>, UpstreamError>>),
}

/// One attempt against one deployment.
pub struct Call<'a, Req> {
    pub request: Req,
    pub deployment: &'a DeploymentView<'a>,
    pub credentials: &'a ResolvedCredentials,
    pub timeouts: Timeouts,
    /// End of the request-wide budget shared by retries and fallbacks.
    pub request_budget: Instant,
    pub cancel: CancellationToken,
    pub span: &'a tracing::Span,
    pub attempt_index: u16,
    /// The caller's session id (never a generated one): it picks the pod of a K8s Service endpoint.
    pub session_id: Option<&'a str>,
}

pub type CallResult<'a, R, C> = BoxFuture<'a, Result<Outcome<R, C>, UpstreamError>>;

pub trait Provider: Send + Sync {
    fn id(&self) -> ProviderId;
    fn capabilities(&self, d: &DeploymentView<'_>) -> Capabilities;

    /// The HTTP statuses this adapter's contract declares as not billed when received before the
    /// commit point (design §8.7.1 `ProvenZero`). A status outside the set cannot prove zero.
    fn proven_zero_statuses(&self, _d: &DeploymentView<'_>) -> BTreeSet<u16> {
        BTreeSet::new()
    }
}

pub trait ChatProvider: Provider {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk>;
}

pub trait MessagesProvider: Provider {
    fn messages<'a>(
        &'a self,
        call: Call<'a, messages::Request>,
    ) -> CallResult<'a, messages::Response, messages::StreamEvent>;
}

pub trait ResponsesProvider: Provider {
    fn responses<'a>(
        &'a self,
        call: Call<'a, responses::Request>,
    ) -> CallResult<'a, responses::Response, responses::StreamEvent>;
}

pub trait CompletionProvider: Provider {
    fn complete<'a>(
        &'a self,
        call: Call<'a, completions::Request>,
    ) -> CallResult<'a, completions::Response, completions::Chunk>;
}

pub trait EmbeddingsProvider: Provider {
    fn embed<'a>(
        &'a self,
        call: Call<'a, embeddings::Request>,
    ) -> BoxFuture<'a, Result<(embeddings::Response, Usage), UpstreamError>>;
}

pub trait CountTokensProvider: Provider {
    fn count_tokens<'a>(
        &'a self,
        call: Call<'a, messages::CountTokensRequest>,
    ) -> BoxFuture<'a, Result<messages::CountTokensResponse, UpstreamError>>;
}

pub trait ModelListingProvider: Provider {
    fn list_models<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
    ) -> BoxFuture<'a, Result<Vec<ListedModel>, UpstreamError>>;
}

pub trait CostBoundProvider: Provider {
    /// The hard-budget cost upper bound of `req` (§8.2), under the rules of `price`.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable>;
}

/// The catalog entry a cost bound prices a model with: the version's catalog row with that
/// version's price overrides applied (§8.8). `None` when the version does not price the model.
pub trait PriceLookup: Send + Sync {
    fn model(
        &self,
        version: &PriceVersion,
        provider: &ProviderId,
        model: &str,
    ) -> Option<Arc<CatalogEntry>>;
}

/// Every port one adapter implements; `bound` is mandatory.
#[derive(Clone)]
pub struct ProviderPorts {
    pub chat: Option<Arc<dyn ChatProvider>>,
    pub messages: Option<Arc<dyn MessagesProvider>>,
    pub responses: Option<Arc<dyn ResponsesProvider>>,
    pub completions: Option<Arc<dyn CompletionProvider>>,
    pub embeddings: Option<Arc<dyn EmbeddingsProvider>>,
    pub count_tokens: Option<Arc<dyn CountTokensProvider>>,
    pub models: Option<Arc<dyn ModelListingProvider>>,
    pub bound: Arc<dyn CostBoundProvider>,
}

impl ProviderPorts {
    /// The adapter's identity and capabilities.
    pub fn provider(&self) -> &dyn Provider {
        &*self.bound
    }

    /// The id of every present port; one adapter reports one id.
    fn port_ids(&self) -> impl Iterator<Item = ProviderId> {
        [
            self.chat.as_ref().map(|p| p.id()),
            self.messages.as_ref().map(|p| p.id()),
            self.responses.as_ref().map(|p| p.id()),
            self.completions.as_ref().map(|p| p.id()),
            self.embeddings.as_ref().map(|p| p.id()),
            self.count_tokens.as_ref().map(|p| p.id()),
            self.models.as_ref().map(|p| p.id()),
        ]
        .into_iter()
        .flatten()
    }
}

/// Why a set of adapters cannot form a registry.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RegistryError {
    #[error("provider `{0}` is registered twice")]
    Duplicate(ProviderId),
    /// One entry mixes ports of different adapters.
    #[error("provider `{expected}` has a port reporting `{found}`")]
    MixedPorts {
        expected: ProviderId,
        found: ProviderId,
    },
}

/// Adapters by `ProviderId`.
#[derive(Clone, Default)]
pub struct ProviderRegistry {
    ports: BTreeMap<ProviderId, ProviderPorts>,
}

impl ProviderRegistry {
    /// Keys each entry by its own `Provider::id`, which every port of the entry must report.
    pub fn new(
        entries: impl IntoIterator<Item = ProviderPorts>,
    ) -> Result<ProviderRegistry, RegistryError> {
        entries
            .into_iter()
            .try_fold(BTreeMap::new(), |mut ports, entry| {
                let id = entry.provider().id();
                if let Some(found) = entry.port_ids().find(|other| *other != id) {
                    return Err(RegistryError::MixedPorts {
                        expected: id,
                        found,
                    });
                }
                match ports.insert(id.clone(), entry) {
                    None => Ok(ports),
                    Some(_) => Err(RegistryError::Duplicate(id)),
                }
            })
            .map(|ports| ProviderRegistry { ports })
    }

    pub fn get(&self, id: &ProviderId) -> Option<&ProviderPorts> {
        self.ports.get(id)
    }
}
