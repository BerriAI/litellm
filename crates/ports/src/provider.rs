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
use litellm_domain::catalog::beta_headers::{Placed, Placement};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::catalog::CatalogEntry;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::RequestId;
pub use litellm_domain::jobs::JobTerminal;
use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_protocol::{
    assistants, audio, batches, chat, completions, containers, embeddings, evals, files,
    fine_tuning, gemini_agents, generate_content, images, interactions, messages, moderations, ocr,
    rerank, responses, skills, vector_stores, video,
};
use litellm_util::secret::SecretValue;
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::config::{CredentialRow, DeploymentRow};
use crate::decisions::{DecisionsProvider, ExtractionProvider};
use crate::media::{MediaBody, StagedFile};
use crate::search::SearchProvider;
use crate::session::RealtimeProvider;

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
    ImageGeneration,
    ImageEdit,
    ImageVariation,
    Transcription,
    Translation,
    Speech,
    Moderations,
    Rerank,
    Ocr,
    Decisions,
    Extraction,
    AssistantsRuns,
}

impl Protocol {
    pub const ALL: [Protocol; 20] = [
        Protocol::Chat,
        Protocol::Messages,
        Protocol::Responses,
        Protocol::TextCompletion,
        Protocol::GenerateContent,
        Protocol::Interactions,
        Protocol::A2a,
        Protocol::Embeddings,
        Protocol::ImageGeneration,
        Protocol::ImageEdit,
        Protocol::ImageVariation,
        Protocol::Transcription,
        Protocol::Translation,
        Protocol::Speech,
        Protocol::Moderations,
        Protocol::Rerank,
        Protocol::Ocr,
        Protocol::Decisions,
        Protocol::Extraction,
        Protocol::AssistantsRuns,
    ];

    fn bit(self) -> u32 {
        1 << (self as u32)
    }
}

const _: () = assert!(
    Protocol::ALL.len() <= u32::BITS as usize,
    "ProtocolSet is one bit per protocol"
);

/// A set of protocols.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ProtocolSet(u32);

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
    /// The catalog's flags of the model; `None` when the catalog has no entry for it (the spec's
    /// own unknown-model profile then applies).
    pub flags: Option<ModelFlags>,
}

/// What the price catalog says a model can do, read-only for adapters and hooks. A flag the
/// catalog entry does not carry is `false`; `unsupported` tells a flag the entry states false
/// apart from one it leaves out.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelFlags {
    pub reasoning: bool,
    pub thinking_always_on: bool,
    pub adaptive_thinking: bool,
    pub function_calling: bool,
    pub response_schema: bool,
    pub unsupported: UnsupportedFlags,
}

/// The flags a catalog entry states false (`supports_function_calling: false`). A flag neither
/// set in [`ModelFlags`] nor here is unknown: the entry does not say, or the catalog does not list
/// the model (§8.8 tri-state).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnsupportedFlags {
    pub reasoning: bool,
    pub thinking_always_on: bool,
    pub adaptive_thinking: bool,
    pub function_calling: bool,
    pub response_schema: bool,
}

impl ModelFlags {
    /// The flags of a catalog entry: those it sets true, and those it states false.
    pub fn of_catalog(capabilities: &litellm_domain::cost::catalog::Capabilities) -> ModelFlags {
        use litellm_domain::cost::catalog::Support;
        let is = |name: &str, wanted: Support| capabilities.support(name) == wanted;
        let has = |name: &str| is(name, Support::Supported);
        let lacks = |name: &str| is(name, Support::Unsupported);
        ModelFlags {
            reasoning: has("reasoning"),
            thinking_always_on: has("thinking_always_on"),
            adaptive_thinking: has("adaptive_thinking"),
            function_calling: has("function_calling"),
            response_schema: has("response_schema"),
            unsupported: UnsupportedFlags {
                reasoning: lacks("reasoning"),
                thinking_always_on: lacks("thinking_always_on"),
                adaptive_thinking: lacks("adaptive_thinking"),
                function_calling: lacks("function_calling"),
                response_schema: lacks("response_schema"),
            },
        }
    }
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

    /// The key material of the same identity, for a transport that signs every message of an
    /// event stream itself (Bedrock's bidirectional stream). It is the identity `sign` uses:
    /// static keys or the role assumed on top of them, never a fallback to another identity.
    fn session_keys(&self) -> BoxFuture<'_, Result<AwsSessionKeys, SigningError>>;
}

/// The keys of an AWS identity at one moment, with the instant a temporary key expires.
pub struct AwsSessionKeys {
    pub access_key_id: String,
    pub secret_access_key: SecretValue,
    pub session_token: Option<SecretValue>,
    pub expires_at: Option<SystemTime>,
}

// Manual: the keys must not reach a log.
impl fmt::Debug for AwsSessionKeys {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AwsSessionKeys")
            .field("expires_at", &self.expires_at)
            .finish_non_exhaustive()
    }
}

/// Signs a request with an OCI API key (HTTP Signature, `rsa-sha256`).
pub trait OciSigner: Send + Sync {
    fn sign(&self, request: &mut http::Request<Bytes>) -> Result<(), SigningError>;
}

/// The signer could not obtain credentials or sign; the message never carries key material.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("aws request signing failed: {0}")]
pub struct SigningError(pub String);

/// Why a credential could not be turned into request credentials. The text is fixed and carries
/// no secret.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct TokenSourceError(pub &'static str);

/// Turns a stored credential of one kind into the credentials a call sends (a signing identity or
/// an access token). One source serves one `CredentialKind`.
pub trait TokenSource: Send + Sync {
    fn resolve<'a>(
        &'a self,
        row: &'a CredentialRow,
        d: &'a DeploymentRow,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>>;
}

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
    OciSignature(Arc<dyn OciSigner>),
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
            ResolvedCredentials::OciSignature(_) => f.write_str("OciSignature(..)"),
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
    GenerateContent(generate_content::Invocation),
    Interactions(interactions::CreateRequest),
    /// A streamed assistants run; the pipeline bounds it itself from the assistant's context
    /// capacity and the run's output cap, so no adapter prices it.
    AssistantsRun(assistants::CreateRunRequest),
    Media(MediaBody),
}

impl FrozenBody {
    pub fn protocol(&self) -> Protocol {
        match self {
            FrozenBody::Chat(_) => Protocol::Chat,
            FrozenBody::Messages(_) => Protocol::Messages,
            FrozenBody::Completions(_) => Protocol::TextCompletion,
            FrozenBody::Embeddings(_) => Protocol::Embeddings,
            FrozenBody::Responses(_) => Protocol::Responses,
            FrozenBody::GenerateContent(_) => Protocol::GenerateContent,
            FrozenBody::Interactions(_) => Protocol::Interactions,
            FrozenBody::AssistantsRun(_) => Protocol::AssistantsRuns,
            FrozenBody::Media(body) => body.protocol(),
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
    /// The instant the call is priced at: its cost adjustment is resolved there for the bound and
    /// for the settlement alike (persisted on the operation at admission, §8.8).
    pub priced_at: jiff::Timestamp,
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
            .field("priced_at", &self.priced_at)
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

/// A stream is shown as `Stream(..)`: its items are not read to print it.
impl<R: fmt::Debug, C> fmt::Debug for Outcome<R, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Outcome::Complete(response, usage) => f
                .debug_tuple("Complete")
                .field(response)
                .field(usage)
                .finish(),
            Outcome::Stream(_) => f.write_str("Stream(..)"),
        }
    }
}

/// The few values a client chooses that a deployment may let through to its upstream: the Azure
/// `api-version` and the `anthropic-beta` header, and nothing else. Empty by default, and an
/// adapter still checks each value against the deployment's own allowlist.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClientHeaders {
    pub api_version: Option<String>,
    pub anthropic_beta: Option<String>,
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
    pub client_headers: ClientHeaders,
}

tokio::task_local! {
    static CALL_REQUEST: RequestId;
}

/// Runs the provider call `work` as part of the gateway request `request_id`, so an exchange
/// recorder inside the outbound path can tag what it writes. A call outside this scope is
/// recorded under a fresh id ([`recording_request`]).
pub async fn within_request<F: std::future::Future>(request_id: RequestId, work: F) -> F::Output {
    CALL_REQUEST.scope(request_id, work).await
}

/// The gateway request the running provider call belongs to; `None` outside [`within_request`].
pub fn request_in_scope() -> Option<RequestId> {
    CALL_REQUEST.try_with(|request_id| *request_id).ok()
}

/// The id an exchange is recorded under: the request of [`within_request`], or a fresh id for a
/// call that belongs to no gateway request (a background poll, a probe), so its exchange still
/// gets a name of its own.
pub fn recording_request() -> RequestId {
    request_in_scope().unwrap_or_else(|| RequestId::from_ulid(ulid::Ulid::new()))
}

pub type CallResult<'a, R, C> = BoxFuture<'a, Result<Outcome<R, C>, UpstreamError>>;

/// Whose credential a call to an adapter is made with (design §7.3.5, user ruling 28 of
/// 2026-12-04).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CallerCredential {
    /// The deployment's own credential, a client key or the host identity.
    #[default]
    Deployment,
    /// The calling user's own personal connection (`user_provider_connections`) to the
    /// deployment's `per_user_oauth` credential.
    PersonalConnection,
    /// The calling user's own delegated OAuth token, kept by the MCP per-user credential store
    /// for the MCP server the deployment names.
    DelegatedOauth,
}

pub trait Provider: Send + Sync {
    fn id(&self) -> ProviderId;
    fn capabilities(&self, d: &DeploymentView<'_>) -> Capabilities;

    /// The client keys outside a protocol type's own fields that this adapter takes in a
    /// `protocol` request on `d` (user ruling 122): top-level names, and nested ones as dotted
    /// paths without indices (`messages.cache_control`, `tools.max_uses`). The gateway refuses
    /// every other such key before dispatch, for a protocol the adapter serves natively. By
    /// default the deployment's parameter matrix lists the top-level names and no nested key is
    /// taken; an adapter whose matrix does not describe every protocol it serves, or that takes
    /// nested keys, lists them itself.
    fn accepted_extra(&self, _protocol: Protocol, d: &DeploymentView<'_>) -> BTreeSet<String> {
        self.capabilities(d).params.supported
    }

    /// `key` as this adapter sends a plain API key; `None` when the adapter takes no such key or
    /// the key is malformed.
    fn credentials_for(&self, _key: &SecretValue) -> Option<ResolvedCredentials> {
        None
    }

    /// Whether a stored api key credential is a credential of this adapter. `false` for an
    /// adapter whose stored credentials are cloud identities only (Vertex AI, design §8.13): a
    /// stored api key is then refused as a configuration error before it is opened, while a
    /// client key still goes through [`Provider::credentials_for`].
    fn takes_stored_api_key(&self) -> bool {
        true
    }

    /// Whose credential a call is made with. Anything but `Deployment` is served only for a call
    /// whose principal is a user, with that user's own token; it never falls back to a client
    /// key, the deployment's credential, another user's token or the host identity.
    fn caller_credential(&self) -> CallerCredential {
        CallerCredential::Deployment
    }

    /// The host's own cloud identity for a deployment that carries no credential. `None` when the
    /// adapter has no host identity. A caller consults it only for a gateway-wide deployment
    /// without a credential row and without a client key.
    fn host_credentials<'a>(
        &'a self,
        _d: &'a DeploymentRow,
    ) -> Option<BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>>> {
        None
    }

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
    /// Whether the models this adapter lists are refreshed in the background (`remote_model_info`).
    fn refreshes_model_info(&self) -> bool {
        false
    }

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

/// How the active Anthropic beta header catalog places a beta for a provider (design §8.23.19).
/// A gateway without a catalog loaded answers [`Placement::Strip`] for everything.
pub trait BetaPlacements: Send + Sync + fmt::Debug {
    fn placement(&self, provider: &str, beta: &str) -> Placement;

    /// Where `beta` may travel for `provider` and under which name: the `anthropic-beta` header
    /// and the `anthropic_beta` body field of a hosted Claude, which differ for a header-only beta.
    /// A beta the catalog does not name for the provider travels nowhere.
    fn placed(&self, provider: &str, beta: &str) -> Placed;
}

/// The placements of a gateway whose adapter has no catalog attached: nothing travels.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoBetaPlacements;

impl BetaPlacements for NoBetaPlacements {
    fn placement(&self, _provider: &str, _beta: &str) -> Placement {
        Placement::Strip
    }

    fn placed(&self, _provider: &str, _beta: &str) -> Placed {
        Placed::default()
    }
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

    /// [`model`](PriceLookup::model) with the cost adjustment that applies at the provider's level
    /// at `at` laid over its rates (§8.8). `at` is the instant the call is priced at, persisted on
    /// its operation, so the bound and the settlement carry one adjustment. The default knows no
    /// adjustment, which only a lookup without adjustment data may keep.
    fn model_at(
        &self,
        version: &PriceVersion,
        provider: &ProviderId,
        model: &str,
        _at: jiff::Timestamp,
    ) -> Option<Arc<CatalogEntry>> {
        self.model(version, provider, model)
    }

    /// [`model_at`](PriceLookup::model_at) for a call of the deployment `row`: an organization's
    /// private deployment is priced under that organization's own price overrides and every
    /// deployment under the cost adjustment that applies to it (§8.8). The default knows neither,
    /// which only a lookup without organization or adjustment data may keep.
    fn model_for(
        &self,
        version: &PriceVersion,
        _row: &DeploymentRow,
        provider: &ProviderId,
        model: &str,
        at: jiff::Timestamp,
    ) -> Option<Arc<CatalogEntry>> {
        self.model_at(version, provider, model, at)
    }
}

pub type ProviderFuture<'a, T> = BoxFuture<'a, Result<T, UpstreamError>>;

/// A non-streaming call: the response with the usage the provider reported for it.
pub type UnaryResult<'a, R> = ProviderFuture<'a, (R, Usage)>;

/// The upstream id of a managed resource. It never reaches a log, a span, an error or `Debug`
/// (the gateway hands clients its own id, §8.18.7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderResourceRef(SecretValue);

impl ProviderResourceRef {
    pub fn new(id: impl Into<String>) -> ProviderResourceRef {
        ProviderResourceRef(SecretValue::new(id))
    }

    pub fn expose(&self) -> &str {
        self.0.expose()
    }
}

/// Separates the parent from the child in a nested job reference.
pub const NESTED_SEPARATOR: char = ':';

/// The upstream reference of an asynchronous job, held under the same rules as
/// [`ProviderResourceRef`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderJobRef(SecretValue);

impl ProviderJobRef {
    pub fn new(reference: impl Into<String>) -> ProviderJobRef {
        ProviderJobRef(SecretValue::new(reference))
    }

    /// The reference of a job that lives under a parent (a run under its thread): `{parent}:{child}`.
    /// The upstream ids never contain `:`.
    pub fn nested(parent: &str, child: &str) -> ProviderJobRef {
        ProviderJobRef::new(format!("{parent}{NESTED_SEPARATOR}{child}"))
    }

    pub fn expose(&self) -> &str {
        self.0.expose()
    }
}

/// A resource the upstream created, with its upstream reference and the view it answered with.
#[derive(Debug, Clone)]
pub struct Created<V> {
    pub reference: ProviderResourceRef,
    pub view: V,
}

/// What a delete on one binding did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeleteOutcome {
    Deleted,
    /// The upstream no longer has the resource; the binding can be dropped all the same.
    AlreadyGone,
}

/// One poll of an upstream job.
#[derive(Debug, Clone)]
pub enum JobPoll<S> {
    Running(S),
    Terminal(S, JobTerminal),
    NotFound,
}

/// The upstream's answer to a cancel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelAck {
    Accepted,
    AlreadyTerminal,
}

/// One file part of a multipart request; the body streams and is never buffered whole.
pub struct UploadPart {
    pub field: String,
    pub filename: Option<String>,
    pub content_type: Option<String>,
    pub body: BoxStream<'static, Result<Bytes, std::io::Error>>,
}

impl fmt::Debug for UploadPart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UploadPart")
            .field("field", &self.field)
            .field("filename", &self.filename)
            .field("content_type", &self.content_type)
            .finish_non_exhaustive()
    }
}

/// A multipart request: the text fields as the protocol type, then the file parts.
#[derive(Debug)]
pub struct Upload<T> {
    pub fields: T,
    pub files: Vec<UploadPart>,
}

/// A content event of an image stream.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(untagged)]
pub enum ImageStreamEvent {
    Partial(images::PartialImageEvent),
    Completed(images::CompletedEvent),
}

/// The request that creates a video job: a new clip, a remix, an edit or an extension of an
/// existing one, or a character made from a clip. `source` is the upstream's own id of that
/// video, never one the client wrote.
#[derive(Debug, Clone)]
pub enum VideoRequest {
    Create(video::CreateRequest),
    /// A new clip that starts from an uploaded image or clip (`input_reference`).
    CreateFromReference {
        request: video::CreateRequest,
        reference: StagedFile,
    },
    /// A character made from an uploaded clip.
    Character {
        name: String,
        clip: StagedFile,
    },
    Remix {
        source: ProviderResourceRef,
        request: video::RemixRequest,
    },
    Edit {
        source: ProviderResourceRef,
        request: video::EditRequest,
    },
    Extend {
        source: ProviderResourceRef,
        request: video::ExtensionRequest,
    },
}

/// What a fine-tuning job's provider can prove of the training it did. The gateway settles a
/// job that was cut short only on one of the first three, and keeps one that is `Unreported`
/// unsettled rather than bill it at a guess.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainingReport {
    /// The tokens the provider reports it trained.
    Tokens(u64),
    /// No training took place.
    NotStarted,
    /// Whole epochs were trained but no token count is reported.
    Epochs {
        completed: u64,
    },
    Unreported,
}

pub trait ImagesProvider: Provider {
    fn generate<'a>(
        &'a self,
        call: Call<'a, images::GenerateRequest>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent>;

    fn edit<'a>(
        &'a self,
        call: Call<'a, Upload<images::EditRequest>>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent>;

    fn variation<'a>(
        &'a self,
        call: Call<'a, Upload<images::VariationRequest>>,
    ) -> UnaryResult<'a, images::Response>;
}

pub trait AudioProvider: Provider {
    fn transcribe<'a>(
        &'a self,
        call: Call<'a, Upload<audio::TranscriptionRequest>>,
    ) -> CallResult<'a, audio::TranscriptionResponse, audio::TranscriptEvent>;

    fn translate<'a>(
        &'a self,
        call: Call<'a, Upload<audio::TranslationRequest>>,
    ) -> UnaryResult<'a, audio::TranscriptionResponse>;

    /// The audio bytes: whole when the upstream answers with one body, chunks when it streams.
    fn speech<'a>(&'a self, call: Call<'a, audio::SpeechRequest>) -> CallResult<'a, Bytes, Bytes>;
}

pub trait ModerationsProvider: Provider {
    fn moderate<'a>(
        &'a self,
        call: Call<'a, moderations::Request>,
    ) -> UnaryResult<'a, moderations::Response>;
}

pub trait RerankProvider: Provider {
    fn rerank<'a>(&'a self, call: Call<'a, rerank::Request>) -> UnaryResult<'a, rerank::Response>;
}

pub trait OcrProvider: Provider {
    fn ocr<'a>(&'a self, call: Call<'a, ocr::Request>) -> UnaryResult<'a, ocr::Response>;
}

pub trait GeminiGenerateProvider: Provider {
    fn generate<'a>(
        &'a self,
        call: Call<'a, generate_content::Invocation>,
    ) -> CallResult<'a, generate_content::Response, generate_content::Chunk>;
}

/// `POST /v1/responses/compact`, a per-deployment capability (§8.18.4.4).
pub trait CompactProvider: Provider {
    fn compact<'a>(
        &'a self,
        call: Call<'a, responses::CompactRequest>,
    ) -> UnaryResult<'a, responses::CompactResponse>;
}

pub trait InteractionsProvider: Provider {
    fn create<'a>(
        &'a self,
        call: Call<'a, interactions::CreateRequest>,
    ) -> CallResult<'a, interactions::Interaction, interactions::StreamEvent>;

    /// `background=true`: the upstream accepts the work and the gateway polls it.
    fn submit<'a>(
        &'a self,
        call: Call<'a, interactions::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef>;

    fn poll<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<interactions::Interaction>>;

    fn cancel<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck>;

    /// The authoritative usage of a job that reached a terminal state.
    fn finalize<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
        status: &'a interactions::Interaction,
    ) -> ProviderFuture<'a, Usage>;

    fn delete<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, DeleteOutcome>;
}

pub trait FilesProvider: Provider {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, Upload<files::CreateRequest>>,
    ) -> ProviderFuture<'a, Created<files::File>>;

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, files::File>;

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome>;

    fn content_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, BoxStream<'static, Result<Bytes, UpstreamError>>>;
}

pub trait BatchesProvider: Provider {
    fn submit<'a>(
        &'a self,
        call: Call<'a, batches::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef>;

    /// Whether the upstream takes the requests of a batch inline. The gateway then keeps the lines
    /// of the input file it validated at upload and creation calls `submit_stored` with them
    /// instead of `submit`.
    fn takes_stored_lines(&self) -> bool {
        false
    }

    /// `submit` for an upstream that takes the requests inline: `lines` are the validated JSONL
    /// lines of the input file, `call.request.input_file_id` is the binding's own marker.
    fn submit_stored<'a>(
        &'a self,
        _call: Call<'a, batches::CreateRequest>,
        _lines: &'a [u8],
    ) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(std::future::ready(Err(UpstreamError {
            class: UpstreamErrorClass::BadRequest,
            status: None,
            provider_code: None,
            retry_after: None,
            sent: false,
        })))
    }

    fn poll<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<batches::Batch>>;

    fn cancel<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck>;

    /// Reads the output and error files and sums the rows' usage. A total whose `usage_source` is
    /// `Estimated` says the usage of at least one answered row could not be read: the job then
    /// settles at the bound it was admitted with, never at the partial sum.
    fn finalize<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
        status: &'a batches::Batch,
    ) -> ProviderFuture<'a, Usage>;
}

pub trait FineTuningProvider: Provider {
    fn submit<'a>(
        &'a self,
        call: Call<'a, fine_tuning::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef>;

    fn poll<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<fine_tuning::FineTuningJob>>;

    fn cancel<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck>;

    fn finalize<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
        status: &'a fine_tuning::FineTuningJob,
    ) -> ProviderFuture<'a, TrainingReport>;
}

pub trait VideoProvider: Provider {
    fn submit<'a>(&'a self, call: Call<'a, VideoRequest>) -> ProviderFuture<'a, ProviderJobRef>;

    fn poll<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<video::Video>>;

    fn cancel<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck>;

    fn finalize<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
        status: &'a video::Video,
    ) -> ProviderFuture<'a, Usage>;

    fn content_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, BoxStream<'static, Result<Bytes, UpstreamError>>>;

    /// A character the upstream made from an uploaded clip. An adapter whose upstream has no
    /// characters keeps this refusal, so a character request never reaches it as another call.
    fn character_on<'a>(
        &'a self,
        _d: &'a DeploymentView<'a>,
        _c: &'a ResolvedCredentials,
        _character: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, video::Character> {
        Box::pin(std::future::ready(Err(UpstreamError {
            class: UpstreamErrorClass::BadRequest,
            status: Some(501),
            provider_code: None,
            retry_after: None,
            sent: false,
        })))
    }
}

pub trait AssistantsProvider: Provider {
    fn create_assistant_on<'a>(
        &'a self,
        call: Call<'a, assistants::CreateAssistantRequest>,
    ) -> ProviderFuture<'a, Created<assistants::Assistant>>;

    fn get_assistant_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        assistant: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, assistants::Assistant>;

    fn update_assistant_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        assistant: &'a ProviderResourceRef,
        request: &'a assistants::UpdateAssistantRequest,
    ) -> ProviderFuture<'a, assistants::Assistant>;

    fn delete_assistant_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        assistant: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome>;

    fn create_thread_on<'a>(
        &'a self,
        call: Call<'a, assistants::CreateThreadRequest>,
    ) -> ProviderFuture<'a, Created<assistants::Thread>>;

    fn get_thread_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, assistants::Thread>;

    fn update_thread_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
        request: &'a assistants::UpdateThreadRequest,
    ) -> ProviderFuture<'a, assistants::Thread>;

    fn delete_thread_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome>;

    fn create_message_on<'a>(
        &'a self,
        thread: &'a ProviderResourceRef,
        call: Call<'a, assistants::CreateMessageRequest>,
    ) -> ProviderFuture<'a, Created<assistants::Message>>;

    fn get_message_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
        message: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, assistants::Message>;

    fn update_message_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
        message: &'a ProviderResourceRef,
        request: &'a assistants::UpdateMessageRequest,
    ) -> ProviderFuture<'a, assistants::Message>;

    fn delete_message_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
        message: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome>;

    /// Starts a non-streaming run on `thread` (§8.18.3 D); a streamed run is a Call.
    fn submit_run<'a>(
        &'a self,
        thread: &'a ProviderResourceRef,
        call: Call<'a, assistants::CreateRunRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef>;

    /// Starts a streamed run on `thread`: a Call whose events are the upstream's, named as it
    /// names them, and which ends with the usage of its terminal run event.
    fn stream_run<'a>(
        &'a self,
        thread: &'a ProviderResourceRef,
        call: Call<'a, assistants::CreateRunRequest>,
    ) -> CallResult<'a, assistants::Run, assistants::RunEvent>;

    /// Answers the tool calls of a run that stopped and streams its continuation.
    fn stream_tool_outputs<'a>(
        &'a self,
        thread: &'a ProviderResourceRef,
        run: &'a ProviderJobRef,
        call: Call<'a, assistants::SubmitToolOutputsRequest>,
    ) -> CallResult<'a, assistants::Run, assistants::RunEvent>;

    /// Answers the tool calls a run stopped for (`requires_action`) and lets it continue; the
    /// reference returned polls the continued run.
    fn submit_tool_outputs<'a>(
        &'a self,
        thread: &'a ProviderResourceRef,
        run: &'a ProviderJobRef,
        call: Call<'a, assistants::SubmitToolOutputsRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef>;

    fn poll_run<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<assistants::Run>>;

    fn cancel_run<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck>;

    fn finalize_run<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
        status: &'a assistants::Run,
    ) -> ProviderFuture<'a, Usage>;
}

pub trait ContainersProvider: Provider {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, containers::CreateRequest>,
    ) -> ProviderFuture<'a, Created<containers::Container>>;

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        container: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, containers::Container>;

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        container: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome>;

    fn create_file_on<'a>(
        &'a self,
        container: &'a ProviderResourceRef,
        call: Call<'a, Upload<containers::CreateFileRequest>>,
    ) -> ProviderFuture<'a, Created<containers::ContainerFile>>;

    fn get_file_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        container: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, containers::ContainerFile>;

    fn delete_file_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        container: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome>;
}

pub trait EvalsProvider: Provider {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, evals::CreateRequest>,
    ) -> ProviderFuture<'a, Created<evals::Eval>>;

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, evals::Eval>;

    fn update_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
        request: &'a evals::UpdateRequest,
    ) -> ProviderFuture<'a, evals::Eval>;

    /// `POST /v1/evals/{id}/cancel`: stops the eval's running work; the answer is the eval.
    fn cancel_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, evals::Eval>;

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome>;

    fn submit_run<'a>(
        &'a self,
        eval: &'a ProviderResourceRef,
        call: Call<'a, evals::CreateRunRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef>;

    fn poll_run<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<evals::EvalRun>>;

    fn cancel_run<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck>;

    fn finalize_run<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
        status: &'a evals::EvalRun,
    ) -> ProviderFuture<'a, Usage>;

    fn get_run_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
        run: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, evals::EvalRun>;

    fn delete_run_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        eval: &'a ProviderResourceRef,
        run: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome>;
}

pub trait VectorStoresProvider: Provider {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, vector_stores::CreateRequest>,
    ) -> ProviderFuture<'a, Created<vector_stores::VectorStore>>;

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, vector_stores::VectorStore>;

    fn update_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        request: &'a vector_stores::UpdateRequest,
    ) -> ProviderFuture<'a, vector_stores::VectorStore>;

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome>;

    fn create_file_on<'a>(
        &'a self,
        store: &'a ProviderResourceRef,
        call: Call<'a, vector_stores::CreateFileRequest>,
    ) -> ProviderFuture<'a, Created<vector_stores::VectorStoreFile>>;

    fn get_file_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, vector_stores::VectorStoreFile>;

    fn delete_file_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome>;

    /// Replaces the attributes of an attached file. The reference serves it on the OpenAI wire
    /// only; any other provider refuses it before anything is sent.
    fn update_file_on<'a>(
        &'a self,
        _d: &'a DeploymentView<'a>,
        _c: &'a ResolvedCredentials,
        _store: &'a ProviderResourceRef,
        _file: &'a ProviderResourceRef,
        _request: &'a vector_stores::UpdateFileRequest,
    ) -> ProviderFuture<'a, vector_stores::VectorStoreFile> {
        Box::pin(std::future::ready(Err(not_sent_refusal())))
    }

    /// The parsed text of an attached file. The reference serves it on the OpenAI wire only; any
    /// other provider refuses it before anything is sent.
    fn file_content_on<'a>(
        &'a self,
        _d: &'a DeploymentView<'a>,
        _c: &'a ResolvedCredentials,
        _store: &'a ProviderResourceRef,
        _file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, vector_stores::VectorStoreFileContent> {
        Box::pin(std::future::ready(Err(not_sent_refusal())))
    }

    /// The query travels in the request body; only the store reference is part of the path.
    fn search_on<'a>(
        &'a self,
        store: &'a ProviderResourceRef,
        call: Call<'a, vector_stores::SearchRequest>,
    ) -> UnaryResult<'a, vector_stores::SearchResponse>;

    /// Whether the provider searches by a query vector the gateway computes, with the embedding
    /// model the deployment declares in [`PARAM_EMBEDDING_MODEL`] (user ruling 2026-12-04 #24).
    /// Such a store is searched only through [`VectorStoresProvider::search_vector_on`].
    fn searches_by_vector(&self) -> bool {
        false
    }

    /// The search of a store whose provider does not embed the query. A provider that embeds it
    /// itself refuses it before anything is sent.
    fn search_vector_on<'a>(
        &'a self,
        _store: &'a ProviderResourceRef,
        _call: Call<'a, VectorQuery>,
    ) -> UnaryResult<'a, vector_stores::SearchResponse> {
        Box::pin(std::future::ready(Err(not_sent_refusal())))
    }
}

/// The refusal of a vector store operation the provider does not serve: a bad request that was
/// never sent.
fn not_sent_refusal() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::BadRequest,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

/// Deployment parameter of a store searched by a gateway query vector: the model group the
/// gateway embeds the query with, the one that produced the vectors of the store.
pub const PARAM_EMBEDDING_MODEL: &str = "embedding_model";

/// A search by a query vector: the client's request, the query text the vector was computed from
/// (the strings of `request.query` joined by a space) and the vector. The embedding was admitted
/// and settled as a call of the caller before the provider sees this.
#[derive(Clone, Debug)]
pub struct VectorQuery {
    pub request: vector_stores::SearchRequest,
    pub text: String,
    pub vector: Vec<f32>,
}

impl VectorQuery {
    /// The longest query text a store searched by vector takes, in characters.
    pub const MAX_TEXT_CHARS: usize = 32_000;

    /// The query text of `request`: a string, or the strings of an array joined by a space.
    /// `None` for a query that is not text, is blank or is over [`Self::MAX_TEXT_CHARS`].
    pub fn text_of(request: &vector_stores::SearchRequest) -> Option<String> {
        let text = match &request.query {
            serde_json::Value::String(text) => text.clone(),
            serde_json::Value::Array(items) => items
                .iter()
                .map(serde_json::Value::as_str)
                .collect::<Option<Vec<_>>>()?
                .join(" "),
            _ => return None,
        };
        (!text.trim().is_empty() && text.chars().count() <= Self::MAX_TEXT_CHARS).then_some(text)
    }
}

pub trait SkillsProvider: Provider {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, Upload<skills::CreateRequest>>,
    ) -> ProviderFuture<'a, Created<skills::Skill>>;

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        skill: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, skills::Skill>;

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        skill: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome>;
}

/// Gemini managed agents (`/v1beta/agents`, design §8.18): the adapter names a new agent itself,
/// so an agent id never comes from a client.
pub trait GeminiAgentsProvider: Provider {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, gemini_agents::CreateRequest>,
    ) -> ProviderFuture<'a, Created<gemini_agents::Agent>>;

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        agent: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, gemini_agents::Agent>;

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        agent: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome>;

    fn versions_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        agent: &'a ProviderResourceRef,
        page: &'a gemini_agents::VersionsPage,
    ) -> ProviderFuture<'a, gemini_agents::AgentVersions>;
}

/// The ports of the endpoint families beyond chat, messages, responses, completions and
/// embeddings. A deployment whose adapter holds `None` for a family cannot serve it, and is
/// dropped at candidate filtering (§8.18.2).
#[derive(Clone, Default)]
pub struct FamilyPorts {
    pub images: Option<Arc<dyn ImagesProvider>>,
    pub audio: Option<Arc<dyn AudioProvider>>,
    pub moderations: Option<Arc<dyn ModerationsProvider>>,
    pub rerank: Option<Arc<dyn RerankProvider>>,
    pub ocr: Option<Arc<dyn OcrProvider>>,
    pub decisions: Option<Arc<dyn DecisionsProvider>>,
    pub extraction: Option<Arc<dyn ExtractionProvider>>,
    pub video: Option<Arc<dyn VideoProvider>>,
    pub realtime: Option<Arc<dyn RealtimeProvider>>,
    pub files: Option<Arc<dyn FilesProvider>>,
    pub batches: Option<Arc<dyn BatchesProvider>>,
    pub fine_tuning: Option<Arc<dyn FineTuningProvider>>,
    pub assistants: Option<Arc<dyn AssistantsProvider>>,
    pub containers: Option<Arc<dyn ContainersProvider>>,
    pub evals: Option<Arc<dyn EvalsProvider>>,
    pub vector_stores: Option<Arc<dyn VectorStoresProvider>>,
    pub skills: Option<Arc<dyn SkillsProvider>>,
    pub interactions: Option<Arc<dyn InteractionsProvider>>,
    pub gemini_agents: Option<Arc<dyn GeminiAgentsProvider>>,
    pub gemini_generate: Option<Arc<dyn GeminiGenerateProvider>>,
    pub compact: Option<Arc<dyn CompactProvider>>,
    pub search: Option<Arc<dyn SearchProvider>>,
}

impl FamilyPorts {
    fn port_ids(&self) -> impl Iterator<Item = ProviderId> {
        [
            self.images.as_ref().map(|p| p.id()),
            self.audio.as_ref().map(|p| p.id()),
            self.moderations.as_ref().map(|p| p.id()),
            self.rerank.as_ref().map(|p| p.id()),
            self.ocr.as_ref().map(|p| p.id()),
            self.decisions.as_ref().map(|p| p.id()),
            self.extraction.as_ref().map(|p| p.id()),
            self.video.as_ref().map(|p| p.id()),
            self.realtime.as_ref().map(|p| p.id()),
            self.files.as_ref().map(|p| p.id()),
            self.batches.as_ref().map(|p| p.id()),
            self.fine_tuning.as_ref().map(|p| p.id()),
            self.assistants.as_ref().map(|p| p.id()),
            self.containers.as_ref().map(|p| p.id()),
            self.evals.as_ref().map(|p| p.id()),
            self.vector_stores.as_ref().map(|p| p.id()),
            self.skills.as_ref().map(|p| p.id()),
            self.interactions.as_ref().map(|p| p.id()),
            self.gemini_agents.as_ref().map(|p| p.id()),
            self.gemini_generate.as_ref().map(|p| p.id()),
            self.compact.as_ref().map(|p| p.id()),
            self.search.as_ref().map(|p| p.id()),
        ]
        .into_iter()
        .flatten()
    }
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
    pub families: FamilyPorts,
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
        .chain(self.families.port_ids())
    }
}

/// One provider served by two adapters: the first holds the chat-shaped ports and their cost
/// bound, the second the endpoint families. A protocol is bounded and described by the adapter
/// that serves it.
struct JoinedProvider {
    base: Arc<dyn CostBoundProvider>,
    families: Arc<dyn CostBoundProvider>,
}

impl JoinedProvider {
    fn base_serves(body: &FrozenBody) -> bool {
        matches!(
            body,
            FrozenBody::Chat(_)
                | FrozenBody::Messages(_)
                | FrozenBody::Completions(_)
                | FrozenBody::Embeddings(_)
                | FrozenBody::Responses(_)
        )
    }

    /// The protocols of the bodies [`JoinedProvider::base_serves`] sends to the base adapter.
    fn base_serves_protocol(protocol: Protocol) -> bool {
        matches!(
            protocol,
            Protocol::Chat
                | Protocol::Messages
                | Protocol::TextCompletion
                | Protocol::Embeddings
                | Protocol::Responses
        )
    }
}

impl Provider for JoinedProvider {
    fn id(&self) -> ProviderId {
        self.base.id()
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        self.base.credentials_for(key)
    }

    fn takes_stored_api_key(&self) -> bool {
        self.base.takes_stored_api_key()
    }

    fn caller_credential(&self) -> CallerCredential {
        self.base.caller_credential()
    }

    fn host_credentials<'a>(
        &'a self,
        d: &'a DeploymentRow,
    ) -> Option<BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>>> {
        self.base.host_credentials(d)
    }

    fn capabilities(&self, d: &DeploymentView<'_>) -> Capabilities {
        let mut caps = self.base.capabilities(d);
        let extra = self.families.capabilities(d);
        caps.native = extra
            .native
            .iter()
            .fold(caps.native, |native, protocol| native.with(protocol));
        for (protocol, source) in extra.usage_source {
            caps.usage_source.entry(protocol).or_insert(source);
        }
        caps
    }

    /// The keys of a protocol are the ones the adapter that serves it takes.
    fn accepted_extra(&self, protocol: Protocol, d: &DeploymentView<'_>) -> BTreeSet<String> {
        if Self::base_serves_protocol(protocol) {
            self.base.accepted_extra(protocol, d)
        } else {
            self.families.accepted_extra(protocol, d)
        }
    }

    fn proven_zero_statuses(&self, d: &DeploymentView<'_>) -> BTreeSet<u16> {
        let mut statuses = self.base.proven_zero_statuses(d);
        statuses.extend(self.families.proven_zero_statuses(d));
        statuses
    }
}

impl CostBoundProvider for JoinedProvider {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        if Self::base_serves(&req.body) {
            self.base.bound(d, req, price)
        } else {
            self.families.bound(d, req, price)
        }
    }
}

impl FamilyPorts {
    fn or(self, other: FamilyPorts) -> FamilyPorts {
        FamilyPorts {
            images: self.images.or(other.images),
            audio: self.audio.or(other.audio),
            moderations: self.moderations.or(other.moderations),
            rerank: self.rerank.or(other.rerank),
            ocr: self.ocr.or(other.ocr),
            decisions: self.decisions.or(other.decisions),
            extraction: self.extraction.or(other.extraction),
            video: self.video.or(other.video),
            realtime: self.realtime.or(other.realtime),
            files: self.files.or(other.files),
            batches: self.batches.or(other.batches),
            fine_tuning: self.fine_tuning.or(other.fine_tuning),
            assistants: self.assistants.or(other.assistants),
            containers: self.containers.or(other.containers),
            evals: self.evals.or(other.evals),
            vector_stores: self.vector_stores.or(other.vector_stores),
            skills: self.skills.or(other.skills),
            interactions: self.interactions.or(other.interactions),
            gemini_agents: self.gemini_agents.or(other.gemini_agents),
            gemini_generate: self.gemini_generate.or(other.gemini_generate),
            compact: self.compact.or(other.compact),
            search: self.search.or(other.search),
        }
    }
}

impl ProviderPorts {
    /// This adapter's ports together with the endpoint families another adapter of the same
    /// provider serves. A port both hold stays this adapter's.
    pub fn join(self, families: ProviderPorts) -> ProviderPorts {
        let bound: Arc<dyn CostBoundProvider> = Arc::new(JoinedProvider {
            base: self.bound,
            families: families.bound,
        });
        ProviderPorts {
            chat: self.chat.or(families.chat),
            messages: self.messages.or(families.messages),
            responses: self.responses.or(families.responses),
            completions: self.completions.or(families.completions),
            embeddings: self.embeddings.or(families.embeddings),
            count_tokens: self.count_tokens.or(families.count_tokens),
            models: self.models.or(families.models),
            families: self.families.or(families.families),
            bound,
        }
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
    #[error("alias `{0}` is also a provider id")]
    AliasIsId(String),
    #[error("alias `{alias}` names `{target}`, which is not registered")]
    AliasTargetUnknown { alias: String, target: ProviderId },
}

/// Adapters by `ProviderId`.
#[derive(Clone, Default)]
pub struct ProviderRegistry {
    ports: BTreeMap<ProviderId, ProviderPorts>,
    aliases: BTreeMap<String, ProviderId>,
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
            .map(|ports| ProviderRegistry {
                ports,
                aliases: BTreeMap::new(),
            })
    }

    /// Names `aliases` for the registered providers; an alias never gets an entry of its own.
    pub fn with_aliases(
        self,
        aliases: BTreeMap<String, ProviderId>,
    ) -> Result<ProviderRegistry, RegistryError> {
        for (alias, target) in &aliases {
            if self.ports.contains_key(&ProviderId(alias.clone())) {
                return Err(RegistryError::AliasIsId(alias.clone()));
            }
            if !self.ports.contains_key(target) {
                return Err(RegistryError::AliasTargetUnknown {
                    alias: alias.clone(),
                    target: target.clone(),
                });
            }
        }
        Ok(ProviderRegistry { aliases, ..self })
    }

    /// The provider `name` is, or is an alias of.
    pub fn resolve(&self, name: &str) -> Option<&ProviderPorts> {
        let id = ProviderId(name.to_owned());
        self.ports
            .get(&id)
            .or_else(|| self.ports.get(self.aliases.get(name)?))
    }

    pub fn get(&self, id: &ProviderId) -> Option<&ProviderPorts> {
        self.ports.get(id)
    }

    pub fn ids(&self) -> impl Iterator<Item = &ProviderId> {
        self.ports.keys()
    }
}
