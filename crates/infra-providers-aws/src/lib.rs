#![deny(warnings)]
#![forbid(unsafe_code)]
//! `BedrockAdapter`: AWS Bedrock Runtime (design §7.3.8 #5, D23). Chat is the Converse API
//! (`/converse`, `/converse-stream`), messages is InvokeModel with an Anthropic body (`/invoke`,
//! `/invoke-with-response-stream`), token counting is `/count-tokens`, all under
//! `/model/{modelId}`. Requests are signed with SigV4 (service `bedrock`) through
//! `litellm-infra-cloud-auth`, or carry a Bedrock API key as a bearer token. The deployment's
//! `base_url` is the runtime endpoint; the signing region is the deployment parameter `region`,
//! else the one in the endpoint host, else the one in an ARN model id. Streams are AWS
//! event-stream frames, cut by the shared framer (frame length bounded, prelude and message CRC
//! checked), then limited again here to [`event_stream::MAX_EVENT_PAYLOAD_BYTES`] per event.
//! Usage comes from the Converse `metadata` event and from Anthropic's `message_start` and
//! `message_delta` events; a stream that ends without it is an error, never an estimate.

mod bound;
mod converse;
mod count_tokens;
pub mod event_stream;
mod invoke;
pub mod sigv4;
mod transport;

use std::collections::BTreeSet;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::HeaderName;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::UsageSource;
use litellm_infra_cloud_auth::aws::AwsAuth;
use litellm_infra_http::{HttpClients, UrlPolicy};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::provider::{
    Call, CallResult, Capabilities, ChatProvider, CountTokensProvider, DeploymentView,
    MessagesProvider, ParamMatrix, PriceLookup, Protocol, ProtocolSet, Provider, ProviderId,
    ProviderPorts, ResolvedCredentials, UpstreamError, signature_family,
};
use litellm_protocol::{chat, messages};
use litellm_util::secret::SecretValue;

use crate::sigv4::SigV4Signer;

pub use crate::transport::{MAX_RESPONSE_BYTES, PARAM_REGION, SERVICE};

pub const PROVIDER_ID: &str = "bedrock";
/// The public tokenizer that estimates the input of a model Bedrock cannot count (D33).
pub const TOKENIZER: &str = "cl100k_base";
/// Deployment parameter: the output cap used when a call carries none.
pub const PARAM_DEFAULT_MAX_TOKENS: &str = "default_max_tokens";
/// Deployment parameter: `anthropic_version` of InvokeModel bodies.
pub const PARAM_ANTHROPIC_VERSION: &str = "anthropic_version";
/// The `anthropic_version` an InvokeModel body carries unless the deployment names another.
pub const DEFAULT_ANTHROPIC_VERSION: &str = "bedrock-2023-05-31";
/// Statuses Bedrock documents as not billed (design §7.3.8): validation, access, not found and
/// throttling. 408 and 424 are excluded because the model may have run.
const PROVEN_ZERO: [u16; 4] = [400, 403, 404, 429];

/// What every adapter of one gateway shares.
#[derive(Clone)]
pub struct BedrockDeps {
    pub http: HttpClients,
    /// The URL policy of gateway-wide deployments (E-T5-1 7); an organization's deployment
    /// reaches public addresses only.
    pub global_policy: UrlPolicy,
    pub prices: Arc<dyn PriceLookup>,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
}

#[derive(Clone)]
pub struct BedrockAdapter {
    pub(crate) deps: BedrockDeps,
}

impl BedrockAdapter {
    pub fn new(deps: BedrockDeps) -> BedrockAdapter {
        BedrockAdapter { deps }
    }

    /// Every port the adapter serves natively: chat, messages (Claude on InvokeModel) and token
    /// counting. Responses and text completion calls reach it through the pipeline's bridges.
    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: Some(Arc::clone(&adapter) as Arc<dyn ChatProvider>),
            messages: Some(Arc::clone(&adapter) as Arc<dyn MessagesProvider>),
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: Some(Arc::clone(&adapter) as Arc<dyn CountTokensProvider>),
            models: None,
            families: litellm_ports::provider::FamilyPorts::default(),
            bound: adapter,
        }
    }

    /// The credentials of a Bedrock API key: a bearer token.
    pub fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(ResolvedCredentials::Header {
            name: HeaderName::from_static("authorization"),
            value: SecretValue::new(format!("Bearer {}", key.expose())),
        })
    }

    /// The credentials of an AWS identity: every request is signed with SigV4.
    pub fn sigv4_credentials(auth: Arc<AwsAuth>) -> ResolvedCredentials {
        ResolvedCredentials::AwsSigV4(Arc::new(SigV4Signer::new(auth)))
    }
}

/// A failure before anything was sent.
pub(crate) fn refused(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

pub(crate) fn sent_failure(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        sent: true,
        ..refused(class)
    }
}

/// The upstream answered with bytes that are not the protocol's shape.
pub(crate) fn malformed() -> UpstreamError {
    sent_failure(UpstreamErrorClass::Server)
}

/// The upstream closed the connection cleanly before the event that ends a stream.
pub(crate) fn truncated() -> UpstreamError {
    sent_failure(UpstreamErrorClass::Connection)
}

/// A request the gateway cannot express to Bedrock; the tenant's `BadRequest`.
pub(crate) fn unexpressible(what: &'static str) -> UpstreamError {
    tracing::debug!(what, "bedrock_request_not_expressible");
    refused(UpstreamErrorClass::BadRequest)
}

/// Claude models, on Bedrock or behind an `anthropic` publisher parameter: the one derivation
/// the signature family uses.
pub(crate) fn is_claude(d: &DeploymentView<'_>) -> bool {
    signature_family(d) == "anthropic"
}

/// The output cap the deployment names for a call that carries none.
pub(crate) fn default_max_tokens(d: &DeploymentView<'_>) -> Option<u64> {
    d.provider_params
        .get(PARAM_DEFAULT_MAX_TOKENS)
        .and_then(|raw| raw.parse::<u64>().ok())
}

pub(crate) fn smaller(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// Refuses an unsupported parameter under the `reject` policy and returns, under `drop`, the
/// names to leave out.
pub(crate) fn check_params(
    supported: &[&str],
    present: &[String],
    d: &DeploymentView<'_>,
) -> Result<Vec<String>, UpstreamError> {
    let matrix = ParamMatrix {
        supported: supported.iter().map(|name| (*name).to_owned()).collect(),
    };
    let names: Vec<&str> = present.iter().map(String::as_str).collect();
    matrix
        .check(&names, d.row.params.unsupported_params)
        .map_err(|unsupported| {
            tracing::debug!(param = %unsupported.name, "bedrock_parameter_refused");
            refused(UpstreamErrorClass::BadRequest)
        })
}

/// Facts of one response that every chunk of it repeats.
pub(crate) struct Meta {
    pub(crate) id: String,
    pub(crate) created: u64,
    pub(crate) model: String,
}

impl Meta {
    pub(crate) fn new(deps: &BedrockDeps, model: &str) -> Meta {
        Meta {
            id: deps.ids.ulid().to_string().to_lowercase(),
            created: u64::try_from(deps.clock.now().as_second()).unwrap_or_default(),
            model: model.to_owned(),
        }
    }
}

/// The parameter names the Converse mapping forwards.
pub(crate) fn chat_supported(claude: bool) -> Vec<&'static str> {
    let mut names = vec![
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "stream",
        "tools",
        "tool_choice",
    ];
    if claude {
        names.extend(["top_k", "thinking", "reasoning_effort"]);
    }
    names
}

/// The body fields of an InvokeModel Claude request Bedrock accepts.
pub(crate) const INVOKE_SUPPORTED: [&str; 12] = [
    "messages",
    "max_tokens",
    "system",
    "stop_sequences",
    "stream",
    "temperature",
    "top_k",
    "top_p",
    "tool_choice",
    "tools",
    "thinking",
    "output_config",
];

impl Provider for BedrockAdapter {
    fn credentials_for(
        &self,
        key: &litellm_util::secret::SecretValue,
    ) -> Option<litellm_ports::provider::ResolvedCredentials> {
        Self::credentials_for(self, key)
    }

    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn capabilities(&self, d: &DeploymentView<'_>) -> Capabilities {
        let claude = is_claude(d);
        let native = if claude {
            ProtocolSet::EMPTY
                .with(Protocol::Chat)
                .with(Protocol::Messages)
        } else {
            ProtocolSet::EMPTY.with(Protocol::Chat)
        };
        Capabilities {
            native,
            params: ParamMatrix {
                supported: chat_supported(claude)
                    .into_iter()
                    .chain(INVOKE_SUPPORTED)
                    .map(str::to_owned)
                    .collect(),
            },
            usage_source: native
                .iter()
                .map(|protocol| (protocol, UsageSource::Upstream))
                .collect(),
            max_batch: None,
            tokenizer: Some(TOKENIZER),
            count_tokens_native: claude,
            assistant_prefill: claude,
        }
    }

    fn proven_zero_statuses(&self, _: &DeploymentView<'_>) -> BTreeSet<u16> {
        PROVEN_ZERO.into_iter().collect()
    }
}

impl ChatProvider for BedrockAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(self.chat_call(call))
    }
}

impl MessagesProvider for BedrockAdapter {
    fn messages<'a>(
        &'a self,
        call: Call<'a, messages::Request>,
    ) -> CallResult<'a, messages::Response, messages::StreamEvent> {
        Box::pin(self.messages_call(call))
    }
}

impl CountTokensProvider for BedrockAdapter {
    fn count_tokens<'a>(
        &'a self,
        call: Call<'a, messages::CountTokensRequest>,
    ) -> BoxFuture<'a, Result<messages::CountTokensResponse, UpstreamError>> {
        Box::pin(self.count_call(call))
    }
}

pub fn all(deps: BedrockDeps) -> Vec<ProviderPorts> {
    vec![BedrockAdapter::new(deps).ports()]
}
