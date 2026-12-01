//! The OpenAI and Azure OpenAI adapters: the compat adapter of the provider's spec (request
//! matrix, wire parsing, usage normalization, cost bound) behind the provider's addressing, its
//! credential forms and the `service_tier` the upstream billed under.

use std::collections::BTreeSet;
use std::future::ready;
use std::sync::Arc;

use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceTier, Usage};
pub use litellm_infra_providers_core::adapter::BuildError;
use litellm_infra_providers_core::adapter::{CompatAdapter, CompatDeps, build_builtin};
use litellm_infra_providers_core::quirks::QuirkRegistry;
use litellm_ports::provider::{
    Call, CallResult, Capabilities, ChatProvider, CompletionProvider, CostBoundProvider,
    DeploymentView, EmbeddingsProvider, FamilyPorts, FrozenRequest, ListedModel,
    ModelListingProvider, Outcome, Protocol, Provider, ProviderId, ProviderPorts,
    ResolvedCredentials, ResponsesProvider, StreamItem, UpstreamError, upstream_model_of,
};
use litellm_protocol::{Nullable, chat, completions, embeddings, responses};
use litellm_util::secret::SecretValue;
use url::Url;

use crate::azure::{self, Target};

pub const TOKENIZERS: [&str; 2] = ["o200k_base", "cl100k_base"];
const OPENAI_SPEC: &str = include_str!("../specs/openai.toml");
const AZURE_SPEC: &str = include_str!("../specs/azure.toml");

/// How one provider addresses a call and formats credentials.
pub trait Scheme: Send + Sync + 'static {
    const SPEC: &'static str;

    fn base_url(
        d: &DeploymentView<'_>,
        target: Target,
        credentials: &ResolvedCredentials,
        client_version: Option<&str>,
    ) -> Result<Url, UpstreamError>;

    /// The credentials the compat adapter sends in place of `credentials`, when they differ.
    fn credentials(credentials: &ResolvedCredentials) -> Option<ResolvedCredentials>;
}

pub struct OpenAi;

impl Scheme for OpenAi {
    const SPEC: &'static str = OPENAI_SPEC;

    fn base_url(
        d: &DeploymentView<'_>,
        _target: Target,
        _credentials: &ResolvedCredentials,
        _client_version: Option<&str>,
    ) -> Result<Url, UpstreamError> {
        Ok(d.base_url.clone())
    }

    fn credentials(_credentials: &ResolvedCredentials) -> Option<ResolvedCredentials> {
        None
    }
}

pub struct Azure;

impl Scheme for Azure {
    const SPEC: &'static str = AZURE_SPEC;

    fn base_url(
        d: &DeploymentView<'_>,
        target: Target,
        credentials: &ResolvedCredentials,
        client_version: Option<&str>,
    ) -> Result<Url, UpstreamError> {
        azure::base_url(d, target, credentials, client_version)
    }

    fn credentials(credentials: &ResolvedCredentials) -> Option<ResolvedCredentials> {
        match credentials {
            ResolvedCredentials::AzureAd(token) => Some(azure::bearer(token)),
            _ => None,
        }
    }
}

pub type OpenAiAdapter = Adapter<OpenAi>;
pub type AzureOpenAiAdapter = Adapter<Azure>;

pub struct Adapter<S: Scheme> {
    inner: Arc<CompatAdapter>,
    scheme: std::marker::PhantomData<fn() -> S>,
}

impl<S: Scheme> Adapter<S> {
    pub fn new(
        deps: &CompatDeps,
        quirks: &'static QuirkRegistry,
    ) -> Result<Adapter<S>, BuildError> {
        Ok(Adapter {
            inner: Arc::new(build_builtin(S::SPEC, &TOKENIZERS, deps, quirks)?),
            scheme: std::marker::PhantomData,
        })
    }

    /// `key` as the provider's api-key credential.
    pub fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        self.inner.credentials_for(None, key)
    }

    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: Some(Arc::clone(&adapter) as Arc<dyn ChatProvider>),
            messages: None,
            responses: Some(Arc::clone(&adapter) as Arc<dyn ResponsesProvider>),
            completions: Some(Arc::clone(&adapter) as Arc<dyn CompletionProvider>),
            embeddings: Some(Arc::clone(&adapter) as Arc<dyn EmbeddingsProvider>),
            count_tokens: None,
            models: Some(Arc::clone(&adapter) as Arc<dyn ModelListingProvider>),
            families: FamilyPorts::default(),
            bound: adapter,
        }
    }
}

macro_rules! retarget {
    ($adapter:ident, $call:ident, $target:expr, $method:ident) => {{
        let Call {
            request,
            deployment,
            credentials,
            timeouts,
            request_budget,
            cancel,
            span,
            attempt_index,
            session_id,
            client_headers,
        } = $call;
        let base = S::base_url(
            deployment,
            $target,
            credentials,
            client_headers.api_version.as_deref(),
        )?;
        let view = DeploymentView {
            base_url: &base,
            ..*deployment
        };
        let mapped = S::credentials(credentials);
        $adapter
            .inner
            .$method(Call {
                request,
                deployment: &view,
                credentials: mapped.as_ref().unwrap_or(credentials),
                timeouts,
                request_budget,
                cancel,
                span,
                attempt_index,
                session_id,
                client_headers,
            })
            .await
    }};
}

/// The tokenizer that counts a model's input (matrix note O11); a model outside the mapping is
/// bounded by its context window instead.
pub fn tokenizer_for(model: &str) -> Option<&'static str> {
    const O200K: [&str; 8] = [
        "gpt-4o",
        "gpt-4.1",
        "gpt-4.5",
        "gpt-5",
        "chatgpt-4o",
        "o1",
        "o3",
        "o4",
    ];
    const CL100K: [&str; 3] = ["gpt-4", "gpt-3.5", "text-embedding-"];
    let starts = |prefixes: &[&str]| prefixes.iter().any(|prefix| model.starts_with(prefix));
    if starts(&O200K) {
        Some(TOKENIZERS[0])
    } else if starts(&CL100K) {
        Some(TOKENIZERS[1])
    } else {
        None
    }
}

impl<S: Scheme> Provider for Adapter<S> {
    fn credentials_for(
        &self,
        key: &litellm_util::secret::SecretValue,
    ) -> Option<litellm_ports::provider::ResolvedCredentials> {
        self.inner.credentials_for(None, key)
    }

    fn id(&self) -> ProviderId {
        self.inner.id()
    }

    fn capabilities(&self, d: &DeploymentView<'_>) -> Capabilities {
        let inner = self.inner.capabilities(d);
        Capabilities {
            tokenizer: tokenizer_for(&upstream_model_of(d.row, d.captured_model)),
            // The assistants port is a family of its own, not a spec protocol: a streamed run is a
            // call this adapter serves natively.
            native: inner.native.with(Protocol::AssistantsRuns),
            ..inner
        }
    }

    fn proven_zero_statuses(&self, d: &DeploymentView<'_>) -> BTreeSet<u16> {
        self.inner.proven_zero_statuses(d)
    }
}

fn malformed_tier(tier: &str) -> UpstreamError {
    tracing::warn!(tier, "openai_unknown_service_tier");
    UpstreamError {
        class: UpstreamErrorClass::Server,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

/// The tier the upstream reports. An unlisted tier would be billed at the wrong price.
pub fn service_tier(raw: Option<&str>) -> Result<ServiceTier, UpstreamError> {
    match raw {
        None | Some("default" | "standard") => Ok(ServiceTier::Standard),
        Some("flex") => Ok(ServiceTier::Flex),
        Some("priority") => Ok(ServiceTier::Priority),
        Some("batch") => Ok(ServiceTier::Batch),
        Some(other) => Err(malformed_tier(other)),
    }
}

fn with_tier<R, C>(
    outcome: Outcome<R, C>,
    of_response: fn(&R) -> Option<&str>,
    of_chunk: fn(&C) -> Option<String>,
) -> Result<Outcome<R, C>, UpstreamError>
where
    R: Send + 'static,
    C: Send + 'static,
{
    match outcome {
        Outcome::Complete(response, usage) => {
            let usage = Usage {
                service_tier: service_tier(of_response(&response))?,
                ..usage
            };
            Ok(Outcome::Complete(response, usage))
        }
        Outcome::Stream(stream) => Ok(Outcome::Stream(
            stream
                .scan(None::<String>, move |seen, item| {
                    ready(Some(match item {
                        Ok(StreamItem::Event(chunk)) => {
                            if let Some(tier) = of_chunk(&chunk) {
                                *seen = Some(tier);
                            }
                            Ok(StreamItem::Event(chunk))
                        }
                        Ok(StreamItem::Usage(usage)) => {
                            service_tier(seen.as_deref()).map(|service_tier| {
                                StreamItem::Usage(Usage {
                                    service_tier,
                                    ..usage
                                })
                            })
                        }
                        Err(err) => Err(err),
                    }))
                })
                .boxed(),
        )),
    }
}

fn chat_response_tier(response: &chat::Response) -> Option<&str> {
    match &response.service_tier {
        Nullable::Value(tier) => Some(tier),
        Nullable::Absent | Nullable::Null => None,
    }
}

fn chat_chunk_tier(chunk: &chat::Chunk) -> Option<String> {
    match &chunk.service_tier {
        Nullable::Value(tier) => Some(tier.clone()),
        Nullable::Absent | Nullable::Null => None,
    }
}

fn responses_response_tier(response: &responses::Response) -> Option<&str> {
    response.extra.get("service_tier")?.as_str()
}

fn responses_event_tier(event: &responses::StreamEvent) -> Option<String> {
    event
        .data
        .get("response")?
        .get("service_tier")?
        .as_str()
        .map(str::to_owned)
}

impl<S: Scheme> ChatProvider for Adapter<S> {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(async move {
            let outcome = retarget!(self, call, Target::Deployment, chat)?;
            with_tier(outcome, chat_response_tier, chat_chunk_tier)
        })
    }
}

impl<S: Scheme> CompletionProvider for Adapter<S> {
    fn complete<'a>(
        &'a self,
        call: Call<'a, completions::Request>,
    ) -> CallResult<'a, completions::Response, completions::Chunk> {
        Box::pin(async move { retarget!(self, call, Target::Deployment, complete) })
    }
}

impl<S: Scheme> ResponsesProvider for Adapter<S> {
    fn responses<'a>(
        &'a self,
        call: Call<'a, responses::Request>,
    ) -> CallResult<'a, responses::Response, responses::StreamEvent> {
        Box::pin(async move {
            let outcome = retarget!(self, call, Target::Responses, responses)?;
            with_tier(outcome, responses_response_tier, responses_event_tier)
        })
    }
}

impl<S: Scheme> EmbeddingsProvider for Adapter<S> {
    fn embed<'a>(
        &'a self,
        call: Call<'a, embeddings::Request>,
    ) -> BoxFuture<'a, Result<(embeddings::Response, Usage), UpstreamError>> {
        Box::pin(async move { retarget!(self, call, Target::Deployment, embed) })
    }
}

impl<S: Scheme> ModelListingProvider for Adapter<S> {
    fn list_models<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
    ) -> BoxFuture<'a, Result<Vec<ListedModel>, UpstreamError>> {
        Box::pin(async move {
            let base = S::base_url(d, Target::Resource, c, None)?;
            let view = DeploymentView {
                base_url: &base,
                ..*d
            };
            let mapped = S::credentials(c);
            self.inner
                .list_models(&view, mapped.as_ref().unwrap_or(c))
                .await
        })
    }
}

impl<S: Scheme> CostBoundProvider for Adapter<S> {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        self.inner.bound(d, req, price)
    }
}
