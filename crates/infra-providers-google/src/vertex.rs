//! `VertexAdapter`: Vertex AI (design §7.3.8 #6). Every model is addressed under
//! `/v1/projects/{project}/locations/{location}/publishers/{publisher}/models/{model}:{method}`.
//! The `google` publisher serves Gemini chat (`generateContent`, the conversion Gemini shares)
//! and embeddings (`predict`); the `anthropic` publisher serves Claude in the Messages shape
//! (`rawPredict`, `streamRawPredict`) and its free token count (`count-tokens:rawPredict`). The
//! publisher is the deployment's `publisher` parameter, else Claude model names choose
//! `anthropic`. Requests carry a Google access token minted from the credential's service
//! account through `infra-cloud-auth`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::HeaderValue;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::normalize::AnthropicUsage;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_cloud_auth::gcp::GcpAuth;
use litellm_infra_providers_core::betas::{self, PARAM_ANTHROPIC_BETA};
use litellm_infra_providers_core::params::MESSAGES_NESTED_EXTRA;
use litellm_ports::provider::{
    AudioProvider, BatchesProvider, BetaPlacements, Call, CallResult, Capabilities, ChatProvider,
    CostBoundProvider, CountTokensProvider, DeploymentView, EmbeddingsProvider, FamilyPorts,
    FilesProvider, FineTuningProvider, FrozenBody, FrozenRequest, ImagesProvider,
    InteractionsProvider, MessagesProvider, NoBetaPlacements, Outcome, ParamMatrix, Protocol,
    ProtocolSet, Provider, ProviderId, ProviderPorts, RerankProvider, ResolvedCredentials,
    UpstreamError, VectorStoresProvider, VideoProvider, upstream_model_of,
};
use litellm_protocol::{chat, embeddings, messages};
use litellm_util::framer::sse::SseEvent;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use url::Url;

use crate::embeddings::Flavor;
use crate::gemini::{self, PROVEN_ZERO_STATUSES};
use crate::{
    Attempt, BoundRules, Decoder, EVENT_STREAM, GoogleDeps, JSON, MAX_RESPONSE_BYTES, Sender,
    endpoint, is_path_token, malformed, messages_params, misconfigured, refused, unexpressible,
};

pub const PROVIDER_ID: &str = "vertex_ai";
/// Deployment parameter: the Google Cloud project that serves the model.
pub const PARAM_PROJECT: &str = "project";
/// Deployment parameter: the location (`us-central1`, `europe-west4`, `global`).
pub const PARAM_LOCATION: &str = "location";
/// Deployment parameter: the model's publisher (`google`, `anthropic`).
pub const PARAM_PUBLISHER: &str = "publisher";
/// The OAuth scope of every Vertex AI call.
pub const GCP_SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";
/// What the `anthropic_version` of a Claude request body is on Vertex AI.
pub const ANTHROPIC_VERSION: &str = "vertex-2023-10-16";
/// Embeddings inputs one `predict` call may carry, except for the models below.
pub const MAX_EMBEDDINGS_BATCH: u32 = 250;
/// `gemini-embedding-*` models embed one input per call.
pub const SINGLE_INPUT_EMBEDDING_PREFIX: &str = "gemini-embedding";
/// Why an organization's deployment cannot use the host's identity.
pub const NO_OWN_ACCOUNT: &str = "an organization's deployment has no service account of its own";
const COUNT_TOKENS_MODEL: &str = "count-tokens";
const GOOGLE: &str = "google";
/// The provider of the beta header catalog whose column Claude on Vertex AI follows.
const PROVIDER_VERTEX: &str = "vertex_ai";
const ANTHROPIC: &str = "anthropic";
const TOKEN_CACHE_CAPACITY: u64 = 256;
const TOKEN_CACHE_IDLE: Duration = Duration::from_secs(3600);
const DEFAULT_CREDENTIALS_KEY: [u8; 32] = [0; 32];
/// The request fields Claude on Vertex AI accepts.
const CLAUDE_FORWARDED: [&str; 11] = [
    "system",
    "stop_sequences",
    "stream",
    "temperature",
    "top_k",
    "top_p",
    "tool_choice",
    "tools",
    "thinking",
    "metadata",
    "cache_control",
];

/// Who published the model a deployment calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Publisher {
    Google,
    Anthropic,
    Other(String),
}

fn names_claude(model: &str) -> bool {
    model.to_ascii_lowercase().contains("claude")
}

/// The deployment's publisher: its `publisher` parameter, else `anthropic` for a Claude model
/// and `google` for any other.
pub fn publisher_of(d: &DeploymentView<'_>) -> Publisher {
    match d.provider_params.get(PARAM_PUBLISHER) {
        Some(name) => match name.to_ascii_lowercase().as_str() {
            GOOGLE => Publisher::Google,
            ANTHROPIC => Publisher::Anthropic,
            other => Publisher::Other(other.to_owned()),
        },
        None if names_claude(&upstream_model_of(d.row, d.captured_model)) => Publisher::Anthropic,
        None => Publisher::Google,
    }
}

pub(crate) fn is_region_token(token: &str) -> bool {
    !token.is_empty()
        && token
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Whether `base` is a Vertex AI endpoint of Google: `https` on the global host, a regional
/// `{location}-aiplatform.googleapis.com` or a multi-region `aiplatform.{geo}.rep.googleapis.com`.
/// A gateway-issued access token is sent to no other host.
pub fn is_google_endpoint(base: &Url) -> bool {
    if base.scheme() != "https" || base.port().is_some() || !base.username().is_empty() {
        return false;
    }
    let Some(host) = base.host_str() else {
        return false;
    };
    host == "aiplatform.googleapis.com"
        || host
            .strip_suffix("-aiplatform.googleapis.com")
            .is_some_and(is_region_token)
        || host
            .strip_prefix("aiplatform.")
            .and_then(|rest| rest.strip_suffix(".rep.googleapis.com"))
            .is_some_and(is_region_token)
}

/// `global`, or a lowercase alphanumeric token with hyphens: a location reaches a URL path.
fn is_location(location: &str) -> bool {
    location == "global"
        || (!location.is_empty()
            && location
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            && location.bytes().next().is_some_and(|b| b != b'-')
            && location.bytes().last().is_some_and(|b| b != b'-'))
}

/// The path of `method` on `model` of `publisher` in `project` and `location`.
pub fn publisher_path(
    project: &str,
    location: &str,
    publisher: &str,
    model: &str,
    method: &str,
) -> Result<String, UpstreamError> {
    if !is_path_token(project) {
        return Err(misconfigured("vertex_project"));
    }
    if !is_location(location) {
        return Err(misconfigured("vertex_location"));
    }
    if !is_path_token(publisher) || !is_path_token(model) {
        return Err(unexpressible("model_name"));
    }
    Ok(format!(
        "/v1/projects/{project}/locations/{location}/publishers/{publisher}/models/{model}:{method}"
    ))
}

/// The URL of `method` on the deployment's model, under its configured project and location.
pub(crate) fn model_url(
    d: &DeploymentView<'_>,
    publisher: &str,
    model: &str,
    method: &str,
    query: Option<&str>,
) -> Result<Url, UpstreamError> {
    let param = |name: &str, what: &'static str| {
        d.provider_params
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| misconfigured(what))
    };
    let path = publisher_path(
        param(PARAM_PROJECT, "vertex_project_missing")?,
        param(PARAM_LOCATION, "vertex_location_missing")?,
        publisher,
        model,
        method,
    )?;
    Ok(endpoint(d.base_url, &path, query))
}

/// The project the deployment is configured with.
pub(crate) fn project_of<'a>(d: &'a DeploymentView<'_>) -> Result<&'a str, UpstreamError> {
    let project = d
        .provider_params
        .get(PARAM_PROJECT)
        .map(String::as_str)
        .ok_or_else(|| misconfigured("vertex_project_missing"))?;
    if is_path_token(project) {
        Ok(project)
    } else {
        Err(misconfigured("vertex_project"))
    }
}

/// The project and location the deployment is configured with.
pub(crate) fn project_location<'a>(
    d: &'a DeploymentView<'_>,
) -> Result<(&'a str, &'a str), UpstreamError> {
    let project = project_of(d)?;
    let location = d
        .provider_params
        .get(PARAM_LOCATION)
        .map(String::as_str)
        .ok_or_else(|| misconfigured("vertex_location_missing"))?;
    if !is_location(location) {
        return Err(misconfigured("vertex_location"));
    }
    Ok((project, location))
}

/// The URL of `suffix` below the deployment's project and location.
pub(crate) fn parent_url(d: &DeploymentView<'_>, suffix: &str) -> Result<Url, UpstreamError> {
    let (project, location) = project_location(d)?;
    Ok(endpoint(
        d.base_url,
        &format!("/v1/projects/{project}/locations/{location}/{suffix}"),
        None,
    ))
}

/// The URL of a resource name Vertex AI answered with, which must lie in the deployment's own
/// project and location and name a resource of `collection`.
pub(crate) fn resource_url(
    d: &DeploymentView<'_>,
    name: &str,
    collection: &str,
    action: Option<&str>,
) -> Result<Url, UpstreamError> {
    let (project, location) = project_location(d)?;
    let parts: Vec<&str> = name.split('/').collect();
    let [
        "projects",
        found_project,
        "locations",
        found_location,
        found_collection,
        id,
    ] = parts.as_slice()
    else {
        return Err(misconfigured("resource_name"));
    };
    if *found_project != project
        || *found_location != location
        || *found_collection != collection
        || !is_path_token(id)
    {
        return Err(misconfigured("resource_name"));
    }
    let path = match action {
        Some(action) => format!("/v1/{name}:{action}"),
        None => format!("/v1/{name}"),
    };
    Ok(endpoint(d.base_url, &path, None))
}

/// The media protocols a Google model serves instead of chat: Imagen generates and edits; a
/// Vertex AI Search deployment serves no model protocol.
fn media_protocols(model: &str) -> Option<ProtocolSet> {
    let protocols = if crate::rerank::serves(model) {
        ProtocolSet::EMPTY.with(Protocol::Rerank)
    } else if crate::images::serves(model) {
        ProtocolSet::EMPTY
            .with(Protocol::ImageGeneration)
            .with(Protocol::ImageEdit)
    } else if crate::audio::serves_transcription(model) {
        ProtocolSet::EMPTY.with(Protocol::Transcription)
    } else if crate::audio::serves_speech(model) {
        ProtocolSet::EMPTY.with(Protocol::Speech)
    } else if crate::vertex_vector_stores::serves_search(model) {
        ProtocolSet::EMPTY
    } else {
        return None;
    };
    Some(protocols)
}

fn embedding_batch(model: &str) -> u32 {
    if model.starts_with(SINGLE_INPUT_EMBEDDING_PREFIX) {
        1
    } else {
        MAX_EMBEDDINGS_BATCH
    }
}

fn claude_matrix() -> ParamMatrix {
    ParamMatrix {
        supported: CLAUDE_FORWARDED
            .iter()
            .map(|name| (*name).to_owned())
            .collect(),
    }
}

// ---------------------------------------------------------------------------------------------
// Claude
// ---------------------------------------------------------------------------------------------

/// A JSON string as a raw value.
fn raw_string(text: &str) -> Result<Box<RawValue>, UpstreamError> {
    serde_json::to_string(text)
        .and_then(RawValue::from_string)
        .map_err(|_| refused(UpstreamErrorClass::Server))
}

/// The fields of a serialized request.
fn fields_of<T: serde::Serialize>(
    request: &T,
) -> Result<BTreeMap<String, Box<RawValue>>, UpstreamError> {
    let bytes = serde_json::to_vec(request).map_err(|_| refused(UpstreamErrorClass::Server))?;
    serde_json::from_slice(&bytes).map_err(|_| refused(UpstreamErrorClass::Server))
}

fn encode(fields: &BTreeMap<String, Box<RawValue>>) -> Result<Bytes, UpstreamError> {
    serde_json::to_vec(fields)
        .map(Bytes::from)
        .map_err(|_| refused(UpstreamErrorClass::Server))
}

/// The Claude request body Vertex AI takes: the model is in the URL, not the body, the
/// `anthropic_version` is Vertex's, a field the deployment drops is left out, and `stream` is set
/// only for a stream. `betas` is the catalog's body list; a client's own `anthropic_beta` field
/// never goes through.
pub fn claude_body(
    req: &messages::Request,
    streaming: bool,
    dropped: &[String],
    betas: &[String],
) -> Result<Bytes, UpstreamError> {
    let mut fields = fields_of(req)?;
    fields.remove("model");
    fields.remove("stream");
    fields.remove(PARAM_ANTHROPIC_BETA);
    for name in dropped {
        fields.remove(name);
    }
    fields.insert(
        "anthropic_version".to_owned(),
        raw_string(ANTHROPIC_VERSION)?,
    );
    if streaming {
        fields.insert(
            "stream".to_owned(),
            RawValue::from_string("true".to_owned())
                .map_err(|_| refused(UpstreamErrorClass::Server))?,
        );
    }
    if !betas.is_empty() {
        let betas =
            serde_json::to_string(betas).map_err(|_| refused(UpstreamErrorClass::Server))?;
        fields.insert(
            PARAM_ANTHROPIC_BETA.to_owned(),
            RawValue::from_string(betas).map_err(|_| refused(UpstreamErrorClass::Server))?,
        );
    }
    encode(&fields)
}

#[derive(Deserialize)]
struct UsageEnvelope {
    usage: AnthropicUsage,
}

/// Usage of an Anthropic-shaped usage object; an inconsistent one settles on the estimate.
fn claude_usage(usage: Result<AnthropicUsage, serde_json::Error>) -> Usage {
    usage
        .ok()
        .and_then(|usage| usage.normalize().ok())
        .unwrap_or_else(|| {
            tracing::warn!("vertex_claude_usage_is_inconsistent");
            Usage::estimated()
        })
}

/// A non-streamed Claude answer and its usage.
pub fn claude_response(bytes: &[u8]) -> Result<(messages::Response, Usage), UpstreamError> {
    let response: messages::Response = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let usage = claude_usage(serde_json::from_slice::<UsageEnvelope>(bytes).map(|e| e.usage));
    Ok((response, usage))
}

/// The class of an `error` event Claude streams.
fn claude_stream_error(kind: &str) -> UpstreamError {
    let class = match kind {
        "overloaded_error" => UpstreamErrorClass::Overloaded,
        "rate_limit_error" => UpstreamErrorClass::RateLimited,
        "invalid_request_error" => UpstreamErrorClass::BadRequest,
        "authentication_error" | "permission_error" => UpstreamErrorClass::Auth,
        "not_found_error" => UpstreamErrorClass::NotFound,
        "timeout_error" => UpstreamErrorClass::Timeout,
        _ => UpstreamErrorClass::Server,
    };
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

/// Reads the events of `streamRawPredict`: the usage is `message_start`'s with the counts
/// `message_delta` and `message_stop` update, and a stream is complete at `message_stop`.
struct ClaudeDecoder {
    usage: Map<String, Value>,
    stopped: bool,
}

impl ClaudeDecoder {
    fn merge(&mut self, usage: &messages::Usage) {
        if let Ok(Value::Object(counts)) = serde_json::to_value(usage) {
            self.usage
                .extend(counts.into_iter().filter(|(_, value)| !value.is_null()));
        }
    }
}

impl Decoder for ClaudeDecoder {
    type Chunk = messages::StreamEvent;

    fn decode(&mut self, event: &SseEvent) -> Result<Option<messages::StreamEvent>, UpstreamError> {
        let data = event.data.trim();
        if data.is_empty() {
            return Ok(None);
        }
        let parsed: messages::StreamEvent = serde_json::from_str(data).map_err(|_| malformed())?;
        match &parsed {
            messages::StreamEvent::MessageStart(start) => {
                if let Some(usage) = start.message.usage.value() {
                    self.merge(usage);
                }
            }
            messages::StreamEvent::MessageDelta(delta) => {
                if let Some(usage) = &delta.usage {
                    self.merge(usage);
                }
            }
            messages::StreamEvent::MessageStop(stop) => {
                if let Some(usage) = &stop.usage {
                    self.merge(usage);
                }
                self.stopped = true;
            }
            messages::StreamEvent::Error(error) => {
                return Err(claude_stream_error(&error.error.kind));
            }
            _ => {}
        }
        Ok(Some(parsed))
    }

    fn terminal(&self) -> bool {
        self.stopped
    }

    fn complete(&self) -> bool {
        self.stopped
    }

    fn usage(&self) -> Usage {
        claude_usage(serde_json::from_value(Value::Object(self.usage.clone())))
    }

    fn carries_content(chunk: &messages::StreamEvent) -> bool {
        chunk.carries_content()
    }
}

// ---------------------------------------------------------------------------------------------
// The adapter
// ---------------------------------------------------------------------------------------------

#[derive(Clone)]
pub struct VertexAdapter {
    pub(crate) sender: Sender,
    tokens: moka::sync::Cache<[u8; 32], Arc<GcpAuth>>,
    /// Places the `anthropic-beta` values of a Claude call (design §8.23.19); without a catalog
    /// no beta is sent.
    betas: Arc<dyn BetaPlacements>,
}

impl VertexAdapter {
    pub fn new(deps: GoogleDeps) -> VertexAdapter {
        VertexAdapter {
            sender: Sender::new(deps),
            tokens: moka::sync::Cache::builder()
                .max_capacity(TOKEN_CACHE_CAPACITY)
                .time_to_idle(TOKEN_CACHE_IDLE)
                .build(),
            betas: Arc::new(NoBetaPlacements),
        }
    }

    /// This adapter placing the betas of Claude calls by `betas`.
    pub fn with_betas(mut self, betas: Arc<dyn BetaPlacements>) -> VertexAdapter {
        self.betas = betas;
        self
    }

    /// The token goes only to a Google endpoint: Vertex AI, or Cloud Text-to-Speech and
    /// Speech-to-Text (or a host the deployment of the gateway names in
    /// `GoogleDeps::extra_token_hosts`).
    pub(crate) fn pinned(&self, base: &Url) -> Result<(), UpstreamError> {
        let named = base.host_str().is_some_and(|host| {
            self.sender
                .deps
                .extra_token_hosts
                .iter()
                .any(|allowed| allowed == host)
        });
        if named || is_google_endpoint(base) || crate::audio::is_speech_endpoint(base) {
            Ok(())
        } else {
            Err(misconfigured("vertex_base_url_is_not_a_google_endpoint"))
        }
    }

    /// Chat (Gemini), Messages (Claude), embeddings, Claude's token count and the endpoint
    /// families (images, audio, rerank, video, files, batches, fine-tuning, interactions, vector
    /// stores).
    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: Some(Arc::clone(&adapter) as Arc<dyn ChatProvider>),
            messages: Some(Arc::clone(&adapter) as Arc<dyn MessagesProvider>),
            responses: None,
            completions: None,
            embeddings: Some(Arc::clone(&adapter) as Arc<dyn EmbeddingsProvider>),
            count_tokens: Some(Arc::clone(&adapter) as Arc<dyn CountTokensProvider>),
            models: None,
            families: FamilyPorts {
                images: Some(Arc::clone(&adapter) as Arc<dyn ImagesProvider>),
                audio: Some(Arc::clone(&adapter) as Arc<dyn AudioProvider>),
                rerank: Some(Arc::clone(&adapter) as Arc<dyn RerankProvider>),
                video: Some(Arc::clone(&adapter) as Arc<dyn VideoProvider>),
                files: Some(Arc::clone(&adapter) as Arc<dyn FilesProvider>),
                batches: Some(Arc::clone(&adapter) as Arc<dyn BatchesProvider>),
                fine_tuning: Some(Arc::clone(&adapter) as Arc<dyn FineTuningProvider>),
                interactions: Some(Arc::clone(&adapter) as Arc<dyn InteractionsProvider>),
                vector_stores: Some(Arc::clone(&adapter) as Arc<dyn VectorStoresProvider>),
                ..FamilyPorts::default()
            },
            bound: adapter,
        }
    }

    /// An access token of the service account `json`; the SDK's token cache of an account is
    /// kept across calls, keyed by a digest of the key file.
    pub async fn service_account_credentials(
        &self,
        json: &SecretValue,
    ) -> Result<ResolvedCredentials, CloudAuthError> {
        let digest: [u8; 32] = Sha256::digest(json.expose().as_bytes()).into();
        let auth = self
            .tokens
            .try_get_with(digest, || {
                GcpAuth::from_service_account_json(json, &[GCP_SCOPE]).map(Arc::new)
            })
            .map_err(|error| (*error).clone())?;
        auth.token().await.map(ResolvedCredentials::GcpToken)
    }

    /// An access token of the host's own cloud identity, for a gateway-wide deployment only: a
    /// deployment that belongs to an organization never borrows the gateway's identity.
    pub async fn host_credentials(
        &self,
        org_owned: bool,
    ) -> Result<ResolvedCredentials, CloudAuthError> {
        if org_owned {
            tracing::error!(
                "an organization's vertex ai deployment has no service account of its own"
            );
            return Err(CloudAuthError::Credentials(NO_OWN_ACCOUNT.to_owned()));
        }
        self.default_credentials().await
    }

    async fn default_credentials(&self) -> Result<ResolvedCredentials, CloudAuthError> {
        let auth = self
            .tokens
            .try_get_with(DEFAULT_CREDENTIALS_KEY, || {
                GcpAuth::application_default(&[GCP_SCOPE]).map(Arc::new)
            })
            .map_err(|error| (*error).clone())?;
        auth.token().await.map(ResolvedCredentials::GcpToken)
    }

    async fn chat_call(
        &self,
        call: Call<'_, chat::Request>,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let d = call.deployment;
        self.pinned(d.base_url)?;
        if publisher_of(d) != Publisher::Google {
            return Err(unexpressible("chat_on_a_non_google_publisher"));
        }
        let attempt = Attempt::of(&call);
        let model = upstream_model_of(d.row, d.captured_model);
        let streaming = call.request.stream == Some(true);
        let url = if streaming {
            model_url(d, GOOGLE, &model, "streamGenerateContent", Some("alt=sse"))?
        } else {
            model_url(d, GOOGLE, &model, "generateContent", None)?
        };
        self.sender
            .generate_chat(&attempt, &call.request, &url, streaming, &model)
            .await
    }

    async fn messages_call(
        &self,
        call: Call<'_, messages::Request>,
    ) -> Result<Outcome<messages::Response, messages::StreamEvent>, UpstreamError> {
        litellm_infra_providers_core::media::gate_content("vertex_ai", &call.request.messages)?;
        let d = call.deployment;
        self.pinned(d.base_url)?;
        if publisher_of(d) != Publisher::Anthropic {
            return Err(unexpressible("messages_on_a_non_anthropic_publisher"));
        }
        let attempt = Attempt::of(&call);
        let model = upstream_model_of(d.row, d.captured_model);
        let streaming = call.request.stream == Some(true);
        let params = messages_params(&call.request);
        // A client's `anthropic_beta` body field is never sent (the catalog's list replaces it in
        // `claude_body`), so it is not a parameter the matrix judges.
        let names: Vec<&str> = params
            .iter()
            .map(String::as_str)
            .filter(|name| *name != PARAM_ANTHROPIC_BETA)
            .collect();
        let dropped = claude_matrix()
            .check(&names, d.row.params.unsupported_params)
            .map_err(|unsupported| {
                tracing::debug!(param = %unsupported.name, "google_parameter_refused");
                refused(UpstreamErrorClass::BadRequest)
            })?;
        let requested = betas::requested(d, call.client_headers.anthropic_beta.as_deref());
        let placed = betas::place(&*self.betas, PROVIDER_VERTEX, &requested);
        let body = claude_body(&call.request, streaming, &dropped, &placed.body)?;
        let method = if streaming {
            "streamRawPredict"
        } else {
            "rawPredict"
        };
        let url = model_url(d, ANTHROPIC, &model, method, None)?;
        let header: Vec<(&'static str, HeaderValue)> = placed
            .header_value()
            .map(|value| (betas::BETA_HEADER, value))
            .into_iter()
            .collect();
        let out = self.sender.request_with(
            &attempt,
            http::Method::POST,
            &url,
            body,
            Some(JSON),
            if streaming { EVENT_STREAM } else { JSON },
            &header,
        )?;
        if streaming {
            let decoder = ClaudeDecoder {
                usage: Map::new(),
                stopped: false,
            };
            return Ok(Outcome::Stream(
                self.sender.open_stream(out, &attempt, decoder).await?,
            ));
        }
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        let (response, usage) = claude_response(&bytes)?;
        Ok(Outcome::Complete(response, usage))
    }

    async fn embed_call(
        &self,
        call: Call<'_, embeddings::Request>,
    ) -> Result<(embeddings::Response, Usage), UpstreamError> {
        let d = call.deployment;
        self.pinned(d.base_url)?;
        if publisher_of(d) != Publisher::Google {
            return Err(unexpressible("embeddings_on_a_non_google_publisher"));
        }
        let attempt = Attempt::of(&call);
        let model = upstream_model_of(d.row, d.captured_model);
        let url = model_url(d, GOOGLE, &model, "predict", None)?;
        crate::embeddings::run(
            &self.sender,
            &attempt,
            Flavor::Vertex,
            &url,
            &call.request,
            &model,
        )
        .await
    }

    async fn count_tokens_call(
        &self,
        call: Call<'_, messages::CountTokensRequest>,
    ) -> Result<messages::CountTokensResponse, UpstreamError> {
        litellm_infra_providers_core::media::gate_content("vertex_ai", &call.request.messages)?;
        let d = call.deployment;
        self.pinned(d.base_url)?;
        if publisher_of(d) != Publisher::Anthropic {
            return Err(unexpressible("count_tokens_on_a_non_anthropic_publisher"));
        }
        let attempt = Attempt::of(&call);
        let model = upstream_model_of(d.row, d.captured_model);
        let mut fields = fields_of(&call.request)?;
        fields.insert("model".to_owned(), raw_string(&model)?);
        let url = model_url(d, ANTHROPIC, COUNT_TOKENS_MODEL, "rawPredict", None)?;
        let out = self.sender.post(&attempt, &url, encode(&fields)?, JSON)?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        serde_json::from_slice(&bytes).map_err(|_| malformed())
    }
}

impl Provider for VertexAdapter {
    fn credentials_for(
        &self,
        key: &litellm_util::secret::SecretValue,
    ) -> Option<ResolvedCredentials> {
        Some(ResolvedCredentials::GcpToken(key.clone()))
    }

    /// A stored credential of Vertex AI is a GCP service account or the host's identity; a stored
    /// api key is refused (user ruling 2026-12-04). A client key stays a ready access token.
    fn takes_stored_api_key(&self) -> bool {
        false
    }

    fn host_credentials<'a>(
        &'a self,
        d: &'a litellm_ports::config::DeploymentRow,
    ) -> Option<
        futures_util::future::BoxFuture<
            'a,
            Result<ResolvedCredentials, litellm_ports::provider::TokenSourceError>,
        >,
    > {
        Some(Box::pin(async move {
            Self::host_credentials(self, d.owner_org.is_some())
                .await
                .map_err(|error| {
                    tracing::error!(%error, "a google access token cannot be obtained");
                    litellm_ports::provider::TokenSourceError(
                        "a google access token cannot be obtained",
                    )
                })
        }))
    }

    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    /// Messages to Claude also takes the nested keys Anthropic documents (user ruling 122).
    fn accepted_extra(&self, protocol: Protocol, d: &DeploymentView<'_>) -> BTreeSet<String> {
        let mut accepted = self.capabilities(d).params.supported;
        if protocol == Protocol::Messages {
            accepted.extend(MESSAGES_NESTED_EXTRA.iter().map(|name| (*name).to_owned()));
        }
        accepted
    }

    fn capabilities(&self, d: &DeploymentView<'_>) -> Capabilities {
        match publisher_of(d) {
            Publisher::Google => {
                let model = upstream_model_of(d.row, d.captured_model);
                if let Some(protocols) = media_protocols(&model) {
                    return Capabilities {
                        native: protocols,
                        params: ParamMatrix::default(),
                        usage_source: protocols
                            .iter()
                            .map(|protocol| (protocol, UsageSource::Estimated))
                            .collect(),
                        max_batch: None,
                        tokenizer: None,
                        count_tokens_native: false,
                        assistant_prefill: false,
                    };
                }
                let native = ProtocolSet::EMPTY
                    .with(Protocol::Chat)
                    .with(Protocol::Embeddings)
                    .with(Protocol::Interactions);
                gemini::chat_capabilities(native, Some(embedding_batch(&model)))
            }
            Publisher::Anthropic => Capabilities {
                native: ProtocolSet::EMPTY.with(Protocol::Messages),
                params: claude_matrix(),
                usage_source: BTreeMap::from([(Protocol::Messages, UsageSource::Upstream)]),
                max_batch: None,
                tokenizer: None,
                count_tokens_native: true,
                assistant_prefill: true,
            },
            Publisher::Other(_) => Capabilities {
                native: ProtocolSet::EMPTY,
                params: ParamMatrix::default(),
                usage_source: BTreeMap::new(),
                max_batch: None,
                tokenizer: None,
                count_tokens_native: false,
                assistant_prefill: false,
            },
        }
    }

    fn proven_zero_statuses(&self, _: &DeploymentView<'_>) -> BTreeSet<u16> {
        PROVEN_ZERO_STATUSES.into_iter().collect()
    }
}

impl ChatProvider for VertexAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(self.chat_call(call))
    }
}

impl MessagesProvider for VertexAdapter {
    fn messages<'a>(
        &'a self,
        call: Call<'a, messages::Request>,
    ) -> CallResult<'a, messages::Response, messages::StreamEvent> {
        Box::pin(self.messages_call(call))
    }
}

impl EmbeddingsProvider for VertexAdapter {
    fn embed<'a>(
        &'a self,
        call: Call<'a, embeddings::Request>,
    ) -> BoxFuture<'a, Result<(embeddings::Response, Usage), UpstreamError>> {
        Box::pin(self.embed_call(call))
    }
}

impl CountTokensProvider for VertexAdapter {
    fn count_tokens<'a>(
        &'a self,
        call: Call<'a, messages::CountTokensRequest>,
    ) -> BoxFuture<'a, Result<messages::CountTokensResponse, UpstreamError>> {
        Box::pin(self.count_tokens_call(call))
    }
}

impl CostBoundProvider for VertexAdapter {
    /// Vertex does not declare that thinking tokens count against `maxOutputTokens` (V3), so a
    /// Gemini call that may think is unboundable.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        if let FrozenBody::Interactions(request) = &req.body {
            let deps = &self.sender.deps;
            return crate::interactions::bound(
                &*deps.prices,
                &*deps.clock,
                &self.id(),
                false,
                d,
                req,
                request,
                price,
            );
        }
        if let FrozenBody::Media(body) = &req.body {
            return crate::media_bound(
                &self.sender.deps,
                &self.id(),
                d,
                body,
                price,
                req.priced_at,
            );
        }
        crate::bound(
            &self.sender.deps,
            &self.id(),
            BoundRules {
                reasoning_in_cap: false,
                serves_messages: true,
            },
            d,
            req,
            price,
        )
    }
}
