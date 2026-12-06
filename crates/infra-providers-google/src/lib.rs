#![deny(warnings)]
#![forbid(unsafe_code)]
//! Google Gemini and Vertex AI provider adapters (design §7.3.8 #6 and #7). The two share one
//! `generateContent` conversion (`gemini`), the embeddings conversions (`embeddings`), and this
//! module's sending, stream-reading and cost-bound machinery. Vertex AI adds the project and
//! location addressing, the Google access token, and Claude through its `rawPredict` publisher
//! path (`vertex`).

pub mod agent_engine;
pub mod audio;
mod batches;
pub mod embeddings;
mod files;
mod fine_tuning;
pub mod gcs;
pub mod gemini;
mod gemini_agents;
mod gemini_batches;
mod gemini_files;
pub mod gemini_transcription;
pub mod gemini_vector_stores;
mod images;
pub mod interactions;
pub mod listing;
mod live;
mod native;
pub mod rerank;
pub mod vertex;
pub mod vertex_vector_stores;
mod video;

pub use native::{GoogleAdapter, GoogleNativeDeps};

use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use futures_util::stream::{self, BoxStream};
use futures_util::{Stream, StreamExt};
use http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use http::{HeaderMap, HeaderValue, Method};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BilledUnits, BoundInputs, BoundUnit, PRICE_MISSING, Unboundable, UpperBound,
    apply_estimate_margin, image_service_unit, output_cap, price_upper_bound, require_prices,
    token_bound_usage, unit_upper_bound,
};
use litellm_domain::cost::catalog::Capabilities as CatalogCapabilities;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_infra_http::{HttpClients, UrlPolicy};
use litellm_infra_providers_core::deadline::stream_by;
use litellm_infra_providers_core::error::classify;
use litellm_infra_providers_core::send::{self, Outbound};
use litellm_infra_providers_core::stream::{Frame, sse_frames};
use litellm_infra_providers_core::transport::PodRoute;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::media::{MediaBody, bound_inputs};
use litellm_ports::provider::{
    Call, DeploymentView, FrozenBody, FrozenRequest, ParamMatrix, PriceLookup, ProviderId,
    ResolvedCredentials, StreamItem, UpstreamError, upstream_model_of,
};
use litellm_protocol::{chat, embeddings as embeddings_protocol, messages};
use litellm_util::framer::sse::SseEvent;
use serde_json::Value;
use url::Url;

pub(crate) const JSON: &str = "application/json";
pub(crate) const EVENT_STREAM: &str = "text/event-stream";
pub(crate) const REASONING: &str = "reasoning";
const REASONING_OFF: &str = "none";
/// Largest non-streaming response body read.
pub const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
const MAX_PROVIDER_CODE_BYTES: usize = 64;

/// What every adapter of one gateway shares.
#[derive(Clone)]
pub struct GoogleDeps {
    pub http: HttpClients,
    /// The URL policy of gateway-wide deployments; an organization's deployment reaches public
    /// addresses only.
    pub global_policy: UrlPolicy,
    pub prices: Arc<dyn PriceLookup>,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
    /// `cost_bound.estimate_margin_permille`, applied to an estimating `count_tokens` input.
    pub estimate_margin_permille: u32,
    /// Hosts besides Google's own that may receive a Vertex AI access token; empty in production.
    pub extra_token_hosts: Vec<String>,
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

/// The upstream closed the connection cleanly before the frame that ends a stream.
pub(crate) fn truncated() -> UpstreamError {
    sent_failure(UpstreamErrorClass::Connection)
}

/// A request the gateway cannot express to the upstream; the tenant's `BadRequest`.
pub(crate) fn unexpressible(what: &'static str) -> UpstreamError {
    tracing::debug!(what, "google_request_not_expressible");
    refused(UpstreamErrorClass::BadRequest)
}

/// A deployment configured in a way no request can be served with; the operator's `Server` fault.
pub(crate) fn misconfigured(what: &'static str) -> UpstreamError {
    tracing::error!(what, "google_deployment_misconfigured");
    refused(UpstreamErrorClass::Server)
}

pub(crate) fn smaller(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// `base` with `path` appended to the path it already has.
pub(crate) fn endpoint(base: &Url, path: &str, query: Option<&str>) -> Url {
    let mut url = base.clone();
    url.set_path(&format!("{}{path}", base.path().trim_end_matches('/')));
    url.set_query(query);
    url
}

/// A path segment value the adapters put into a URL: a letter, digit, `.`, `_`, `-`, `@` or `:`.
pub(crate) fn is_path_token(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'@' | b':'))
}

fn authorize(
    headers: &mut HeaderMap,
    credentials: &ResolvedCredentials,
) -> Result<(), UpstreamError> {
    let (name, raw) = match credentials {
        ResolvedCredentials::None => return Ok(()),
        ResolvedCredentials::Header { name, value } => (name.clone(), value.expose().to_owned()),
        ResolvedCredentials::GcpToken(token) => {
            (AUTHORIZATION, format!("Bearer {}", token.expose()))
        }
        _ => return Err(refused(UpstreamErrorClass::Auth)),
    };
    let mut value = HeaderValue::from_str(&raw).map_err(|_| refused(UpstreamErrorClass::Auth))?;
    value.set_sensitive(true);
    headers.insert(name, value);
    Ok(())
}

/// What one attempt needs besides the request body.
pub(crate) struct Attempt<'a> {
    pub(crate) deployment: &'a DeploymentView<'a>,
    pub(crate) credentials: &'a ResolvedCredentials,
    pub(crate) timeouts: Timeouts,
    pub(crate) request_budget: Instant,
    pub(crate) route: PodRoute<'a>,
}

impl<'a> Attempt<'a> {
    pub(crate) fn of<R>(call: &Call<'a, R>) -> Attempt<'a> {
        Attempt {
            deployment: call.deployment,
            credentials: call.credentials,
            timeouts: call.timeouts,
            request_budget: call.request_budget,
            route: PodRoute::of(call),
        }
    }

    /// A call that is not an attempt of a request: default limits and no session.
    pub(crate) fn bare(
        deployment: &'a DeploymentView<'a>,
        credentials: &'a ResolvedCredentials,
    ) -> Attempt<'a> {
        let timeouts = Timeouts::default();
        Attempt {
            deployment,
            credentials,
            timeouts,
            request_budget: Instant::now()
                .checked_add(timeouts.total_non_stream)
                .unwrap_or_else(Instant::now),
            route: PodRoute {
                session: None,
                attempt_index: 0,
            },
        }
    }
}

/// The status of a body the upstream sent in place of an answer: Google's `error.code`, else a
/// `5xx`.
fn error_status(error: &Value) -> u16 {
    error
        .get("code")
        .and_then(Value::as_u64)
        .and_then(|code| u16::try_from(code).ok())
        .unwrap_or(500)
}

/// The failure an `error` object inside a response body (or a stream frame) stands for.
pub(crate) fn error_in_body(error: &Value) -> UpstreamError {
    let status = error_status(error);
    let text = error.to_string();
    tracing::debug!(status, "google_error_in_a_response_body");
    UpstreamError {
        class: classify(status, text.as_bytes(), &[]),
        status: Some(status),
        provider_code: status_code_of(error),
        retry_after: None,
        sent: true,
    }
}

/// The `status` string of a Google error object (`RESOURCE_EXHAUSTED`), when it is a plain token.
fn status_code_of(error: &Value) -> Option<String> {
    error
        .get("status")
        .and_then(Value::as_str)
        .filter(|code| {
            code.len() <= MAX_PROVIDER_CODE_BYTES
                && code.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        })
        .map(str::to_owned)
}

/// The error object of an error response body: a Google error is `{"error": {...}}`, or an array
/// holding that object.
fn error_object(body: &[u8]) -> Option<Value> {
    let parsed: Value = serde_json::from_slice(body).ok()?;
    let object = match parsed {
        Value::Array(items) => items.into_iter().next()?,
        other => other,
    };
    object.get("error").cloned()
}

/// The `provider_code` of an error answer: Google's `status` token, else `model_not_found` for a
/// 404.
fn provider_code(status: u16, _headers: &HeaderMap, body: &[u8]) -> Option<String> {
    error_object(body)
        .as_ref()
        .and_then(status_code_of)
        .or_else(|| (status == 404).then(|| "model_not_found".to_owned()))
}

#[derive(Clone)]
pub(crate) struct Sender {
    pub(crate) deps: GoogleDeps,
    http: Arc<send::Sender>,
}

impl Sender {
    pub(crate) fn new(deps: GoogleDeps) -> Sender {
        let http = Arc::new(send::Sender::new(
            deps.http.clone(),
            deps.global_policy.clone(),
            Arc::clone(&deps.clock),
            Vec::new(),
            provider_code,
        ));
        Sender { deps, http }
    }

    pub(crate) fn post(
        &self,
        attempt: &Attempt<'_>,
        url: &Url,
        body: Bytes,
        accept: &'static str,
    ) -> Result<Outbound, UpstreamError> {
        self.request(attempt, Method::POST, url, body, Some(JSON), accept)
    }

    pub(crate) fn request(
        &self,
        attempt: &Attempt<'_>,
        method: Method,
        url: &Url,
        body: Bytes,
        content_type: Option<&'static str>,
        accept: &'static str,
    ) -> Result<Outbound, UpstreamError> {
        self.request_with(attempt, method, url, body, content_type, accept, &[])
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn request_with(
        &self,
        attempt: &Attempt<'_>,
        method: Method,
        url: &Url,
        body: Bytes,
        content_type: Option<&'static str>,
        accept: &'static str,
        extra: &[(&'static str, HeaderValue)],
    ) -> Result<Outbound, UpstreamError> {
        let mut headers = HeaderMap::new();
        headers.insert(ACCEPT, HeaderValue::from_static(accept));
        if let Some(content_type) = content_type {
            headers.insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
        }
        for (name, value) in extra {
            headers.insert(http::HeaderName::from_static(name), value.clone());
        }
        authorize(&mut headers, attempt.credentials)?;
        self.http.request(
            attempt.deployment,
            attempt.route,
            method,
            url,
            headers,
            body,
        )
    }

    /// One non-streaming exchange within `total_non_stream`: the body of a 2xx response.
    pub(crate) async fn exchange(
        &self,
        out: Outbound,
        attempt: &Attempt<'_>,
        max_bytes: usize,
    ) -> Result<Bytes, UpstreamError> {
        self.http
            .exchange(out, &attempt.timeouts, attempt.request_budget, max_bytes)
            .await
    }

    /// Like `exchange`, with the response headers.
    pub(crate) async fn exchange_with_headers(
        &self,
        out: Outbound,
        attempt: &Attempt<'_>,
        max_bytes: usize,
    ) -> Result<(HeaderMap, Bytes), UpstreamError> {
        self.http
            .exchange_with_headers(out, &attempt.timeouts, attempt.request_budget, max_bytes)
            .await
    }

    /// The chunks of an SSE stream and, once it ends, its usage. The first content chunk must
    /// arrive within `ttft`, every later one within `idle`.
    pub(crate) async fn open_stream<D: Decoder>(
        &self,
        out: Outbound,
        attempt: &Attempt<'_>,
        decoder: D,
    ) -> Result<BoxStream<'static, Result<StreamItem<D::Chunk>, UpstreamError>>, UpstreamError>
    {
        let timeouts = attempt.timeouts;
        let (response, first_by) = self
            .http
            .open(out, &timeouts, attempt.request_budget)
            .await?;
        let frames = sse_frames(response.into_stream()).boxed();
        Ok(stream_by(
            events(frames, decoder),
            first_by,
            timeouts.idle,
            |item| matches!(item, StreamItem::Event(chunk) if D::carries_content(chunk)),
        )
        .boxed())
    }
}

/// How one SSE stream turns events into the chunks of its protocol.
pub(crate) trait Decoder: Send + 'static {
    type Chunk: Send + 'static;

    fn decode(&mut self, event: &SseEvent) -> Result<Option<Self::Chunk>, UpstreamError>;

    /// The event just decoded ends the stream: nothing after it is read.
    fn terminal(&self) -> bool;

    /// A stream that ends cleanly is complete only once this holds.
    fn complete(&self) -> bool;

    fn usage(&self) -> Usage;

    fn carries_content(chunk: &Self::Chunk) -> bool;
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Reading,
    Usage,
    Over,
}

struct StreamState<D> {
    frames: BoxStream<'static, Result<Frame, UpstreamError>>,
    decoder: D,
    stage: Stage,
}

fn events<D: Decoder>(
    frames: BoxStream<'static, Result<Frame, UpstreamError>>,
    decoder: D,
) -> impl Stream<Item = Result<StreamItem<D::Chunk>, UpstreamError>> + Send + 'static {
    let state = StreamState {
        frames,
        decoder,
        stage: Stage::Reading,
    };
    stream::unfold(Some(state), |state| async move {
        let mut state = state?;
        loop {
            match state.stage {
                Stage::Over => return None,
                Stage::Usage => {
                    state.stage = Stage::Over;
                    return Some((Ok(StreamItem::Usage(state.decoder.usage())), None));
                }
                Stage::Reading => {}
            }
            match state.frames.next().await {
                None if state.decoder.complete() => state.stage = Stage::Usage,
                None => return Some((Err(truncated()), None)),
                Some(Err(error)) => return Some((Err(error), None)),
                Some(Ok(Frame::Sse(event))) => match state.decoder.decode(&event) {
                    Ok(chunk) => {
                        if state.decoder.terminal() {
                            state.stage = Stage::Usage;
                        }
                        if let Some(chunk) = chunk {
                            return Some((Ok(StreamItem::Event(chunk)), Some(state)));
                        }
                    }
                    Err(error) => return Some((Err(error), None)),
                },
                Some(Ok(_)) => return Some((Err(malformed()), None)),
            }
        }
    })
}

// ---------------------------------------------------------------------------------------------
// The cost bound (design §7.2, §7.3.8 matrix rows vertex_ai and gemini)
// ---------------------------------------------------------------------------------------------

const fn fail(unit: &'static str, reason: &'static str) -> Unboundable {
    Unboundable { unit, reason }
}

/// What differs between the providers that share the bound.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BoundRules {
    /// The provider serves the Messages protocol (Claude on Vertex AI).
    pub(crate) serves_messages: bool,
    /// Thinking tokens count against `maxOutputTokens` (Gemini API, G2); Vertex does not declare
    /// it (V3), so a reasoning call is unboundable there.
    pub(crate) reasoning_in_cap: bool,
}

/// The chat request declares a tool the upstream runs and bills by itself (Google Search
/// grounding): its number of queries has no cap.
pub(crate) fn chat_server_tool(body: &chat::Request) -> bool {
    body.web_search_options.is_some()
        || body
            .tools
            .iter()
            .flatten()
            .any(|tool| tool.kind != "function")
}

fn chat_reasoning(body: &chat::Request) -> bool {
    body.reasoning_effort
        .as_deref()
        .is_some_and(|effort| effort != REASONING_OFF)
}

/// Input and output tokens a request can cost at most.
fn token_bounds(
    deps: &GoogleDeps,
    rules: BoundRules,
    req: &FrozenRequest,
    caps: &CatalogCapabilities,
) -> Result<(u64, u64), Unboundable> {
    let window = caps
        .max_input_tokens
        .ok_or(fail("input_uncached", "missing_input"));
    match &req.body {
        FrozenBody::Chat(body) => {
            if req.has_images {
                return Err(fail("image_in", "unbounded"));
            }
            if chat_server_tool(body) {
                return Err(fail("server_tool_calls", "unbounded"));
            }
            let reasoning = caps.supports.contains(REASONING) || chat_reasoning(body);
            if reasoning && !rules.reasoning_in_cap {
                return Err(fail("output_reasoning", "reasoning_not_in_cap"));
            }
            let requested = smaller(body.max_completion_tokens, body.max_tokens);
            Ok((
                window?,
                output_cap(requested, None, caps.max_output_tokens)?,
            ))
        }
        FrozenBody::Messages(body) => {
            if !rules.serves_messages {
                return Err(fail("output_text", "protocol_not_served"));
            }
            if body.mcp_servers.is_some() || body.tools.iter().flatten().any(|t| !t.is_custom()) {
                return Err(fail("server_tool_calls", "unbounded"));
            }
            let input = match (req.input_tokens, req.has_images) {
                (Some(tokens), _) => apply_estimate_margin(tokens, deps.estimate_margin_permille)?,
                (None, true) => return Err(fail("image_in", "unbounded")),
                (None, false) => window?,
            };
            Ok((
                input,
                output_cap(Some(body.max_tokens), None, caps.max_output_tokens)?,
            ))
        }
        FrozenBody::Embeddings(body) => {
            let inputs = embedding_inputs(&body.input);
            let input = window?
                .checked_mul(inputs)
                .ok_or(fail("input_uncached", "overflow"))?;
            Ok((input, 0))
        }
        FrozenBody::Completions(_)
        | FrozenBody::Responses(_)
        | FrozenBody::GenerateContent(_)
        | FrozenBody::Interactions(_)
        | FrozenBody::Media(_)
        | FrozenBody::AssistantsRun(_) => Err(fail("output_text", "protocol_not_served")),
    }
}

fn embedding_inputs(input: &embeddings_protocol::Input) -> u64 {
    let count = match input {
        embeddings_protocol::Input::Text(_) | embeddings_protocol::Input::Tokens(_) => 1,
        embeddings_protocol::Input::Texts(texts) => texts.len(),
        embeddings_protocol::Input::TokenArrays(arrays) => arrays.len(),
    };
    u64::try_from(count).unwrap_or(u64::MAX).max(1)
}

/// §7.3.8: input is the catalog context window (a Claude call counted through `count_tokens`
/// widened by the estimate margin), output `cap x n`, images, server tools and reasoning outside
/// the cap cannot be bounded.
pub(crate) fn bound(
    deps: &GoogleDeps,
    provider: &ProviderId,
    rules: BoundRules,
    d: &DeploymentView<'_>,
    req: &FrozenRequest,
    price: &PriceVersion,
) -> Result<UpperBound, Unboundable> {
    let model = upstream_model_of(d.row, d.captured_model);
    let entry = deps
        .prices
        .model_for(price, d.row, provider, &model, req.priced_at)
        .ok_or(fail("cost", PRICE_MISSING))?;
    let ctx = PricingContext {
        at: deps.clock.now(),
        explicit_cache: false,
        price_version: *price,
    };
    let prices = &entry.lowered.prices;
    let adjustments = &entry.lowered.adjustments;
    let billed = match &req.body {
        FrozenBody::Embeddings(_) => BilledUnits::of(&Usage::estimated()).input_tokens(),
        _ => BilledUnits::of(&Usage::estimated())
            .input_tokens()
            .output_tokens(),
    };
    require_prices(prices, adjustments, &billed, &ctx)?;
    let (input, output) = token_bounds(deps, rules, req, &entry.capabilities)?;
    let inputs = BoundInputs {
        input_tokens: Some(input),
        output_cap: Some(output),
        n: req.n,
        streaming: req.streaming,
        ..BoundInputs::default()
    };
    let usage = token_bound_usage(prices, adjustments, &inputs, &Usage::estimated(), &ctx)?;
    price_upper_bound(prices, adjustments, &usage, &ctx)
}

/// The bound of a rerank, image generation, speech or transcription call: its units priced at the
/// model's rates.
pub(crate) fn media_bound(
    deps: &GoogleDeps,
    provider: &ProviderId,
    d: &DeploymentView<'_>,
    body: &MediaBody,
    price: &PriceVersion,
    priced_at: jiff::Timestamp,
) -> Result<UpperBound, Unboundable> {
    let model = upstream_model_of(d.row, d.captured_model);
    let entry = deps
        .prices
        .model_for(price, d.row, provider, &model, priced_at)
        .ok_or(fail("cost", PRICE_MISSING))?;
    let prices = &entry.lowered.prices;
    let adjustments = &entry.lowered.adjustments;
    let ctx = PricingContext {
        at: deps.clock.now(),
        explicit_cache: false,
        price_version: *price,
    };
    // Ruling 118: the unit's price before any fact of the request is read.
    let priced = |unit: ServiceUnit| {
        require_prices(
            prices,
            adjustments,
            &BilledUnits::of(&Usage::estimated()).service(unit),
            &ctx,
        )
    };
    let usage = match body {
        MediaBody::Rerank(request) if rerank::serves(&model) => {
            priced(ServiceUnit::RerankQueries)?;
            rerank::usage(rerank::billed_queries(request))
        }
        MediaBody::ImageGeneration(_) | MediaBody::ImageEdit(_) if images::serves(&model) => {
            let inputs = bound_inputs(body);
            let unit = image_service_unit(prices, &inputs)?;
            priced(unit.clone())?;
            let mut usage = Usage {
                requests: 1,
                ..Usage::estimated()
            };
            usage
                .service
                .insert(unit, unit_upper_bound(BoundUnit::ImageCount, &inputs)?);
            usage
        }
        MediaBody::Speech(request) if audio::serves_gemini_speech(&model) => {
            audio::gemini_speech_bound(request)
        }
        MediaBody::Speech(_) if audio::serves_speech(&model) => {
            priced(ServiceUnit::TtsCharacters)?;
            audio_bound(ServiceUnit::TtsCharacters, BoundUnit::TtsCharacters, body)?
        }
        MediaBody::Transcription(_) if audio::serves_transcription(&model) => {
            priced(ServiceUnit::AudioInSeconds)?;
            audio_bound(ServiceUnit::AudioInSeconds, BoundUnit::AudioInSeconds, body)?
        }
        _ => return Err(fail("media", "protocol_not_served")),
    };
    price_upper_bound(prices, adjustments, &usage, &ctx)
}

/// The usage bound of a speech or transcription call: one request and its metered unit.
fn audio_bound(
    service: ServiceUnit,
    unit: BoundUnit,
    body: &MediaBody,
) -> Result<Usage, Unboundable> {
    let mut usage = Usage {
        requests: 1,
        ..Usage::estimated()
    };
    usage
        .service
        .insert(service, unit_upper_bound(unit, &bound_inputs(body))?);
    Ok(usage)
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
            tracing::debug!(param = %unsupported.name, "google_parameter_refused");
            refused(UpstreamErrorClass::BadRequest)
        })
}

/// The names of the fields a request sets, with its unknown ones.
pub(crate) fn set_names<'a>(
    fields: &[(&str, bool)],
    extra: impl Iterator<Item = &'a String>,
) -> Vec<String> {
    fields
        .iter()
        .filter(|(_, set)| *set)
        .map(|(name, _)| (*name).to_owned())
        .chain(extra.cloned())
        .collect()
}

/// The names of the parameters a Claude `messages` request sets, for the parameter matrix.
pub(crate) fn messages_params(req: &messages::Request) -> Vec<String> {
    [
        ("system", req.system.is_some()),
        ("metadata", req.metadata.is_some()),
        ("stop_sequences", req.stop_sequences.is_some()),
        ("stream", req.stream.is_some()),
        ("temperature", req.temperature.is_some()),
        ("top_k", req.top_k.is_some()),
        ("top_p", req.top_p.is_some()),
        ("tool_choice", req.tool_choice.is_some()),
        ("tools", req.tools.is_some()),
        ("thinking", req.thinking.is_some()),
        ("output_config", req.output_config.is_some()),
        ("service_tier", req.service_tier.is_some()),
        ("container", req.container.is_some()),
        ("mcp_servers", req.mcp_servers.is_some()),
        ("context_management", req.context_management.is_some()),
        ("cache_control", req.cache_control.is_some()),
        ("inference_geo", req.inference_geo.is_some()),
        ("speed", req.speed.is_some()),
        ("diagnostics", req.diagnostics.is_some()),
    ]
    .into_iter()
    .filter(|(_, set)| *set)
    .map(|(name, _)| name.to_owned())
    .chain(req.extra.keys().cloned())
    .collect()
}

/// Gemini with its endpoint families, Vertex AI and the Vertex AI Agent Engine.
pub fn all(
    deps: GoogleDeps,
    native: GoogleNativeDeps,
    betas: Arc<dyn litellm_ports::provider::BetaPlacements>,
) -> Vec<litellm_ports::provider::ProviderPorts> {
    vec![
        gemini::GeminiAdapter::new(deps.clone())
            .ports()
            .join(GoogleAdapter::new(native).ports()),
        agent_engine::AgentEngineAdapter::new(vertex::VertexAdapter::new(deps.clone())).ports(),
        vertex::VertexAdapter::new(deps).with_betas(betas).ports(),
    ]
}
