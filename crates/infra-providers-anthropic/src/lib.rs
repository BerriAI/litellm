#![deny(warnings)]
#![forbid(unsafe_code)]
//! `AnthropicAdapter`: Anthropic's Messages API (design §7.3.8 #4, D14). Messages is native, Chat
//! is converted inside the adapter, token counting is the free `count_tokens` endpoint. Usage is
//! the upstream's own and is read from `message_start` (input and cache counts) and the
//! cumulative `message_delta` (design §7.3.8 matrix, [A7]). `max_tokens` is required by the API,
//! so a Chat call without a cap is sent the deployment's default or refused before anything is
//! sent. Every request goes through `Transport` (§8.14). Thinking signatures and cache control
//! pass through byte for byte; the pipeline wraps and unwraps their provenance (§8.15).

mod batches;
mod chat;
mod count_tokens;
mod files;
mod messages;
mod skills;

pub use skills::{SkillsAdapter, SkillsDeps};

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::header::{ACCEPT, CONTENT_TYPE};
use http::{HeaderMap, HeaderName, HeaderValue, Method};
use litellm_domain::catalog::beta_headers::Placement;
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BoundInputs, Unboundable, UpperBound, apply_estimate_margin, output_cap, price_upper_bound,
    token_bound_usage,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_http::{HttpClients, OutboundResponse, UrlPolicy};
use litellm_infra_providers_core::deadline::{attempt_deadline, complete_by};
use litellm_infra_providers_core::error::{ErrorRule, classify, transport_error};
use litellm_infra_providers_core::retry_after::retry_after;
use litellm_infra_providers_core::transport::{PodRoute, Transport};
use litellm_ports::clock::Clock;
use litellm_ports::provider::{
    BetaPlacements, Call, CallResult, Capabilities, ChatProvider, CostBoundProvider,
    CountTokensProvider, DeploymentView, FrozenBody, FrozenRequest, MessagesProvider, ParamMatrix,
    PriceLookup, Protocol, ProtocolSet, Provider, ProviderId, ProviderPorts, ResolvedCredentials,
    UpstreamError, upstream_model_of,
};
use litellm_protocol::{chat as chat_wire, messages as messages_wire};
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::Url;

pub const PROVIDER_ID: &str = "anthropic";
/// The `anthropic-version` a deployment without an `anthropic_version` parameter sends.
pub const DEFAULT_API_VERSION: &str = "2023-06-01";
/// Deployment parameter: the `anthropic-version` the deployment sends, `YYYY-MM-DD`. It is never
/// taken from a client header.
pub const PARAM_ANTHROPIC_VERSION: &str = "anthropic_version";
/// The first dated `anthropic-version` that removed `temperature`, `top_p` and `top_k`.
const FIRST_VERSION_WITHOUT_SAMPLING: &str = "2026-10-21";
const SAMPLING_PARAMS: [&str; 3] = ["temperature", "top_p", "top_k"];
/// Largest non-streaming response body read.
pub const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
/// Largest error body read for classification.
pub const MAX_ERROR_BYTES: usize = 64 * 1024;
/// Deployment parameter: the output cap a Chat call without one is sent.
pub const PARAM_DEFAULT_MAX_TOKENS: &str = "default_max_tokens";
/// Deployment parameter: comma separated `anthropic-beta` values the deployment asks for; only
/// those on the bootstrap allowlist are sent.
pub const PARAM_ANTHROPIC_BETA: &str = "anthropic_beta";
const JSON: &str = "application/json";
const EVENT_STREAM: &str = "text/event-stream";
const VERSION_HEADER: &str = "anthropic-version";
const BETA_HEADER: &str = "anthropic-beta";
const API_KEY_HEADER: &str = "x-api-key";
const OAUTH_TOKEN_PREFIX: &str = "sk-ant-oat";
const BEARER_PREFIX: &str = "Bearer ";
const V1_SUFFIX: &str = "/v1";
/// Statuses the adapter's contract declares as not billed before the commit point (§7.3.8
/// matrix, [A8]).
const PROVEN_ZERO: [u16; 8] = [400, 401, 402, 403, 404, 409, 413, 429];
/// Substrings of a 400 body that say the input does not fit the model's context.
const CONTEXT_WINDOW_MARKERS: [&str; 2] = ["prompt is too long", "exceed context limit"];

/// The `anthropic-beta` values the gateway may send, set in the bootstrap configuration (design
/// §3). Any other value a deployment or a client asks for is dropped. With a catalog attached
/// (design §8.23.19) a value must also be accepted by the active beta header catalog, which can
/// map it to another name; the catalog narrows what the allowlist lets through and never widens
/// it.
#[derive(Debug, Clone, Default)]
pub struct BetaPolicy {
    allowed: BTreeSet<String>,
    catalog: Option<Arc<dyn BetaPlacements>>,
}

impl BetaPolicy {
    pub fn new(allowed: impl IntoIterator<Item = String>) -> BetaPolicy {
        BetaPolicy {
            allowed: allowed.into_iter().collect(),
            catalog: None,
        }
    }

    /// This policy with the beta header catalog the values are placed by.
    pub fn with_catalog(mut self, catalog: Arc<dyn BetaPlacements>) -> BetaPolicy {
        self.catalog = Some(catalog);
        self
    }

    /// The name `beta` is sent under, `None` when the catalog strips it.
    fn placed(&self, beta: &str) -> Option<String> {
        let Some(catalog) = &self.catalog else {
            return Some(beta.to_owned());
        };
        match catalog.placement(PROVIDER_ID, beta) {
            Placement::Strip => None,
            Placement::Mapped(name) => Some(name),
            Placement::Header | Placement::Body => Some(beta.to_owned()),
        }
    }

    /// The header value for the comma separated `requested` betas: the allowed ones, once each and
    /// in sorted order; `None` when none is allowed.
    pub fn header(&self, requested: &str) -> Option<HeaderValue> {
        let kept: BTreeSet<String> = requested
            .split(',')
            .map(str::trim)
            .filter(|beta| self.allowed.contains(*beta))
            .filter_map(|beta| self.placed(beta))
            .collect();
        if kept.is_empty() {
            return None;
        }
        HeaderValue::from_str(&kept.into_iter().collect::<Vec<_>>().join(",")).ok()
    }
}

/// What every adapter of one gateway shares.
#[derive(Clone)]
pub struct AnthropicDeps {
    pub http: HttpClients,
    /// The URL policy of gateway-wide deployments (E-T5-1 ⑦); an organization's deployment
    /// reaches public addresses only.
    pub global_policy: UrlPolicy,
    pub prices: Arc<dyn PriceLookup>,
    pub clock: Arc<dyn Clock>,
    pub betas: BetaPolicy,
    /// `cost_bound.estimate_margin_permille` (E-T10-1 ①), applied to a counted input.
    pub estimate_margin_permille: u32,
}

pub struct AnthropicAdapter {
    deps: AnthropicDeps,
    rules: Vec<ErrorRule>,
}

impl AnthropicAdapter {
    pub fn new(deps: AnthropicDeps) -> AnthropicAdapter {
        let rules = CONTEXT_WINDOW_MARKERS
            .iter()
            .map(|marker| ErrorRule {
                status: Some(400),
                body_contains: (*marker).to_owned(),
                class: UpstreamErrorClass::ContextWindow,
            })
            .collect();
        AnthropicAdapter { deps, rules }
    }

    /// Every port the adapter serves natively: Messages, Chat and `count_tokens`. Responses calls
    /// reach it through the pipeline's bridges.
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

    /// The credentials of `key`: an OAuth access token is a bearer, any other key is `x-api-key`.
    pub fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        let raw = key.expose().trim();
        if raw.is_empty() {
            return None;
        }
        let token = raw.strip_prefix(BEARER_PREFIX).unwrap_or(raw);
        Some(if token.starts_with(OAUTH_TOKEN_PREFIX) {
            ResolvedCredentials::Header {
                name: http::header::AUTHORIZATION,
                value: SecretValue::new(format!("{BEARER_PREFIX}{token}")),
            }
        } else {
            ResolvedCredentials::Header {
                name: HeaderName::from_static(API_KEY_HEADER),
                value: SecretValue::new(raw.to_owned()),
            }
        })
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

pub(crate) fn after_send(err: &litellm_infra_http::HttpError) -> UpstreamError {
    UpstreamError {
        sent: true,
        ..transport_error(err)
    }
}

/// A request the gateway cannot express to Anthropic: the tenant's `BadRequest`.
pub(crate) fn unexpressible(what: &'static str) -> UpstreamError {
    tracing::debug!(what, "anthropic_request_not_expressible");
    refused(UpstreamErrorClass::BadRequest)
}

/// What one attempt needs besides the request body.
pub(crate) struct Attempt<'a> {
    pub(crate) deployment: &'a DeploymentView<'a>,
    credentials: &'a ResolvedCredentials,
    pub(crate) timeouts: Timeouts,
    pub(crate) request_budget: Instant,
    route: PodRoute<'a>,
    client_beta: Option<String>,
}

impl<'a> Attempt<'a> {
    pub(crate) fn of<R>(call: &Call<'a, R>) -> Attempt<'a> {
        Attempt {
            deployment: call.deployment,
            credentials: call.credentials,
            timeouts: call.timeouts,
            request_budget: call.request_budget,
            route: PodRoute::of(call),
            client_beta: call.client_headers.anthropic_beta.clone(),
        }
    }
}

pub(crate) struct Outbound {
    pub(crate) transport: Transport,
    pub(crate) request: http::Request<Bytes>,
}

fn endpoint(base: &Url, path: &str) -> Url {
    let mut url = base.clone();
    let root = base.path().trim_end_matches('/');
    let root = root.strip_suffix(V1_SUFFIX).unwrap_or(root);
    url.set_path(&format!("{root}{path}"));
    url
}

fn authorize(
    headers: &mut HeaderMap,
    credentials: &ResolvedCredentials,
) -> Result<(), UpstreamError> {
    match credentials {
        ResolvedCredentials::Header { name, value } => {
            let mut value = HeaderValue::from_str(value.expose())
                .map_err(|_| refused(UpstreamErrorClass::Auth))?;
            value.set_sensitive(true);
            headers.insert(name.clone(), value);
            Ok(())
        }
        _ => Err(refused(UpstreamErrorClass::Auth)),
    }
}

#[derive(Deserialize)]
struct ErrorEnvelope {
    #[serde(default)]
    error: Option<ErrorDetail>,
}

#[derive(Deserialize)]
struct ErrorDetail {
    #[serde(default, rename = "type")]
    kind: Option<String>,
}

/// The deployment's own betas, plus the client's when the deployment lists the header in
/// `forward_headers`; the bootstrap allowlist still filters the union.
fn requested_betas(attempt: &Attempt<'_>) -> String {
    let own = attempt
        .deployment
        .provider_params
        .get(PARAM_ANTHROPIC_BETA)
        .map_or("", String::as_str);
    let forwarded = attempt
        .deployment
        .row
        .params
        .forward_headers
        .contains(BETA_HEADER);
    match (&attempt.client_beta, forwarded) {
        (Some(client), true) => format!("{own},{client}"),
        _ => own.to_owned(),
    }
}

impl AnthropicAdapter {
    pub(crate) fn post<B: Serialize>(
        &self,
        attempt: &Attempt<'_>,
        path: &str,
        body: &B,
        accept: &'static str,
    ) -> Result<Outbound, UpstreamError> {
        let bytes = serde_json::to_vec(body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let url = endpoint(attempt.deployment.base_url, path);
        let mut headers = HeaderMap::new();
        headers.insert(ACCEPT, HeaderValue::from_static(accept));
        headers.insert(CONTENT_TYPE, HeaderValue::from_static(JSON));
        headers.insert(
            HeaderName::from_static(VERSION_HEADER),
            HeaderValue::from_str(api_version(attempt.deployment)?)
                .map_err(|_| refused(UpstreamErrorClass::Server))?,
        );
        let requested = requested_betas(attempt);
        if let Some(betas) = self.deps.betas.header(&requested) {
            headers.insert(HeaderName::from_static(BETA_HEADER), betas);
        }
        authorize(&mut headers, attempt.credentials)?;
        let mut request = http::Request::builder()
            .method(Method::POST)
            .uri(url.as_str())
            .body(Bytes::from(bytes))
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        *request.headers_mut() = headers;
        let transport = Transport::new(
            self.deps.http.clone(),
            self.deps.global_policy.clone(),
            attempt.deployment,
            attempt.route,
        )?;
        Ok(Outbound { transport, request })
    }

    /// The response when its status is 2xx, else its classified failure.
    pub(crate) async fn success(
        &self,
        response: OutboundResponse,
    ) -> Result<OutboundResponse, UpstreamError> {
        if response.status.is_success() {
            return Ok(response);
        }
        let status = response.status.as_u16();
        let headers = response.headers.clone();
        let body = response
            .bytes_limited(MAX_ERROR_BYTES)
            .await
            .unwrap_or_default();
        let class = classify(status, &body, &self.rules);
        let provider_code = serde_json::from_slice::<ErrorEnvelope>(&body)
            .ok()
            .and_then(|envelope| envelope.error)
            .and_then(|detail| detail.kind);
        tracing::debug!(status, class = class.name(), "anthropic_upstream_error");
        Err(UpstreamError {
            class,
            status: Some(status),
            provider_code,
            retry_after: retry_after(&headers, &["retry-after"], self.deps.clock.now()),
            sent: true,
        })
    }

    /// One non-streaming exchange within `total_non_stream`: the body of a 2xx response.
    pub(crate) async fn exchange(
        &self,
        out: Outbound,
        attempt: &Attempt<'_>,
        max_bytes: usize,
    ) -> Result<Bytes, UpstreamError> {
        let deadline = attempt_deadline(
            Instant::now(),
            attempt.timeouts.total_non_stream,
            attempt.request_budget,
        );
        let timeouts = attempt.timeouts;
        let exchange = async {
            let sent = out.transport.send(out.request, &timeouts).await?;
            let response = self.success(sent.response).await?;
            response
                .bytes_limited(max_bytes)
                .await
                .map_err(|err| after_send(&err))
        };
        complete_by(exchange, deadline).await
    }
}

impl Provider for AnthropicAdapter {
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
        let native = ProtocolSet::EMPTY
            .with(Protocol::Messages)
            .with(Protocol::Chat);
        Capabilities {
            native,
            params: param_matrix(d),
            usage_source: native
                .iter()
                .map(|protocol| (protocol, UsageSource::Upstream))
                .collect(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: true,
            assistant_prefill: true,
        }
    }

    fn proven_zero_statuses(&self, _: &DeploymentView<'_>) -> BTreeSet<u16> {
        PROVEN_ZERO.into_iter().collect()
    }
}

/// Whether `version` is a `YYYY-MM-DD` date, the only shape the API versions take.
fn is_dated_version(version: &str) -> bool {
    let bytes = version.as_bytes();
    bytes.len() == 10
        && bytes.iter().enumerate().all(|(index, byte)| match index {
            4 | 7 => *byte == b'-',
            _ => byte.is_ascii_digit(),
        })
        && matches!(version[5..7].parse::<u8>(), Ok(1..=12))
        && matches!(version[8..10].parse::<u8>(), Ok(1..=31))
}

/// The `anthropic-version` the deployment sends: its `anthropic_version` parameter, else the
/// default. A value that is not a date is a misconfiguration and is refused before anything is
/// sent; a client header never reaches this value.
pub(crate) fn api_version<'a>(d: &DeploymentView<'a>) -> Result<&'a str, UpstreamError> {
    let Some(version) = d.provider_params.get(PARAM_ANTHROPIC_VERSION) else {
        return Ok(DEFAULT_API_VERSION);
    };
    if !is_dated_version(version) {
        tracing::error!(deployment = %d.row.id, "anthropic_version_invalid");
        return Err(refused(UpstreamErrorClass::Server));
    }
    Ok(version)
}

/// Whether the deployment's version is one that removed the sampling parameters. An invalid
/// version removes nothing here; the call itself is refused by `api_version`.
fn removes_sampling_params(d: &DeploymentView<'_>) -> bool {
    api_version(d).is_ok_and(|version| version >= FIRST_VERSION_WITHOUT_SAMPLING)
}

/// The matrix of the protocol the deployment names, Messages by default. A version that removed
/// the sampling parameters takes them out, so the deployment's `unsupported_params` policy drops
/// or refuses them before any upstream call.
fn param_matrix(d: &DeploymentView<'_>) -> ParamMatrix {
    let mut matrix = if d.row.protocol.as_deref() == Some("chat") {
        chat::matrix()
    } else {
        ParamMatrix {
            supported: messages_wire::Request::KNOWN_FIELDS
                .iter()
                .map(|name| (*name).to_owned())
                .collect(),
        }
    };
    if removes_sampling_params(d) {
        for name in SAMPLING_PARAMS {
            matrix.supported.remove(name);
        }
    }
    matrix
}

/// The output cap a Chat call without one is sent.
pub(crate) fn default_max_tokens(d: &DeploymentView<'_>) -> Option<u64> {
    d.provider_params
        .get(PARAM_DEFAULT_MAX_TOKENS)
        .and_then(|raw| raw.parse::<u64>().ok())
}

// ---------------------------------------------------------------------------------------------
// The cost bound
// ---------------------------------------------------------------------------------------------

const fn fail(unit: &'static str, reason: &'static str) -> Unboundable {
    Unboundable { unit, reason }
}

/// Source types that count_tokens cannot read: the image or document is fetched by the upstream.
const REMOTE_SOURCES: [&str; 2] = ["url", "file"];

/// Whether `value` holds an Anthropic image or document block whose bytes the upstream fetches.
fn has_remote_source(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            map.get("source")
                .and_then(|source| source.get("type"))
                .and_then(Value::as_str)
                .is_some_and(|kind| REMOTE_SOURCES.contains(&kind))
                || map.values().any(has_remote_source)
        }
        Value::Array(items) => items.iter().any(has_remote_source),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => false,
    }
}

/// Whether a Chat content part names media by a URL or a stored file instead of inline bytes.
fn chat_part_is_remote(part: &Value) -> bool {
    let inline = |url: Option<&str>| url.is_some_and(|url| url.starts_with("data:"));
    match part.get("type").and_then(Value::as_str) {
        Some("image_url" | "video_url") => {
            let media = part.get("image_url").or_else(|| part.get("video_url"));
            let url = media.and_then(|media| media.as_str().or_else(|| media.get("url")?.as_str()));
            !inline(url)
        }
        Some("file") => part
            .get("file")
            .is_some_and(|file| file.get("file_id").is_some()),
        Some("document") => has_remote_source(part),
        _ => false,
    }
}

/// `remote(raw)`; content that does not parse counts as remote, so the context window stands in
/// for it.
fn raw_has(raw: &serde_json::value::RawValue, remote: impl Fn(&Value) -> bool) -> bool {
    match serde_json::from_str::<Value>(raw.get()) {
        Ok(value) => remote(&value),
        Err(_) => true,
    }
}

/// Content the upstream resolves itself, which count_tokens refuses.
fn has_remote_content(body: &FrozenBody) -> bool {
    match body {
        FrozenBody::Messages(request) => request
            .messages
            .iter()
            .any(|message| raw_has(&message.content, has_remote_source)),
        FrozenBody::Chat(request) => request.messages.iter().any(|message| {
            message.content.value().is_some_and(|raw| {
                raw_has(raw, |value| {
                    value
                        .as_array()
                        .is_some_and(|parts| parts.iter().any(chat_part_is_remote))
                })
            })
        }),
        _ => true,
    }
}

/// A billed feature the bound cannot price: server tools, MCP connectors, containers and
/// non-standard speed (§7.3.8 matrix, [A5][A6]).
fn unpriced_feature(request: &messages_wire::Request) -> Option<Unboundable> {
    if request.tools.iter().flatten().any(|tool| !tool.is_custom()) {
        return Some(fail("server_tool_calls", "unbounded"));
    }
    if request.mcp_servers.is_some() {
        return Some(fail("server_tool_calls", "mcp_unbounded"));
    }
    if request.container.is_some() {
        return Some(fail("server_tool_calls", "container_unbounded"));
    }
    request
        .speed
        .as_deref()
        .filter(|speed| *speed != "standard")
        .map(|_| fail("speed", "unpriced"))
}

fn chat_has_server_tools(request: &chat_wire::Request) -> bool {
    request
        .tools
        .iter()
        .flatten()
        .any(|tool| tool.kind != "function")
        || request.web_search_options.is_some()
}

fn requested_cap(body: &FrozenBody, d: &DeploymentView<'_>) -> Result<Option<u64>, Unboundable> {
    match body {
        FrozenBody::Messages(request) => Ok(Some(request.max_tokens)),
        FrozenBody::Chat(request) => Ok(request
            .max_completion_tokens
            .or(request.max_tokens)
            .or_else(|| default_max_tokens(d))),
        _ => Err(fail("output_text", "protocol_not_served")),
    }
}

impl AnthropicAdapter {
    /// The counted input widened by the margin, else the catalog context window. Input the
    /// upstream resolves itself is not counted, so the window stands in for it.
    fn input_bound(&self, req: &FrozenRequest, window: Option<u64>) -> Result<u64, Unboundable> {
        let counted = match req.input_tokens {
            Some(tokens) if !has_remote_content(&req.body) => Some(apply_estimate_margin(
                tokens,
                self.deps.estimate_margin_permille,
            )?),
            _ => None,
        };
        match (counted, window) {
            (Some(counted), Some(window)) => Ok(counted.min(window)),
            (Some(counted), None) => Ok(counted),
            (None, Some(window)) => Ok(window),
            (None, None) => Err(fail("input_uncached", "missing_input")),
        }
    }
}

impl CostBoundProvider for AnthropicAdapter {
    /// §7.3.8: input is the counted tokens with the safety margin, else the context window;
    /// output is the cap the call sends (thinking is inside it), at the catalog price; server
    /// tools, MCP connectors, containers and fast mode cannot be bounded.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        let model = upstream_model_of(d.row, d.captured_model);
        let entry = self
            .deps
            .prices
            .model_for(price, d.row, &self.id(), &model, req.priced_at)
            .ok_or(fail("cost", "price_missing"))?;
        let caps = &entry.capabilities;
        match &req.body {
            FrozenBody::Messages(request) => {
                if let Some(unbounded) = unpriced_feature(request) {
                    return Err(unbounded);
                }
            }
            FrozenBody::Chat(request) if chat_has_server_tools(request) => {
                return Err(fail("server_tool_calls", "unbounded"));
            }
            _ => {}
        }
        let output = output_cap(requested_cap(&req.body, d)?, None, caps.max_output_tokens)?;
        let inputs = BoundInputs {
            input_tokens: Some(self.input_bound(req, caps.max_input_tokens)?),
            output_cap: Some(output),
            n: req.n.max(1),
            streaming: req.streaming,
            ..BoundInputs::default()
        };
        let ctx = PricingContext {
            at: self.deps.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        let prices = &entry.lowered.prices;
        let adjustments = &entry.lowered.adjustments;
        let usage = token_bound_usage(prices, adjustments, &inputs, &Usage::estimated(), &ctx)?;
        price_upper_bound(prices, adjustments, &usage, &ctx)
    }
}

impl MessagesProvider for AnthropicAdapter {
    fn messages<'a>(
        &'a self,
        call: Call<'a, messages_wire::Request>,
    ) -> CallResult<'a, messages_wire::Response, messages_wire::StreamEvent> {
        Box::pin(self.messages_call(call))
    }
}

impl ChatProvider for AnthropicAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat_wire::Request>,
    ) -> CallResult<'a, chat_wire::Response, chat_wire::Chunk> {
        Box::pin(self.chat_call(call))
    }
}

impl CountTokensProvider for AnthropicAdapter {
    fn count_tokens<'a>(
        &'a self,
        call: Call<'a, messages_wire::CountTokensRequest>,
    ) -> BoxFuture<'a, Result<messages_wire::CountTokensResponse, UpstreamError>> {
        Box::pin(self.count_tokens_call(call))
    }
}

/// Messages and the skills endpoints.
pub fn all(deps: AnthropicDeps, skills: SkillsDeps) -> Vec<ProviderPorts> {
    vec![
        AnthropicAdapter::new(deps)
            .ports()
            .join(SkillsAdapter::new(skills).ports()),
    ]
}
