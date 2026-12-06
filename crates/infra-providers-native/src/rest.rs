//! The shared part of the native adapters whose upstream takes one prompt and answers one text
//! (design §7.3.8, §7.5.1 R2): the transport plumbing, the chat and text-completion ports over a
//! `Backend`, the response objects and the cost bound. A backend only says how one prompt becomes
//! one upstream exchange. Streaming is not offered: a streaming call is refused before anything is
//! sent. Usage is the gateway's estimate, none of these upstreams reports token counts.

use std::sync::Arc;
use std::time::{Instant, SystemTime};

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::header::{ACCEPT, CONTENT_TYPE};
use http::{HeaderMap, HeaderName, HeaderValue, Method};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BilledUnits, BoundInputs, PRICE_MISSING, Unboundable, UpperBound, output_cap,
    price_upper_bound, require_prices, token_bound_usage,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_http::{HttpClients, OutboundResponse, TlsProfile, TrustRoots, UrlPolicy};
use litellm_infra_providers_core::deadline::{attempt_deadline, complete_by};
use litellm_infra_providers_core::error::{classify, transport_error};
use litellm_infra_providers_core::retry_after::retry_after;
use litellm_infra_providers_core::transport::{PodRoute, Transport};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::provider::{
    Call, CallResult, Capabilities, ChatProvider, CompletionProvider, CostBoundProvider,
    DeploymentView, FrozenBody, FrozenRequest, Outcome, ParamMatrix, PriceLookup, Protocol,
    ProtocolSet, Provider, ProviderId, ProviderPorts, ResolvedCredentials, UpstreamError,
    upstream_model_of,
};
use litellm_protocol::{Extra, Nullable, chat, completions};
use litellm_util::secret::SecretValue;
use serde_json::Value;
use url::Url;

use crate::prompt::render;

/// Largest response body read.
pub const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
/// Largest error body read for classification.
pub const MAX_ERROR_BYTES: usize = 64 * 1024;
/// The public tokenizer that estimates these providers' input (D33).
pub const TOKENIZER: &str = "cl100k_base";
/// Deployment parameter: the output cap used when a call carries none.
pub const PARAM_DEFAULT_MAX_TOKENS: &str = "default_max_tokens";
const REASONING: &str = "reasoning";
const OBJECT_COMPLETION: &str = "chat.completion";
const OBJECT_TEXT: &str = "text_completion";
const ASSISTANT: &str = "assistant";
const GATEWAY_LEVEL: [&str; 5] = [
    "stream_options",
    "user",
    "store",
    "metadata",
    "service_tier",
];

/// Whether an address the upstream named may be fetched for a call on a deployment at `base`: `http`
/// or `https` only, never `http` where the deployment is `https` (no downgrade), and no userinfo.
pub fn vendor_url_allowed(url: &Url, base: &Url) -> bool {
    let downgrade = url.scheme() != "https" && base.scheme() == "https";
    matches!(url.scheme(), "http" | "https")
        && !downgrade
        && url.username().is_empty()
        && url.password().is_none()
}
/// What every adapter of one gateway shares.
#[derive(Clone)]
pub struct RestDeps {
    pub http: HttpClients,
    pub global_policy: UrlPolicy,
    pub prices: Arc<dyn PriceLookup>,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
}

/// A failure before anything was sent.
pub fn refused(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

pub fn sent_failure(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        sent: true,
        ..refused(class)
    }
}

/// The upstream answered with bytes that are not the protocol's shape.
pub fn malformed() -> UpstreamError {
    sent_failure(UpstreamErrorClass::Server)
}

/// A request the gateway cannot express to the upstream; the tenant's `BadRequest`.
pub fn unexpressible(adapter: &'static str, what: &'static str) -> UpstreamError {
    tracing::debug!(adapter, what, "request_not_expressible");
    refused(UpstreamErrorClass::BadRequest)
}

/// What one attempt needs besides the request body.
pub struct Attempt<'a> {
    pub deployment: &'a DeploymentView<'a>,
    pub credentials: &'a ResolvedCredentials,
    pub timeouts: Timeouts,
    pub request_budget: Instant,
    /// Extra trust roots for the deployment's origin, from `Backend::trust_roots`.
    pub trust_roots: Option<Arc<TrustRoots>>,
    route: PodRoute<'a>,
}

impl<'a> Attempt<'a> {
    pub(crate) fn of<R>(call: &Call<'a, R>) -> Attempt<'a> {
        Attempt {
            deployment: call.deployment,
            credentials: call.credentials,
            timeouts: call.timeouts,
            request_budget: call.request_budget,
            trust_roots: None,
            route: PodRoute::of(call),
        }
    }

    /// An attempt outside a call (reading or deleting a resource the gateway bound): the default
    /// timeouts, a budget of one `total_non_stream` window and the first pod route.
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
            trust_roots: None,
            route: PodRoute {
                session: None,
                attempt_index: 0,
            },
        }
    }

    /// The end of the attempt's `total_non_stream` window.
    pub fn deadline(&self) -> Instant {
        attempt_deadline(
            Instant::now(),
            self.timeouts.total_non_stream,
            self.request_budget,
        )
    }
}

/// `base` with `segments` appended to its path, each percent-encoded as one segment. An empty or
/// dot segment could change the path and is the tenant's bad request.
pub fn model_url(base: &Url, segments: &[&str]) -> Result<Url, UpstreamError> {
    if segments
        .iter()
        .any(|segment| segment.is_empty() || *segment == "." || *segment == "..")
    {
        return Err(refused(UpstreamErrorClass::BadRequest));
    }
    let mut url = base.clone();
    url.path_segments_mut()
        .map_err(|()| refused(UpstreamErrorClass::Server))?
        .pop_if_empty()
        .extend(segments);
    Ok(url)
}

/// `base` with `path` appended to its own path.
pub fn endpoint(base: &Url, path: &str) -> Url {
    let mut url = base.clone();
    url.set_path(&format!("{}{path}", base.path().trim_end_matches('/')));
    url
}

fn authorize(
    headers: &mut HeaderMap,
    credentials: &ResolvedCredentials,
) -> Result<(), UpstreamError> {
    match credentials {
        ResolvedCredentials::None => Ok(()),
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

/// The header credential of an adapter that sends `value` under `name`.
pub fn header_credentials(name: &'static str, value: String) -> ResolvedCredentials {
    ResolvedCredentials::Header {
        name: HeaderName::from_static(name),
        value: SecretValue::new(value),
    }
}

/// One request to build: its body and the headers beside the credentials.
pub struct Request {
    pub method: Method,
    pub url: Url,
    pub content_type: Option<&'static str>,
    pub headers: Vec<(&'static str, String)>,
    pub body: Bytes,
}

/// How an AWS-signed request is scoped: the SigV4 service and the region of its credential scope.
pub struct Signing {
    pub service: &'static str,
    pub region: String,
}

/// The transport plumbing of one gateway's native REST adapters.
#[derive(Clone)]
pub struct Rest {
    deps: RestDeps,
}

impl Rest {
    pub fn new(deps: RestDeps) -> Rest {
        Rest { deps }
    }

    pub fn deps(&self) -> &RestDeps {
        &self.deps
    }

    /// One exchange: the body of a 2xx response, a failure classified otherwise. It is not bound
    /// by a deadline, the caller bounds the attempt (`Backend::generate`).
    pub async fn send(
        &self,
        attempt: &Attempt<'_>,
        request: Request,
        max_bytes: usize,
    ) -> Result<Bytes, UpstreamError> {
        self.send_signed(attempt, request, None, max_bytes).await
    }

    /// One exchange with an address the upstream named (a presigned upload, a result location).
    /// No credential of the call is sent and only the content type is: the address is the
    /// upstream's to name, not a place the gateway's credential may go. The address must
    /// be `http` or `https`, never `http` where the deployment is `https`, and carry no userinfo; the
    /// deployment's URL policy applies to its origin.
    pub async fn send_vendor(
        &self,
        attempt: &Attempt<'_>,
        request: Request,
        max_bytes: usize,
    ) -> Result<Bytes, UpstreamError> {
        let url = &request.url;
        if !vendor_url_allowed(url, attempt.deployment.base_url) {
            tracing::error!(deployment = %attempt.deployment.row.id, "native_vendor_url_refused");
            return Err(refused(UpstreamErrorClass::Server));
        }
        let mut headers = HeaderMap::new();
        if let Some(content_type) = request.content_type {
            headers.insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
        }
        let mut outgoing = http::Request::builder()
            .method(request.method)
            .uri(request.url.as_str())
            .body(request.body)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        *outgoing.headers_mut() = headers;
        let transport = Transport::for_vendor_url(
            self.deps.http.clone(),
            self.deps.global_policy.clone(),
            attempt.deployment,
            attempt.route.attempt_index,
            &request.url,
        )?;
        let sent = transport.send(outgoing, &attempt.timeouts).await?;
        let response = self.success(sent.response).await?;
        response
            .bytes_limited(max_bytes)
            .await
            .map_err(|err| UpstreamError {
                sent: true,
                ..transport_error(&err)
            })
    }

    /// `send_vendor` within the attempt's window.
    pub async fn exchange_vendor(
        &self,
        attempt: &Attempt<'_>,
        request: Request,
        max_bytes: usize,
    ) -> Result<Bytes, UpstreamError> {
        complete_by(
            self.send_vendor(attempt, request, max_bytes),
            attempt.deadline(),
        )
        .await
    }

    /// `send`, with the request signed by the call's AWS or OCI credentials when `signing` is given.
    /// AWS and OCI credentials without a `signing` scope are refused, so a signature is never made for a host the
    /// adapter did not scope.
    pub async fn send_signed(
        &self,
        attempt: &Attempt<'_>,
        request: Request,
        signing: Option<Signing>,
        max_bytes: usize,
    ) -> Result<Bytes, UpstreamError> {
        let mut headers = HeaderMap::new();
        headers.insert(ACCEPT, HeaderValue::from_static("application/json"));
        if let Some(content_type) = request.content_type {
            headers.insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
        }
        for (name, value) in request.headers {
            headers.insert(
                HeaderName::from_static(name),
                HeaderValue::from_str(&value).map_err(|_| refused(UpstreamErrorClass::Server))?,
            );
        }
        let (signer, oci) = match (&signing, attempt.credentials) {
            (Some(_), ResolvedCredentials::AwsSigV4(signer)) => (Some(signer), None),
            (Some(_), ResolvedCredentials::OciSignature(signer)) => (None, Some(signer)),
            _ => {
                authorize(&mut headers, attempt.credentials)?;
                (None, None)
            }
        };
        let mut outgoing = http::Request::builder()
            .method(request.method)
            .uri(request.url.as_str())
            .body(request.body)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        *outgoing.headers_mut() = headers;
        if let (Some(signer), Some(scope)) = (signer, &signing) {
            let at = SystemTime::from(self.deps.clock.now());
            signer
                .sign(&mut outgoing, scope.service, &scope.region, at)
                .await
                .map_err(|error| {
                    tracing::error!(%error, "native_request_signing_failed");
                    refused(UpstreamErrorClass::Auth)
                })?;
        }
        if let Some(signer) = oci {
            signer.sign(&mut outgoing).map_err(|error| {
                tracing::error!(%error, "native_request_signing_failed");
                refused(UpstreamErrorClass::Auth)
            })?;
        }
        let mut transport = Transport::new(
            self.deps.http.clone(),
            self.deps.global_policy.clone(),
            attempt.deployment,
            attempt.route,
        )?;
        if let Some(roots) = &attempt.trust_roots {
            transport = transport.with_tls(TlsProfile::ExtraRoots(Arc::clone(roots)));
        }
        let sent = transport.send(outgoing, &attempt.timeouts).await?;
        let response = self.success(sent.response).await?;
        response
            .bytes_limited(max_bytes)
            .await
            .map_err(|err| UpstreamError {
                sent: true,
                ..transport_error(&err)
            })
    }

    /// `send` within the attempt's window.
    pub async fn exchange(
        &self,
        attempt: &Attempt<'_>,
        request: Request,
        max_bytes: usize,
    ) -> Result<Bytes, UpstreamError> {
        complete_by(self.send(attempt, request, max_bytes), attempt.deadline()).await
    }

    /// `send_signed` within the attempt's window.
    pub async fn exchange_signed(
        &self,
        attempt: &Attempt<'_>,
        request: Request,
        signing: Signing,
        max_bytes: usize,
    ) -> Result<Bytes, UpstreamError> {
        complete_by(
            self.send_signed(attempt, request, Some(signing), max_bytes),
            attempt.deadline(),
        )
        .await
    }

    async fn success(&self, response: OutboundResponse) -> Result<OutboundResponse, UpstreamError> {
        if response.status.is_success() {
            return Ok(response);
        }
        let status = response.status.as_u16();
        let headers = response.headers.clone();
        let body = response
            .bytes_limited(MAX_ERROR_BYTES)
            .await
            .unwrap_or_default();
        let class = classify(status, &body, &[]);
        tracing::debug!(status, class = class.name(), "upstream_error");
        Err(UpstreamError {
            class,
            status: Some(status),
            provider_code: None,
            retry_after: retry_after(&headers, &["retry-after"], self.deps.clock.now()),
            sent: true,
        })
    }
}

/// What a backend sends of the call's sampling parameters, already past the support check.
pub struct Sampling<'a> {
    /// The output cap: the request's, else the deployment's default; `None` when neither names one.
    pub cap: Option<u64>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub stop: Vec<String>,
    pub seed: Option<u64>,
    /// The chat call's `response_format`; `None` for a text completion.
    pub response_format: Option<&'a chat::ResponseFormat>,
    pub extra: &'a Extra,
}

/// What a backend answered: the text and, for an upstream that reports them, the token counts
/// (input, output).
pub struct Generation {
    pub text: String,
    pub tokens: Option<(u64, u64)>,
    /// The upstream's finish reason; a plain stop when it names none.
    pub finish_reason: Option<&'static str>,
}

impl Generation {
    pub fn text(text: String) -> Generation {
        Generation {
            text,
            tokens: None,
            finish_reason: None,
        }
    }
}

/// One prompt to answer. `messages` is the chat the prompt was rendered from, empty for a text
/// completion.
pub struct Job<'a> {
    pub model: &'a str,
    pub prompt: &'a str,
    pub messages: &'a [chat::Message],
    pub sampling: Sampling<'a>,
}

/// How one prompt becomes one upstream exchange.
pub trait Backend: Send + Sync {
    fn id(&self) -> &'static str;

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials>;

    /// The OpenAI parameter names the backend forwards; any other the request carries is refused
    /// or dropped by the deployment's policy.
    fn supported(&self) -> &'static [&'static str];

    /// The parameter names forwarded for calls to `model`, a subset of `supported`; a backend
    /// whose models take different parameters narrows it.
    fn supported_for(&self, _model: &str) -> &'static [&'static str] {
        self.supported()
    }

    /// The backend answers chat calls (by the deployment's prompt template); text completion is
    /// always served.
    fn serves_chat(&self) -> bool {
        true
    }

    /// Text completion is served.
    fn serves_completions(&self) -> bool {
        true
    }

    /// A chat is rendered into a prompt by the deployment's template; a backend that takes the
    /// messages as they are says no.
    fn renders_prompt(&self) -> bool {
        true
    }

    /// The extra trust roots the deployment's origin is verified against, `None` for the platform
    /// roots alone.
    fn trust_roots(
        &self,
        _deployment: &DeploymentView<'_>,
    ) -> Result<Option<Arc<TrustRoots>>, UpstreamError> {
        Ok(None)
    }

    /// The upstream refuses a call without an output cap.
    fn requires_cap(&self) -> bool {
        false
    }

    /// The upstream is documented to enforce the cap it is sent.
    fn enforces_cap(&self) -> bool;

    /// The upstream reports token counts, which settle the call.
    fn reports_usage(&self) -> bool {
        false
    }

    /// The answer of the upstream, within `attempt.deadline()`.
    fn generate<'a>(
        &'a self,
        rest: &'a Rest,
        attempt: &'a Attempt<'a>,
        job: Job<'a>,
    ) -> BoxFuture<'a, Result<Generation, UpstreamError>>;
}

/// Chat and text completion over one `Backend`.
pub struct PromptAdapter {
    rest: Rest,
    backend: Arc<dyn Backend>,
}

pub(crate) fn present_params(
    named: &[(&'static str, bool)],
    extra: &Extra,
    n: Option<u32>,
) -> Vec<String> {
    named
        .iter()
        .filter(|(_, set)| *set)
        .map(|(name, _)| (*name).to_owned())
        .chain(extra.keys().cloned())
        .chain((n.is_some_and(|n| n != 1)).then(|| "n".to_owned()))
        .filter(|name| !GATEWAY_LEVEL.contains(&name.as_str()))
        .collect()
}

pub(crate) fn chat_params(req: &chat::Request) -> Vec<String> {
    present_params(
        &[
            ("temperature", req.temperature.is_some()),
            ("top_p", req.top_p.is_some()),
            ("max_tokens", req.max_tokens.is_some()),
            ("max_completion_tokens", req.max_completion_tokens.is_some()),
            ("stop", req.stop.is_some()),
            ("tools", req.tools.is_some()),
            ("tool_choice", req.tool_choice.is_some()),
            ("parallel_tool_calls", req.parallel_tool_calls.is_some()),
            ("response_format", req.response_format.is_some()),
            ("seed", req.seed.is_some()),
            ("reasoning_effort", req.reasoning_effort.is_some()),
            ("logprobs", req.logprobs.is_some()),
            ("top_logprobs", req.top_logprobs.is_some()),
            ("logit_bias", req.logit_bias.is_some()),
            ("presence_penalty", req.presence_penalty.is_some()),
            ("frequency_penalty", req.frequency_penalty.is_some()),
            ("modalities", req.modalities.is_some()),
            ("audio", req.audio.is_some()),
            ("prediction", req.prediction.is_some()),
            ("web_search_options", req.web_search_options.is_some()),
        ],
        &req.extra,
        req.n,
    )
}

pub(crate) fn completions_params(req: &completions::Request) -> Vec<String> {
    present_params(
        &[
            ("suffix", req.suffix.is_some()),
            ("max_tokens", req.max_tokens.is_some()),
            ("temperature", req.temperature.is_some()),
            ("top_p", req.top_p.is_some()),
            ("logprobs", req.logprobs.is_some()),
            ("echo", req.echo.is_some()),
            ("stop", req.stop.is_some()),
            ("presence_penalty", req.presence_penalty.is_some()),
            ("frequency_penalty", req.frequency_penalty.is_some()),
            ("best_of", req.best_of.is_some()),
            ("logit_bias", req.logit_bias.is_some()),
            ("seed", req.seed.is_some()),
        ],
        &req.extra,
        req.n,
    )
}

pub(crate) fn smaller(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

fn default_max_tokens(d: &DeploymentView<'_>) -> Option<u64> {
    d.provider_params
        .get(PARAM_DEFAULT_MAX_TOKENS)
        .and_then(|raw| raw.parse::<u64>().ok())
}

impl PromptAdapter {
    pub fn new(deps: RestDeps, backend: Arc<dyn Backend>) -> PromptAdapter {
        PromptAdapter {
            rest: Rest::new(deps),
            backend,
        }
    }

    /// Chat and text completion; every other protocol reaches the adapter through the pipeline's
    /// bridges.
    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: adapter
                .backend
                .serves_chat()
                .then(|| Arc::clone(&adapter) as Arc<dyn ChatProvider>),
            messages: None,
            responses: None,
            completions: adapter
                .backend
                .serves_completions()
                .then(|| Arc::clone(&adapter) as Arc<dyn CompletionProvider>),
            embeddings: None,
            count_tokens: None,
            models: None,
            families: litellm_ports::provider::FamilyPorts::default(),
            bound: adapter,
        }
    }

    fn matrix(&self) -> ParamMatrix {
        ParamMatrix {
            supported: self
                .backend
                .supported()
                .iter()
                .map(|name| (*name).to_owned())
                .collect(),
        }
    }

    fn check_params(
        &self,
        params: &[String],
        d: &DeploymentView<'_>,
        model: &str,
    ) -> Result<(), UpstreamError> {
        let names: Vec<&str> = params.iter().map(String::as_str).collect();
        let matrix = ParamMatrix {
            supported: self
                .backend
                .supported_for(model)
                .iter()
                .map(|name| (*name).to_owned())
                .collect(),
        };
        matrix
            .check(&names, d.row.params.unsupported_params)
            .map(drop)
            .map_err(|unsupported| {
                tracing::debug!(
                    adapter = self.backend.id(),
                    param = %unsupported.name,
                    "parameter_refused"
                );
                refused(UpstreamErrorClass::BadRequest)
            })
    }

    /// The cap a call sends: the request's, else the deployment's default.
    fn cap(
        &self,
        requested: Option<u64>,
        d: &DeploymentView<'_>,
    ) -> Result<Option<u64>, UpstreamError> {
        let cap = requested.or_else(|| default_max_tokens(d));
        if cap.is_none() && self.backend.requires_cap() {
            return Err(unexpressible(self.backend.id(), "call_without_output_cap"));
        }
        Ok(cap)
    }

    async fn answer(
        &self,
        attempt: Attempt<'_>,
        prompt: &str,
        messages: &[chat::Message],
        sampling: Sampling<'_>,
        model: &str,
    ) -> Result<(Generation, Meta), UpstreamError> {
        let attempt = Attempt {
            trust_roots: self.backend.trust_roots(attempt.deployment)?,
            ..attempt
        };
        let meta = Meta::new(self.rest.deps(), model);
        let job = Job {
            model,
            prompt,
            messages,
            sampling,
        };
        let generation = self.backend.generate(&self.rest, &attempt, job).await?;
        Ok((generation, meta))
    }

    async fn chat_call(
        &self,
        call: Call<'_, chat::Request>,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let id = self.backend.id();
        let d = call.deployment;
        if !self.backend.serves_chat() || call.request.stream == Some(true) {
            return Err(unexpressible(id, "chat_or_stream"));
        }
        let model = upstream_model_of(d.row, d.captured_model);
        self.check_params(&chat_params(&call.request), d, &model)?;
        let prompt = if self.backend.renders_prompt() {
            let template = d
                .row
                .params
                .prompt_template
                .as_ref()
                .ok_or_else(|| unexpressible(id, "chat_without_prompt_template"))?;
            render(template, &call.request.messages)
                .map_err(|_| unexpressible(id, "message_not_renderable"))?
        } else {
            String::new()
        };
        let requested = smaller(call.request.max_completion_tokens, call.request.max_tokens);
        let sampling = Sampling {
            cap: self.cap(requested, d)?,
            temperature: call.request.temperature,
            top_p: call.request.top_p,
            stop: stop_list(call.request.stop.as_ref()),
            seed: call.request.seed.and_then(|seed| u64::try_from(seed).ok()),
            response_format: call.request.response_format.as_ref(),
            extra: &call.request.extra,
        };
        let attempt = Attempt::of(&call);
        let (generation, meta) = self
            .answer(attempt, &prompt, &call.request.messages, sampling, &model)
            .await?;
        let (usage, wire) = usage_of(&generation);
        let finish = generation.finish_reason.unwrap_or("stop");
        Ok(Outcome::Complete(
            chat_response(generation.text, finish, wire, &meta),
            usage,
        ))
    }

    async fn complete_call(
        &self,
        call: Call<'_, completions::Request>,
    ) -> Result<Outcome<completions::Response, completions::Chunk>, UpstreamError> {
        let id = self.backend.id();
        let d = call.deployment;
        if call.request.stream == Some(true) {
            return Err(unexpressible(id, "stream"));
        }
        let model = upstream_model_of(d.row, d.captured_model);
        self.check_params(&completions_params(&call.request), d, &model)?;
        let prompt = match &call.request.prompt {
            completions::Prompt::Text(text) => text.as_str(),
            completions::Prompt::Texts(texts) if texts.len() == 1 => texts
                .first()
                .map(String::as_str)
                .ok_or_else(|| unexpressible(id, "prompt"))?,
            _ => return Err(unexpressible(id, "prompt")),
        };
        let sampling = Sampling {
            cap: self.cap(call.request.max_tokens, d)?,
            temperature: call.request.temperature,
            top_p: call.request.top_p,
            stop: stop_list(call.request.stop.as_ref()),
            seed: call.request.seed.and_then(|seed| u64::try_from(seed).ok()),
            response_format: None,
            extra: &call.request.extra,
        };
        let attempt = Attempt::of(&call);
        let (generation, meta) = self.answer(attempt, prompt, &[], sampling, &model).await?;
        let (usage, wire) = usage_of(&generation);
        Ok(Outcome::Complete(
            completion_response(generation.text, wire, &meta),
            usage,
        ))
    }
}

/// Facts of one response.
struct Meta {
    id: String,
    created: u64,
    model: String,
}

impl Meta {
    fn new(deps: &RestDeps, model: &str) -> Meta {
        Meta {
            id: deps.ids.ulid().to_string().to_lowercase(),
            created: u64::try_from(deps.clock.now().as_second()).unwrap_or_default(),
            model: model.to_owned(),
        }
    }
}

fn chat_response(
    text: String,
    finish_reason: &str,
    usage: Option<chat::Usage>,
    meta: &Meta,
) -> chat::Response {
    chat::Response {
        id: format!("chatcmpl-{}", meta.id),
        object: OBJECT_COMPLETION.to_owned(),
        created: meta.created,
        model: meta.model.clone(),
        choices: vec![chat::Choice {
            index: 0,
            message: chat::AssistantMessage {
                role: ASSISTANT.to_owned(),
                content: Nullable::Value(text),
                refusal: Nullable::Absent,
                tool_calls: None,
                reasoning_content: None,
                thinking_blocks: None,
                extra: Extra::new(),
            },
            finish_reason: Nullable::Value(finish_reason.to_owned()),
            logprobs: Nullable::Absent,
            extra: Extra::new(),
        }],
        usage: usage.map_or(Nullable::Absent, Nullable::Value),
        system_fingerprint: Nullable::Absent,
        service_tier: Nullable::Absent,
        extra: Extra::new(),
    }
}

fn completion_response(
    text: String,
    usage: Option<chat::Usage>,
    meta: &Meta,
) -> completions::Response {
    completions::Response {
        id: format!("cmpl-{}", meta.id),
        object: OBJECT_TEXT.to_owned(),
        created: meta.created,
        model: meta.model.clone(),
        usage,
        choices: vec![completions::Choice {
            text,
            index: 0,
            logprobs: Nullable::Absent,
            finish_reason: Nullable::Value("stop".to_owned()),
            extra: Extra::new(),
        }],
        system_fingerprint: Nullable::Absent,
        extra: Extra::new(),
    }
}

fn stop_list(stop: Option<&chat::Stop>) -> Vec<String> {
    match stop {
        None => Vec::new(),
        Some(chat::Stop::One(one)) => vec![one.clone()],
        Some(chat::Stop::Many(many)) => many.clone(),
    }
}

/// The usage the call settles with and the wire usage of its reply: the upstream's counts when it
/// gave them, else the gateway's estimate.
fn usage_of(generation: &Generation) -> (Usage, Option<chat::Usage>) {
    let Some((input, output)) = generation.tokens else {
        return (Usage::estimated(), None);
    };
    let usage = Usage {
        input_uncached: input,
        output_text: output,
        requests: 1,
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    };
    let wire = chat::Usage {
        prompt_tokens: Some(input),
        completion_tokens: Some(output),
        total_tokens: input.checked_add(output),
        ..chat::Usage::default()
    };
    (usage, Some(wire))
}

/// The JSON of a response body.
pub fn json_of(bytes: &[u8]) -> Result<Value, UpstreamError> {
    serde_json::from_slice(bytes).map_err(|_| malformed())
}

impl Provider for PromptAdapter {
    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        self.backend.credentials_for(key)
    }

    fn id(&self) -> ProviderId {
        ProviderId(self.backend.id().to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        let source = if self.backend.reports_usage() {
            UsageSource::Upstream
        } else {
            UsageSource::Estimated
        };
        let chat = if self.backend.serves_chat() {
            ProtocolSet::EMPTY.with(Protocol::Chat)
        } else {
            ProtocolSet::EMPTY
        };
        let native = if self.backend.serves_completions() {
            chat.with(Protocol::TextCompletion)
        } else {
            chat
        };
        Capabilities {
            native,
            params: self.matrix(),
            usage_source: native.iter().map(|protocol| (protocol, source)).collect(),
            max_batch: None,
            tokenizer: Some(TOKENIZER),
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl ChatProvider for PromptAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(self.chat_call(call))
    }
}

impl CompletionProvider for PromptAdapter {
    fn complete<'a>(
        &'a self,
        call: Call<'a, completions::Request>,
    ) -> CallResult<'a, completions::Response, completions::Chunk> {
        Box::pin(self.complete_call(call))
    }
}

const fn fail(unit: &'static str, reason: &'static str) -> Unboundable {
    Unboundable { unit, reason }
}

fn reasoning_requested(body: &FrozenBody) -> bool {
    match body {
        FrozenBody::Chat(body) => body
            .reasoning_effort
            .as_deref()
            .is_some_and(|effort| effort != "none"),
        _ => false,
    }
}

impl PromptAdapter {
    /// The output cap the request sends, which must not exceed the model's own limit.
    fn output_bound(
        &self,
        req: &FrozenRequest,
        max_output: Option<u64>,
        default_cap: Option<u64>,
    ) -> Result<u64, Unboundable> {
        let requested = match &req.body {
            FrozenBody::Chat(body) => smaller(body.max_completion_tokens, body.max_tokens),
            FrozenBody::Completions(body) => body.max_tokens,
            _ => return Err(fail("output_text", "protocol_not_served")),
        };
        let sent = requested.or(default_cap);
        if sent.zip(max_output).is_some_and(|(sent, max)| sent > max) {
            return Err(fail("output_text", "cap_above_model_limit"));
        }
        output_cap(sent, None, max_output)
    }
}

impl CostBoundProvider for PromptAdapter {
    /// Input is the catalog context window, output the cap the call sends, priced at the
    /// deployment's price. An upstream that is not documented to enforce the cap, or a reasoning
    /// model, cannot be bounded.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        let model = upstream_model_of(d.row, d.captured_model);
        let entry = self
            .rest
            .deps()
            .prices
            .model_for(price, d.row, &self.id(), &model, req.priced_at)
            .ok_or(fail("cost", PRICE_MISSING))?;
        let ctx = PricingContext {
            at: self.rest.deps().clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        let prices = &entry.lowered.prices;
        let adjustments = &entry.lowered.adjustments;
        // Ruling 118: the token prices before any cap, input or protocol check.
        let billed = BilledUnits::of(&Usage::estimated())
            .input_tokens()
            .output_tokens();
        require_prices(prices, adjustments, &billed, &ctx)?;
        if !self.backend.enforces_cap() {
            return Err(fail("output_text", "output_cap_not_enforced"));
        }
        let caps = &entry.capabilities;
        if req.has_images {
            return Err(fail("image_in", "unbounded"));
        }
        if caps.supports.contains(REASONING) || reasoning_requested(&req.body) {
            return Err(fail("output_reasoning", "reasoning_not_in_cap"));
        }
        let output = self.output_bound(req, caps.max_output_tokens, default_max_tokens(d))?;
        let window = caps
            .max_input_tokens
            .ok_or(fail("input_uncached", "missing_input"))?;
        let inputs = BoundInputs {
            input_tokens: Some(window),
            output_cap: Some(output),
            n: req.n,
            streaming: req.streaming,
            ..BoundInputs::default()
        };
        let usage = token_bound_usage(prices, adjustments, &inputs, &Usage::estimated(), &ctx)?;
        price_upper_bound(prices, adjustments, &usage, &ctx)
    }
}
