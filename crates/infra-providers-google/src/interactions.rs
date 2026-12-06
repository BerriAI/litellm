//! Gemini Interactions on the Gemini API and on Vertex AI (design §8.18.3 A and D tables,
//! appendix A.1 `int` of gemini and vertex_ai), per the reference
//! `litellm/llms/{gemini,vertex_ai}/interactions/transformation.py`:
//! - Gemini: `POST {base}/v1beta/interactions` (`?alt=sse` for a stream), `GET` and `DELETE`
//!   `/v1beta/interactions/{id}`, `POST /v1beta/interactions/{id}/cancel`, with the API key and
//!   `Api-Revision: 2026-05-20` (the `steps` schema);
//! - Vertex AI: the same under `/v1beta1/projects/{project}/locations/{location}/interactions`,
//!   cancelled with `{id}:cancel`, with the deployment's Google access token.
//!
//! The model (or the hosted agent) sent is always the deployment's upstream name, never the
//! client's. `response_mime_type` is folded into `response_format` as the reference does (the
//! field was removed in that revision). A call is billed on the tokens the interaction reports;
//! audio input counted by modality is billed at the audio rate. An interaction that names a
//! built-in tool (search, code execution, URL context) bills calls the bound cannot know, so it
//! is unboundable, and so is an agent: a background agent run is bounded by the deployment's
//! declared maximum cost in `jobs::runs`.

use bytes::Bytes;
use http::{HeaderValue, Method};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BilledUnits, BoundInputs, PRICE_MISSING, Unboundable, UpperBound, output_cap,
    price_upper_bound, require_prices, token_bound_usage,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::clock::Clock;
use litellm_ports::provider::{
    Call, CallResult, CancelAck, DeleteOutcome, DeploymentView, FrozenRequest,
    InteractionsProvider, JobPoll, JobTerminal, Outcome, PriceLookup, ProviderFuture, ProviderId,
    ProviderJobRef, ResolvedCredentials, UpstreamError, upstream_model_of,
};
use litellm_protocol::interactions::{self, CreateRequest, InteractionStage};
use litellm_util::framer::sse::SseEvent;
use serde_json::{Map, Value, json};
use url::Url;

use crate::gemini::GeminiAdapter;
use crate::vertex::{Publisher, VertexAdapter, project_location, publisher_of};
use crate::{
    Attempt, Decoder, EVENT_STREAM, JSON, MAX_RESPONSE_BYTES, REASONING, Sender, endpoint,
    error_in_body, malformed, misconfigured, refused, unexpressible,
};

/// The header that selects the Interactions schema revision on the Gemini API.
pub const API_REVISION_HEADER: &str = "api-revision";
/// The revision the reference sends (`steps` schema).
pub const API_REVISION: &str = "2026-05-20";
const GEMINI_COLLECTION: &str = "/v1beta/interactions";
const VERTEX_VERSION: &str = "v1beta1";
const SSE_QUERY: &str = "alt=sse";
const COMPLETED_EVENT: &str = "interaction.completed";
const ERROR_EVENT: &str = "error";
const DELTA_EVENT: &str = "step.delta";
const DONE_MARKER: &str = "[DONE]";
const AUDIO_MODALITY: &str = "audio";
const MAX_ID_BYTES: usize = 256;
const THINKING_OFF: &str = "none";

/// Where an interaction lives: the Gemini API, or a Vertex AI project and location.
#[derive(Clone, Copy)]
pub(crate) enum Host<'a> {
    Gemini,
    Vertex { project: &'a str, location: &'a str },
}

impl<'a> Host<'a> {
    pub(crate) fn of_vertex(d: &'a DeploymentView<'_>) -> Result<Host<'a>, UpstreamError> {
        let (project, location) = project_location(d)?;
        Ok(Host::Vertex { project, location })
    }

    /// The collection URL; `?alt=sse` for a streamed create.
    pub fn collection(self, base: &Url, stream: bool) -> Url {
        let query = stream.then_some(SSE_QUERY);
        match self {
            Host::Gemini => endpoint(base, GEMINI_COLLECTION, query),
            Host::Vertex { project, location } => endpoint(
                base,
                &format!("/{VERTEX_VERSION}/projects/{project}/locations/{location}/interactions"),
                query,
            ),
        }
    }

    /// The URL of one interaction, or of its cancel action.
    pub fn interaction(self, base: &Url, id: &str, cancel: bool) -> Result<Url, UpstreamError> {
        let id = interaction_id(id).ok_or_else(|| misconfigured("interaction_reference"))?;
        let mut url = self.collection(base, false);
        let segment = match (self, cancel) {
            (Host::Vertex { .. }, true) => format!("{id}:cancel"),
            _ => id.to_owned(),
        };
        {
            let mut segments = url
                .path_segments_mut()
                .map_err(|()| misconfigured("interactions_base_url"))?;
            segments.pop_if_empty().push(&segment);
            if cancel && matches!(self, Host::Gemini) {
                segments.push("cancel");
            }
        }
        Ok(url)
    }

    /// The headers besides the credential: the schema revision on the Gemini API only (the
    /// reference's Vertex AI config sends none).
    fn extra(self) -> Vec<(&'static str, HeaderValue)> {
        match self {
            Host::Gemini => vec![(API_REVISION_HEADER, HeaderValue::from_static(API_REVISION))],
            Host::Vertex { .. } => Vec::new(),
        }
    }
}

/// An interaction id as it may enter a URL path segment: 1 to 256 bytes of letters, digits,
/// `-`, `_`, `.` and `=`, not `.` or `..`.
pub fn interaction_id(id: &str) -> Option<&str> {
    let plain = !id.is_empty()
        && id.len() <= MAX_ID_BYTES
        && id != "."
        && id != ".."
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'='));
    plain.then_some(id)
}

/// Whom an interaction is addressed to: the deployment's model or its hosted agent.
#[derive(Clone, Copy)]
pub enum Target<'a> {
    Model(&'a str),
    Agent(&'a str),
}

/// The upstream body of `request` addressed to `target` (the reference's `transform_request`):
/// the client's `model` and `agent` are replaced, `response_mime_type` is folded into
/// `response_format`, and `agent_config` is a parameter only an agent with a typed config takes,
/// refused under `reject` and left out under `drop` otherwise.
pub fn wire_body(
    request: &CreateRequest,
    target: Target<'_>,
    policy: UnsupportedPolicy,
) -> Result<Value, UpstreamError> {
    let mut fields = match serde_json::to_value(request) {
        Ok(Value::Object(fields)) => fields,
        _ => return Err(refused(UpstreamErrorClass::Server)),
    };
    fields.remove("model");
    fields.remove("agent");
    match target {
        Target::Model(model) => fields.insert("model".to_owned(), json!(model)),
        Target::Agent(agent) => fields.insert("agent".to_owned(), json!(agent)),
    };
    let typed_config = request
        .agent_config
        .as_ref()
        .is_some_and(|config| config.get("type").is_some_and(Value::is_string));
    if request.agent_config.is_some() && (matches!(target, Target::Model(_)) || !typed_config) {
        match policy {
            UnsupportedPolicy::Drop => {
                fields.remove("agent_config");
            }
            UnsupportedPolicy::Reject => {
                tracing::debug!("google_parameter_refused_agent_config");
                return Err(refused(UpstreamErrorClass::BadRequest));
            }
        }
    }
    if let Some(Value::String(mime)) = fields.remove("response_mime_type") {
        let format = fields.remove("response_format");
        let folded = match format {
            Some(Value::Array(items)) => Value::Array(items),
            Some(Value::Object(object)) if object.contains_key("mime_type") => {
                Value::Object(object)
            }
            other => {
                let mut wrapped = Map::new();
                wrapped.insert("type".to_owned(), json!("text"));
                wrapped.insert("mime_type".to_owned(), json!(mime));
                if let Some(schema) = other {
                    wrapped.insert("schema".to_owned(), schema);
                }
                Value::Object(wrapped)
            }
        };
        fields.insert("response_format".to_owned(), folded);
    }
    Ok(Value::Object(fields))
}

/// The usage an interaction reports: `total_input_tokens` holds the cached tokens and the audio
/// tokens `input_tokens_by_modality` counts; the tool-use prompt is input as well, outside it;
/// `total_output_tokens` leaves out the thoughts. An inconsistent figure is unreadable.
pub fn usage_of(usage: &interactions::Usage) -> Result<Usage, UpstreamError> {
    let input = usage.total_input_tokens.ok_or_else(malformed)?;
    let cached = usage.total_cached_tokens.unwrap_or_default();
    let audio = audio_tokens(usage)?;
    let uncached = input
        .checked_sub(cached)
        .and_then(|rest| rest.checked_sub(audio))
        .ok_or_else(malformed)?
        .checked_add(usage.total_tool_use_tokens.unwrap_or_default())
        .ok_or_else(malformed)?;
    Ok(Usage {
        input_uncached: uncached,
        cache_read: cached,
        audio_in: audio,
        output_text: usage.total_output_tokens.unwrap_or_default(),
        output_reasoning: usage
            .total_thought_tokens
            .or(usage.total_reasoning_tokens)
            .unwrap_or_default(),
        requests: 1,
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    })
}

/// The audio tokens of `input_tokens_by_modality`; an entry that is not `{modality, tokens}` is
/// unreadable.
fn audio_tokens(usage: &interactions::Usage) -> Result<u64, UpstreamError> {
    let Some(entries) = usage.extra.get("input_tokens_by_modality") else {
        return Ok(0);
    };
    let entries = entries.as_array().ok_or_else(malformed)?;
    entries.iter().try_fold(0u64, |total, entry| {
        let modality = entry.get("modality").and_then(Value::as_str);
        let tokens = entry.get("tokens").and_then(Value::as_u64);
        match (modality, tokens) {
            (Some(AUDIO_MODALITY), Some(tokens)) => total.checked_add(tokens).ok_or_else(malformed),
            (Some(_), Some(_)) => Ok(total),
            _ => Err(malformed()),
        }
    })
}

/// The usage of a whole answer: its reported usage. An answer without one is unreadable and fails
/// closed, since a unary answer is never re-estimated and would otherwise settle at zero.
fn answer_usage(response: &interactions::Response) -> Result<Usage, UpstreamError> {
    let Some(usage) = response.usage.as_ref() else {
        tracing::error!("interaction_answer_without_usage");
        return Err(malformed());
    };
    usage_of(usage)
}

/// An interaction answer, which must carry an id that can be addressed again.
pub fn interaction(bytes: &[u8]) -> Result<interactions::Response, UpstreamError> {
    let response: interactions::Response =
        serde_json::from_slice(bytes).map_err(|_| malformed())?;
    interaction_id(&response.id).ok_or_else(malformed)?;
    Ok(response)
}

/// The poll of an interaction answer by its status; a status the gateway does not know keeps the
/// job running.
pub fn poll_of(response: interactions::Response) -> JobPoll<interactions::Response> {
    match response.stage() {
        InteractionStage::Active | InteractionStage::Unknown => JobPoll::Running(response),
        InteractionStage::RequiresAction | InteractionStage::Completed => {
            JobPoll::Terminal(response, JobTerminal::Completed)
        }
        InteractionStage::Failed => JobPoll::Terminal(response, JobTerminal::Failed),
        InteractionStage::Cancelled => JobPoll::Terminal(response, JobTerminal::Cancelled),
    }
}

/// The events of a streamed interaction. The stream is complete once `interaction.completed`
/// arrived; its usage is the last usage an event carried (at the top level or inside the
/// `interaction` it describes). An `error` event fails the stream.
pub(crate) struct InteractionsDecoder {
    usage: Option<Usage>,
    done: bool,
}

impl InteractionsDecoder {
    pub(crate) fn new() -> InteractionsDecoder {
        InteractionsDecoder {
            usage: None,
            done: false,
        }
    }
}

impl Decoder for InteractionsDecoder {
    type Chunk = interactions::StreamEvent;

    fn decode(
        &mut self,
        event: &SseEvent,
    ) -> Result<Option<interactions::StreamEvent>, UpstreamError> {
        let data = event.data.trim();
        if data.is_empty() || data == DONE_MARKER {
            return Ok(None);
        }
        let chunk: interactions::StreamEvent =
            serde_json::from_str(data).map_err(|_| malformed())?;
        if chunk.kind == ERROR_EVENT {
            let error = chunk.extra.get("error").cloned().unwrap_or(Value::Null);
            return Err(error_in_body(&error));
        }
        let nested = chunk
            .extra
            .get("interaction")
            .and_then(|interaction| interaction.get("usage"))
            .map(|usage| serde_json::from_value::<interactions::Usage>(usage.clone()))
            .transpose()
            .map_err(|_| malformed())?;
        if let Some(usage) = chunk.usage.as_ref().or(nested.as_ref()) {
            self.usage = Some(usage_of(usage)?);
        }
        if chunk.kind == COMPLETED_EVENT {
            self.done = true;
        }
        Ok(Some(chunk))
    }

    fn terminal(&self) -> bool {
        self.done
    }

    fn complete(&self) -> bool {
        self.done
    }

    fn usage(&self) -> Usage {
        self.usage.clone().unwrap_or_else(Usage::estimated)
    }

    fn carries_content(chunk: &interactions::StreamEvent) -> bool {
        chunk.kind == DELTA_EVENT
    }
}

/// What a create or submit sends: the URL, the body and the headers beside the credential.
struct Prepared {
    url: Url,
    body: Bytes,
    extra: Vec<(&'static str, HeaderValue)>,
}

fn prepare(
    host: Host<'_>,
    d: &DeploymentView<'_>,
    request: &CreateRequest,
    target: Target<'_>,
    stream: bool,
) -> Result<Prepared, UpstreamError> {
    let body = wire_body(request, target, d.row.params.unsupported_params)?;
    let body = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
    Ok(Prepared {
        url: host.collection(d.base_url, stream),
        body: Bytes::from(body),
        extra: host.extra(),
    })
}

impl Sender {
    /// A turn answered whole or streamed (`background=false`). A hosted agent runs in the
    /// background only.
    async fn interaction_create(
        &self,
        host: Host<'_>,
        call: Call<'_, CreateRequest>,
    ) -> Result<Outcome<interactions::Response, interactions::StreamEvent>, UpstreamError> {
        let d = call.deployment;
        let attempt = Attempt::of(&call);
        let request = call.request;
        if request.agent.is_some() || request.background == Some(true) {
            return Err(unexpressible("interaction_agent_or_background_as_a_call"));
        }
        let model = upstream_model_of(d.row, d.captured_model);
        let stream = request.stream == Some(true);
        let prepared = prepare(host, d, &request, Target::Model(&model), stream)?;
        let accept = if stream { EVENT_STREAM } else { JSON };
        let out = self.request_with(
            &attempt,
            Method::POST,
            &prepared.url,
            prepared.body,
            Some(JSON),
            accept,
            &prepared.extra,
        )?;
        if stream {
            return Ok(Outcome::Stream(
                self.open_stream(out, &attempt, InteractionsDecoder::new())
                    .await?,
            ));
        }
        let bytes = self.exchange(out, &attempt, MAX_RESPONSE_BYTES).await?;
        let response = interaction(&bytes)?;
        let usage = answer_usage(&response)?;
        Ok(Outcome::Complete(response, usage))
    }

    /// A background interaction (`background=true`): the upstream accepts it and answers with
    /// the id the gateway polls. The agent or model sent is the deployment's.
    async fn interaction_submit(
        &self,
        host: Host<'_>,
        call: Call<'_, CreateRequest>,
    ) -> Result<ProviderJobRef, UpstreamError> {
        let d = call.deployment;
        let attempt = Attempt::of(&call);
        let request = call.request;
        if request.background != Some(true) || request.stream == Some(true) {
            return Err(unexpressible("interaction_submit_without_background"));
        }
        let name = upstream_model_of(d.row, d.captured_model);
        let target = if request.agent.is_some() {
            Target::Agent(&name)
        } else {
            Target::Model(&name)
        };
        let prepared = prepare(host, d, &request, target, false)?;
        let out = self.request_with(
            &attempt,
            Method::POST,
            &prepared.url,
            prepared.body,
            Some(JSON),
            JSON,
            &prepared.extra,
        )?;
        let bytes = self.exchange(out, &attempt, MAX_RESPONSE_BYTES).await?;
        Ok(ProviderJobRef::new(interaction(&bytes)?.id))
    }

    async fn interaction_get(
        &self,
        host: Host<'_>,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<interactions::Response, UpstreamError> {
        let attempt = Attempt::bare(d, credentials);
        let url = host.interaction(d.base_url, job.expose(), false)?;
        let out = self.request_with(
            &attempt,
            Method::GET,
            &url,
            Bytes::new(),
            None,
            JSON,
            &host.extra(),
        )?;
        let bytes = self.exchange(out, &attempt, MAX_RESPONSE_BYTES).await?;
        interaction(&bytes)
    }

    async fn interaction_poll(
        &self,
        host: Host<'_>,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<JobPoll<interactions::Response>, UpstreamError> {
        match self.interaction_get(host, d, credentials, job).await {
            Ok(response) => Ok(poll_of(response)),
            Err(error) if error.status == Some(404) => Ok(JobPoll::NotFound),
            Err(error) => Err(error),
        }
    }

    async fn interaction_cancel(
        &self,
        host: Host<'_>,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<CancelAck, UpstreamError> {
        let attempt = Attempt::bare(d, credentials);
        let url = host.interaction(d.base_url, job.expose(), true)?;
        let out = self.request_with(
            &attempt,
            Method::POST,
            &url,
            Bytes::from_static(b"{}"),
            Some(JSON),
            JSON,
            &host.extra(),
        )?;
        match self.exchange(out, &attempt, MAX_RESPONSE_BYTES).await {
            Ok(_) => Ok(CancelAck::Accepted),
            Err(error) if matches!(error.status, Some(400 | 409)) => Ok(CancelAck::AlreadyTerminal),
            Err(error) => Err(error),
        }
    }

    async fn interaction_delete(
        &self,
        host: Host<'_>,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<DeleteOutcome, UpstreamError> {
        let attempt = Attempt::bare(d, credentials);
        let url = host.interaction(d.base_url, job.expose(), false)?;
        let out = self.request_with(
            &attempt,
            Method::DELETE,
            &url,
            Bytes::new(),
            None,
            JSON,
            &host.extra(),
        )?;
        match self.exchange(out, &attempt, MAX_RESPONSE_BYTES).await {
            Ok(_) => Ok(DeleteOutcome::Deleted),
            Err(error) if error.status == Some(404) => Ok(DeleteOutcome::AlreadyGone),
            Err(error) => Err(error),
        }
    }
}

/// The authoritative usage of a terminal interaction: the usage its last poll reported.
fn finalized(status: &interactions::Response) -> Result<Usage, UpstreamError> {
    status
        .usage
        .as_ref()
        .ok_or_else(malformed)
        .and_then(usage_of)
}

const fn fail(unit: &'static str, reason: &'static str) -> Unboundable {
    Unboundable { unit, reason }
}

/// The bound of an interaction call: input is the catalog context window, output the request's
/// `max_output_tokens` capped by the model's limit. A built-in tool, an agent, or thinking where
/// the provider does not count thoughts in the cap (`reasoning_in_cap` false) is unboundable.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bound(
    prices: &dyn PriceLookup,
    clock: &dyn Clock,
    provider: &ProviderId,
    reasoning_in_cap: bool,
    d: &DeploymentView<'_>,
    req: &FrozenRequest,
    request: &CreateRequest,
    price: &PriceVersion,
) -> Result<UpperBound, Unboundable> {
    let model = upstream_model_of(d.row, d.captured_model);
    let entry = prices
        .model_for(price, d.row, provider, &model, req.priced_at)
        .ok_or(fail("cost", PRICE_MISSING))?;
    let ctx = PricingContext {
        at: clock.now(),
        explicit_cache: false,
        price_version: *price,
    };
    let prices = &entry.lowered.prices;
    let adjustments = &entry.lowered.adjustments;
    // Ruling 118: the token prices before the agent, tool, reasoning and cap checks.
    let billed = BilledUnits::of(&Usage::estimated())
        .input_tokens()
        .output_tokens();
    require_prices(prices, adjustments, &billed, &ctx)?;
    if request.agent.is_some() {
        return Err(fail("agent_cost", "unbounded"));
    }
    if request
        .tools
        .iter()
        .flatten()
        .any(|tool| tool.kind != "function")
    {
        return Err(fail("server_tool_calls", "unbounded"));
    }
    let caps = &entry.capabilities;
    let config = request.generation_config.as_ref();
    let thinking = config
        .and_then(|config| config.thinking_level.as_deref())
        .is_some_and(|level| level != THINKING_OFF);
    if (caps.supports.contains(REASONING) || thinking) && !reasoning_in_cap {
        return Err(fail("output_reasoning", "reasoning_not_in_cap"));
    }
    let input = caps
        .max_input_tokens
        .ok_or(fail("input_uncached", "missing_input"))?;
    let output = output_cap(
        config.and_then(|config| config.max_output_tokens),
        None,
        caps.max_output_tokens,
    )?;
    let inputs = BoundInputs {
        input_tokens: Some(input),
        output_cap: Some(output),
        n: 1,
        streaming: req.streaming,
        ..BoundInputs::default()
    };
    let usage = token_bound_usage(prices, adjustments, &inputs, &Usage::estimated(), &ctx)?;
    price_upper_bound(prices, adjustments, &usage, &ctx)
}

macro_rules! interactions_port {
    ($adapter:ty, $host:expr) => {
        impl InteractionsProvider for $adapter {
            fn create<'a>(
                &'a self,
                call: Call<'a, CreateRequest>,
            ) -> CallResult<'a, interactions::Response, interactions::StreamEvent> {
                Box::pin(async move {
                    let host = $host(self, call.deployment)?;
                    self.sender.interaction_create(host, call).await
                })
            }

            fn submit<'a>(
                &'a self,
                call: Call<'a, CreateRequest>,
            ) -> ProviderFuture<'a, ProviderJobRef> {
                Box::pin(async move {
                    let host = $host(self, call.deployment)?;
                    self.sender.interaction_submit(host, call).await
                })
            }

            fn poll<'a>(
                &'a self,
                d: &'a DeploymentView<'a>,
                c: &'a ResolvedCredentials,
                job: &'a ProviderJobRef,
            ) -> ProviderFuture<'a, JobPoll<interactions::Response>> {
                Box::pin(async move {
                    let host = $host(self, d)?;
                    self.sender.interaction_poll(host, d, c, job).await
                })
            }

            fn cancel<'a>(
                &'a self,
                d: &'a DeploymentView<'a>,
                c: &'a ResolvedCredentials,
                job: &'a ProviderJobRef,
            ) -> ProviderFuture<'a, CancelAck> {
                Box::pin(async move {
                    let host = $host(self, d)?;
                    self.sender.interaction_cancel(host, d, c, job).await
                })
            }

            fn finalize<'a>(
                &'a self,
                _d: &'a DeploymentView<'a>,
                _c: &'a ResolvedCredentials,
                _job: &'a ProviderJobRef,
                status: &'a interactions::Response,
            ) -> ProviderFuture<'a, Usage> {
                Box::pin(std::future::ready(finalized(status)))
            }

            fn delete<'a>(
                &'a self,
                d: &'a DeploymentView<'a>,
                c: &'a ResolvedCredentials,
                job: &'a ProviderJobRef,
            ) -> ProviderFuture<'a, DeleteOutcome> {
                Box::pin(async move {
                    let host = $host(self, d)?;
                    self.sender.interaction_delete(host, d, c, job).await
                })
            }
        }
    };
}

fn gemini_host<'a>(
    _: &GeminiAdapter,
    _: &'a DeploymentView<'a>,
) -> Result<Host<'a>, UpstreamError> {
    Ok(Host::Gemini)
}

/// A Vertex AI interaction goes only to a Google endpoint and only for a Google model.
fn vertex_host<'a>(
    adapter: &VertexAdapter,
    d: &'a DeploymentView<'a>,
) -> Result<Host<'a>, UpstreamError> {
    adapter.pinned(d.base_url)?;
    if publisher_of(d) != Publisher::Google {
        return Err(unexpressible("interactions_on_a_non_google_publisher"));
    }
    Host::of_vertex(d)
}

interactions_port!(GeminiAdapter, gemini_host);
interactions_port!(VertexAdapter, vertex_host);
