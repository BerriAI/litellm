//! The Decisions routes: `/v1/decisions` in the OpenAI format and `/v1/systemone` in the System One
//! format, each served by the Rust Decisions route through router-core

use std::{marker::PhantomData, time::Duration};

use axum::{
    Json,
    http::{HeaderMap, Uri},
    response::{IntoResponse, Response},
};
use litellm_cost::candidates::names_another_path;
use litellm_inference::Error as InferenceError;
use litellm_inference_decisions::types::{
    CatalogFacts, DecisionsBody, DecisionsReply, DecisionsRequest, DecisionsResponseBody,
    DeploymentCapabilities,
};
use litellm_llms::{
    ErrorDetail,
    base_llm::decisions::error::{DecisionsRefusal, RequestFault},
};
use litellm_llms_types::formats::chat_completions::{ChatCompletionsUsage, PromptTokensDetails};
use litellm_llms_types::formats::decisions::{
    DecisionsIRUsage, OpenAIDecisionResponse, SystemOneResponse,
};
use litellm_llms_types::headers::{ProviderSpecificHeader, ProviderSpecificHeaders};
use litellm_model_catalog::Catalog;
use litellm_python_compat::truthy::json_truthy;
use litellm_router_core::{Attempt, Deployment, FailureKind, Op};
use serde_json::{Map, Value};

use crate::{
    CallType, Checked, Error, Gateway,
    decisions_error::DecisionsFailure,
    error::ErrorFormat,
    headers,
    messages::ANTHROPIC_API_HEADERS,
    model_restamp::{NamesModel, ReportedModel},
    pricing,
    record::Recorder,
    request::JsonObject,
    routing::{self, Host, Prompt, RouteAttempt},
    serve::{self, Endpoint},
    stream_event::Counts,
};

/// The keys a request sets its own call settings by, which the route takes out of the body and
/// never sends on
pub const REQUEST_SETTINGS: [&str; 3] = ["drop_params", "extra_headers", "stream"];
/// The keys of an OpenAI-format body the route reads
pub const OPENAI_FIELDS: [&str; 9] = [
    "model",
    "input",
    "questions",
    "safety_identifier",
    "prompt_cache_key",
    "prompt_cache_options",
    "audio",
    "videos",
    "documents",
];
/// The keys of a System One body the route reads
pub const SYSTEMONE_FIELDS: [&str; 8] = [
    "model",
    "state",
    "questions",
    "images",
    "assets",
    "audio",
    "videos",
    "documents",
];

/// The request options some providers read and the others are not sent
pub use litellm_llms::bivia::decisions::transformation::PROVIDER_REQUEST_FIELDS;

/// `COMPLETION_HTTP_FALLBACK_SECONDS`, what Python gives a call nothing else sets a timeout for
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(600);

/// The client headers the proxy forwards to TypeSafe alone
const TYPESAFE_DANGER_ZONE_HEADER_PREFIX: &str = "typesafe-danger-zone-";

/// What tells the two Decisions routes apart: the format a caller writes and what the proxy calls
/// the route
pub(crate) trait Format: Send + Sync + 'static {
    const CALL_TYPE: CallType;
    const OP: Op;
    const PATH: &'static str;

    fn body(body: Value) -> Result<DecisionsBody, serde_json::Error>;
}

pub(crate) struct OpenAi;

impl Format for OpenAi {
    const CALL_TYPE: CallType = CallType::Adecisions;
    const OP: Op = Op::DECISIONS;
    const PATH: &'static str = "/v1/decisions";

    fn body(body: Value) -> Result<DecisionsBody, serde_json::Error> {
        serde_json::from_value(body).map(DecisionsBody::OpenAi)
    }
}

pub(crate) struct SystemOne;

impl Format for SystemOne {
    const CALL_TYPE: CallType = CallType::Asystemone;
    const OP: Op = Op::SYSTEMONE;
    const PATH: &'static str = "/v1/systemone";

    fn body(body: Value) -> Result<DecisionsBody, serde_json::Error> {
        serde_json::from_value(body).map(DecisionsBody::SystemOne)
    }
}

pub(crate) async fn create<H: Host, F: Format>(
    Checked { call, body }: Checked<H, JsonObject>,
) -> Response {
    serve::run(&call, body.map(|JsonObject(body)| body), |body| {
        DecisionsAttempt::<H, F>::new(&call.gateway, &call.headers, body)
    })
    .await
}

struct DecisionsAttempt<'a, H, F> {
    gateway: &'a Gateway<H>,
    body: Map<String, Value>,
    call: DecisionsCall,
    provider_specific_header: Option<ProviderSpecificHeaders>,
    format: PhantomData<fn() -> F>,
}

/// The `adecisions` params a deployment's `litellm_params` can set for every call to it
pub const DEPLOYMENT_BODY_PARAMS: [&str; 6] = [
    "safety_identifier",
    "prompt_cache_key",
    "prompt_cache_options",
    "audio",
    "videos",
    "documents",
];

/// The call's body as the route reads it, with the two kwargs Python takes out of it beside it
struct DecisionsCall {
    decisions: DecisionsBody,
    drop_params: Option<Value>,
    extra_headers: Option<Value>,
}

impl DecisionsCall {
    fn read<F: Format>(mut body: Map<String, Value>) -> Result<Self, Error> {
        let [drop_params, extra_headers, _] = REQUEST_SETTINGS.map(|key| body.remove(key));
        let decisions = F::body(Value::Object(body)).map_err(|error| {
            invalid(ErrorDetail::Decisions(DecisionsRefusal::Invalid(
                RequestFault::Unreadable(litellm_error::Source::new(error)),
            )))
        })?;
        Ok(Self {
            decisions,
            drop_params,
            extra_headers,
        })
    }
}

impl<'a, H: Host, F: Format> DecisionsAttempt<'a, H, F> {
    fn new(
        gateway: &'a Gateway<H>,
        headers: &HeaderMap,
        body: Map<String, Value>,
    ) -> Result<Self, Error> {
        Ok(Self {
            gateway,
            call: DecisionsCall::read::<F>(body.clone())?,
            body,
            provider_specific_header: provider_specific_headers(headers),
            format: PhantomData,
        })
    }

    /// The attempt's call as Python's router builds its kwargs, `{**deployment, **request}`: the
    /// deployment's Decisions params beneath the request, a fallback target's params over it
    fn request(&self, attempt: &Attempt) -> Result<DecisionsRequest, Error> {
        let deployment = &attempt.deployment;
        let params = &deployment.params;
        let defaults: Vec<_> = DEPLOYMENT_BODY_PARAMS
            .iter()
            .filter_map(|&name| Some((name.to_owned(), params.extra.get(name)?.clone())))
            .collect();
        let merged;
        let call = if defaults.is_empty() && attempt.params.is_none() {
            &self.call
        } else {
            merged = DecisionsCall::read::<F>(
                defaults
                    .into_iter()
                    .chain(routing::attempt_body(&self.body, attempt))
                    .collect(),
            )?;
            &merged
        };
        let drop_params = call.drop_params.as_ref();
        let cost_map = self.gateway.cost_map();
        let timeout = routing::timeout(
            deployment,
            attempt.timeout,
            false,
            self.gateway.messages_settings.request_timeout(),
        )
        .or(Some(DEFAULT_REQUEST_TIMEOUT));
        Ok(DecisionsRequest {
            body: call.decisions.clone(),
            model: params.model.clone(),
            custom_llm_provider: params.custom_llm_provider.clone(),
            api_base: params.api_base.clone(),
            api_key: params.api_key.clone(),
            extra_headers: extra_headers(
                call.extra_headers
                    .as_ref()
                    .or_else(|| params.extra.get("extra_headers")),
            ),
            provider_specific_header: self.provider_specific_header.clone(),
            timeout,
            connect_timeout: timeout,
            caller_drop_params: routing::caller_drops_params(drop_params, deployment),
            drop_params: routing::drops_params(
                self.gateway.messages_settings.global_drop_params,
                drop_params,
                deployment,
            ),
            deployment: deployment_capabilities(deployment),
            catalog: catalog_facts(
                cost_map.catalog(),
                &params.model,
                params.custom_llm_provider.as_deref(),
            ),
            vertex: params.vertex.clone(),
            pricing: pricing::identity(deployment, cost_map.catalog(), &|_| None),
        })
    }
}

/// The client's headers the proxy forwards, each scoped to the one Decisions provider it is for:
/// `typesafe-danger-zone-*` to TypeSafe and the Anthropic API ones to Vertex AI
fn provider_specific_headers(headers: &HeaderMap) -> Option<ProviderSpecificHeaders> {
    let scoped = |provider: &str, forwards: fn(&str) -> bool| {
        let extra_headers: Map<String, Value> = headers
            .iter()
            .filter(|(name, _)| forwards(name.as_str()))
            .filter_map(|(name, value)| {
                Some((name.as_str().to_owned(), Value::from(value.to_str().ok()?)))
            })
            .collect();
        (!extra_headers.is_empty()).then(|| ProviderSpecificHeader {
            custom_llm_provider: provider.to_owned(),
            extra_headers,
        })
    };
    let forwarded: Vec<_> = [
        scoped("typesafe", |name| {
            name.starts_with(TYPESAFE_DANGER_ZONE_HEADER_PREFIX)
        }),
        scoped("vertex_ai", |name| ANTHROPIC_API_HEADERS.contains(&name)),
    ]
    .into_iter()
    .flatten()
    .collect();
    (!forwarded.is_empty()).then_some(ProviderSpecificHeaders::Many(forwarded))
}

fn invalid(detail: ErrorDetail) -> Error {
    Error::Route(InferenceError::invalid_request(detail))
}

/// Whether a `/v1/systemone` (`systemone`) or `/v1/decisions` body reads as the route's request
/// type and keeps its format's rules, as the route reads it before any `drop_params` rule. Python
/// answers a body that does not in pydantic's words. Under `drop_params` it also thins a value of
/// the wrong type out of a field it validates after routing (`prompt_cache_key`,
/// `prompt_cache_options`, `images`, `assets`) and serves the rest, where the route refuses the
/// whole body, so such a body is Python's
pub fn reads_body(systemone: bool, body: &Map<String, Value>) -> bool {
    let body = Value::Object(
        body.iter()
            .filter(|(key, _)| !REQUEST_SETTINGS.contains(&key.as_str()))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect(),
    );
    let read = if systemone {
        SystemOne::body(body)
    } else {
        OpenAi::body(body)
    };
    read.is_ok_and(|body| litellm_inference_decisions::keeps_its_formats_rules(&body))
}

/// Whether the route serves a call to `deployment` itself, which on Vertex AI depends on the mode
/// `catalog` lists the model with
pub fn serves(catalog: Option<&Catalog>, deployment: &Deployment) -> bool {
    let params = &deployment.params;
    let provider = params.custom_llm_provider.as_deref();
    litellm_inference_decisions::serves(
        &params.model,
        provider,
        catalog.and_then(|catalog| catalog_facts(catalog, &params.model, provider).decisions_mode),
    )
}

/// Whether Python finds a price for `deployment` that the route does not: a Fireworks short name or
/// router, which Python looks up under `accounts/fireworks/` and bills whichever model the router
/// picked, or a name the route's pricing leaves to Python
pub fn priced_by_python(deployment: &Deployment) -> bool {
    let model = &deployment.params.model;
    let name = model.strip_prefix("fireworks_ai/").unwrap_or(model);
    let fireworks_resolves = deployment.provider() == "fireworks_ai"
        && (!name.starts_with("accounts/") || name.contains("/routers/"));
    fireworks_resolves || names_another_path(model)
}

/// Whether the route reads the call's `documents`, the deployment's own when the body has none, as
/// Python does for `deployment`
pub fn reads_documents(body: &Map<String, Value>, deployment: &Deployment) -> bool {
    let params = &deployment.params;
    litellm_inference_decisions::reads_documents(
        &params.model,
        params.custom_llm_provider.as_deref(),
        body.get("documents")
            .or_else(|| params.extra.get("documents")),
    )
}

/// Whether the body carries what a deployment can refuse to take: audio, videos, documents or
/// an `input_json` or `input_file` part
pub fn carries_media(body: &Map<String, Value>) -> bool {
    let entries = |key: &str| {
        body.get(key)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
    };
    let is_refusable = |part: &Value| {
        part.get("type")
            .is_some_and(|kind| kind == "input_json" || kind == "input_file")
    };
    entries("audio").chain(entries("videos")).next().is_some()
        || body.get("documents").is_some_and(json_truthy)
        || entries("input")
            .filter_map(|message| message.get("content")?.as_array())
            .flatten()
            .any(is_refusable)
}

/// Whether `headers`, a request's or a deployment's `extra_headers`, is sent as Python sends it:
/// absent, or an object of text values. Python refuses any other shape, or drops the entries that
/// are not text when it drops params, where the route would send each value as its JSON
pub fn sends_headers_as_python(headers: &Value) -> bool {
    headers.is_null()
        || headers
            .as_object()
            .is_some_and(|named| named.values().all(Value::is_string))
}

/// The call's `extra_headers`, which Python takes from its kwargs as the router builds them,
/// `{**deployment, **request}`, so a request's own replace the deployment's whole. A value that
/// is not text is passed as its JSON so the route's header check refuses it
fn extra_headers(headers: Option<&Value>) -> Vec<(String, String)> {
    let text = |value: &Value| match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    headers
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .map(|(name, value)| (name.clone(), text(value)))
        .collect()
}

/// `_reported_api_base` for a deployment that names no base: the origin of a Vertex AI call, what
/// `get_api_base` knows of the providers `get_llm_provider` resolves a base for, and nothing else.
fn reported_api_base(provider: &str, api_base: &str, model: &str) -> Option<String> {
    match provider {
        "vertex_ai" => {
            let called: Uri = api_base.parse().ok()?;
            Some(format!("{}://{}", called.scheme()?, called.authority()?))
        }
        "gemini" => Some(format!("{api_base}/v1beta/models/{model}:generateContent")),
        "azure_ai" | "empiriolabs" | "fireworks_ai" | "hosted_vllm" | "litellm_proxy"
        | "lm_studio" | "ollama" | "openai" | "perplexity" | "vercel_ai_gateway" => {
            Some(api_base.to_owned())
        }
        _ => None,
    }
}

/// A Decisions `usage` as Python's success log reads it, the Responses API way: the reported input
/// as `prompt_tokens`, with the cache reads and writes named beside it as the provider reported
/// them, even past the input they are part of
fn logged_usage(usage: &DecisionsIRUsage) -> ChatCompletionsUsage {
    ChatCompletionsUsage {
        prompt_tokens: usage.input_tokens,
        completion_tokens: usage.output_tokens,
        total_tokens: usage.input_tokens.saturating_add(usage.output_tokens),
        prompt_tokens_details: Some(PromptTokensDetails {
            cached_tokens: Some(usage.cached_tokens),
            cache_write_tokens: Some(usage.cache_write_tokens),
            ..PromptTokensDetails::default()
        }),
        ..ChatCompletionsUsage::default()
    }
}

fn deployment_capabilities(deployment: &Deployment) -> DeploymentCapabilities {
    let raw = &deployment.model_info.raw;
    let flag = |name: &str| raw.get(name).and_then(Value::as_bool);
    DeploymentCapabilities {
        mode: raw.get("mode").and_then(Value::as_str).map(str::to_owned),
        supports_box_questions: flag("supports_box_questions"),
        supports_audio_input: flag("supports_audio_input"),
        supports_video_input: flag("supports_video_input"),
        supports_pdf_input: flag("supports_pdf_input"),
    }
}

/// The catalog's row of a deployment's model, read under `provider/model` first and the bare model
/// second, as Python's model info lookup reads it
pub(crate) fn catalog_row<'a>(
    catalog: &'a Catalog,
    model: &str,
    provider: Option<&str>,
) -> Option<&'a Map<String, Value>> {
    let bare = model
        .split_once('/')
        .filter(|(prefix, _)| Some(*prefix) == provider)
        .map_or(model, |(_, rest)| rest);
    provider
        .and_then(|provider| catalog.get(&format!("{provider}/{bare}")))
        .or_else(|| catalog.get(bare))
}

/// What the model catalog says about the deployment's model
fn catalog_facts(catalog: &Catalog, model: &str, provider: Option<&str>) -> CatalogFacts {
    let Some(fields) = catalog_row(catalog, model, provider) else {
        return CatalogFacts::default();
    };
    let decisions_mode = fields
        .get("mode")
        .and_then(Value::as_str)
        .map(|mode| matches!(mode, "decisions" | "evaluation"));
    let flag = |name: &str| {
        decisions_mode == Some(true) && fields.get(name).and_then(Value::as_bool).unwrap_or(false)
    };
    CatalogFacts {
        decisions_mode,
        supports_box_questions: flag("supports_box_questions"),
        supports_audio_input: flag("supports_audio_input"),
        supports_video_input: flag("supports_video_input"),
        supports_pdf_input: flag("supports_pdf_input"),
        supported_regions: fields
            .get("supported_regions")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|region| region.as_str().map(str::to_owned))
            .collect(),
    }
}

/// Both formats name a model, the System One one even when its provider sent none, since the proxy
/// sets the `model` attribute every `DecisionsResponse` has
impl NamesModel for DecisionsResponseBody {
    fn naming(self, model: &str) -> Self {
        match self {
            Self::SystemOne(body) => Self::SystemOne(SystemOneResponse {
                model: Some(model.to_owned()),
                ..body
            }),
            Self::OpenAi(body) => Self::OpenAi(OpenAIDecisionResponse {
                model: model.to_owned(),
                ..body
            }),
        }
    }
}

impl<H: Host, F: Format> Endpoint for DecisionsAttempt<'_, H, F> {
    const CALL_TYPE: CallType = F::CALL_TYPE;
    const OP: Op = F::OP;
    const PATH: &'static str = F::PATH;
    const ERRORS: ErrorFormat = ErrorFormat::Decisions;

    fn usage(_counts: Counts) -> Option<ChatCompletionsUsage> {
        None
    }

    fn output_usage(output: &DecisionsReply) -> Option<ChatCompletionsUsage> {
        let extra = match &output.body {
            DecisionsResponseBody::SystemOne(body) => body
                .usage
                .as_ref()
                .map(|usage| usage.extra.clone())
                .unwrap_or_default(),
            DecisionsResponseBody::OpenAi(_) => Map::new(),
        };
        Some(ChatCompletionsUsage {
            extra,
            ..logged_usage(output.usage.as_ref()?)
        })
    }

    fn api_base(output: &DecisionsReply) -> Option<String> {
        reported_api_base(output.custom_llm_provider, &output.api_base, &output.model)
    }

    fn keep_output(output: &DecisionsReply) {
        if let Some(cost) = output.provider_cost {
            headers::tell_stated_cost(cost);
        }
    }

    /// The `id` a provider answers beside its answers, which Python names the spend log row by
    fn response_id(output: &DecisionsReply) -> Option<String> {
        let extra = match &output.body {
            DecisionsResponseBody::SystemOne(body) => &body.extra,
            DecisionsResponseBody::OpenAi(body) => &body.extra,
        };
        extra.get("id")?.as_str().map(str::to_owned)
    }

    fn is_streaming(_body: &Map<String, Value>) -> bool {
        false
    }

    fn configured_timeout<G: Host>(gateway: &Gateway<G>, _: &str) -> Option<Duration> {
        gateway
            .messages_settings
            .request_timeout()
            .or(gateway.router.settings().timeout)
            .or(Some(DEFAULT_REQUEST_TIMEOUT))
    }

    fn render(output: DecisionsReply, reported: ReportedModel<'_>) -> Result<Response, Error> {
        Ok(match reported.complete(output.body) {
            DecisionsResponseBody::SystemOne(body) => Json(body).into_response(),
            DecisionsResponseBody::OpenAi(body) => Json(body).into_response(),
        })
    }
}

impl<H: Host, F: Format> RouteAttempt for DecisionsAttempt<'_, H, F> {
    type Output = DecisionsReply;

    fn prompt(&self) -> Option<Prompt<'_>> {
        None
    }

    async fn run(&self, attempt: &Attempt) -> Result<DecisionsReply, Error> {
        Ok(self
            .gateway
            .decisions
            .execute(self.request(attempt)?, &Recorder, None)
            .await?)
    }

    fn failure_kind(status: u16, body: &str, provider: &str) -> Option<(FailureKind, u16)> {
        DecisionsFailure::fallback_kind(status, body, provider)
    }

    fn counts(output: &DecisionsReply) -> Option<Counts> {
        output.usage.as_ref().map(usage_counts)
    }
}

/// A Decisions `usage` as the gateway counts tokens, the Anthropic way: the cache reads and writes
/// taken out of the input they are part of and held to it, so the router's total is the reported
/// input and output
fn usage_counts(usage: &DecisionsIRUsage) -> Counts {
    let read = usage.cached_tokens.min(usage.input_tokens);
    let written = usage.cache_write_tokens.min(usage.input_tokens - read);
    Counts {
        input_tokens: Some(usage.input_tokens - read - written),
        output_tokens: Some(usage.output_tokens),
        cache_creation_input_tokens: Some(written),
        cache_read_input_tokens: Some(read),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use rstest::rstest;
    use serde_json::json;

    use super::*;

    type Parse = fn(Value) -> Result<DecisionsBody, serde_json::Error>;

    #[rstest]
    #[case::vertex_names_the_origin(
        "vertex_ai",
        "https://aiplatform.eu.rep.googleapis.com/v1/projects/p/locations/eu",
        Some("https://aiplatform.eu.rep.googleapis.com")
    )]
    #[case::gemini_names_its_chat_url(
        "gemini",
        "https://generativelanguage.googleapis.com",
        Some("https://generativelanguage.googleapis.com/v1beta/models/some-model:generateContent")
    )]
    #[case::openai("openai", "https://api.openai.com", Some("https://api.openai.com"))]
    #[case::ollama("ollama", "http://localhost:11434", Some("http://localhost:11434"))]
    #[case::hosted_vllm("hosted_vllm", "http://env.test/base", Some("http://env.test/base"))]
    #[case::openrouter("openrouter", "https://openrouter.ai/api", None)]
    #[case::typesafe("typesafe", "https://api.typesafe.ai", None)]
    fn a_deployment_with_no_base_is_told_what_get_api_base_knows(
        #[case] provider: &str,
        #[case] api_base: &str,
        #[case] expected: Option<&str>,
    ) {
        assert_eq!(
            reported_api_base(provider, api_base, "some-model").as_deref(),
            expected
        );
    }

    #[rstest]
    #[case::openai(
        OpenAi::body as Parse,
        &OPENAI_FIELDS,
        json!({"model": "m", "input": "s", "questions": [{"type": "predicate", "instructions": "?"}],
            "safety_identifier": "u", "prompt_cache_key": "k", "prompt_cache_options": {"ttl": "30m"},
            "audio": [], "videos": [], "documents": []})
    )]
    #[case::systemone(
        SystemOne::body as Parse,
        &SYSTEMONE_FIELDS,
        json!({"model": "m", "state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}},
            "images": [], "assets": {}, "audio": [], "videos": [], "documents": []})
    )]
    fn the_fields_the_route_reads_are_the_ones_its_types_name(
        #[case] parse: Parse,
        #[case] fields: &[&str],
        #[case] sent: Value,
    ) {
        let keys: BTreeSet<String> = sent.as_object().unwrap().keys().cloned().collect();
        let unnamed = match parse(sent).unwrap() {
            DecisionsBody::OpenAi(body) => body.extra,
            DecisionsBody::SystemOne(body) => body.extra,
        };

        assert_eq!(
            (keys, unnamed),
            (
                fields.iter().map(|field| (*field).to_owned()).collect(),
                Map::new()
            )
        );
    }

    #[rstest]
    #[case::absent(json!(null), true)]
    #[case::text_values(json!({"x-a": "b"}), true)]
    #[case::empty(json!({}), true)]
    #[case::a_number(json!({"x-a": 123}), false)]
    #[case::an_object(json!({"x-a": {"b": "c"}}), false)]
    #[case::a_list(json!([["x-a", "b"]]), false)]
    #[case::text(json!("x-a: b"), false)]
    fn only_headers_of_text_values_are_sent_as_python_sends_them(
        #[case] headers: Value,
        #[case] sent: bool,
    ) {
        assert_eq!(sends_headers_as_python(&headers), sent);
    }

    #[rstest]
    #[case::scoped_to_typesafe(
        &[("typesafe-danger-zone-images", "true"), ("x-trace", "7")],
        Some(json!([{"custom_llm_provider": "typesafe", "extra_headers": {"typesafe-danger-zone-images": "true"}}]))
    )]
    #[case::scoped_to_vertex_ai(
        &[("anthropic-version", "2023-06-01"), ("anthropic-beta", "b1"), ("anthropic-other", "7")],
        Some(json!([{"custom_llm_provider": "vertex_ai", "extra_headers": {"anthropic-version": "2023-06-01", "anthropic-beta": "b1"}}]))
    )]
    #[case::none_sent(&[("x-trace", "7")], None)]
    fn a_client_header_is_forwarded_to_the_provider_it_is_for(
        #[case] sent: &[(&str, &str)],
        #[case] forwarded: Option<Value>,
    ) {
        let headers: HeaderMap = sent
            .iter()
            .map(|(name, value)| (name.parse().unwrap(), value.parse().unwrap()))
            .collect();

        assert_eq!(
            provider_specific_headers(&headers).map(|scoped| serde_json::to_value(scoped).unwrap()),
            forwarded
        );
    }

    fn catalog(rows: Value) -> Catalog {
        Catalog::parse(rows.to_string().as_bytes()).unwrap().value
    }

    #[rstest]
    #[case::provider_row("judge", Some("hosted_vllm"), Some(true), true)]
    #[case::prefixed_model("hosted_vllm/judge", Some("hosted_vllm"), Some(true), true)]
    #[case::bare_row("bare-judge", None, Some(false), false)]
    #[case::bare_row_of_a_prefixed_model(
        "hosted_vllm/bare-judge",
        Some("hosted_vllm"),
        Some(false),
        false
    )]
    #[case::unlisted("other", Some("hosted_vllm"), None, false)]
    fn the_catalog_is_read_under_provider_then_bare_model(
        #[case] model: &str,
        #[case] provider: Option<&str>,
        #[case] decisions_mode: Option<bool>,
        #[case] supported: bool,
    ) {
        let catalog = catalog(json!({
            "hosted_vllm/judge": {"litellm_provider": "hosted_vllm", "mode": "decisions", "supports_box_questions": true, "supports_pdf_input": true},
            "bare-judge": {"litellm_provider": "openai", "mode": "chat", "supports_pdf_input": true},
        }));

        let facts = catalog_facts(&catalog, model, provider);

        assert_eq!(facts.decisions_mode, decisions_mode);
        assert_eq!(
            (facts.supports_box_questions, facts.supports_pdf_input),
            (supported, supported)
        );
    }

    #[rstest]
    #[case::uncached(9, 0, 0)]
    #[case::cached(40, 30, 5)]
    #[case::cached_past_the_input(9, 40, 3)]
    #[case::written_past_the_input(9, 4, 30)]
    fn the_reported_usage_is_counted_once_and_logged_with_the_input_as_the_prompt(
        #[case] input_tokens: u64,
        #[case] cached_tokens: u64,
        #[case] cache_write_tokens: u64,
    ) {
        let reported = DecisionsIRUsage {
            input_tokens,
            output_tokens: 2,
            cached_tokens,
            cache_write_tokens,
            ..DecisionsIRUsage::default()
        };
        let usage = logged_usage(&reported);

        assert_eq!(usage_counts(&reported).total(), input_tokens + 2);
        let details = usage.prompt_tokens_details.unwrap();
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens,
                details.cached_tokens,
                details.cache_write_tokens,
            ),
            (
                input_tokens,
                2,
                input_tokens + 2,
                Some(cached_tokens),
                Some(cache_write_tokens),
            )
        );
    }
}
