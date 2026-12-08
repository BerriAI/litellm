//! The Decisions routes: `/v1/decisions` in the OpenAI format and `/v1/systemone` in the System One
//! format, each served by the Rust Decisions route through router-core

use std::{marker::PhantomData, time::Duration};

use axum::{
    Json,
    response::{IntoResponse, Response},
};
use litellm_inference::Error as InferenceError;
use litellm_inference_decisions::types::{
    CatalogFacts, DecisionsBody, DecisionsReply, DecisionsRequest, DecisionsResponseBody,
    DeploymentCapabilities,
};
use litellm_llms::ErrorDetail;
use litellm_llms_types::formats::chat_completions::{ChatCompletionsUsage, PromptTokensDetails};
use litellm_llms_types::formats::decisions::DecisionsIRUsage;
use litellm_model_catalog::Catalog;
use litellm_router_core::{Attempt, Deployment, Op};
use serde_json::{Map, Value};

use crate::{
    CallType, Checked, Error, Gateway,
    error::ErrorFormat,
    model_restamp::ReportedModel,
    pricing,
    record::Recorder,
    request::JsonObject,
    routing::{self, Host, Prompt, RouteAttempt},
    serve::{self, Endpoint},
    stream_event::Counts,
};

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
        DecisionsAttempt::<H, F>::new(&call.gateway, body)
    })
    .await
}

struct DecisionsAttempt<'a, H, F> {
    gateway: &'a Gateway<H>,
    body: Map<String, Value>,
    call: DecisionsCall,
    format: PhantomData<fn() -> F>,
}

/// The `adecisions` params a deployment's `litellm_params` can set for every call to it
const DEPLOYMENT_BODY_PARAMS: [&str; 5] = [
    "safety_identifier",
    "prompt_cache_key",
    "prompt_cache_options",
    "audio",
    "videos",
];

/// The call's body as the route reads it, with the two kwargs Python takes out of it beside it
struct DecisionsCall {
    decisions: DecisionsBody,
    drop_params: Option<Value>,
    extra_headers: Option<Value>,
}

impl DecisionsCall {
    fn read<F: Format>(mut body: Map<String, Value>) -> Result<Self, Error> {
        let drop_params = body.remove("drop_params");
        let extra_headers = body.remove("extra_headers");
        let decisions = F::body(Value::Object(body))
            .map_err(|error| invalid(ErrorDetail::invalid("Decisions request", error)))?;
        Ok(Self {
            decisions,
            drop_params,
            extra_headers,
        })
    }
}

impl<'a, H: Host, F: Format> DecisionsAttempt<'a, H, F> {
    fn new(gateway: &'a Gateway<H>, body: Map<String, Value>) -> Result<Self, Error> {
        Ok(Self {
            gateway,
            call: DecisionsCall::read::<F>(body.clone())?,
            body,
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
            timeout: routing::timeout(
                deployment,
                attempt.timeout,
                false,
                self.gateway.messages_settings.request_timeout(),
            ),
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
            pricing: pricing::identity(deployment, cost_map.catalog(), &|_| None),
        })
    }
}

fn invalid(detail: ErrorDetail) -> Error {
    Error::Route(InferenceError::invalid_request(detail))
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

/// The counts as Python's success log reads a Decisions `usage`, the Responses API way: the whole
/// input, cache reads and writes included, as `prompt_tokens`, with the cache reads and writes also
/// named beside it
fn logged_usage(counts: Counts) -> ChatCompletionsUsage {
    let input = counts.input_tokens.unwrap_or(0)
        + counts.cache_read_input_tokens.unwrap_or(0)
        + counts.cache_creation_input_tokens.unwrap_or(0);
    let output = counts.output_tokens.unwrap_or(0);
    ChatCompletionsUsage {
        prompt_tokens: input,
        completion_tokens: output,
        total_tokens: input + output,
        prompt_tokens_details: Some(PromptTokensDetails {
            cached_tokens: counts.cache_read_input_tokens,
            cache_write_tokens: counts.cache_creation_input_tokens,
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
    }
}

/// What the model catalog says about the deployment's model, read under `provider/model` first
/// and the bare model second, as Python's model info lookup reads it
fn catalog_facts(catalog: &Catalog, model: &str, provider: Option<&str>) -> CatalogFacts {
    let bare = model
        .split_once('/')
        .filter(|(prefix, _)| Some(*prefix) == provider)
        .map_or(model, |(_, rest)| rest);
    let Some(fields) = provider
        .and_then(|provider| catalog.get(&format!("{provider}/{bare}")))
        .or_else(|| catalog.get(bare))
    else {
        return CatalogFacts::default();
    };
    let flag = |name: &str| fields.get(name).and_then(Value::as_bool).unwrap_or(false);
    CatalogFacts {
        decisions_mode: fields
            .get("mode")
            .and_then(Value::as_str)
            .map(|mode| matches!(mode, "decisions" | "evaluation")),
        supports_box_questions: flag("supports_box_questions"),
        supports_audio_input: flag("supports_audio_input"),
        supports_video_input: flag("supports_video_input"),
    }
}

impl<H: Host, F: Format> Endpoint for DecisionsAttempt<'_, H, F> {
    const CALL_TYPE: CallType = F::CALL_TYPE;
    const OP: Op = F::OP;
    const PATH: &'static str = F::PATH;
    const ERRORS: ErrorFormat = ErrorFormat::OpenAi;

    fn usage(counts: Counts) -> Option<ChatCompletionsUsage> {
        Some(logged_usage(counts))
    }

    /// Neither Decisions format answers with an id
    fn response_id(_output: &DecisionsReply) -> Option<String> {
        None
    }

    fn is_streaming(_body: &Map<String, Value>) -> bool {
        false
    }

    fn configured_timeout<G: Host>(gateway: &Gateway<G>, _: &str) -> Option<Duration> {
        gateway.messages_settings.request_timeout()
    }

    fn render(output: DecisionsReply, _reported: ReportedModel<'_>) -> Result<Response, Error> {
        Ok(match output.body {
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

    fn counts(output: &DecisionsReply) -> Option<Counts> {
        output.usage.as_ref().map(usage_counts)
    }
}

/// A Decisions `usage` as the gateway counts tokens, the Anthropic way: the cache reads and writes
/// taken out of the input they are part of, so the router's total counts each token once
fn usage_counts(usage: &DecisionsIRUsage) -> Counts {
    let cache = usage.cached_tokens + usage.cache_write_tokens;
    Counts {
        input_tokens: Some(usage.input_tokens.saturating_sub(cache)),
        output_tokens: Some(usage.output_tokens),
        cache_creation_input_tokens: Some(usage.cache_write_tokens),
        cache_read_input_tokens: Some(usage.cached_tokens),
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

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
        #[case] supports_box_questions: bool,
    ) {
        let catalog = catalog(json!({
            "hosted_vllm/judge": {"litellm_provider": "hosted_vllm", "mode": "decisions", "supports_box_questions": true},
            "bare-judge": {"litellm_provider": "openai", "mode": "chat"},
        }));

        let facts = catalog_facts(&catalog, model, provider);

        assert_eq!(facts.decisions_mode, decisions_mode);
        assert_eq!(facts.supports_box_questions, supports_box_questions);
    }

    #[rstest]
    #[case::uncached(9, 2, 0, 0)]
    #[case::cached(40, 3, 30, 5)]
    fn the_reported_usage_is_counted_once_and_logged_with_the_input_as_the_prompt(
        #[case] input_tokens: u64,
        #[case] output_tokens: u64,
        #[case] cached_tokens: u64,
        #[case] cache_write_tokens: u64,
    ) {
        let counts = usage_counts(&DecisionsIRUsage {
            input_tokens,
            output_tokens,
            cached_tokens,
            cache_write_tokens,
            ..DecisionsIRUsage::default()
        });
        let usage = logged_usage(counts);

        assert_eq!(counts.total(), input_tokens + output_tokens);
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
                output_tokens,
                input_tokens + output_tokens,
                Some(cached_tokens),
                Some(cache_write_tokens),
            )
        );
    }
}
