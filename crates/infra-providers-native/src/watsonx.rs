//! IBM watsonx.ai chat (`watsonx`) and text generation (`watsonx_text`). Evidence is the reference
//! gateway (`litellm/llms/watsonx/common_utils.py`, `chat/transformation.py`, `chat/handler.py`,
//! `completion/transformation.py` and `litellm/types/llms/watsonx.py`, read 2026-11-28, not
//! recorded): `POST {base}/ml/v1/text/chat` and `POST {base}/ml/v1/text/generation`, both with
//! `?version=` (default `2024-03-13`, the deployment's `api_version` parameter), a Bearer token and
//! a body that names the model with `model_id` and the scope with `project_id` or else `space_id`
//! (the deployment's parameters, `project_id` first when both are set). A model written
//! `deployment/<id>` goes to `/ml/v1/deployments/<id>/text/{chat,generation}` with neither field.
//! The chat takes the messages as they are and answers in the chat completion shape. The text
//! generation takes the prompt the deployment's template renders under `input`, the sampling
//! parameters under `parameters` (`max_new_tokens`, `temperature`, `top_p`, `stop_sequences`,
//! `random_seed`) and answers under `results[0]` with token counts and a `stop_reason`. The token
//! is an IBM IAM access token the gateway exchanges from the credential's API key, or a client's
//! own key sent as the Bearer token. The reference's `decoding_method`, `moderations`, zen API key,
//! the model-name prompt templates, tools, `response_format`, `n`, streaming, embeddings, rerank
//! and transcription are not done. Chat serves text messages of the system, user and assistant
//! roles only, an answer that carries tool calls, anything but one text choice or a finish reason
//! outside `stop`, `length` and `content_filter` (generation: `eos_token`, `stop_sequence`,
//! `max_tokens`, `token_limit`) is a failure. The output cap is not treated as enforced.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{ResolvedCredentials, UpstreamError};
use litellm_protocol::chat;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::prompt::text_of;
use crate::rest::{
    Attempt, Backend, Generation, Job, MAX_RESPONSE_BYTES, PromptAdapter, Request, Rest, RestDeps,
    header_credentials, json_of, malformed, model_url, refused, unexpressible,
};

pub const PROVIDER_ID: &str = "watsonx";
pub const TEXT_PROVIDER_ID: &str = "watsonx_text";
/// Deployment parameter: the watsonx.ai project the call is made in.
pub const PARAM_PROJECT_ID: &str = litellm_domain::passthrough::provider::PARAM_PROJECT_ID;
/// Deployment parameter: the deployment space the call is made in, used when no project is named.
pub const PARAM_SPACE_ID: &str = litellm_domain::passthrough::provider::PARAM_SPACE_ID;
/// Deployment parameter: the API `version` query value.
pub const PARAM_API_VERSION: &str = litellm_domain::passthrough::provider::PARAM_API_VERSION;
const DEFAULT_API_VERSION: &str =
    litellm_domain::passthrough::provider::WATSONX_DEFAULT_API_VERSION;
const DEPLOYMENT_PREFIX: &str = "deployment/";
const JSON: &str = "application/json";
const ROLES: [&str; 3] = ["system", "user", "assistant"];
const CHAT_FINISH_REASONS: [&str; 3] = ["stop", "length", "content_filter"];
const SUPPORTED: [&str; 6] = [
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "stop",
    "seed",
];

#[derive(Clone, Copy)]
enum Operation {
    Chat,
    Generation,
}

impl Operation {
    fn leaf(self) -> &'static str {
        match self {
            Operation::Chat => "chat",
            Operation::Generation => "generation",
        }
    }
}

fn parameter<'a>(attempt: &'a Attempt<'_>, name: &str) -> Result<Option<&'a str>, UpstreamError> {
    match attempt
        .deployment
        .provider_params
        .get(name)
        .map(String::as_str)
    {
        Some("") => {
            tracing::error!(
                parameter = name,
                "watsonx_deployment_with_an_empty_parameter"
            );
            Err(refused(UpstreamErrorClass::Server))
        }
        value => Ok(value),
    }
}

fn target(attempt: &Attempt<'_>, model: &str, operation: Operation) -> Result<Url, UpstreamError> {
    let version = parameter(attempt, PARAM_API_VERSION)?.unwrap_or(DEFAULT_API_VERSION);
    let leaf = operation.leaf();
    let mut url = match model.strip_prefix(DEPLOYMENT_PREFIX) {
        Some(id) => model_url(
            attempt.deployment.base_url,
            &["ml", "v1", "deployments", id, "text", leaf],
        )?,
        None => model_url(attempt.deployment.base_url, &["ml", "v1", "text", leaf])?,
    };
    url.query_pairs_mut().append_pair(
        litellm_domain::passthrough::provider::WATSONX_VERSION_QUERY,
        version,
    );
    Ok(url)
}

fn scope(attempt: &Attempt<'_>, model: &str) -> Result<Map<String, Value>, UpstreamError> {
    if model.starts_with(DEPLOYMENT_PREFIX) {
        return Ok(Map::new());
    }
    let (name, id) = match (
        parameter(attempt, PARAM_PROJECT_ID)?,
        parameter(attempt, PARAM_SPACE_ID)?,
    ) {
        (Some(project), _) => (PARAM_PROJECT_ID, project),
        (None, Some(space)) => (PARAM_SPACE_ID, space),
        (None, None) => {
            tracing::error!("watsonx_deployment_with_neither_project_nor_space");
            return Err(refused(UpstreamErrorClass::Server));
        }
    };
    Ok(Map::from_iter([
        ("model_id".to_owned(), json!(model)),
        (name.to_owned(), json!(id)),
    ]))
}

async fn exchange(
    rest: &Rest,
    attempt: &Attempt<'_>,
    model: &str,
    operation: Operation,
    fields: Map<String, Value>,
) -> Result<Value, UpstreamError> {
    let mut body = scope(attempt, model)?;
    body.extend(fields);
    let request = Request {
        method: Method::POST,
        url: target(attempt, model, operation)?,
        content_type: Some(JSON),
        headers: Vec::new(),
        body: serde_json::to_vec(&Value::Object(body))
            .map_err(|_| refused(UpstreamErrorClass::Server))?
            .into(),
    };
    let bytes = rest.exchange(attempt, request, MAX_RESPONSE_BYTES).await?;
    json_of(&bytes)
}

fn bearer(key: &SecretValue) -> ResolvedCredentials {
    header_credentials("authorization", format!("Bearer {}", key.expose()))
}

#[derive(Deserialize)]
struct ChatReply {
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: Option<ChatUsage>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct ChatMessage {
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    function_call: Option<Value>,
}

#[derive(Deserialize)]
struct ChatUsage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct GenerationReply {
    results: Vec<GenerationResult>,
}

#[derive(Deserialize)]
struct GenerationResult {
    generated_text: String,
    #[serde(default)]
    input_token_count: Option<u64>,
    #[serde(default)]
    generated_token_count: Option<u64>,
    stop_reason: String,
}

struct Watsonx;

struct WatsonxText;

pub fn adapter(deps: RestDeps) -> PromptAdapter {
    PromptAdapter::new(deps, Arc::new(Watsonx))
}

pub fn text_adapter(deps: RestDeps) -> PromptAdapter {
    PromptAdapter::new(deps, Arc::new(WatsonxText))
}

fn messages(messages: &[chat::Message]) -> Result<Vec<Value>, UpstreamError> {
    messages
        .iter()
        .map(|message| {
            let role = message.role.as_str();
            if !ROLES.contains(&role) || message.tool_calls.is_some() {
                return Err(unexpressible(PROVIDER_ID, "message_role"));
            }
            let content =
                text_of(message).map_err(|_| unexpressible(PROVIDER_ID, "message_content"))?;
            Ok(json!({"role": role, "content": content}))
        })
        .collect()
}

fn chat_fields(job: &Job<'_>) -> Result<Map<String, Value>, UpstreamError> {
    let sampling = &job.sampling;
    let mut fields = Map::new();
    fields.insert("messages".to_owned(), Value::Array(messages(job.messages)?));
    if let Some(cap) = sampling.cap {
        fields.insert("max_tokens".to_owned(), json!(cap));
    }
    if let Some(temperature) = sampling.temperature {
        fields.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(top_p) = sampling.top_p {
        fields.insert("top_p".to_owned(), json!(top_p));
    }
    if !sampling.stop.is_empty() {
        fields.insert("stop".to_owned(), json!(sampling.stop));
    }
    if let Some(seed) = sampling.seed {
        fields.insert("seed".to_owned(), json!(seed));
    }
    Ok(fields)
}

fn chat_generation(reply: ChatReply) -> Result<Generation, UpstreamError> {
    let mut choices = reply.choices.into_iter();
    let (Some(choice), None) = (choices.next(), choices.next()) else {
        return Err(malformed());
    };
    let message = choice.message;
    if message.function_call.is_some() || message.tool_calls.is_some_and(|calls| !calls.is_empty())
    {
        tracing::debug!("watsonx_answer_with_tool_calls");
        return Err(malformed());
    }
    let finish_reason = match choice.finish_reason.as_deref() {
        None => None,
        Some(reason) => Some(
            *CHAT_FINISH_REASONS
                .iter()
                .find(|known| **known == reason)
                .ok_or_else(malformed)?,
        ),
    };
    let tokens = reply
        .usage
        .and_then(|usage| usage.prompt_tokens.zip(usage.completion_tokens));
    Ok(Generation {
        tokens,
        finish_reason,
        ..Generation::text(message.content.ok_or_else(malformed)?)
    })
}

fn generation_fields(job: &Job<'_>) -> Map<String, Value> {
    let sampling = &job.sampling;
    let mut parameters = Map::new();
    if let Some(cap) = sampling.cap {
        parameters.insert("max_new_tokens".to_owned(), json!(cap));
    }
    if let Some(temperature) = sampling.temperature {
        parameters.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(top_p) = sampling.top_p {
        parameters.insert("top_p".to_owned(), json!(top_p));
    }
    if !sampling.stop.is_empty() {
        parameters.insert("stop_sequences".to_owned(), json!(sampling.stop));
    }
    if let Some(seed) = sampling.seed {
        parameters.insert("random_seed".to_owned(), json!(seed));
    }
    Map::from_iter([
        ("input".to_owned(), json!(job.prompt)),
        ("parameters".to_owned(), Value::Object(parameters)),
    ])
}

fn text_generation(reply: GenerationReply) -> Result<Generation, UpstreamError> {
    let mut results = reply.results.into_iter();
    let (Some(result), None) = (results.next(), results.next()) else {
        return Err(malformed());
    };
    let finish_reason = match result.stop_reason.as_str() {
        "eos_token" | "stop_sequence" => "stop",
        "max_tokens" | "token_limit" => "length",
        _ => return Err(malformed()),
    };
    Ok(Generation {
        tokens: result.input_token_count.zip(result.generated_token_count),
        finish_reason: Some(finish_reason),
        ..Generation::text(result.generated_text)
    })
}

impl Backend for Watsonx {
    fn id(&self) -> &'static str {
        PROVIDER_ID
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(bearer(key))
    }

    fn supported(&self) -> &'static [&'static str] {
        &SUPPORTED
    }

    fn serves_completions(&self) -> bool {
        false
    }

    fn renders_prompt(&self) -> bool {
        false
    }

    fn enforces_cap(&self) -> bool {
        false
    }

    fn reports_usage(&self) -> bool {
        true
    }

    fn generate<'a>(
        &'a self,
        rest: &'a Rest,
        attempt: &'a Attempt<'a>,
        job: Job<'a>,
    ) -> BoxFuture<'a, Result<Generation, UpstreamError>> {
        Box::pin(async move {
            let fields = chat_fields(&job)?;
            let answer = exchange(rest, attempt, job.model, Operation::Chat, fields).await?;
            let reply: ChatReply = serde_json::from_value(answer).map_err(|_| malformed())?;
            chat_generation(reply)
        })
    }
}

impl Backend for WatsonxText {
    fn id(&self) -> &'static str {
        TEXT_PROVIDER_ID
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(bearer(key))
    }

    fn supported(&self) -> &'static [&'static str] {
        &SUPPORTED
    }

    fn enforces_cap(&self) -> bool {
        false
    }

    fn reports_usage(&self) -> bool {
        true
    }

    fn generate<'a>(
        &'a self,
        rest: &'a Rest,
        attempt: &'a Attempt<'a>,
        job: Job<'a>,
    ) -> BoxFuture<'a, Result<Generation, UpstreamError>> {
        Box::pin(async move {
            let fields = generation_fields(&job);
            let answer = exchange(rest, attempt, job.model, Operation::Generation, fields).await?;
            let reply: GenerationReply = serde_json::from_value(answer).map_err(|_| malformed())?;
            text_generation(reply)
        })
    }
}
