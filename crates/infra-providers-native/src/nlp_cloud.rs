//! NLP Cloud generation. Evidence is third party, not the vendor's docs (docs.nlpcloud.com answered
//! 403 on 2026-11-21): the vendor's own Python client
//! (https://github.com/nlpcloud/nlpcloud-python, `nlpcloud/__init__.py`, read 2026-11-21) for
//! `POST {base}/{model}/generation` under `https://api.nlpcloud.io/v1/`, `Authorization: Token
//! <key>` and the body fields `text`, `max_length`, `length_no_input`, `end_sequence`,
//! `remove_input`, `num_beams`, `num_return_sequences`, `top_k`, `top_p`, `temperature`,
//! `repetition_penalty`, `bad_words`, `remove_end_sequence`; and the reference gateway
//! (`litellm/llms/nlp_cloud`) for the field meanings (its docstring of the vendor page), the answer
//! `generated_text` with `nb_input_tokens` and `nb_generated_tokens`, and an `error` key. The cap
//! is sent as `max_length` with `length_no_input` and the input is removed from the answer
//! (`remove_input`), so the cap counts new tokens and the text is the generation alone; the
//! reference sends neither. `stop` is not forwarded: the reference names it `stop_sequences`, the
//! client has `end_sequence`. Token counts are read when the answer carries both and are an
//! estimate otherwise. Streaming is not offered. A GPU or async variant of the service is a
//! different base the deployment names.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{ResolvedCredentials, UpstreamError};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::rest::{
    Attempt, Backend, Generation, Job, MAX_RESPONSE_BYTES, PromptAdapter, Request, Rest, RestDeps,
    header_credentials, json_of, malformed, model_url, refused, sent_failure, unexpressible,
};

pub const PROVIDER_ID: &str = "nlp_cloud";
const JSON: &str = "application/json";
const SUPPORTED: [&str; 6] = [
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
];

#[derive(Deserialize)]
struct Reply {
    #[serde(default)]
    generated_text: Option<String>,
    #[serde(default)]
    nb_input_tokens: Option<u64>,
    #[serde(default)]
    nb_generated_tokens: Option<u64>,
    #[serde(default)]
    error: Option<Value>,
}

struct NlpCloud;

pub fn adapter(deps: RestDeps) -> PromptAdapter {
    PromptAdapter::new(deps, Arc::new(NlpCloud))
}

fn number(name: &'static str, value: &Value) -> Result<Value, UpstreamError> {
    let valid = match name {
        "top_k" => value.is_u64(),
        _ => value.is_number(),
    };
    if valid {
        Ok(value.clone())
    } else {
        Err(unexpressible(PROVIDER_ID, name))
    }
}

fn body(job: &Job<'_>) -> Result<Value, UpstreamError> {
    let mut body = Map::new();
    body.insert("text".to_owned(), Value::from(job.prompt));
    body.insert("remove_input".to_owned(), Value::Bool(true));
    if let Some(cap) = job.sampling.cap {
        body.insert("max_length".to_owned(), Value::from(cap));
        body.insert("length_no_input".to_owned(), Value::Bool(true));
    }
    if let Some(temperature) = job.sampling.temperature {
        body.insert("temperature".to_owned(), Value::from(temperature));
    }
    if let Some(top_p) = job.sampling.top_p {
        body.insert("top_p".to_owned(), Value::from(top_p));
    }
    for name in ["top_k", "repetition_penalty"] {
        if let Some(value) = job.sampling.extra.get(name) {
            body.insert(name.to_owned(), number(name, value)?);
        }
    }
    Ok(Value::Object(body))
}

impl Backend for NlpCloud {
    fn id(&self) -> &'static str {
        PROVIDER_ID
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(header_credentials(
            "authorization",
            format!("Token {}", key.expose()),
        ))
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
            let body = body(&job)?;
            let request = Request {
                method: Method::POST,
                url: model_url(attempt.deployment.base_url, &[job.model, "generation"])?,
                content_type: Some(JSON),
                headers: Vec::new(),
                body: serde_json::to_vec(&body)
                    .map_err(|_| refused(UpstreamErrorClass::Server))?
                    .into(),
            };
            let bytes = rest.exchange(attempt, request, MAX_RESPONSE_BYTES).await?;
            let reply: Reply = serde_json::from_value(json_of(&bytes)?).map_err(|_| malformed())?;
            if reply.error.as_ref().is_some_and(|error| !error.is_null()) {
                tracing::debug!("nlp_cloud_error_in_a_response_body");
                return Err(sent_failure(UpstreamErrorClass::Server));
            }
            let text = reply.generated_text.ok_or_else(malformed)?;
            Ok(Generation {
                tokens: reply.nb_input_tokens.zip(reply.nb_generated_tokens),
                ..Generation::text(text)
            })
        })
    }
}
