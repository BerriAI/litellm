//! Predibase generate. Evidence is third party: the Predibase docs now redirect to another site
//! (read 2026-11-21), so the contract is Hugging Face Text Generation Inference's `POST /generate`
//! (https://raw.githubusercontent.com/huggingface/text-generation-inference/main/docs/openapi.json,
//! read 2026-11-21: `inputs` and `parameters` with `max_new_tokens`, `temperature` > 0, `top_p` in
//! (0, 1], `top_k` > 0, `repetition_penalty` > 0, `seed`, `stop` of at most 4, `return_full_text`,
//! `details`; the answer `generated_text`; errors `{error, error_type}`) and the reference gateway
//! (`litellm/llms/predibase`) for the Predibase URL
//! `{base}/{tenant}/deployments/v2/llms/{model}/generate`, `Authorization: Bearer` and the default
//! host `https://serving.app.predibase.com`. The tenant is the deployment's `tenant_id` provider
//! parameter. A temperature the schema refuses (zero or less) is refused here, the reference
//! rewrites it to 0.01. `n`, `response_format` and streaming are not forwarded, the reference maps
//! `n` to `best_of`. The prompt comes from the deployment's template, the generation alone is
//! asked for (`return_full_text`, no `details`), the text is returned as the upstream gave it
//! (the reference strips special chat tokens). Usage is estimated, no token count is read.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{ResolvedCredentials, UpstreamError};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::rest::{
    Attempt, Backend, Generation, Job, MAX_RESPONSE_BYTES, PromptAdapter, Request, Rest, RestDeps,
    header_credentials, json_of, malformed, model_url, refused, sent_failure, unexpressible,
};

pub const PROVIDER_ID: &str = "predibase";
/// Deployment parameter: the Predibase tenant the model is served under.
pub const PARAM_TENANT_ID: &str = "tenant_id";
const JSON: &str = "application/json";
const MAX_STOP: usize = 4;
const SUPPORTED: [&str; 8] = [
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "stop",
    "seed",
    "top_k",
    "repetition_penalty",
];

#[derive(Deserialize)]
struct Reply {
    #[serde(default)]
    generated_text: Option<String>,
    #[serde(default)]
    error: Option<Value>,
}

struct Predibase;

pub fn adapter(deps: RestDeps) -> PromptAdapter {
    PromptAdapter::new(deps, Arc::new(Predibase))
}

fn positive(name: &'static str, value: f64) -> Result<f64, UpstreamError> {
    if value > 0.0 {
        Ok(value)
    } else {
        Err(unexpressible(PROVIDER_ID, name))
    }
}

fn parameters(job: &Job<'_>, cap: u64) -> Result<Value, UpstreamError> {
    let sampling = &job.sampling;
    let mut parameters = Map::new();
    parameters.insert("max_new_tokens".to_owned(), json!(cap));
    parameters.insert("return_full_text".to_owned(), Value::Bool(false));
    parameters.insert("details".to_owned(), Value::Bool(false));
    if let Some(temperature) = sampling.temperature {
        parameters.insert(
            "temperature".to_owned(),
            json!(positive("temperature", temperature)?),
        );
    }
    if let Some(top_p) = sampling.top_p {
        if top_p > 1.0 {
            return Err(unexpressible(PROVIDER_ID, "top_p"));
        }
        parameters.insert("top_p".to_owned(), json!(positive("top_p", top_p)?));
    }
    if let Some(seed) = sampling.seed {
        parameters.insert("seed".to_owned(), json!(seed));
    }
    if !sampling.stop.is_empty() {
        if sampling.stop.len() > MAX_STOP {
            return Err(unexpressible(PROVIDER_ID, "stop"));
        }
        parameters.insert("stop".to_owned(), json!(sampling.stop));
    }
    if let Some(top_k) = sampling.extra.get("top_k") {
        match top_k.as_u64().filter(|k| *k > 0) {
            Some(k) => parameters.insert("top_k".to_owned(), json!(k)),
            None => return Err(unexpressible(PROVIDER_ID, "top_k")),
        };
    }
    if let Some(penalty) = sampling.extra.get("repetition_penalty") {
        match penalty.as_f64().filter(|p| *p > 0.0) {
            Some(p) => parameters.insert("repetition_penalty".to_owned(), json!(p)),
            None => return Err(unexpressible(PROVIDER_ID, "repetition_penalty")),
        };
    }
    Ok(Value::Object(parameters))
}

impl Backend for Predibase {
    fn id(&self) -> &'static str {
        PROVIDER_ID
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(header_credentials(
            "authorization",
            format!("Bearer {}", key.expose()),
        ))
    }

    fn supported(&self) -> &'static [&'static str] {
        &SUPPORTED
    }

    fn requires_cap(&self) -> bool {
        true
    }

    fn enforces_cap(&self) -> bool {
        true
    }

    fn generate<'a>(
        &'a self,
        rest: &'a Rest,
        attempt: &'a Attempt<'a>,
        job: Job<'a>,
    ) -> BoxFuture<'a, Result<Generation, UpstreamError>> {
        Box::pin(async move {
            let cap = job
                .sampling
                .cap
                .ok_or_else(|| unexpressible(PROVIDER_ID, "call_without_output_cap"))?;
            let tenant = attempt
                .deployment
                .provider_params
                .get(PARAM_TENANT_ID)
                .filter(|tenant| !tenant.is_empty())
                .ok_or_else(|| {
                    tracing::error!("predibase_deployment_without_a_tenant_id");
                    refused(UpstreamErrorClass::Server)
                })?;
            let body = json!({"inputs": job.prompt, "parameters": parameters(&job, cap)?});
            let request = Request {
                method: Method::POST,
                url: model_url(
                    attempt.deployment.base_url,
                    &[tenant, "deployments", "v2", "llms", job.model, "generate"],
                )?,
                content_type: Some(JSON),
                headers: Vec::new(),
                body: serde_json::to_vec(&body)
                    .map_err(|_| refused(UpstreamErrorClass::Server))?
                    .into(),
            };
            let bytes = rest.exchange(attempt, request, MAX_RESPONSE_BYTES).await?;
            let reply: Reply = serde_json::from_value(json_of(&bytes)?).map_err(|_| malformed())?;
            if reply.error.as_ref().is_some_and(|error| !error.is_null()) {
                tracing::debug!("predibase_error_in_a_response_body");
                return Err(sent_failure(UpstreamErrorClass::Server));
            }
            reply
                .generated_text
                .map(Generation::text)
                .ok_or_else(malformed)
        })
    }
}
