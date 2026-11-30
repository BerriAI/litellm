//! Petals over HTTP (https://github.com/petals-infra/chat.petals.dev, README read 2026-11-21):
//! `POST /api/v1/generate` takes a form with `model`, `inputs`, one of `max_length` and
//! `max_new_tokens`, and the sampling parameters `do_sample` (0 is greedy, 1 samples),
//! `temperature`, `top_k`, `top_p` and `repetition_penalty`. It answers `{"ok": true, "outputs":
//! "<text>"}` or `{"ok": false, "traceback": ...}`, the traceback is never read. The README names
//! no authentication and no usage, so no key is sent and usage is estimated. It does not say
//! whether `outputs` repeats the prompt, the text is returned as the upstream gave it. The
//! in-process library mode of the reference does not exist here, only an HTTP server the
//! deployment names is called.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{ResolvedCredentials, UpstreamError};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::Value;
use url::form_urlencoded;

use crate::rest::{
    Attempt, Backend, Generation, Job, MAX_RESPONSE_BYTES, PromptAdapter, Request, Rest, RestDeps,
    endpoint, json_of, malformed, sent_failure, unexpressible,
};

pub const PROVIDER_ID: &str = "petals";
const PATH: &str = "/api/v1/generate";
const FORM: &str = "application/x-www-form-urlencoded";
const SUPPORTED: [&str; 7] = [
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "do_sample",
];

#[derive(Deserialize)]
struct Reply {
    ok: bool,
    #[serde(default)]
    outputs: Option<String>,
}

struct Petals;

pub fn adapter(deps: RestDeps) -> PromptAdapter {
    PromptAdapter::new(deps, Arc::new(Petals))
}

/// The form field of an unnamed request field: a non-negative integer for `top_k`, a number for
/// `repetition_penalty`, 0 or 1 for `do_sample`.
fn extra_field(name: &'static str, value: &Value) -> Result<String, UpstreamError> {
    let valid = match name {
        "top_k" => value.is_u64(),
        "repetition_penalty" => value.is_number(),
        _ => matches!(value.as_u64(), Some(0 | 1)),
    };
    if !valid {
        return Err(unexpressible(PROVIDER_ID, name));
    }
    Ok(value.to_string())
}

fn form(job: &Job<'_>, cap: u64) -> Result<String, UpstreamError> {
    let mut form = form_urlencoded::Serializer::new(String::new());
    form.append_pair("model", job.model)
        .append_pair("inputs", job.prompt)
        .append_pair("max_new_tokens", &cap.to_string());
    if let Some(temperature) = job.sampling.temperature {
        form.append_pair("temperature", &temperature.to_string());
    }
    if let Some(top_p) = job.sampling.top_p {
        form.append_pair("top_p", &top_p.to_string());
    }
    for name in ["top_k", "repetition_penalty", "do_sample"] {
        if let Some(value) = job.sampling.extra.get(name) {
            form.append_pair(name, &extra_field(name, value)?);
        }
    }
    Ok(form.finish())
}

impl Backend for Petals {
    fn id(&self) -> &'static str {
        PROVIDER_ID
    }

    fn credentials_for(&self, _: &SecretValue) -> Option<ResolvedCredentials> {
        Some(ResolvedCredentials::None)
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
            let body = form(&job, cap)?;
            let request = Request {
                method: Method::POST,
                url: endpoint(attempt.deployment.base_url, PATH),
                content_type: Some(FORM),
                headers: Vec::new(),
                body: body.into_bytes().into(),
            };
            let bytes = rest.exchange(attempt, request, MAX_RESPONSE_BYTES).await?;
            let reply: Reply = serde_json::from_value(json_of(&bytes)?).map_err(|_| malformed())?;
            match (reply.ok, reply.outputs) {
                (true, Some(text)) => Ok(Generation::text(text)),
                (true, None) => Err(malformed()),
                (false, _) => {
                    tracing::debug!("petals_generation_failed");
                    Err(sent_failure(UpstreamErrorClass::Server))
                }
            }
        })
    }
}
