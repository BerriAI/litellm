//! AWS SageMaker real-time endpoints, Hugging Face TGI payload. Evidence is the reference gateway
//! (`litellm/llms/sagemaker/completion/transformation.py` and `handler.py`, read 2026-11-27, not
//! recorded): `POST https://runtime.sagemaker.{region}.amazonaws.com/endpoints/{endpoint}/invocations`
//! signed with SigV4 (service `sagemaker`), the body `{inputs, parameters}` with `inputs` the prompt
//! the deployment's template renders and `parameters` of `temperature`, `top_p`, `max_new_tokens`
//! and `stop`, and the answer `generation` or `generated_text`, alone or as the first item of a
//! list. An echo of the prompt is cut from the answer when the prompt carries `<s>`, as the
//! reference does. The container behind an endpoint decides its real payload, so this is the
//! reference's default shape only. The endpoint is the deployment's upstream model, the region the
//! deployment's `region` parameter, else the one in the endpoint host. An organization's
//! deployment reaches only an official `runtime.sagemaker` host over https in that region, and a
//! request is signed only for such a host or for a gateway-wide deployment's own endpoint. A
//! credential must be an AWS identity: a client key, a missing credential and the host's own
//! identity are refused. NOT implemented: streaming (`invocations-response-stream`), `n` (the
//! reference maps it to `best_of`), a zero temperature (the reference rewrites it to 0.01), the
//! inference component and custom attribute headers, embeddings, the Messages API variant
//! (`sagemaker_chat`) and Nova (`sagemaker_nova`) here: both are `infra-providers-aws`. Usage is estimated, the cap is not treated as
//! enforced.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{DeploymentView, ResolvedCredentials, UpstreamError};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};

use crate::rest::{
    Attempt, Backend, Generation, Job, MAX_RESPONSE_BYTES, PromptAdapter, Request, Rest, RestDeps,
    Signing, json_of, malformed, model_url, refused, unexpressible,
};

pub const PROVIDER_ID: &str = "sagemaker";
/// Deployment parameter: the AWS region requests are signed for.
pub const PARAM_REGION: &str = "region";
const SERVICE: &str = "sagemaker";
const JSON: &str = "application/json";
const BOS: &str = "<s>";
const MAX_REGION_BYTES: usize = 32;
const SUPPORTED: [&str; 5] = [
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "stop",
];

struct Sagemaker;

pub fn adapter(deps: RestDeps) -> PromptAdapter {
    PromptAdapter::new(deps, Arc::new(Sagemaker))
}

fn valid_region(region: &str) -> bool {
    !region.is_empty()
        && region.len() <= MAX_REGION_BYTES
        && region
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

/// The region of a `runtime[-fips].sagemaker.<region>.amazonaws.com[.cn]` host.
fn region_of_host(host: &str) -> Option<&str> {
    let labels: Vec<&str> = host.split('.').collect();
    let (runtime, region, domain) = match labels.as_slice() {
        [runtime, "sagemaker", region, domain @ ..] => (*runtime, *region, domain),
        _ => return None,
    };
    (matches!(runtime, "runtime" | "runtime-fips")
        && matches!(domain, ["amazonaws", "com"] | ["amazonaws", "com", "cn"])
        && valid_region(region))
    .then_some(region)
}

/// The signing region of `d`, or `None` when the endpoint may not be signed for. An
/// organization's endpoint must be an official https host in the region it names.
fn signing_region(d: &DeploymentView<'_>) -> Option<String> {
    let host_region = d.base_url.host_str().and_then(region_of_host);
    let named = d.provider_params.get(PARAM_REGION).map(String::as_str);
    if d.row.owner_org.is_some() {
        let url = d.base_url;
        let official = url.scheme() == "https"
            && url.port().is_none()
            && url.username().is_empty()
            && url.password().is_none();
        let region = host_region?;
        return (official && named.is_none_or(|named| named == region)).then(|| region.to_owned());
    }
    named
        .or(host_region)
        .filter(|region| valid_region(region))
        .map(str::to_owned)
}

fn parameters(job: &Job<'_>) -> Result<Value, UpstreamError> {
    let sampling = &job.sampling;
    let mut parameters = Map::new();
    if let Some(cap) = sampling.cap {
        if cap == 0 {
            return Err(unexpressible(PROVIDER_ID, "max_tokens"));
        }
        parameters.insert("max_new_tokens".to_owned(), json!(cap));
    }
    if let Some(temperature) = sampling.temperature {
        if temperature <= 0.0 {
            return Err(unexpressible(PROVIDER_ID, "temperature"));
        }
        parameters.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(top_p) = sampling.top_p {
        parameters.insert("top_p".to_owned(), json!(top_p));
    }
    if !sampling.stop.is_empty() {
        parameters.insert("stop".to_owned(), json!(sampling.stop));
    }
    Ok(Value::Object(parameters))
}

fn text_of(value: Value) -> Result<String, UpstreamError> {
    let item = match value {
        Value::Array(items) => items.into_iter().next().ok_or_else(malformed)?,
        other => other,
    };
    let Value::Object(mut fields) = item else {
        return Err(malformed());
    };
    match fields
        .remove("generation")
        .or_else(|| fields.remove("generated_text"))
    {
        Some(Value::String(text)) => Ok(text),
        _ => Err(malformed()),
    }
}

fn without_echo(text: String, prompt: &str) -> String {
    if prompt.contains(BOS) && text.starts_with(prompt) {
        text.replacen(prompt, "", 1)
    } else {
        text
    }
}

impl Backend for Sagemaker {
    fn id(&self) -> &'static str {
        PROVIDER_ID
    }

    fn credentials_for(&self, _: &SecretValue) -> Option<ResolvedCredentials> {
        None
    }

    fn supported(&self) -> &'static [&'static str] {
        &SUPPORTED
    }

    fn enforces_cap(&self) -> bool {
        false
    }

    fn generate<'a>(
        &'a self,
        rest: &'a Rest,
        attempt: &'a Attempt<'a>,
        job: Job<'a>,
    ) -> BoxFuture<'a, Result<Generation, UpstreamError>> {
        Box::pin(async move {
            if !matches!(attempt.credentials, ResolvedCredentials::AwsSigV4(_)) {
                tracing::error!("sagemaker_call_without_an_aws_identity");
                return Err(refused(UpstreamErrorClass::Auth));
            }
            let Some(region) = signing_region(attempt.deployment) else {
                tracing::error!(
                    deployment = %attempt.deployment.row.id,
                    "sagemaker_endpoint_is_not_signable"
                );
                return Err(refused(UpstreamErrorClass::Server));
            };
            let body = json!({"inputs": job.prompt, "parameters": parameters(&job)?});
            let request = Request {
                method: Method::POST,
                url: model_url(
                    attempt.deployment.base_url,
                    &["endpoints", job.model, "invocations"],
                )?,
                content_type: Some(JSON),
                headers: Vec::new(),
                body: serde_json::to_vec(&body)
                    .map_err(|_| refused(UpstreamErrorClass::Server))?
                    .into(),
            };
            let signing = Signing {
                service: SERVICE,
                region,
            };
            let bytes = rest
                .exchange_signed(attempt, request, signing, MAX_RESPONSE_BYTES)
                .await?;
            let text = text_of(json_of(&bytes)?)?;
            Ok(Generation::text(without_echo(text, job.prompt)))
        })
    }
}
