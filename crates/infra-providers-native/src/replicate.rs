//! Replicate (https://replicate.com/docs/reference/http and .../topics/predictions/create-a-prediction,
//! read 2026-11-21): `POST {base}/predictions` with `version` (an `owner/model`, an
//! `owner/model:version` or a version id) and `input`, the `Prefer: wait=n` header holds the answer
//! for up to n seconds, an unfinished prediction is read from `urls.get` until its status is
//! `succeeded`, `failed` or `canceled`. Auth is `Authorization: Bearer`. The only usage figures
//! are times, so usage is estimated and the output cap is not enforced. The page defines no input
//! names, a model's schema does: the prompt is sent as `input.prompt`, the name the reference uses
//! and the vendor does not state, and no sampling parameter is forwarded. The poll is bound by the
//! attempt's window and the prediction is cancelled when the window ends. The deployment's base
//! URL is the only origin the poll and the cancel may reach, the transport refuses any other.

use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_core::deadline::complete_by;
use litellm_ports::provider::{ResolvedCredentials, UpstreamError};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::rest::{
    Attempt, Backend, Generation, Job, MAX_RESPONSE_BYTES, PromptAdapter, Request, Rest, RestDeps,
    endpoint, header_credentials, json_of, malformed, sent_failure,
};

pub const PROVIDER_ID: &str = "replicate";
const PATH: &str = "/predictions";
const JSON: &str = "application/json";
const POLL_INTERVAL: Duration = Duration::from_secs(1);
const CANCEL_WINDOW: Duration = Duration::from_secs(5);
const MAX_WAIT_SECONDS: u64 = 60;

#[derive(Deserialize)]
struct Prediction {
    status: String,
    #[serde(default)]
    output: Option<Value>,
    #[serde(default)]
    urls: Option<Urls>,
}

#[derive(Deserialize)]
struct Urls {
    get: Option<String>,
    cancel: Option<String>,
}

struct Replicate;

pub fn adapter(deps: RestDeps) -> PromptAdapter {
    PromptAdapter::new(deps, Arc::new(Replicate))
}

/// The text of a finished prediction: a string, or the strings a language model streams as a list.
fn text_of(output: Option<Value>) -> Result<String, UpstreamError> {
    match output {
        Some(Value::String(text)) => Ok(text),
        Some(Value::Array(parts)) => parts
            .into_iter()
            .map(|part| match part {
                Value::String(text) => Ok(text),
                _ => Err(malformed()),
            })
            .collect(),
        _ => Err(malformed()),
    }
}

fn wait_seconds(deadline: Instant) -> u64 {
    deadline
        .saturating_duration_since(Instant::now())
        .as_secs()
        .clamp(1, MAX_WAIT_SECONDS)
}

/// A prediction URL the response gave, in the deployment's own origin or not at all.
fn prediction_url(raw: Option<&str>) -> Result<Url, UpstreamError> {
    raw.and_then(|raw| Url::parse(raw).ok())
        .ok_or_else(malformed)
}

async fn read(
    rest: &Rest,
    attempt: &Attempt<'_>,
    request: Request,
) -> Result<Prediction, UpstreamError> {
    let bytes = rest.send(attempt, request, MAX_RESPONSE_BYTES).await?;
    serde_json::from_value(json_of(&bytes)?).map_err(|_| malformed())
}

fn get(url: Url) -> Request {
    Request {
        method: Method::GET,
        url,
        content_type: None,
        headers: Vec::new(),
        body: bytes::Bytes::new(),
    }
}

async fn cancel(rest: &Rest, attempt: &Attempt<'_>, url: Option<&str>) {
    let Ok(url) = prediction_url(url) else {
        tracing::warn!("replicate_prediction_not_cancelled_no_url");
        return;
    };
    let request = Request {
        method: Method::POST,
        url,
        content_type: None,
        headers: Vec::new(),
        body: bytes::Bytes::new(),
    };
    let deadline = Instant::now() + CANCEL_WINDOW;
    if complete_by(rest.send(attempt, request, MAX_RESPONSE_BYTES), deadline)
        .await
        .is_err()
    {
        tracing::warn!("replicate_prediction_cancel_failed");
    }
}

fn settled(prediction: Prediction) -> Result<String, UpstreamError> {
    match prediction.status.as_str() {
        "succeeded" => text_of(prediction.output),
        _ => {
            tracing::debug!(status = %prediction.status, "replicate_prediction_did_not_succeed");
            Err(sent_failure(UpstreamErrorClass::Server))
        }
    }
}

fn running(status: &str) -> bool {
    matches!(status, "starting" | "processing")
}

/// Once the prediction was created, every failure may have reached the upstream.
fn after_create(err: UpstreamError) -> UpstreamError {
    UpstreamError { sent: true, ..err }
}

impl Backend for Replicate {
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
        &[]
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
            let deadline = attempt.deadline();
            let body = json!({"version": job.model, "input": {"prompt": job.prompt}});
            let create = Request {
                method: Method::POST,
                url: endpoint(attempt.deployment.base_url, PATH),
                content_type: Some(JSON),
                headers: vec![("prefer", format!("wait={}", wait_seconds(deadline)))],
                body: serde_json::to_vec(&body)
                    .map_err(|_| crate::rest::refused(UpstreamErrorClass::Server))?
                    .into(),
            };
            let mut prediction = complete_by(read(rest, attempt, create), deadline).await?;
            let cancel_url = prediction
                .urls
                .as_ref()
                .and_then(|urls| urls.cancel.clone());
            while running(&prediction.status) {
                let poll = async {
                    let url = prediction_url(
                        prediction
                            .urls
                            .as_ref()
                            .and_then(|urls| urls.get.as_deref()),
                    )
                    .map_err(after_create)?;
                    tokio::time::sleep(POLL_INTERVAL).await;
                    read(rest, attempt, get(url)).await.map_err(after_create)
                };
                match complete_by(poll, deadline).await {
                    Ok(next) => prediction = next,
                    Err(err) => {
                        cancel(rest, attempt, cancel_url.as_deref()).await;
                        return Err(err);
                    }
                }
            }
            settled(prediction).map(Generation::text)
        })
    }
}
