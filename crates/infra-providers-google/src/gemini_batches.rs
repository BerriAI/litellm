//! Gemini API batch mode (design §7.4.2 E-P5T22-9): `models/{model}:batchGenerateContent` over a
//! Files API input file. The OpenAI lines are translated to `{"key", "request"}` lines when the
//! file is uploaded (`gemini_files`, the Files API cannot return an uploaded file), so the custom
//! id is the line key and comes back on the result rows. The result file is the generated file
//! `output.responsesFile`; the error file is the virtual `batch-error/{token}` over the same
//! rows. Only `/v1/chat/completions` lines are served.

use std::collections::BTreeSet;

use bytes::Bytes;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_providers_core::services::wire::batch_total;
use litellm_ports::provider::{
    BatchesProvider, Call, CancelAck, DeploymentView, JobPoll, JobTerminal, ProviderFuture,
    ProviderJobRef, ResolvedCredentials, UpstreamError, upstream_model_of,
};
use litellm_protocol::{Extra, Nullable, batches, chat};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::batches::sum;
use crate::gcs::lines;
use crate::gemini::{GeminiAdapter, check_params, from_response, to_generate_content};
use crate::gemini_files::{ERRORS, file_token, is_token};
use crate::{Attempt, JSON, MAX_RESPONSE_BYTES, endpoint, malformed, refused};

const ENDPOINT: &str = "/v1/chat/completions";
const MODEL_PREFIX: &str = "gemini-";
const BATCH_PREFIX: &str = "batches/";
const MAX_BATCH_TOKEN_BYTES: usize = 64;

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

/// Which rows of a result file a client reads.
pub(crate) enum View {
    Output,
    Errors,
}

#[derive(Deserialize)]
struct InputLine {
    custom_id: String,
    method: String,
    url: String,
    body: Value,
}

/// The Gemini lines of an OpenAI batch input file.
pub(crate) fn translate_input(raw: &[u8], d: &DeploymentView<'_>) -> Result<Bytes, UpstreamError> {
    let mut jsonl = Vec::new();
    let mut seen = BTreeSet::new();
    for line in lines(raw) {
        let parsed: InputLine = serde_json::from_slice(line).map_err(|_| bad_request())?;
        if parsed.custom_id.is_empty()
            || parsed.method != "POST"
            || parsed.url != ENDPOINT
            || !seen.insert(parsed.custom_id.clone())
        {
            return Err(bad_request());
        }
        let request: chat::Request =
            serde_json::from_value(parsed.body).map_err(|_| bad_request())?;
        if request.stream == Some(true) {
            return Err(bad_request());
        }
        check_params(&request, d)?;
        let wire = to_generate_content(&request)?;
        serde_json::to_writer(
            &mut jsonl,
            &json!({"key": parsed.custom_id, "request": wire}),
        )
        .map_err(|_| refused(UpstreamErrorClass::Server))?;
        jsonl.push(b'\n');
    }
    if seen.is_empty() {
        return Err(bad_request());
    }
    Ok(Bytes::from(jsonl))
}

fn batch_token(name: &str) -> Option<&str> {
    name.strip_prefix(BATCH_PREFIX)
        .filter(|token| is_token(token, MAX_BATCH_TOKEN_BYTES))
}

fn plain_model(model: &str) -> Option<&str> {
    let model = model.strip_prefix("models/").unwrap_or(model);
    (model.starts_with(MODEL_PREFIX)
        && model
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_')))
    .then_some(model)
}

/// The batch resource inside the answer: the long-running operation's `metadata` or the answer
/// itself, whichever carries `state` (the pages show both).
fn batch_of(answer: &Value) -> Option<&Value> {
    [answer.get("metadata"), Some(answer)]
        .into_iter()
        .flatten()
        .find(|candidate| candidate.get("state").is_some())
}

fn responses_file(answer: &Value, batch: &Value) -> Result<Option<String>, UpstreamError> {
    let found = [
        answer.pointer("/response/responsesFile"),
        answer.pointer("/response/output/responsesFile"),
        batch.pointer("/output/responsesFile"),
        answer.pointer("/output/responsesFile"),
    ]
    .into_iter()
    .flatten()
    .find(|value| !value.is_null());
    let Some(found) = found else {
        return Ok(None);
    };
    found
        .as_str()
        .filter(|name| file_token(name).is_some())
        .map(|name| Some(name.to_owned()))
        .ok_or_else(malformed)
}

fn count(stats: &Value, key: &str) -> Result<Option<u64>, UpstreamError> {
    match stats.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => text.parse().map(Some).map_err(|_| malformed()),
        Some(_) => Err(malformed()),
    }
}

struct Counts {
    total: u64,
    successful: u64,
    failed: u64,
}

fn counts_of(batch: &Value) -> Result<Option<Counts>, UpstreamError> {
    let Some(stats) = batch.get("batchStats").filter(|stats| !stats.is_null()) else {
        return Ok(None);
    };
    let successful = count(stats, "successfulRequestCount")?.unwrap_or(0);
    let failed = count(stats, "failedRequestCount")?.unwrap_or(0);
    let pending = count(stats, "pendingRequestCount")?.unwrap_or(0);
    let total = match count(stats, "requestCount")? {
        Some(total) => total,
        None => successful
            .checked_add(failed)
            .and_then(|done| done.checked_add(pending))
            .ok_or_else(malformed)?,
    };
    Ok(Some(Counts {
        total,
        successful,
        failed,
    }))
}

fn phase(state: &str) -> (&'static str, Option<JobTerminal>) {
    let state = state
        .strip_prefix("BATCH_STATE_")
        .or_else(|| state.strip_prefix("JOB_STATE_"))
        .unwrap_or(state);
    match state {
        "SUCCEEDED" => ("completed", Some(JobTerminal::Completed)),
        "FAILED" => ("failed", Some(JobTerminal::Failed)),
        "CANCELLED" => ("cancelled", Some(JobTerminal::Cancelled)),
        "EXPIRED" => ("expired", Some(JobTerminal::Expired)),
        _ => ("in_progress", None),
    }
}

struct Polled {
    status: batches::Batch,
    terminal: Option<JobTerminal>,
    file: Option<String>,
    successful: Option<u64>,
}

fn polled(token: &str, answer: &Value) -> Result<Polled, UpstreamError> {
    let batch = batch_of(answer).ok_or_else(malformed)?;
    let state = batch
        .get("state")
        .and_then(Value::as_str)
        .ok_or_else(malformed)?;
    let (literal, terminal) = phase(state);
    let counts = counts_of(batch)?;
    let file = responses_file(answer, batch)?;
    let failed = counts.as_ref().map_or(0, |counts| counts.failed);
    let readable = terminal.is_some() && file.is_some();
    let error_file = if readable && failed > 0 {
        file.as_deref()
            .and_then(file_token)
            .map(|file| format!("{ERRORS}{file}"))
    } else {
        None
    };
    let request_counts = counts.as_ref().map(|counts| batches::RequestCounts {
        total: counts.total,
        completed: counts.successful,
        failed: counts.failed,
        extra: Extra::default(),
    });
    let nullable = |value: Option<String>| value.map_or(Nullable::Null, Nullable::Value);
    Ok(Polled {
        status: batches::Batch {
            id: token.to_owned(),
            status: literal.to_owned(),
            object: Some("batch".to_owned()),
            endpoint: Some(ENDPOINT.to_owned()),
            input_file_id: None,
            completion_window: None,
            output_file_id: nullable(readable.then(|| file.clone()).flatten()),
            error_file_id: nullable(error_file),
            request_counts,
            extra: Extra::default(),
        },
        terminal,
        file,
        successful: counts.map(|counts| counts.successful),
    })
}

fn job_token(job: &ProviderJobRef) -> Result<&str, UpstreamError> {
    batch_token(job.expose()).ok_or_else(|| refused(UpstreamErrorClass::Server))
}

#[derive(Deserialize)]
struct Created {
    name: String,
}

#[derive(Deserialize)]
struct OutputRow {
    key: Option<String>,
    response: Option<Value>,
    error: Option<Value>,
}

impl OutputRow {
    fn failed(&self) -> bool {
        match &self.error {
            None | Some(Value::Null) => false,
            Some(Value::Object(fields)) => !fields.is_empty(),
            Some(_) => true,
        }
    }

    fn answer(&self) -> Option<&Value> {
        self.response.as_ref().filter(|response| {
            response
                .as_object()
                .is_some_and(|fields| !fields.is_empty())
        })
    }
}

impl BatchesProvider for GeminiAdapter {
    fn submit<'a>(
        &'a self,
        call: Call<'a, batches::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(self.batch_submit(call))
    }

    fn poll<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<batches::Batch>> {
        Box::pin(self.batch_poll(d, c, job))
    }

    fn cancel<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        Box::pin(self.batch_cancel(d, c, job))
    }

    fn finalize<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
        _status: &'a batches::Batch,
    ) -> ProviderFuture<'a, Usage> {
        Box::pin(self.batch_finalize(d, c, job))
    }
}

impl GeminiAdapter {
    async fn batch_submit(
        &self,
        call: Call<'_, batches::CreateRequest>,
    ) -> Result<ProviderJobRef, UpstreamError> {
        let d = call.deployment;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let model = plain_model(&model).ok_or_else(bad_request)?;
        let attempt = Attempt::of(&call);
        let request = call.request;
        if request.endpoint != ENDPOINT
            || request.metadata.is_some()
            || request.output_expires_after.is_some()
            || !request.extra.is_empty()
            || file_token(&request.input_file_id).is_none()
        {
            return Err(bad_request());
        }
        let name = format!(
            "litellm-{}",
            self.sender.deps.ids.ulid().to_string().to_lowercase()
        );
        let body = json!({
            "batch": {
                "displayName": name,
                "inputConfig": {"fileName": request.input_file_id}
            }
        });
        let url = endpoint(
            d.base_url,
            &format!("/v1beta/models/{model}:batchGenerateContent"),
            None,
        );
        let bytes = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let out = self.sender.post(&attempt, &url, Bytes::from(bytes), JSON)?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        let created: Created = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        batch_token(&created.name).ok_or_else(malformed)?;
        Ok(ProviderJobRef::new(created.name))
    }

    async fn fetch_batch(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        token: &str,
    ) -> Result<Polled, UpstreamError> {
        let attempt = Attempt::bare(d, credentials);
        let url = endpoint(d.base_url, &format!("/v1beta/{BATCH_PREFIX}{token}"), None);
        let out = self
            .sender
            .request(&attempt, Method::GET, &url, Bytes::new(), None, JSON)?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        let answer: Value = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        polled(token, &answer)
    }

    async fn batch_poll(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<JobPoll<batches::Batch>, UpstreamError> {
        let token = job_token(job)?;
        let polled = match self.fetch_batch(d, credentials, token).await {
            Ok(polled) => polled,
            Err(error) if error.status == Some(404) => return Ok(JobPoll::NotFound),
            Err(error) => return Err(error),
        };
        Ok(match polled.terminal {
            Some(terminal) => JobPoll::Terminal(polled.status, terminal),
            None => JobPoll::Running(polled.status),
        })
    }

    async fn batch_cancel(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<CancelAck, UpstreamError> {
        let token = job_token(job)?;
        let attempt = Attempt::bare(d, credentials);
        let url = endpoint(
            d.base_url,
            &format!("/v1beta/{BATCH_PREFIX}{token}:cancel"),
            None,
        );
        let out = self
            .sender
            .post(&attempt, &url, Bytes::from_static(b"{}"), JSON)?;
        match self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await
        {
            Ok(_) => Ok(CancelAck::Accepted),
            Err(error) if matches!(error.status, Some(400 | 409)) => Ok(CancelAck::AlreadyTerminal),
            Err(error) => Err(error),
        }
    }

    async fn batch_finalize(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<Usage, UpstreamError> {
        let token = job_token(job)?;
        let polled = self.fetch_batch(d, credentials, token).await?;
        let Some(file) = polled.file.as_deref().and_then(file_token) else {
            return if polled.terminal.is_some() && polled.successful == Some(0) {
                Ok(batch_total())
            } else {
                Err(malformed())
            };
        };
        let attempt = Attempt::bare(d, credentials);
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let model = model.strip_prefix("models/").unwrap_or(&model);
        let mut total = batch_total();
        for row in self.output_rows(&attempt, file).await? {
            if row.failed() {
                continue;
            }
            let usage = row
                .answer()
                .and_then(|answer| serde_json::to_vec(answer).ok())
                .and_then(|bytes| {
                    from_response(
                        &bytes,
                        model,
                        self.sender.deps.clock.as_ref(),
                        self.sender.deps.ids.as_ref(),
                    )
                    .ok()
                })
                .map(|(_, usage)| usage)
                .filter(|usage| usage.usage_source == UsageSource::Upstream);
            let counted = match usage {
                Some(usage) => sum(&mut total, &usage),
                None => {
                    tracing::warn!("gemini_batch_row_usage_unreadable");
                    sum(&mut total, &Usage::default())
                }
            };
            counted.ok_or_else(malformed)?;
        }
        Ok(total)
    }

    async fn output_rows(
        &self,
        attempt: &Attempt<'_>,
        file: &str,
    ) -> Result<Vec<OutputRow>, UpstreamError> {
        let bytes = self.download(attempt, file).await?;
        lines(&bytes)
            .map(|line| serde_json::from_slice(line).map_err(|_| malformed()))
            .collect()
    }

    /// The output or error rows of a result file as the OpenAI rows a client reads.
    pub(crate) async fn batch_file(
        &self,
        attempt: &Attempt<'_>,
        file: &str,
        view: &View,
    ) -> Result<Bytes, UpstreamError> {
        let d = attempt.deployment;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let model = model.strip_prefix("models/").unwrap_or(&model);
        let mut out = Vec::new();
        for row in self.output_rows(attempt, file).await? {
            let key = row.key.as_deref().filter(|key| !key.is_empty());
            let key = key.ok_or_else(malformed)?;
            let id = format!(
                "batch_req_{}",
                self.sender.deps.ids.ulid().to_string().to_lowercase()
            );
            let line = match (view, row.failed(), row.answer()) {
                (View::Output, false, Some(answer)) => {
                    let bytes = serde_json::to_vec(answer)
                        .map_err(|_| refused(UpstreamErrorClass::Server))?;
                    let (response, _) = from_response(
                        &bytes,
                        model,
                        self.sender.deps.clock.as_ref(),
                        self.sender.deps.ids.as_ref(),
                    )?;
                    json!({
                        "id": id,
                        "custom_id": key,
                        "response": {
                            "status_code": 200,
                            "request_id": response.id,
                            "body": response
                        },
                        "error": null
                    })
                }
                (View::Errors, true, _) | (View::Errors, false, None) => json!({
                    "id": id,
                    "custom_id": key,
                    "response": null,
                    "error": {
                        "code": "upstream_error",
                        "message": "the upstream failed this request"
                    }
                }),
                _ => continue,
            };
            serde_json::to_writer(&mut out, &line)
                .map_err(|_| refused(UpstreamErrorClass::Server))?;
            out.push(b'\n');
        }
        Ok(Bytes::from(out))
    }
}
