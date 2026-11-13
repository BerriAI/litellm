//! `BatchesProvider` on Anthropic's Message Batches API (design §7.4.2 E-P5T23-1). A batch takes
//! all its requests inline (`requests[{custom_id, params}]`) and the Files API cannot return an
//! upload, so the gateway keeps the validated lines of the input file and creation hands them to
//! `submit_stored`, which translates each Chat line to Messages params. Results come from
//! `/results` in no particular order and are read as the virtual files `batch-out/{id}` and
//! `batch-error/{id}`, translated back to OpenAI rows. Only `/v1/chat/completions` lines are
//! served, and every URL is derived from a checked batch id, never from the upstream's
//! `results_url`.

use std::collections::BTreeSet;
use std::time::Instant;

use bytes::Bytes;
use http::{HeaderValue, Method};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_providers_core::deadline::{attempt_deadline, complete_by};
use litellm_infra_providers_core::exchange::{after_send, checked, malformed, refused};
use litellm_infra_providers_core::services::wire::{add_usage, batch_total};
use litellm_infra_providers_core::transport::PodRoute;
use litellm_ports::provider::{
    BatchesProvider, Call, CancelAck, DeploymentView, JobPoll, JobTerminal, ProviderFuture,
    ProviderJobRef, ResolvedCredentials, UpstreamError, upstream_model_of,
};
use litellm_protocol::{Extra, Nullable, batches, chat, messages as wire};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use serde_json::json;
use serde_json::value::RawValue;

use crate::files::STORED_INPUT;
use crate::messages::usage_of;
use crate::skills::{Attempt, SkillsAdapter};

pub(crate) const OUTPUT_PREFIX: &str = "batch-out/";
pub(crate) const ERRORS_PREFIX: &str = "batch-error/";
const ID_PREFIX: &str = "msgbatch_";
const MAX_ID_BYTES: usize = 64;
const ENDPOINT: &str = "/v1/chat/completions";
const COLLECTION: [&str; 2] = ["messages", "batches"];
const MAX_REQUESTS: usize = 100_000;
const MAX_BODY_BYTES: usize = 256_000_000;
const MAX_RESULTS_BYTES: usize = 256 * 1024 * 1024;
const MAX_CUSTOM_ID_BYTES: usize = 64;

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

/// Which rows of the results a client reads.
#[derive(Clone, Copy)]
pub(crate) enum View {
    Output,
    Errors,
}

pub(crate) fn is_batch_id(id: &str) -> bool {
    id.len() <= MAX_ID_BYTES
        && id
            .strip_prefix(ID_PREFIX)
            .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_alphanumeric()))
}

fn is_custom_id(id: &str) -> bool {
    (1..=MAX_CUSTOM_ID_BYTES).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

fn lines_of(raw: &[u8]) -> impl Iterator<Item = &[u8]> {
    raw.split(|b| *b == b'\n')
        .map(|line| line.strip_suffix(b"\r").unwrap_or(line))
        .filter(|line| !line.is_empty())
}

#[derive(Deserialize)]
struct InputLine {
    custom_id: String,
    method: String,
    url: String,
    body: Value,
}

#[derive(Serialize)]
struct Entry<'a> {
    custom_id: &'a str,
    params: &'a wire::Request,
}

/// The creation body of the kept lines, each translated to Messages params for `model`.
fn translate(lines: &[u8], model: &str, d: &DeploymentView<'_>) -> Result<Bytes, UpstreamError> {
    let mut body = b"{\"requests\":[".to_vec();
    let mut seen = BTreeSet::new();
    for line in lines_of(lines) {
        let parsed: InputLine = serde_json::from_slice(line).map_err(|_| bad_request())?;
        if !is_custom_id(&parsed.custom_id)
            || parsed.method != "POST"
            || parsed.url != ENDPOINT
            || !seen.insert(parsed.custom_id.clone())
            || seen.len() > MAX_REQUESTS
        {
            return Err(bad_request());
        }
        let request: chat::Request =
            serde_json::from_value(parsed.body).map_err(|_| bad_request())?;
        if request.stream == Some(true) {
            return Err(bad_request());
        }
        litellm_infra_providers_core::media::gate_content("anthropic", &request.messages)?;
        let params = crate::chat::request(&request, model.to_owned(), d)?;
        if params.max_tokens == 0 {
            return Err(bad_request());
        }
        let params = wire::Request {
            stream: None,
            ..params
        };
        if seen.len() > 1 {
            body.push(b',');
        }
        let entry = Entry {
            custom_id: &parsed.custom_id,
            params: &params,
        };
        serde_json::to_writer(&mut body, &entry)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        if body.len() > MAX_BODY_BYTES {
            return Err(bad_request());
        }
    }
    if seen.is_empty() {
        return Err(bad_request());
    }
    body.extend_from_slice(b"]}");
    Ok(Bytes::from(body))
}

#[derive(Deserialize)]
struct Counts {
    processing: u64,
    succeeded: u64,
    errored: u64,
    canceled: u64,
    expired: u64,
}

impl Counts {
    fn failed(&self) -> Option<u64> {
        self.errored
            .checked_add(self.canceled)?
            .checked_add(self.expired)
    }

    fn total(&self) -> Option<u64> {
        self.failed()?
            .checked_add(self.succeeded)?
            .checked_add(self.processing)
    }
}

#[derive(Deserialize)]
struct Wire {
    id: String,
    processing_status: String,
    request_counts: Counts,
    cancel_initiated_at: Option<String>,
}

struct Polled {
    status: batches::Batch,
    terminal: Option<JobTerminal>,
    succeeded: u64,
}

fn ended(wire: &Wire, total: u64) -> (&'static str, JobTerminal) {
    let counts = &wire.request_counts;
    if wire.cancel_initiated_at.is_some() {
        ("cancelled", JobTerminal::Cancelled)
    } else if total > 0 && counts.expired == total {
        ("expired", JobTerminal::Expired)
    } else {
        ("completed", JobTerminal::Completed)
    }
}

fn polled(id: &str, wire: &Wire) -> Result<Polled, UpstreamError> {
    if wire.id != id {
        return Err(malformed());
    }
    let counts = &wire.request_counts;
    let failed = counts.failed().ok_or_else(malformed)?;
    let total = counts.total().ok_or_else(malformed)?;
    let (literal, terminal) = match wire.processing_status.as_str() {
        "canceling" => ("cancelling", None),
        "ended" => {
            let (literal, terminal) = ended(wire, total);
            (literal, Some(terminal))
        }
        _ => ("in_progress", None),
    };
    let readable = terminal.is_some();
    let file = |prefix: &str, wanted: bool| {
        if readable && wanted {
            Nullable::Value(format!("{prefix}{id}"))
        } else {
            Nullable::Null
        }
    };
    Ok(Polled {
        status: batches::Batch {
            id: id.to_owned(),
            status: literal.to_owned(),
            object: Some("batch".to_owned()),
            endpoint: Some(ENDPOINT.to_owned()),
            input_file_id: None,
            completion_window: None,
            output_file_id: file(OUTPUT_PREFIX, counts.succeeded > 0),
            error_file_id: file(ERRORS_PREFIX, failed > 0),
            request_counts: Some(batches::RequestCounts {
                total,
                completed: counts.succeeded,
                failed,
                extra: Extra::default(),
            }),
            extra: Extra::default(),
        },
        terminal,
        succeeded: counts.succeeded,
    })
}

fn job_id(job: &ProviderJobRef) -> Result<&str, UpstreamError> {
    let id = job.expose();
    if is_batch_id(id) {
        Ok(id)
    } else {
        Err(refused(UpstreamErrorClass::Server))
    }
}

#[derive(Deserialize)]
struct Head {
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Deserialize)]
struct Succeeded {
    message: wire::Response,
}

#[derive(Deserialize)]
struct ResultLine<'a> {
    custom_id: String,
    #[serde(borrow)]
    result: &'a RawValue,
}

enum Failure {
    Errored,
    Canceled,
    Expired,
}

enum Answer {
    Succeeded(Box<wire::Response>),
    Failed(Failure),
}

struct Row {
    custom_id: String,
    answer: Answer,
}

fn rows_of(raw: &[u8]) -> Result<Vec<Row>, UpstreamError> {
    lines_of(raw)
        .map(|line| {
            let parsed: ResultLine<'_> = serde_json::from_slice(line).map_err(|_| malformed())?;
            let head: Head = serde_json::from_str(parsed.result.get()).map_err(|_| malformed())?;
            let answer = match head.kind.as_str() {
                "succeeded" => {
                    let found: Succeeded =
                        serde_json::from_str(parsed.result.get()).map_err(|_| malformed())?;
                    if found.message.kind != "message" {
                        return Err(malformed());
                    }
                    Answer::Succeeded(Box::new(found.message))
                }
                "errored" => Answer::Failed(Failure::Errored),
                "canceled" => Answer::Failed(Failure::Canceled),
                "expired" => Answer::Failed(Failure::Expired),
                _ => return Err(malformed()),
            };
            Ok(Row {
                custom_id: parsed.custom_id,
                answer,
            })
        })
        .collect()
}

fn failure_line(id: &str, custom_id: &str, failure: &Failure) -> Value {
    let (code, message) = match failure {
        Failure::Errored => ("upstream_error", "the upstream failed this request"),
        Failure::Canceled => (
            "batch_cancelled",
            "the batch was cancelled before this request ran",
        ),
        Failure::Expired => ("batch_expired", "the batch expired before this request ran"),
    };
    json!({
        "id": id,
        "custom_id": custom_id,
        "response": null,
        "error": {"code": code, "message": message}
    })
}

impl BatchesProvider for SkillsAdapter {
    fn takes_stored_lines(&self) -> bool {
        true
    }

    fn submit<'a>(
        &'a self,
        _call: Call<'a, batches::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(std::future::ready(Err(bad_request())))
    }

    fn submit_stored<'a>(
        &'a self,
        call: Call<'a, batches::CreateRequest>,
        lines: &'a [u8],
    ) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(self.batch_submit(call, lines))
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

impl SkillsAdapter {
    async fn batch_submit(
        &self,
        call: Call<'_, batches::CreateRequest>,
        lines: &[u8],
    ) -> Result<ProviderJobRef, UpstreamError> {
        let d = call.deployment;
        let request = &call.request;
        if request.endpoint != ENDPOINT
            || request.input_file_id != STORED_INPUT
            || request.output_expires_after.is_some()
            || !request.extra.is_empty()
        {
            return Err(bad_request());
        }
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let body = translate(lines, &model, d)?;
        let attempt = Attempt {
            route: PodRoute::of(&call),
            timeouts: call.timeouts,
            budget: call.request_budget,
        };
        let payload = (HeaderValue::from_static("application/json"), body);
        let created: Wire = self
            .exchange(
                d,
                call.credentials,
                Method::POST,
                &COLLECTION,
                Some(payload),
                attempt,
            )
            .await?;
        if !is_batch_id(&created.id) {
            return Err(malformed());
        }
        Ok(ProviderJobRef::new(created.id))
    }

    async fn fetch_batch(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        id: &str,
    ) -> Result<Polled, UpstreamError> {
        let wire: Wire = self
            .exchange(
                d,
                credentials,
                Method::GET,
                &[COLLECTION[0], COLLECTION[1], id],
                None,
                Attempt::bare(),
            )
            .await?;
        polled(id, &wire)
    }

    async fn batch_poll(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<JobPoll<batches::Batch>, UpstreamError> {
        let id = job_id(job)?;
        let polled = match self.fetch_batch(d, credentials, id).await {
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
        let id = job_id(job)?;
        let cancelled: Result<serde::de::IgnoredAny, UpstreamError> = self
            .exchange(
                d,
                credentials,
                Method::POST,
                &[COLLECTION[0], COLLECTION[1], id, "cancel"],
                None,
                Attempt::bare(),
            )
            .await;
        match cancelled {
            Ok(_) => Ok(CancelAck::Accepted),
            Err(error) if matches!(error.status, Some(400 | 409)) => Ok(CancelAck::AlreadyTerminal),
            Err(error) => Err(error),
        }
    }

    async fn results(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        id: &str,
    ) -> Result<Vec<Row>, UpstreamError> {
        let attempt = Attempt::bare();
        let (transport, request) = self.request(
            d,
            credentials,
            Method::GET,
            &[COLLECTION[0], COLLECTION[1], id, "results"],
            None,
            attempt.route,
        )?;
        let deadline = attempt_deadline(
            Instant::now(),
            attempt.timeouts.total_non_stream,
            attempt.budget,
        );
        let now = self.deps.clock.now();
        let read = async {
            let sent = transport.send(request, &attempt.timeouts).await?;
            let response = checked(sent.response, now, &[]).await?;
            response
                .bytes_limited(MAX_RESULTS_BYTES)
                .await
                .map_err(|err| after_send(&err))
        };
        rows_of(&complete_by(read, deadline).await?)
    }

    async fn batch_finalize(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<Usage, UpstreamError> {
        let id = job_id(job)?;
        let polled = self.fetch_batch(d, credentials, id).await?;
        if polled.terminal.is_none() {
            return Err(malformed());
        }
        let mut total = batch_total();
        if polled.succeeded == 0 {
            return Ok(total);
        }
        let mut answered = 0u64;
        for row in self.results(d, credentials, id).await? {
            let Answer::Succeeded(message) = row.answer else {
                continue;
            };
            answered = answered.checked_add(1).ok_or_else(malformed)?;
            let usage = message
                .usage
                .value()
                .and_then(|usage| serde_json::to_value(usage).ok())
                .map(usage_of)
                .filter(|usage| usage.usage_source == UsageSource::Upstream);
            let counted = match usage {
                Some(usage) => add_usage(&mut total, &usage),
                None => {
                    tracing::warn!("anthropic_batch_row_usage_unreadable");
                    add_usage(&mut total, &Usage::default())
                }
            };
            counted.ok_or_else(malformed)?;
        }
        if answered != polled.succeeded {
            return Err(malformed());
        }
        Ok(total)
    }

    /// The output or error rows of the results of batch `id` as the OpenAI rows a client reads.
    pub(crate) async fn batch_file(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        id: &str,
        view: &View,
    ) -> Result<Bytes, UpstreamError> {
        let created = u64::try_from(self.deps.clock.now().as_second()).unwrap_or_default();
        let mut out = Vec::new();
        for row in self.results(d, credentials, id).await? {
            let line_id = format!(
                "batch_req_{}",
                self.deps.ids.ulid().to_string().to_lowercase()
            );
            let line = match (view, row.answer) {
                (View::Output, Answer::Succeeded(message)) => {
                    let request_id = message.id.clone();
                    let body = crate::chat::response_of(*message, created);
                    json!({
                        "id": line_id,
                        "custom_id": row.custom_id,
                        "response": {
                            "status_code": 200,
                            "request_id": request_id,
                            "body": body
                        },
                        "error": null
                    })
                }
                (View::Errors, Answer::Failed(failure)) => {
                    failure_line(&line_id, &row.custom_id, &failure)
                }
                _ => continue,
            };
            serde_json::to_writer(&mut out, &line)
                .map_err(|_| refused(UpstreamErrorClass::Server))?;
            out.push(b'\n');
        }
        Ok(Bytes::from(out))
    }
}
