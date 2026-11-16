//! Vertex AI batch inference (design §7.4.2 E-P5T22-5): `batchPredictionJobs` with Cloud Storage
//! input and output in the deployment's bucket. The OpenAI batch lines of the input file become
//! Gemini `{"request": ...}` lines, each carrying its row number in a label, the custom ids are
//! kept in a side object, and the output rows are translated back (custom id, chat body or error)
//! when the client reads the output file, which is the virtual file `litellm/batch-out/{id}`
//! over the objects of the job's output directory. Only `/v1/chat/completions` lines are served.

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

use crate::gcs::{MAX_OBJECT_BYTES, bucket_of, is_object, lines, uri};
use crate::gemini::{check_params, from_response, to_generate_content};
use crate::vertex::{Publisher, VertexAdapter, parent_url, publisher_of, resource_url};
use crate::{Attempt, JSON, MAX_RESPONSE_BYTES, malformed, refused};

pub(crate) const FILES: &str = "litellm/files/";
pub(crate) const OUT: &str = "litellm/batch-out/";
pub(crate) const ERRORS: &str = "litellm/batch-error/";
const IN: &str = "litellm/batch-in/";
const COLLECTION: &str = "batchPredictionJobs";
const ENDPOINT: &str = "/v1/chat/completions";
const ROW_LABEL: &str = "litellm_row";
const MODEL_PREFIX: &str = "gemini-";
const REF_SEPARATOR: char = '|';
const ID_LEN: usize = 26;
const MAX_OUTPUT_BYTES: usize = 4 * MAX_OBJECT_BYTES;

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

pub(crate) fn is_id(id: &str) -> bool {
    id.len() == ID_LEN
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

/// A file the gateway shows over the objects of a job's output directory.
pub(crate) enum View<'a> {
    Output(&'a str),
    Errors(&'a str),
}

impl<'a> View<'a> {
    pub(crate) fn of(reference: &'a str) -> Option<View<'a>> {
        if let Some(id) = reference.strip_prefix(OUT).filter(|id| is_id(id)) {
            return Some(View::Output(id));
        }
        reference
            .strip_prefix(ERRORS)
            .filter(|id| is_id(id))
            .map(View::Errors)
    }

    pub(crate) fn id(&self) -> &'a str {
        match self {
            View::Output(id) | View::Errors(id) => id,
        }
    }
}

struct Translated {
    jsonl: Bytes,
    custom_ids: Vec<String>,
}

#[derive(Deserialize)]
struct InputLine {
    custom_id: String,
    method: String,
    url: String,
    body: Value,
}

fn translate_input(raw: &[u8], d: &DeploymentView<'_>) -> Result<Translated, UpstreamError> {
    let mut jsonl = Vec::new();
    let mut custom_ids: Vec<String> = Vec::new();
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
        let mut wire = to_generate_content(&request)?;
        wire.labels = Some(json!({ ROW_LABEL: custom_ids.len().to_string() }));
        serde_json::to_writer(&mut jsonl, &json!({ "request": wire }))
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        jsonl.push(b'\n');
        custom_ids.push(parsed.custom_id);
    }
    if custom_ids.is_empty() {
        return Err(bad_request());
    }
    Ok(Translated {
        jsonl: Bytes::from(jsonl),
        custom_ids,
    })
}

struct JobRef<'a> {
    id: &'a str,
    name: &'a str,
}

impl<'a> JobRef<'a> {
    fn parse(job: &'a ProviderJobRef) -> Result<JobRef<'a>, UpstreamError> {
        let (id, name) = job
            .expose()
            .split_once(REF_SEPARATOR)
            .filter(|(id, _)| is_id(id))
            .ok_or_else(|| refused(UpstreamErrorClass::Server))?;
        Ok(JobRef { id, name })
    }
}

#[derive(Deserialize)]
struct Created {
    name: String,
}

#[derive(Deserialize)]
struct Job {
    state: Option<String>,
    #[serde(rename = "completionStats")]
    stats: Option<Stats>,
    #[serde(rename = "outputInfo")]
    output: Option<OutputInfo>,
}

#[derive(Deserialize)]
struct Stats {
    #[serde(rename = "successfulCount")]
    successful: Option<String>,
    #[serde(rename = "failedCount")]
    failed: Option<String>,
    #[serde(rename = "incompleteCount")]
    incomplete: Option<String>,
}

#[derive(Deserialize)]
struct OutputInfo {
    #[serde(rename = "gcsOutputDirectory")]
    directory: Option<String>,
}

fn count(text: Option<&str>) -> Option<u64> {
    text.map_or(Some(0), |text| text.parse().ok())
}

impl Stats {
    fn counts(&self) -> Option<(u64, u64, u64)> {
        Some((
            count(self.successful.as_deref())?,
            count(self.failed.as_deref())?,
            count(self.incomplete.as_deref())?,
        ))
    }
}

fn phase(state: &str) -> (&'static str, Option<JobTerminal>) {
    match state {
        "JOB_STATE_SUCCEEDED" | "JOB_STATE_PARTIALLY_SUCCEEDED" => {
            ("completed", Some(JobTerminal::Completed))
        }
        "JOB_STATE_FAILED" => ("failed", Some(JobTerminal::Failed)),
        "JOB_STATE_CANCELLED" => ("cancelled", Some(JobTerminal::Cancelled)),
        "JOB_STATE_EXPIRED" => ("expired", Some(JobTerminal::Expired)),
        "JOB_STATE_CANCELLING" => ("cancelling", None),
        _ => ("in_progress", None),
    }
}

fn status_of(
    job: &JobRef<'_>,
    wire: &Job,
    expected_directory: &str,
) -> Result<(batches::Batch, Option<JobTerminal>), UpstreamError> {
    let state = wire.state.as_deref().ok_or_else(malformed)?;
    let (literal, terminal) = phase(state);
    let counts = match &wire.stats {
        Some(stats) => Some(stats.counts().ok_or_else(malformed)?),
        None => None,
    };
    if let Some(directory) = wire
        .output
        .as_ref()
        .and_then(|output| output.directory.as_deref())
        && !directory.starts_with(expected_directory)
    {
        tracing::error!("vertex_batch_output_is_outside_the_gateway_prefix");
        return Err(malformed());
    }
    let successful = counts.map_or(0, |(successful, _, _)| successful);
    let has_rows = match terminal {
        Some(JobTerminal::Completed | JobTerminal::Cancelled) => true,
        Some(JobTerminal::Failed | JobTerminal::Expired | JobTerminal::Stopped) => successful > 0,
        None => false,
    };
    let failed = counts.map_or(0, |(_, failed, _)| failed);
    let file = |prefix: &str, wanted: bool| {
        if wanted {
            Nullable::Value(format!("{prefix}{}", job.id))
        } else {
            Nullable::Null
        }
    };
    let request_counts = counts.and_then(|(successful, failed, incomplete)| {
        Some(batches::RequestCounts {
            total: successful.checked_add(failed)?.checked_add(incomplete)?,
            completed: successful,
            failed,
            extra: Extra::default(),
        })
    });
    Ok((
        batches::Batch {
            id: job.id.to_owned(),
            status: literal.to_owned(),
            object: Some("batch".to_owned()),
            endpoint: Some(ENDPOINT.to_owned()),
            input_file_id: None,
            completion_window: None,
            output_file_id: file(OUT, has_rows),
            error_file_id: file(ERRORS, has_rows && failed > 0),
            request_counts,
            extra: Extra::default(),
        },
        terminal,
    ))
}

impl BatchesProvider for VertexAdapter {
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

#[derive(Deserialize)]
struct OutputRow {
    request: Option<RowRequest>,
    response: Option<Value>,
    status: Option<Value>,
}

#[derive(Deserialize)]
struct RowRequest {
    labels: Option<Value>,
}

impl OutputRow {
    fn index(&self) -> Result<usize, UpstreamError> {
        self.request
            .as_ref()
            .and_then(|request| request.labels.as_ref())
            .and_then(|labels| labels.get(ROW_LABEL))
            .and_then(Value::as_str)
            .and_then(|text| text.parse().ok())
            .ok_or_else(malformed)
    }

    fn failed(&self) -> bool {
        match &self.status {
            None | Some(Value::Null) => false,
            Some(Value::String(text)) => !text.is_empty(),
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

pub(crate) fn sum(total: &mut Usage, row: &Usage) -> Option<()> {
    total.input_uncached = total.input_uncached.checked_add(row.input_uncached)?;
    total.cache_read = total.cache_read.checked_add(row.cache_read)?;
    total.output_text = total.output_text.checked_add(row.output_text)?;
    total.output_reasoning = total.output_reasoning.checked_add(row.output_reasoning)?;
    total.image_in = total.image_in.checked_add(row.image_in)?;
    total.audio_in = total.audio_in.checked_add(row.audio_in)?;
    total.video_in = total.video_in.checked_add(row.video_in)?;
    total.requests = total.requests.checked_add(1)?;
    for (kind, calls) in &row.server_tool_calls {
        let slot = total.server_tool_calls.entry(*kind).or_insert(0);
        *slot = slot.checked_add(*calls)?;
    }
    Some(())
}

impl VertexAdapter {
    async fn batch_submit(
        &self,
        call: Call<'_, batches::CreateRequest>,
    ) -> Result<ProviderJobRef, UpstreamError> {
        let d = call.deployment;
        self.pinned(d.base_url)?;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        if !model.starts_with(MODEL_PREFIX)
            || !crate::is_path_token(&model)
            || publisher_of(d) != Publisher::Google
        {
            return Err(bad_request());
        }
        let bucket = bucket_of(d)?;
        let attempt = Attempt::of(&call);
        let request = call.request;
        if request.endpoint != ENDPOINT
            || request.metadata.is_some()
            || request.output_expires_after.is_some()
            || !request.extra.is_empty()
            || !request.input_file_id.starts_with(FILES)
            || !is_object(&request.input_file_id)
        {
            return Err(bad_request());
        }
        let raw = self.get_object(&attempt, &request.input_file_id).await?;
        let translated = translate_input(&raw, d)?;
        let id = self.sender.deps.ids.ulid().to_string().to_lowercase();
        let input = format!("{IN}{id}.jsonl");
        let ids = format!("{IN}{id}.ids.json");
        let names = serde_json::to_vec(&translated.custom_ids)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        self.put_object(&attempt, &input, translated.jsonl).await?;
        self.put_object(&attempt, &ids, Bytes::from(names)).await?;
        let body = json!({
            "displayName": format!("litellm-{id}"),
            "model": format!("publishers/google/models/{model}"),
            "inputConfig": {
                "instancesFormat": "jsonl",
                "gcsSource": {"uris": [uri(bucket, &input)]}
            },
            "outputConfig": {
                "predictionsFormat": "jsonl",
                "gcsDestination": {"outputUriPrefix": uri(bucket, &format!("{OUT}{id}/"))}
            }
        });
        match self.create_job(&attempt, &body).await {
            Ok(name) => Ok(ProviderJobRef::new(format!("{id}{REF_SEPARATOR}{name}"))),
            Err(error) => {
                self.discard(&attempt, &[&input, &ids]).await;
                Err(error)
            }
        }
    }

    async fn create_job(
        &self,
        attempt: &Attempt<'_>,
        body: &Value,
    ) -> Result<String, UpstreamError> {
        let d = attempt.deployment;
        let url = parent_url(d, "batchPredictionJobs")?;
        let bytes = serde_json::to_vec(body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let out = self.sender.post(attempt, &url, Bytes::from(bytes), JSON)?;
        let bytes = self
            .sender
            .exchange(out, attempt, MAX_RESPONSE_BYTES)
            .await?;
        let created: Created = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        resource_url(d, &created.name, COLLECTION, None).map_err(|_| malformed())?;
        Ok(created.name)
    }

    pub(crate) async fn discard(&self, attempt: &Attempt<'_>, objects: &[&str]) {
        for object in objects {
            if let Err(error) = self.delete_object(attempt, object).await {
                tracing::warn!(class = error.class.name(), "vertex_batch_input_not_removed");
            }
        }
    }

    async fn fetch_job(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &JobRef<'_>,
    ) -> Result<Job, UpstreamError> {
        let attempt = Attempt::bare(d, credentials);
        let url = resource_url(d, job.name, COLLECTION, None)?;
        let out = self
            .sender
            .request(&attempt, Method::GET, &url, Bytes::new(), None, JSON)?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        serde_json::from_slice(&bytes).map_err(|_| malformed())
    }

    async fn batch_poll(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<JobPoll<batches::Batch>, UpstreamError> {
        self.pinned(d.base_url)?;
        let job = JobRef::parse(job)?;
        let wire = match self.fetch_job(d, credentials, &job).await {
            Ok(wire) => wire,
            Err(error) if error.status == Some(404) => return Ok(JobPoll::NotFound),
            Err(error) => return Err(error),
        };
        let expected = uri(bucket_of(d)?, &format!("{OUT}{}/", job.id));
        let (status, terminal) = status_of(&job, &wire, &expected)?;
        Ok(match terminal {
            Some(terminal) => JobPoll::Terminal(status, terminal),
            None => JobPoll::Running(status),
        })
    }

    async fn batch_cancel(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<CancelAck, UpstreamError> {
        self.pinned(d.base_url)?;
        let job = JobRef::parse(job)?;
        let attempt = Attempt::bare(d, credentials);
        let url = resource_url(d, job.name, COLLECTION, Some("cancel"))?;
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

    /// The rows of every `.jsonl` object of a job's output directory, read one object at a time.
    async fn output_rows(
        &self,
        attempt: &Attempt<'_>,
        id: &str,
    ) -> Result<Vec<OutputRow>, UpstreamError> {
        let names = self.list_objects(attempt, &format!("{OUT}{id}/")).await?;
        let mut rows = Vec::new();
        let mut read = 0usize;
        for name in names.iter().filter(|name| name.ends_with(".jsonl")) {
            let bytes = self.get_object(attempt, name).await?;
            read = read.saturating_add(bytes.len());
            if read > MAX_OUTPUT_BYTES {
                return Err(malformed());
            }
            for line in lines(&bytes) {
                rows.push(serde_json::from_slice(line).map_err(|_| malformed())?);
            }
        }
        Ok(rows)
    }

    async fn batch_finalize(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<Usage, UpstreamError> {
        self.pinned(d.base_url)?;
        let job = JobRef::parse(job)?;
        let attempt = Attempt::bare(d, credentials);
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let mut total = batch_total();
        for row in self.output_rows(&attempt, job.id).await? {
            if row.failed() {
                continue;
            }
            let usage = row
                .answer()
                .and_then(|answer| serde_json::to_vec(answer).ok())
                .and_then(|bytes| {
                    from_response(
                        &bytes,
                        &model,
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
                    tracing::warn!("vertex_batch_row_usage_unreadable");
                    sum(&mut total, &Usage::default())
                }
            };
            counted.ok_or_else(malformed)?;
        }
        Ok(total)
    }

    /// The output or error file of a job as the OpenAI rows a client reads.
    pub(crate) async fn batch_file(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        view: &View<'_>,
    ) -> Result<Bytes, UpstreamError> {
        self.pinned(d.base_url)?;
        let attempt = Attempt::bare(d, credentials);
        let id = view.id();
        let names: Vec<String> = serde_json::from_slice(
            &self
                .get_object(&attempt, &format!("{IN}{id}.ids.json"))
                .await?,
        )
        .map_err(|_| malformed())?;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let mut out = Vec::new();
        for row in self.output_rows(&attempt, id).await? {
            let custom_id = names.get(row.index()?).ok_or_else(malformed)?;
            let line = match (view, row.failed(), row.answer()) {
                (View::Output(_), false, Some(answer)) => {
                    let bytes = serde_json::to_vec(answer)
                        .map_err(|_| refused(UpstreamErrorClass::Server))?;
                    let (response, _) = from_response(
                        &bytes,
                        &model,
                        self.sender.deps.clock.as_ref(),
                        self.sender.deps.ids.as_ref(),
                    )?;
                    json!({
                        "id": format!("batch_req_{}", self.sender.deps.ids.ulid().to_string().to_lowercase()),
                        "custom_id": custom_id,
                        "response": {
                            "status_code": 200,
                            "request_id": response.id,
                            "body": response
                        },
                        "error": null
                    })
                }
                (View::Errors(_), true, _) | (View::Errors(_), false, None) => json!({
                    "id": format!("batch_req_{}", self.sender.deps.ids.ulid().to_string().to_lowercase()),
                    "custom_id": custom_id,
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

    /// Removes the objects of a job's output directory; the translated input and the id list stay
    /// until the bucket's own lifecycle rule removes them.
    pub(crate) async fn remove_batch_output(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        id: &str,
    ) -> Result<(), UpstreamError> {
        self.pinned(d.base_url)?;
        let attempt = Attempt::bare(d, credentials);
        for name in self.list_objects(&attempt, &format!("{OUT}{id}/")).await? {
            self.delete_object(&attempt, &name).await?;
        }
        Ok(())
    }
}
