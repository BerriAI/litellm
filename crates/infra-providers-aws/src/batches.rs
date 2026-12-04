//! Bedrock batch inference (design §7.4.2 E-P5T21-6): `CreateModelInvocationJob` over S3 input and
//! output in the deployment's bucket. The OpenAI batch lines of the input file become
//! `{"recordId", "modelInput"}` lines whose `modelInput` is the Converse body of the chat request
//! (`modelInvocationType = Converse`), the custom ids are kept in a side object by row number, and
//! the output rows are translated back when the client reads the output file, which is the virtual
//! file `litellm/batch-out/{id}` over the objects of the job's output directory. Only
//! `/v1/chat/completions` lines are served.

use std::collections::BTreeSet;

use bytes::Bytes;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::normalize::CacheWriteTtl;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_providers_core::services::wire::batch_total;
use litellm_ports::provider::{
    BatchesProvider, Call, CancelAck, DeploymentView, JobPoll, JobTerminal, ProviderFuture,
    ProviderJobRef, ResolvedCredentials, UpstreamError, upstream_model_of,
};
use litellm_protocol::{Extra, Nullable, batches, chat};
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::converse;
use crate::rerank::partition_of;
use crate::s3::{MAX_OBJECT_BYTES, bucket_of, is_object, require_sigv4, uri};
use crate::transport::{Attempt, Wire, region_of};
use crate::{BedrockAdapter, MAX_RESPONSE_BYTES, Meta, malformed, refused};

pub(crate) const FILES: &str = "litellm/files/";
pub(crate) const OUT: &str = "litellm/batch-out/";
pub(crate) const ERRORS: &str = "litellm/batch-error/";
const IN: &str = "litellm/batch-in/";
const ENDPOINT: &str = "/v1/chat/completions";
const SERVICE: &str = "bedrock";
const JSON: &str = "application/json";
const REF_SEPARATOR: char = '|';
const ID_LEN: usize = 26;
const JOB_ID_LEN: usize = 12;
const RECORD_WIDTH: usize = 11;
const MAX_ROLE_BYTES: usize = 512;
const OUTPUT_SUFFIX: &str = ".jsonl.out";
const MAX_OUTPUT_BYTES: usize = 4 * MAX_OBJECT_BYTES;
/// Deployment parameter: the IAM role Bedrock assumes to read and write the batch objects. Like
/// the bucket, it is read only from the deployment's own parameters, never from the environment.
pub const PARAM_ROLE_ARN: &str = "role_arn";

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn misconfigured(what: &'static str) -> UpstreamError {
    tracing::error!(what, "bedrock_deployment_misconfigured");
    refused(UpstreamErrorClass::Server)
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
    for line in raw
        .split(|b| *b == b'\n')
        .filter(|line| !line.iter().all(u8::is_ascii_whitespace))
    {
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
        let (body, ttl) = converse::build(&request, d, &[])?;
        if ttl != CacheWriteTtl::FiveMinutes {
            return Err(bad_request());
        }
        let record = format!("{:0width$}", custom_ids.len(), width = RECORD_WIDTH);
        serde_json::to_writer(&mut jsonl, &json!({"recordId": record, "modelInput": body}))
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

/// The IAM role of the deployment, in the partition of its signing region.
fn role_of<'a>(d: &'a DeploymentView<'_>, region: &str) -> Result<&'a str, UpstreamError> {
    let role = d
        .provider_params
        .get(PARAM_ROLE_ARN)
        .map(String::as_str)
        .ok_or_else(|| misconfigured("bedrock_role_arn_missing"))?;
    let prefix = format!("arn:{}:iam::", partition_of(region));
    let tail = role
        .strip_prefix(prefix.as_str())
        .and_then(|rest| rest.split_once(":role/"));
    let valid = role.len() <= MAX_ROLE_BYTES
        && tail.is_some_and(|(account, name)| {
            account.len() == 12
                && account.bytes().all(|b| b.is_ascii_digit())
                && !name.is_empty()
                && name.bytes().all(|b| {
                    b.is_ascii_alphanumeric()
                        || matches!(b, b'+' | b'=' | b',' | b'.' | b'@' | b'_' | b'-' | b'/')
                })
        });
    if valid {
        Ok(role)
    } else {
        Err(misconfigured("bedrock_role_arn"))
    }
}

/// The control-plane URL of the deployment's `bedrock-runtime` endpoint, in the same region and
/// partition. An endpoint the platform overrode is used as is.
pub fn control_url(base: &Url, path: &str) -> Result<String, UpstreamError> {
    let mut url = base.clone();
    if let Some(rest) = base
        .host_str()
        .and_then(|host| host.strip_prefix("bedrock-runtime"))
    {
        url.set_host(Some(&format!("bedrock{rest}")))
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
    }
    Ok(format!("{}{path}", url.as_str().trim_end_matches('/')))
}

/// The 12-character identifier of a job ARN of this deployment's region and partition.
fn job_identifier<'a>(arn: &'a str, region: &str) -> Option<&'a str> {
    let mut fields = arn.splitn(6, ':');
    let (scheme, partition, service, found, account, resource) = (
        fields.next()?,
        fields.next()?,
        fields.next()?,
        fields.next()?,
        fields.next()?,
        fields.next()?,
    );
    let identifier = resource.strip_prefix("model-invocation-job/")?;
    (scheme == "arn"
        && partition == partition_of(region)
        && service == "bedrock"
        && found == region
        && account.len() == 12
        && account.bytes().all(|b| b.is_ascii_digit())
        && identifier.len() == JOB_ID_LEN
        && identifier
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()))
    .then_some(identifier)
}

struct JobRef<'a> {
    id: &'a str,
    arn: &'a str,
}

impl<'a> JobRef<'a> {
    fn parse(job: &'a ProviderJobRef, region: &str) -> Result<JobRef<'a>, UpstreamError> {
        let (id, arn) = job
            .expose()
            .split_once(REF_SEPARATOR)
            .filter(|(id, arn)| is_id(id) && job_identifier(arn, region).is_some())
            .ok_or_else(|| refused(UpstreamErrorClass::Server))?;
        Ok(JobRef { id, arn })
    }

    fn identifier(&self, region: &str) -> Result<&'a str, UpstreamError> {
        job_identifier(self.arn, region).ok_or_else(|| refused(UpstreamErrorClass::Server))
    }
}

#[derive(Deserialize)]
struct Created {
    #[serde(rename = "jobArn")]
    arn: String,
}

#[derive(Deserialize)]
struct Job {
    status: Option<String>,
    #[serde(rename = "jobArn")]
    arn: Option<String>,
    #[serde(rename = "totalRecordCount")]
    total: Option<u64>,
    #[serde(rename = "successRecordCount")]
    successful: Option<u64>,
    #[serde(rename = "errorRecordCount")]
    failed: Option<u64>,
    #[serde(rename = "outputDataConfig")]
    output: Option<Value>,
}

fn phase(status: &str) -> (&'static str, Option<JobTerminal>) {
    match status {
        "Completed" | "PartiallyCompleted" => ("completed", Some(JobTerminal::Completed)),
        "Failed" => ("failed", Some(JobTerminal::Failed)),
        "Stopped" => ("cancelled", Some(JobTerminal::Cancelled)),
        "Expired" => ("expired", Some(JobTerminal::Expired)),
        "Stopping" => ("cancelling", None),
        _ => ("in_progress", None),
    }
}

fn status_of(
    job: &JobRef<'_>,
    wire: &Job,
    expected_directory: &str,
) -> Result<(batches::Batch, Option<JobTerminal>), UpstreamError> {
    let state = wire.status.as_deref().ok_or_else(malformed)?;
    let (literal, terminal) = phase(state);
    if wire.arn.as_deref().is_some_and(|arn| arn != job.arn) {
        return Err(malformed());
    }
    if let Some(found) = wire
        .output
        .as_ref()
        .and_then(|output| output.pointer("/s3OutputDataConfig/s3Uri"))
        .and_then(Value::as_str)
        && !found.starts_with(expected_directory)
    {
        tracing::error!("bedrock_batch_output_is_outside_the_gateway_prefix");
        return Err(malformed());
    }
    let successful = wire.successful.unwrap_or(0);
    let failed = wire.failed.unwrap_or(0);
    let has_rows = match terminal {
        Some(JobTerminal::Completed) => true,
        Some(JobTerminal::Cancelled | JobTerminal::Failed | JobTerminal::Expired) => successful > 0,
        None => false,
    };
    let file = |prefix: &str, wanted: bool| {
        if wanted {
            Nullable::Value(format!("{prefix}{}", job.id))
        } else {
            Nullable::Null
        }
    };
    let request_counts = wire.total.map(|total| batches::RequestCounts {
        total,
        completed: successful,
        failed,
        extra: Extra::default(),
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

#[derive(Deserialize)]
struct OutputRow {
    #[serde(rename = "recordId")]
    record: Option<String>,
    #[serde(rename = "modelOutput")]
    output: Option<Value>,
    error: Option<Value>,
}

impl OutputRow {
    fn index(&self) -> Result<usize, UpstreamError> {
        self.record
            .as_deref()
            .filter(|record| !record.is_empty() && record.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|record| record.parse().ok())
            .ok_or_else(malformed)
    }

    fn failed(&self) -> bool {
        match &self.error {
            None | Some(Value::Null) => false,
            Some(Value::Object(fields)) => !fields.is_empty(),
            Some(_) => true,
        }
    }

    fn answer(&self) -> Option<&Value> {
        self.output
            .as_ref()
            .filter(|output| output.as_object().is_some_and(|fields| !fields.is_empty()))
    }
}

fn sum(total: &mut Usage, row: &Usage) -> Option<()> {
    total.input_uncached = total.input_uncached.checked_add(row.input_uncached)?;
    total.cache_read = total.cache_read.checked_add(row.cache_read)?;
    total.cache_write_5m = total.cache_write_5m.checked_add(row.cache_write_5m)?;
    total.output_text = total.output_text.checked_add(row.output_text)?;
    total.output_reasoning = total.output_reasoning.checked_add(row.output_reasoning)?;
    total.requests = total.requests.checked_add(1)?;
    Some(())
}

impl BatchesProvider for BedrockAdapter {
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

impl BedrockAdapter {
    async fn control(
        &self,
        attempt: &Attempt<'_>,
        method: Method,
        path: &str,
        body: Bytes,
    ) -> Result<Bytes, UpstreamError> {
        require_sigv4(attempt.credentials)?;
        let url = control_url(attempt.deployment.base_url, path)?;
        let wire = Wire {
            method,
            content_type: (!body.is_empty()).then_some(JSON),
            accept: JSON,
            target: None,
            extra_headers: Vec::new(),
        };
        let out = self
            .outbound_wire(attempt, &url, SERVICE, "", body, wire)
            .await?;
        self.exchange(out, attempt, MAX_RESPONSE_BYTES).await
    }

    async fn batch_submit(
        &self,
        call: Call<'_, batches::CreateRequest>,
    ) -> Result<ProviderJobRef, UpstreamError> {
        let d = call.deployment;
        let bucket = bucket_of(d)?;
        let region = region_of(d, "").ok_or_else(|| misconfigured("bedrock_region_unresolved"))?;
        let role = role_of(d, &region)?;
        require_sigv4(call.credentials)?;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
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
        let id = self.deps.ids.ulid().to_string().to_lowercase();
        let input = format!("{IN}{id}.jsonl");
        let ids = format!("{IN}{id}.ids.json");
        let names = serde_json::to_vec(&translated.custom_ids)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        self.put_object(&attempt, &input, translated.jsonl).await?;
        self.put_object(&attempt, &ids, Bytes::from(names)).await?;
        let body = json!({
            "jobName": format!("litellm{id}"),
            "modelId": model,
            "roleArn": role,
            "clientRequestToken": id,
            "modelInvocationType": "Converse",
            "inputDataConfig": {"s3InputDataConfig": {
                "s3Uri": uri(bucket, &input), "s3InputFormat": "JSONL"
            }},
            "outputDataConfig": {"s3OutputDataConfig": {
                "s3Uri": uri(bucket, &format!("{OUT}{id}/"))
            }}
        });
        match self.create_job(&attempt, &region, &body).await {
            Ok(arn) => Ok(ProviderJobRef::new(format!("{id}{REF_SEPARATOR}{arn}"))),
            Err(error) => {
                self.discard(&attempt, &[&input, &ids]).await;
                Err(error)
            }
        }
    }

    async fn create_job(
        &self,
        attempt: &Attempt<'_>,
        region: &str,
        body: &Value,
    ) -> Result<String, UpstreamError> {
        let bytes = serde_json::to_vec(body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let answer = self
            .control(
                attempt,
                Method::POST,
                "/model-invocation-job",
                Bytes::from(bytes),
            )
            .await?;
        let created: Created = serde_json::from_slice(&answer).map_err(|_| malformed())?;
        job_identifier(&created.arn, region).ok_or_else(malformed)?;
        Ok(created.arn)
    }

    async fn discard(&self, attempt: &Attempt<'_>, objects: &[&str]) {
        for object in objects {
            if let Err(error) = self.delete_object(attempt, object).await {
                tracing::warn!(
                    class = error.class.name(),
                    "bedrock_batch_input_not_removed"
                );
            }
        }
    }

    async fn fetch_job(
        &self,
        attempt: &Attempt<'_>,
        region: &str,
        job: &JobRef<'_>,
    ) -> Result<Job, UpstreamError> {
        let path = format!("/model-invocation-job/{}", job.identifier(region)?);
        let answer = self
            .control(attempt, Method::GET, &path, Bytes::new())
            .await?;
        serde_json::from_slice(&answer).map_err(|_| malformed())
    }

    fn region_for(d: &DeploymentView<'_>) -> Result<String, UpstreamError> {
        region_of(d, "").ok_or_else(|| misconfigured("bedrock_region_unresolved"))
    }

    async fn batch_poll(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<JobPoll<batches::Batch>, UpstreamError> {
        let region = Self::region_for(d)?;
        let job = JobRef::parse(job, &region)?;
        let attempt = Attempt::bare(d, credentials);
        let wire = match self.fetch_job(&attempt, &region, &job).await {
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
        let region = Self::region_for(d)?;
        let job = JobRef::parse(job, &region)?;
        let attempt = Attempt::bare(d, credentials);
        let path = format!("/model-invocation-job/{}/stop", job.identifier(&region)?);
        match self
            .control(&attempt, Method::POST, &path, Bytes::new())
            .await
        {
            Ok(_) => Ok(CancelAck::Accepted),
            Err(error) if error.status == Some(400) => Ok(CancelAck::AlreadyTerminal),
            Err(error) => Err(error),
        }
    }

    /// The rows of every `.jsonl.out` object of a job's output directory, read one object at a
    /// time.
    async fn output_rows(
        &self,
        attempt: &Attempt<'_>,
        id: &str,
    ) -> Result<Vec<OutputRow>, UpstreamError> {
        let names = self.list_objects(attempt, &format!("{OUT}{id}/")).await?;
        let mut rows = Vec::new();
        let mut read = 0usize;
        for name in names.iter().filter(|name| name.ends_with(OUTPUT_SUFFIX)) {
            let bytes = self.get_object(attempt, name).await?;
            read = read.saturating_add(bytes.len());
            if read > MAX_OUTPUT_BYTES {
                return Err(malformed());
            }
            for line in bytes
                .split(|b| *b == b'\n')
                .filter(|line| !line.iter().all(u8::is_ascii_whitespace))
            {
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
        let region = Self::region_for(d)?;
        let job = JobRef::parse(job, &region)?;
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
                    converse::response(
                        &bytes,
                        &Meta::new(&self.deps, &model),
                        CacheWriteTtl::FiveMinutes,
                    )
                    .ok()
                })
                .map(|(_, usage)| usage)
                .filter(|usage| usage.usage_source == UsageSource::Upstream);
            let counted = match usage {
                Some(usage) => sum(&mut total, &usage),
                None => {
                    tracing::warn!("bedrock_batch_row_usage_unreadable");
                    total.usage_source = UsageSource::Estimated;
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
        attempt: &Attempt<'_>,
        view: &View<'_>,
    ) -> Result<Bytes, UpstreamError> {
        let id = view.id();
        let names: Vec<String> = serde_json::from_slice(
            &self
                .get_object(attempt, &format!("{IN}{id}.ids.json"))
                .await?,
        )
        .map_err(|_| malformed())?;
        let d = attempt.deployment;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let mut out = Vec::new();
        for row in self.output_rows(attempt, id).await? {
            let custom_id = names.get(row.index()?).ok_or_else(malformed)?;
            let line_id = format!(
                "batch_req_{}",
                self.deps.ids.ulid().to_string().to_lowercase()
            );
            let line = match (view, row.failed(), row.answer()) {
                (View::Output(_), false, Some(answer)) => {
                    let bytes = serde_json::to_vec(answer)
                        .map_err(|_| refused(UpstreamErrorClass::Server))?;
                    let (response, _) = converse::response(
                        &bytes,
                        &Meta::new(&self.deps, &model),
                        CacheWriteTtl::FiveMinutes,
                    )?;
                    json!({
                        "id": line_id,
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
                    "id": line_id,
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
        attempt: &Attempt<'_>,
        id: &str,
    ) -> Result<(), UpstreamError> {
        for name in self.list_objects(attempt, &format!("{OUT}{id}/")).await? {
            self.delete_object(attempt, &name).await?;
        }
        Ok(())
    }
}
