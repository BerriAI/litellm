//! Vertex AI video generation (design §7.4.2 E-P5T22-4): Veo through the publisher
//! `predictLongRunning` method, polled with `fetchPredictOperation`. The clip comes back inline
//! because no `storageUri` is ever sent, so the gateway needs no bucket. The operation carries no
//! duration, so the job reference holds the requested seconds and size beside the operation name,
//! and the finished job is billed for those seconds. Remix, edit and extension are refused.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_providers_core::services::wire::video_usage;
use litellm_ports::provider::{
    Call, CancelAck, DeploymentView, JobPoll, JobTerminal, ProviderFuture, ProviderJobRef,
    ResolvedCredentials, UpstreamError, VideoProvider, VideoRequest, upstream_model_of,
};
use litellm_protocol::video;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::vertex::{Publisher, VertexAdapter, model_url, publisher_of};
use crate::{Attempt, JSON, MAX_RESPONSE_BYTES, malformed, refused};

const MODEL_PREFIX: &str = "veo-";
const GOOGLE: &str = "google";
const DURATIONS: [u64; 3] = [4, 6, 8];
const ASPECT_RATIOS: [(u32, u32); 2] = [(16, 9), (9, 16)];
const RESOLUTIONS: [(u32, &str); 3] = [(720, "720p"), (1080, "1080p"), (2160, "4k")];
const REF_SEPARATOR: char = '|';
const UNSUPPORTED: u16 = 501;

pub(crate) fn serves(model: &str) -> bool {
    model.starts_with(MODEL_PREFIX)
}

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn size_parameters(size: &str) -> Result<(String, &'static str), UpstreamError> {
    let (width, height) = litellm_ports::media::pixels_of(size).ok_or_else(bad_request)?;
    let divisor = gcd(width, height);
    if divisor == 0 {
        return Err(bad_request());
    }
    let ratio = (width / divisor, height / divisor);
    if !ASPECT_RATIOS.contains(&ratio) {
        return Err(bad_request());
    }
    let resolution = RESOLUTIONS
        .iter()
        .find(|(short, _)| *short == width.min(height))
        .map(|(_, label)| *label)
        .ok_or_else(bad_request)?;
    Ok((format!("{}:{}", ratio.0, ratio.1), resolution))
}

fn is_operation_name(name: &str) -> bool {
    let token = |segment: &str| {
        segment != "."
            && segment != ".."
            && !segment.contains(':')
            && !segment.contains('@')
            && crate::is_path_token(segment)
    };
    let parts: Vec<&str> = name.split('/').collect();
    let [
        "projects",
        project,
        "locations",
        location,
        "publishers",
        "google",
        "models",
        model,
        "operations",
        id,
    ] = parts.as_slice()
    else {
        return false;
    };
    [project, location, model, id]
        .into_iter()
        .all(|segment| token(segment))
}

struct JobFacts<'a> {
    seconds: u64,
    size: &'a str,
    operation: &'a str,
}

impl<'a> JobFacts<'a> {
    fn parse(job: &'a ProviderJobRef) -> Result<JobFacts<'a>, UpstreamError> {
        let mut parts = job.expose().splitn(3, REF_SEPARATOR);
        let (Some(seconds), Some(size), Some(operation)) =
            (parts.next(), parts.next(), parts.next())
        else {
            return Err(refused(UpstreamErrorClass::Server));
        };
        let seconds = seconds
            .parse::<u64>()
            .ok()
            .filter(|seconds| DURATIONS.contains(seconds))
            .ok_or_else(|| refused(UpstreamErrorClass::Server))?;
        if !is_operation_name(operation) {
            return Err(refused(UpstreamErrorClass::Server));
        }
        Ok(JobFacts {
            seconds,
            size,
            operation,
        })
    }

    fn id(&self) -> &str {
        self.operation.rsplit('/').next().unwrap_or(self.operation)
    }

    fn video(&self, model: &str, status: &str) -> video::Video {
        video::Video {
            id: self.id().to_owned(),
            status: status.to_owned(),
            object: Some("video".to_owned()),
            model: Some(model.to_owned()),
            size: Some(self.size.to_owned()).filter(|size| !size.is_empty()),
            seconds: Some(self.seconds.to_string()),
            progress: None,
            completed_at: litellm_protocol::Nullable::Absent,
            extra: litellm_protocol::Extra::default(),
        }
    }
}

#[derive(Deserialize)]
struct Started {
    name: String,
}

#[derive(Deserialize)]
struct Operation {
    #[serde(default)]
    done: bool,
    error: Option<Value>,
    response: Option<Finished>,
}

#[derive(Deserialize)]
struct Finished {
    #[serde(default)]
    videos: Vec<Clip>,
}

#[derive(Deserialize)]
struct Clip {
    #[serde(rename = "bytesBase64Encoded")]
    bytes: Option<String>,
}

fn clip_bytes(operation: &Operation) -> Option<&str> {
    operation
        .response
        .as_ref()?
        .videos
        .iter()
        .find_map(|clip| clip.bytes.as_deref().filter(|bytes| !bytes.is_empty()))
}

fn submit_body(request: &video::CreateRequest) -> Result<(Value, u64), UpstreamError> {
    if !request.extra.is_empty() {
        return Err(bad_request());
    }
    let seconds = request
        .seconds
        .as_deref()
        .and_then(|text| text.parse::<u64>().ok())
        .filter(|seconds| DURATIONS.contains(seconds))
        .ok_or_else(bad_request)?;
    let mut parameters = serde_json::Map::new();
    parameters.insert("sampleCount".to_owned(), json!(1));
    parameters.insert("durationSeconds".to_owned(), json!(seconds));
    if let Some(size) = request.size.as_deref() {
        let (aspect, resolution) = size_parameters(size)?;
        parameters.insert("aspectRatio".to_owned(), Value::String(aspect));
        parameters.insert("resolution".to_owned(), json!(resolution));
    }
    let body = json!({
        "instances": [{"prompt": request.prompt}],
        "parameters": parameters
    });
    Ok((body, seconds))
}

impl VideoProvider for VertexAdapter {
    fn submit<'a>(&'a self, call: Call<'a, VideoRequest>) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(self.video_submit(call))
    }

    fn poll<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<video::Video>> {
        Box::pin(self.video_poll(d, c, job))
    }

    fn cancel<'a>(
        &'a self,
        _d: &'a DeploymentView<'a>,
        _c: &'a ResolvedCredentials,
        _job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        Box::pin(std::future::ready(Err(UpstreamError {
            status: Some(UNSUPPORTED),
            ..bad_request()
        })))
    }

    fn finalize<'a>(
        &'a self,
        _d: &'a DeploymentView<'a>,
        _c: &'a ResolvedCredentials,
        _job: &'a ProviderJobRef,
        status: &'a video::Video,
    ) -> ProviderFuture<'a, Usage> {
        Box::pin(std::future::ready(Ok(video_usage(status))))
    }

    fn content_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, BoxStream<'static, Result<Bytes, UpstreamError>>> {
        Box::pin(self.video_content(d, c, job))
    }
}

impl VertexAdapter {
    fn veo_model(&self, d: &DeploymentView<'_>) -> Result<String, UpstreamError> {
        self.pinned(d.base_url)?;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        if !serves(&model) || publisher_of(d) != Publisher::Google {
            return Err(bad_request());
        }
        Ok(model)
    }

    async fn video_submit(
        &self,
        call: Call<'_, VideoRequest>,
    ) -> Result<ProviderJobRef, UpstreamError> {
        let d = call.deployment;
        let model = self.veo_model(d)?;
        let attempt = Attempt::of(&call);
        let VideoRequest::Create(request) = call.request else {
            return Err(bad_request());
        };
        let (body, seconds) = submit_body(&request)?;
        let url = model_url(d, GOOGLE, &model, "predictLongRunning", None)?;
        let bytes = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let out = self.sender.post(&attempt, &url, Bytes::from(bytes), JSON)?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        let started: Started = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        if !is_operation_name(&started.name) {
            return Err(malformed());
        }
        let size = request.size.as_deref().unwrap_or_default();
        Ok(ProviderJobRef::new(format!(
            "{seconds}{REF_SEPARATOR}{size}{REF_SEPARATOR}{}",
            started.name
        )))
    }

    async fn video_fetch(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        model: &str,
        facts: &JobFacts<'_>,
    ) -> Result<Operation, UpstreamError> {
        let attempt = Attempt::bare(d, credentials);
        let url = model_url(d, GOOGLE, model, "fetchPredictOperation", None)?;
        let body = serde_json::to_vec(&json!({"operationName": facts.operation}))
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let out = self.sender.post(&attempt, &url, Bytes::from(body), JSON)?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        serde_json::from_slice(&bytes).map_err(|_| malformed())
    }

    async fn video_poll(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<JobPoll<video::Video>, UpstreamError> {
        let model = self.veo_model(d)?;
        let facts = JobFacts::parse(job)?;
        let operation = match self.video_fetch(d, credentials, &model, &facts).await {
            Ok(operation) => operation,
            Err(error) if error.status == Some(404) => return Ok(JobPoll::NotFound),
            Err(error) => return Err(error),
        };
        if !operation.done {
            return Ok(JobPoll::Running(facts.video(&model, "in_progress")));
        }
        if operation.error.is_some() {
            return Ok(JobPoll::Terminal(
                facts.video(&model, "failed"),
                JobTerminal::Failed,
            ));
        }
        if clip_bytes(&operation).is_some() {
            return Ok(JobPoll::Terminal(
                facts.video(&model, "completed"),
                JobTerminal::Completed,
            ));
        }
        if operation
            .response
            .as_ref()
            .is_some_and(|response| response.videos.is_empty())
        {
            return Ok(JobPoll::Terminal(
                facts.video(&model, "failed"),
                JobTerminal::Failed,
            ));
        }
        Err(malformed())
    }

    async fn video_content(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<BoxStream<'static, Result<Bytes, UpstreamError>>, UpstreamError> {
        let model = self.veo_model(d)?;
        let facts = JobFacts::parse(job)?;
        let operation = self.video_fetch(d, credentials, &model, &facts).await?;
        let encoded = clip_bytes(&operation).ok_or_else(malformed)?;
        let clip = STANDARD.decode(encoded).map_err(|_| malformed())?;
        Ok(stream::once(std::future::ready(Ok(Bytes::from(clip)))).boxed())
    }
}
